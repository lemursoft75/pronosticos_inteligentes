"""Motor de pronóstico de ventas mensuales.

Flujo:
1. ``preparar_datos`` convierte el Excel "ancho" (una fila por artículo-año,
   una columna por mes) en una serie mensual limpia por artículo.
2. ``pronosticar`` evalúa cada modelo con un backtest de origen móvil
   (varios cortes de 12 meses), elige el de menor WAPE por artículo,
   reentrena TODOS los modelos con el histórico completo y pronostica desde
   el mes siguiente al último dato hasta diciembre del año objetivo.
"""
from __future__ import annotations

import logging
import unicodedata
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

MESES = ['enero', 'febrero', 'marzo', 'abril', 'mayo', 'junio',
         'julio', 'agosto', 'septiembre', 'octubre', 'noviembre', 'diciembre']

HORIZONTE_VALIDACION = 12  # meses que se pronostican en cada corte del backtest
MAX_CORTES = 3


# --------------------------------------------------------------------------
# Preparación de datos
# --------------------------------------------------------------------------

def _normalizar_nombre(col) -> str:
    """'Artículo ' -> 'articulo', 'Año' -> 'año' (la ñ se conserva)."""
    texto = str(col).strip().lower().replace(' ', '_')
    texto = texto.replace('ñ', '\0')
    texto = ''.join(c for c in unicodedata.normalize('NFD', texto)
                    if unicodedata.category(c) != 'Mn')
    return texto.replace('\0', 'ñ')


def preparar_datos(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Convierte el formato ancho a largo: columnas ``articulo, fecha, ventas``.

    - Valida columnas obligatorias y que los meses sean numéricos.
    - Suma filas duplicadas artículo-año (con advertencia).
    - Recorta meses vacíos al inicio/fin de cada artículo (años parciales).
    - Interpola huecos internos (con advertencia).
    """
    advertencias: list[str] = []
    df = df.dropna(how='all').dropna(axis=1, how='all').copy()
    df.columns = [_normalizar_nombre(c) for c in df.columns]
    df = df.rename(columns={'ano': 'año', 'anio': 'año', 'producto': 'articulo'})

    faltantes = [c for c in ('articulo', 'año') if c not in df.columns]
    if faltantes:
        raise ValueError(f"❌ Faltan columnas obligatorias: {', '.join(faltantes)}. "
                         "El archivo debe tener 'Artículo', 'Año' y una columna por mes (Enero…Diciembre).")
    meses_presentes = [m for m in MESES if m in df.columns]
    if not meses_presentes:
        raise ValueError("❌ No se encontró ninguna columna de mes (Enero…Diciembre).")
    if len(meses_presentes) < 12:
        faltan = [m for m in MESES if m not in meses_presentes]
        advertencias.append(f"⚠️ Columnas de mes ausentes (se tratan como vacías): {', '.join(faltan)}.")

    df['año'] = pd.to_numeric(df['año'], errors='coerce')
    if df['año'].isna().any():
        filas = (df.index[df['año'].isna()] + 2).tolist()
        raise ValueError(f"❌ Hay registros sin año válido (filas de Excel aprox.: {filas[:10]}).")
    df['año'] = df['año'].astype(int)
    df['articulo'] = df['articulo'].astype(str).str.strip()

    for m in meses_presentes:
        original = df[m]
        df[m] = pd.to_numeric(original, errors='coerce')
        malos = original.notna() & df[m].isna()
        if malos.any():
            advertencias.append(f"⚠️ {int(malos.sum())} celda(s) no numéricas en '{m}' se ignoraron.")
    negativos = (df[meses_presentes] < 0).sum().sum()
    if negativos:
        advertencias.append(f"⚠️ Hay {int(negativos)} valor(es) negativos (devoluciones?). Se conservan tal cual.")

    dup = df.duplicated(subset=['articulo', 'año'], keep=False)
    if dup.any():
        pares = df.loc[dup, ['articulo', 'año']].drop_duplicates()
        advertencias.append(
            f"⚠️ {len(pares)} combinación(es) artículo-año duplicadas; sus ventas se sumaron: "
            + ', '.join(f"{a} {y}" for a, y in pares.head(5).itertuples(index=False)))
    df = df.groupby(['articulo', 'año'], as_index=False)[meses_presentes].sum(min_count=1)

    largo = df.melt(id_vars=['articulo', 'año'], value_vars=meses_presentes,
                    var_name='mes', value_name='ventas')
    largo['fecha'] = pd.to_datetime(dict(year=largo['año'],
                                         month=largo['mes'].map({m: i + 1 for i, m in enumerate(MESES)}),
                                         day=1))

    series = []
    for articulo, g in largo.groupby('articulo', sort=False):
        s = g.set_index('fecha')['ventas'].sort_index()
        validos = s.dropna()
        if validos.empty:
            advertencias.append(f"⚠️ '{articulo}' no tiene ventas registradas; se omite.")
            continue
        idx = pd.date_range(validos.index.min(), validos.index.max(), freq='MS')
        s = s.reindex(idx)
        huecos = int(s.isna().sum())
        if huecos:
            advertencias.append(f"⚠️ '{articulo}': {huecos} mes(es) vacíos dentro del histórico se interpolaron.")
            s = s.interpolate(limit_direction='both')
        series.append(pd.DataFrame({'articulo': articulo, 'fecha': idx, 'ventas': s.values}))

    if not series:
        raise ValueError("❌ El archivo no contiene ventas utilizables.")
    return pd.concat(series, ignore_index=True), advertencias


# --------------------------------------------------------------------------
# Modelos: cada uno recibe una serie (índice mensual 'MS') y un horizonte h,
# y devuelve un array de h pronósticos.
# --------------------------------------------------------------------------

def _repetir_estacional(y: np.ndarray, h: int, factor: float = 1.0) -> np.ndarray:
    hist = list(y[-12:])
    out = []
    for _ in range(h):
        v = hist[-12] * factor
        out.append(v)
        hist.append(v)
    return np.array(out)


def modelo_naive_estacional(y: pd.Series, h: int) -> np.ndarray:
    """Mismo mes del año anterior."""
    return _repetir_estacional(y.values, h)


def modelo_naive_crecimiento(y: pd.Series, h: int) -> np.ndarray:
    """Mismo mes del año anterior × crecimiento de los últimos 12 meses."""
    v = y.values
    previo = v[-24:-12].sum()
    g = v[-12:].sum() / previo if previo > 0 else 1.0
    return _repetir_estacional(v, h, float(np.clip(g, 0.5, 2.0)))


def modelo_regresion_lineal(y: pd.Series, h: int) -> np.ndarray:
    """Tendencia lineal + efecto fijo por mes (estacionalidad)."""
    from sklearn.linear_model import LinearRegression

    def diseno(t, meses):
        X = np.zeros((len(t), 12))
        X[:, 0] = t
        for i, m in enumerate(meses):
            if m > 1:
                X[i, m - 1] = 1.0
        return X

    n = len(y)
    t = np.arange(n)
    modelo = LinearRegression().fit(diseno(t, y.index.month), y.values)
    fechas = pd.date_range(y.index[-1] + pd.offsets.MonthBegin(), periods=h, freq='MS')
    return modelo.predict(diseno(np.arange(n, n + h), fechas.month))


def modelo_ets(y: pd.Series, h: int) -> np.ndarray:
    """Holt-Winters con tendencia amortiguada."""
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    estacionalidad = 'mul' if (y > 0).all() else 'add'
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        ajuste = ExponentialSmoothing(y, trend='add', damped_trend=True, seasonal=estacionalidad,
                                      seasonal_periods=12, initialization_method='estimated').fit()
        return np.asarray(ajuste.forecast(h))


def modelo_sarima(y: pd.Series, h: int) -> np.ndarray:
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        ajuste = SARIMAX(y, order=(1, 0, 1), seasonal_order=(0, 1, 1, 12), trend='c',
                         enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
        return np.asarray(ajuste.forecast(h))


def modelo_prophet(y: pd.Series, h: int) -> np.ndarray:
    from prophet import Prophet
    for nombre in ('cmdstanpy', 'prophet'):
        logging.getLogger(nombre).setLevel(logging.ERROR)
    modo = 'multiplicative' if (y > 0).all() else 'additive'
    m = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False,
                seasonality_mode=modo)
    m.fit(pd.DataFrame({'ds': y.index, 'y': y.values}))
    futuro = m.make_future_dataframe(periods=h, freq='MS', include_history=False)
    return m.predict(futuro)['yhat'].values


# --- Modelos de árboles con variables de rezago (pronóstico recursivo) -----
# El objetivo se normaliza por el nivel de los últimos 12 meses para que los
# árboles puedan seguir tendencias (por sí solos no extrapolan).

def _variables(hist: np.ndarray, mes: int) -> tuple[list[float], float]:
    nivel = max(hist[-12:].mean(), 1e-9)
    nivel_previo = max(hist[-24:-12].mean(), 1e-9)
    x = [np.sin(2 * np.pi * mes / 12), np.cos(2 * np.pi * mes / 12), mes,
         hist[-1] / nivel, hist[-2] / nivel, hist[-3] / nivel,
         hist[-12] / nivel, hist[-11] / nivel, nivel / nivel_previo]
    return x, nivel


def _modelo_arboles(y: pd.Series, h: int, crear_modelo) -> np.ndarray:
    v = y.values.astype(float)
    X, objetivo = [], []
    for t in range(24, len(v)):
        x, nivel = _variables(v[:t], y.index[t].month)
        X.append(x)
        objetivo.append(v[t] / nivel)
    modelo = crear_modelo().fit(np.array(X), np.array(objetivo))
    hist = list(v)
    fechas = pd.date_range(y.index[-1] + pd.offsets.MonthBegin(), periods=h, freq='MS')
    out = []
    for f in fechas:
        x, nivel = _variables(np.array(hist), f.month)
        pred = float(modelo.predict(np.array([x]))[0]) * nivel
        out.append(pred)
        hist.append(pred)
    return np.array(out)


def modelo_random_forest(y: pd.Series, h: int) -> np.ndarray:
    from sklearn.ensemble import RandomForestRegressor
    return _modelo_arboles(y, h, lambda: RandomForestRegressor(n_estimators=200, min_samples_leaf=2,
                                                               random_state=42, n_jobs=1))


def modelo_xgboost(y: pd.Series, h: int) -> np.ndarray:
    from xgboost import XGBRegressor
    return _modelo_arboles(y, h, lambda: XGBRegressor(n_estimators=200, max_depth=3, learning_rate=0.05,
                                                      subsample=0.9, random_state=42, n_jobs=1))


@dataclass(frozen=True)
class Modelo:
    nombre: str
    funcion: object
    min_obs: int  # observaciones mínimas de entrenamiento


# El orden importa: ante empate gana el modelo más simple (primero en la lista).
MODELOS: dict[str, Modelo] = {m.nombre: m for m in [
    Modelo('Naive estacional', modelo_naive_estacional, 12),
    Modelo('Naive con crecimiento', modelo_naive_crecimiento, 24),
    Modelo('Regresión lineal', modelo_regresion_lineal, 24),
    Modelo('Holt-Winters (ETS)', modelo_ets, 24),
    Modelo('SARIMA', modelo_sarima, 36),
    Modelo('Prophet', modelo_prophet, 24),
    Modelo('Random Forest', modelo_random_forest, 36),
    Modelo('XGBoost', modelo_xgboost, 36),
]}
MODELOS_BASE = ('Naive estacional', 'Naive con crecimiento')


# --------------------------------------------------------------------------
# Métricas y backtest
# --------------------------------------------------------------------------

def calcular_metricas(reales: np.ndarray, pred: np.ndarray, escala_mase: float) -> dict:
    error = pred - reales
    total = np.abs(reales).sum()
    mae = float(np.abs(error).mean())
    return {
        'wape': float(np.abs(error).sum() / total) if total > 0 else np.nan,
        'mae': mae,
        'sesgo': float(error.sum() / total) if total > 0 else np.nan,
        'mase': mae / escala_mase if escala_mase > 0 else np.nan,
    }


def _ejecutar(modelo: Modelo, y: pd.Series, h: int) -> np.ndarray:
    pred = np.asarray(modelo.funcion(y, h), dtype=float)
    if pred.shape != (h,) or not np.isfinite(pred).all():
        raise RuntimeError('pronóstico inválido (NaN/inf)')
    return np.clip(pred, 0, None)  # no existen ventas negativas


def backtest(y: pd.Series, modelos: list[Modelo]) -> tuple[pd.DataFrame, list[str]]:
    """Origen móvil: entrena hasta el corte y pronostica los 12 meses siguientes."""
    filas, errores = [], []
    n = len(y)
    cortes = [n - HORIZONTE_VALIDACION * i for i in range(1, MAX_CORTES + 1)]
    cortes = [c for c in cortes if c >= 12]
    for corte in cortes:
        entreno, prueba = y.iloc[:corte], y.iloc[corte:corte + HORIZONTE_VALIDACION]
        # MASE: error del naive estacional dentro del entrenamiento
        v = entreno.values
        escala = float(np.abs(v[12:] - v[:-12]).mean()) if corte > 12 else np.nan
        for m in modelos:
            if corte < m.min_obs:
                continue
            try:
                pred = _ejecutar(m, entreno, len(prueba))
            except Exception as e:  # noqa: BLE001 - un modelo que falla no detiene a los demás
                errores.append(f"{m.nombre} (corte {entreno.index[-1]:%Y-%m}): {e}")
                continue
            filas.append({'modelo': m.nombre, 'corte': entreno.index[-1],
                          **calcular_metricas(prueba.values, pred, escala)})
    return pd.DataFrame(filas), errores


def _resumir(bt: pd.DataFrame) -> pd.DataFrame:
    """Promedia métricas sobre los cortes en los que TODOS los modelos se evaluaron
    (comparación justa)."""
    if bt.empty:
        return pd.DataFrame(columns=['modelo', 'wape', 'mae', 'sesgo', 'mase', 'cortes'])
    por_modelo = bt.groupby('modelo')['corte'].apply(set)
    comunes = set.intersection(*por_modelo)
    bt = bt[bt['corte'].isin(comunes)]
    res = bt.groupby('modelo', sort=False)[['wape', 'mae', 'sesgo', 'mase']].mean()
    res['cortes'] = len(comunes)
    orden = {nombre: i for i, nombre in enumerate(MODELOS)}
    res = res.reset_index()
    res['_orden'] = res['modelo'].map(orden)
    return res.sort_values(['wape', '_orden']).drop(columns='_orden').reset_index(drop=True)


# --------------------------------------------------------------------------
# Orquestación
# --------------------------------------------------------------------------

@dataclass
class ResultadoPronostico:
    año_objetivo: int
    historico: pd.DataFrame          # articulo, fecha, ventas
    pronosticos: pd.DataFrame        # articulo, fecha, modelo, pronostico
    metricas: pd.DataFrame           # articulo, modelo, wape, mae, sesgo, mase, cortes
    recomendado: dict[str, str]
    advertencias: list[str] = field(default_factory=list)

    def pronostico_recomendado(self) -> pd.DataFrame:
        """Pronóstico usando, para cada artículo, su modelo recomendado."""
        sel = self.pronosticos.merge(
            pd.DataFrame(list(self.recomendado.items()), columns=['articulo', 'modelo']))
        return sel.sort_values(['articulo', 'fecha']).reset_index(drop=True)

    @staticmethod
    def a_formato_ancho(pron: pd.DataFrame) -> pd.DataFrame:
        """articulo, modelo, año, enero…diciembre, total_anual."""
        df = pron.assign(año=pron['fecha'].dt.year, mes=pron['fecha'].dt.month.map(lambda m: MESES[m - 1]))
        ancho = df.pivot_table(index=['articulo', 'modelo', 'año'], columns='mes',
                               values='pronostico', aggfunc='sum')
        ancho = ancho.reindex(columns=[m for m in MESES if m in ancho.columns])
        ancho['total_anual'] = ancho.sum(axis=1)
        return ancho.reset_index()


def pronosticar(df_ancho: pd.DataFrame, modelos: list[str] | None = None,
                progreso=None) -> ResultadoPronostico:
    """Punto de entrada principal.

    ``modelos``: nombres de ``MODELOS`` a evaluar (por defecto, todos).
    ``progreso``: callback opcional ``f(fraccion, texto)``.
    """
    historico, advertencias = preparar_datos(df_ancho)
    seleccion = [MODELOS[n] for n in (modelos or MODELOS)]
    ultima_fecha = historico['fecha'].max()
    año_objetivo = int(ultima_fecha.year) + 1
    fin = pd.Timestamp(year=año_objetivo, month=12, day=1)

    pronosticos, metricas, recomendado = [], [], {}
    articulos = historico['articulo'].unique()
    for k, articulo in enumerate(articulos):
        if progreso:
            progreso(k / len(articulos), f"Analizando {articulo} ({k + 1}/{len(articulos)})")
        g = historico[historico['articulo'] == articulo]
        y = pd.Series(g['ventas'].values, index=pd.DatetimeIndex(g['fecha'], freq='MS'), name=articulo)

        if len(y) < 12:
            advertencias.append(f"⚠️ '{articulo}' tiene solo {len(y)} meses de historia (mínimo 12); se omite.")
            continue
        if y.index[-1] < ultima_fecha:
            advertencias.append(f"⚠️ '{articulo}': su último dato es {y.index[-1]:%Y-%m} "
                                f"(el resto llega a {ultima_fecha:%Y-%m}); el pronóstico cubre esos meses sin datos.")

        bt, errores = backtest(y, seleccion)
        for e in errores:
            advertencias.append(f"⚠️ '{articulo}': falló {e}")
        resumen = _resumir(bt)
        if resumen.empty:
            mejor = 'Naive estacional'
            advertencias.append(f"⚠️ '{articulo}': historia insuficiente para validar; "
                                "se usa Naive estacional sin métricas.")
        else:
            mejor = resumen.iloc[0]['modelo']
            if resumen.iloc[0]['cortes'] < 2:
                advertencias.append(f"ℹ️ '{articulo}': solo 1 año de validación; la elección de modelo es poco robusta.")
        recomendado[articulo] = mejor
        metricas.append(resumen.assign(articulo=articulo))

        # Reentrenar con TODO el histórico y pronosticar hasta diciembre del año objetivo
        h = (fin.year - y.index[-1].year) * 12 + fin.month - y.index[-1].month
        fechas = pd.date_range(y.index[-1] + pd.offsets.MonthBegin(), periods=h, freq='MS')
        for m in seleccion:
            if len(y) < m.min_obs:
                continue
            try:
                pred = _ejecutar(m, y, h)
            except Exception as e:  # noqa: BLE001
                advertencias.append(f"⚠️ '{articulo}': {m.nombre} falló en el pronóstico final: {e}")
                if m.nombre == mejor:
                    recomendado[articulo] = mejor = 'Naive estacional'
                continue
            pronosticos.append(pd.DataFrame({'articulo': articulo, 'fecha': fechas,
                                             'modelo': m.nombre, 'pronostico': pred}))
    if progreso:
        progreso(1.0, 'Listo')

    if not pronosticos:
        raise ValueError("❌ Ningún artículo tiene historia suficiente para pronosticar (mínimo 12 meses).")
    cols_met = ['articulo', 'modelo', 'wape', 'mae', 'sesgo', 'mase', 'cortes']
    return ResultadoPronostico(
        año_objetivo=año_objetivo,
        historico=historico,
        pronosticos=pd.concat(pronosticos, ignore_index=True),
        metricas=pd.concat(metricas, ignore_index=True)[cols_met] if metricas else pd.DataFrame(columns=cols_met),
        recomendado=recomendado,
        advertencias=advertencias,
    )
