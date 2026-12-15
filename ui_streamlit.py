import hashlib
import io

import pandas as pd
import streamlit as st

from convertir_a_formato import a_formato_app, detectar_columnas
from predictor import MESES, MODELOS, MODELOS_BASE, ResultadoPronostico, _normalizar_nombre, pronosticar

AUTOMATICO = "Automático (mejor modelo por artículo)"


@st.cache_data(show_spinner=False)
def leer_archivo(contenido: bytes, nombre: str) -> pd.DataFrame:
    if nombre.lower().endswith(".csv"):
        for codificacion in ("utf-8-sig", "latin-1"):
            try:
                return pd.read_csv(io.BytesIO(contenido), sep=None, engine="python", encoding=codificacion)
            except UnicodeDecodeError:
                continue
    return pd.read_excel(io.BytesIO(contenido))


def es_formato_app(df: pd.DataFrame) -> bool:
    cols = {_normalizar_nombre(c) for c in df.columns}
    return bool({"articulo", "producto"} & cols) and bool({"año", "ano", "anio"} & cols) and bool(set(MESES) & cols)


@st.cache_data(show_spinner="Convirtiendo a ventas mensuales…")
def convertir_cacheado(df: pd.DataFrame, fecha: str, articulo: str, ventas: str, top: int | None):
    return a_formato_app(df, fecha=fecha, articulo=articulo, ventas=ventas, top=top)


def convertir_en_app(crudo: pd.DataFrame):
    """Para archivos de transacciones (una fila por venta): elegir columnas y convertir."""
    st.info("Este archivo no viene en formato **Artículo / Año / Enero…Diciembre**. Parece un archivo de "
            "transacciones (una fila por venta), así que se sumarán las ventas por mes y por artículo. "
            "Revisa que las columnas detectadas sean las correctas.")
    det = detectar_columnas(crudo)
    columnas = [str(c) for c in crudo.columns]
    crudo = crudo.set_axis(columnas, axis=1)

    def indice(nombre):
        return columnas.index(str(nombre)) if nombre is not None and str(nombre) in columnas else None

    c1, c2, c3, c4 = st.columns(4)
    fecha = c1.selectbox("Columna de fecha", columnas, index=indice(det["fecha"]), placeholder="Elige…")
    articulo = c2.selectbox("Columna de artículo", columnas, index=indice(det["articulo"]), placeholder="Elige…",
                            help="Lo que quieres pronosticar por separado: producto, SKU, categoría…")
    ventas = c3.selectbox("Columna de ventas", columnas, index=indice(det["ventas"]), placeholder="Elige…",
                          help="Importe o unidades. Se suma por mes.")
    top = c4.number_input("Solo los N artículos con más ventas (0 = todos)", min_value=0, value=0, step=5)
    if not (fecha and articulo and ventas):
        st.warning("Elige las tres columnas para continuar.")
        return None, ""
    n_articulos = crudo[articulo].nunique()
    if n_articulos > 100 and not top:
        st.warning(f"La columna '{articulo}' tiene {n_articulos:,} valores distintos; el análisis será muy lento. "
                   "Elige una columna más agregada (p. ej. categoría) o limita a los N artículos principales.")
    try:
        df, avisos = convertir_cacheado(crudo, fecha, articulo, ventas, int(top) or None)
    except ValueError as e:
        st.error(f"❌ {e}")
        return None, ""
    for aviso in avisos:
        st.caption(f"• {aviso}")
    with st.expander(f"🔄 Datos convertidos: {df['Artículo'].nunique()} artículo(s), "
                     f"{df['Año'].min()}–{df['Año'].max()}"):
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.download_button("⬇️ Descargar datos convertidos", a_excel({"Historico": df}),
                           file_name="historico_mensual.xlsx")
    return df, f"{fecha}|{articulo}|{ventas}|{top}"


def a_excel(hojas: dict[str, pd.DataFrame]) -> bytes:
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        for nombre, df in hojas.items():
            df.to_excel(writer, sheet_name=nombre[:31], index=False)
    return buffer.getvalue()


def pct(x) -> str:
    return "—" if pd.isna(x) else f"{x:.1%}"


def main():
    st.set_page_config(page_title="Xibalbá Business", layout="wide")
    st.title("📈 Pronóstico Inteligente de Ventas")

    with st.expander("📝 Instrucciones de uso"):
        st.markdown(f"""
        1. **Carga un Excel o CSV**. Puede ser:
           - ventas mensuales: columnas `Artículo`, `Año` y `Enero` … `Diciembre`, o
           - transacciones (una fila por venta con fecha, artículo e importe): la app las suma por mes.

           El último año puede estar incompleto: se pronostican los meses que faltan y el año siguiente.
        2. Presiona **Analizar y pronosticar**. Cada modelo se valida con un *backtest* de hasta 3 años
           (entrena con el pasado y pronostica 12 meses que ya conocemos) y se elige, **por artículo**,
           el de menor error (WAPE).
        3. Los modelos finales se **reentrenan con todo el histórico** antes de pronosticar.
        4. Descarga el resultado en Excel.

        **Cómo leer las métricas**
        - **WAPE**: error total / ventas totales. 10 % = el pronóstico se desvía 10 % del volumen real.
        - **Sesgo**: positivo = sobrepronostica, negativo = subpronostica.
        - **MASE** < 1: el modelo le gana a "repetir el mismo mes del año anterior".
        - Los modelos **{' / '.join(MODELOS_BASE)}** son referencias simples: si un modelo sofisticado no les
          gana, no se recomienda.
        """)

    st.sidebar.header("Opciones")
    archivo = st.sidebar.file_uploader("📂 1. Cargar histórico de ventas", type=["xlsx", "xls", "csv"])
    modelos_sel = st.sidebar.multiselect("Modelos a evaluar", list(MODELOS), default=list(MODELOS),
                                         help="Quitar Prophet acelera mucho el análisis con muchos artículos.")

    if not archivo:
        st.info("Carga un archivo para comenzar.")
        return

    contenido = archivo.getvalue()
    try:
        crudo = leer_archivo(contenido, archivo.name)
    except Exception as e:  # noqa: BLE001
        st.error(f"❌ No se pudo leer el archivo: {e}")
        return

    with st.expander("📂 Datos cargados", expanded="resultado" not in st.session_state):
        vista = crudo.head(1000).copy()
        mixtas = vista.select_dtypes(include="object").columns
        vista[mixtas] = vista[mixtas].astype(str)  # columnas con tipos mezclados (p. ej. fechas y texto)
        st.dataframe(vista, use_container_width=True)
        if len(crudo) > 1000:
            st.caption(f"Mostrando 1,000 de {len(crudo):,} filas.")

    parametros = ""
    if es_formato_app(crudo):
        df = crudo
    else:
        df, parametros = convertir_en_app(crudo)
        if df is None:
            return

    # Si cambia el archivo o la conversión, se descartan los resultados anteriores.
    huella = hashlib.sha256(contenido + parametros.encode()).hexdigest()
    if st.session_state.get("huella") != huella:
        st.session_state.huella = huella
        st.session_state.pop("resultado", None)

    if st.button("🚀 2. Analizar y pronosticar", type="primary", disabled=not modelos_sel):
        barra = st.progress(0.0)
        try:
            st.session_state.resultado = pronosticar(df, modelos_sel,
                                                     progreso=lambda f, t: barra.progress(f, text=t))
            st.session_state.modelos_usados = list(modelos_sel)
        except ValueError as e:
            st.error(str(e))
        except Exception as e:  # noqa: BLE001
            st.error(f"Error inesperado durante el análisis: {e}")
        finally:
            barra.empty()

    r: ResultadoPronostico | None = st.session_state.get("resultado")
    if r is None:
        return
    if st.session_state.get("modelos_usados") != modelos_sel:
        st.warning("Cambiaste los modelos a evaluar; presiona **Analizar y pronosticar** de nuevo para aplicarlos.")

    if r.advertencias:
        with st.expander(f"⚠️ {len(r.advertencias)} advertencia(s) sobre los datos", expanded=True):
            for a in r.advertencias:
                st.write(a)

    # --- Resumen por artículo ---
    st.subheader(f"🔍 3. Modelo recomendado por artículo (pronóstico hasta dic-{r.año_objetivo})")
    filas = []
    for articulo, modelo in r.recomendado.items():
        met = r.metricas[r.metricas["articulo"] == articulo].set_index("modelo")
        fila = {"Artículo": articulo, "Modelo recomendado": modelo}
        if modelo in met.index:
            m = met.loc[modelo]
            base = met.loc[met.index.intersection(MODELOS_BASE), "wape"].min()
            fila.update({"WAPE": pct(m["wape"]), "Sesgo": pct(m["sesgo"]),
                         "MASE": "—" if pd.isna(m["mase"]) else f"{m['mase']:.2f}",
                         "WAPE mejor referencia": pct(base), "Años validados": int(m["cortes"])})
        filas.append(fila)
    st.dataframe(pd.DataFrame(filas), use_container_width=True, hide_index=True)

    # --- Pronóstico ---
    st.subheader("📊 4. Pronóstico")
    disponibles = [AUTOMATICO] + sorted(r.pronosticos["modelo"].unique(), key=list(MODELOS).index)
    eleccion = st.selectbox("Modelo a usar", disponibles)
    pron = (r.pronostico_recomendado() if eleccion == AUTOMATICO
            else r.pronosticos[r.pronosticos["modelo"] == eleccion])
    ancho = ResultadoPronostico.a_formato_ancho(pron)

    vista = ancho.copy()
    for c in MESES + ["total_anual"]:
        if c in vista.columns:
            vista[c] = vista[c].map(lambda v: "" if pd.isna(v) else f"{v:,.0f}")
    st.dataframe(vista, use_container_width=True, hide_index=True)

    st.download_button(
        "⬇️ Descargar Excel",
        data=a_excel({"Pronostico": ancho,
                      "Metricas_backtest": r.metricas,
                      "Pronostico_todos_modelos": ResultadoPronostico.a_formato_ancho(r.pronosticos)}),
        file_name=f"pronostico_{r.año_objetivo}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

    # --- Detalle por artículo ---
    st.subheader("🔎 Detalle por artículo")
    articulo = st.selectbox("Artículo", list(r.recomendado))
    hist = r.historico[r.historico["articulo"] == articulo].set_index("fecha")["ventas"].rename("Histórico")
    p = pron[pron["articulo"] == articulo].set_index("fecha")["pronostico"].rename("Pronóstico")
    st.line_chart(pd.concat([hist, p], axis=1))

    met = r.metricas[r.metricas["articulo"] == articulo].drop(columns="articulo")
    if not met.empty:
        st.markdown("**Backtest de todos los modelos** (ordenados del mejor al peor)")
        st.dataframe(met.style.format({"wape": "{:.1%}", "sesgo": "{:+.1%}", "mae": "{:,.1f}", "mase": "{:.2f}"},
                                      na_rep="—"),
                     use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
