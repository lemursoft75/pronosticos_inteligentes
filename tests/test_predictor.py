import numpy as np
import pandas as pd
import pytest

from predictor import MESES, ResultadoPronostico, preparar_datos, pronosticar

RAPIDOS = ['Naive estacional', 'Naive con crecimiento', 'Regresión lineal',
           'Holt-Winters (ETS)', 'SARIMA', 'Random Forest', 'XGBoost']


def serie_sintetica(años, crecimiento=0.08, ruido=0.03, semilla=0):
    rng = np.random.default_rng(semilla)
    t = np.arange(12)
    return {y: 1000 * (1 + crecimiento) ** (y - años[0]) * (1 + 0.4 * np.sin(2 * np.pi * t / 12))
            * (1 + rng.normal(0, ruido, 12)) for y in años}


def a_excel_ancho(datos, articulo='A'):
    return pd.DataFrame([{'Artículo': articulo, 'Año': y, **dict(zip([m.capitalize() for m in MESES], v))}
                         for y, v in datos.items()])


def test_pronostica_el_año_siguiente_completo():
    df = a_excel_ancho(serie_sintetica(range(2019, 2025)))
    r = pronosticar(df, RAPIDOS)
    assert r.año_objetivo == 2025
    for _, g in r.pronosticos.groupby('modelo'):
        assert list(g['fecha']) == list(pd.date_range('2025-01-01', '2025-12-01', freq='MS'))


def test_año_parcial_pronostica_meses_restantes_y_año_siguiente():
    df = a_excel_ancho(serie_sintetica(range(2019, 2026)))
    df.loc[df['Año'] == 2025, ['Noviembre', 'Diciembre']] = np.nan  # datos hasta octubre 2025
    r = pronosticar(df, RAPIDOS)
    assert r.año_objetivo == 2026
    fechas = r.pronostico_recomendado()['fecha']
    assert fechas.min() == pd.Timestamp('2025-11-01')
    assert fechas.max() == pd.Timestamp('2026-12-01')
    assert len(fechas) == 14


def test_modelo_recomendado_le_gana_al_naive_en_datos_futuros():
    datos = serie_sintetica(range(2019, 2026))
    real_2025 = datos.pop(2025)
    r = pronosticar(a_excel_ancho(datos), RAPIDOS)
    rec = r.pronostico_recomendado()['pronostico'].values
    mae_rec = np.abs(rec - real_2025).mean()
    mae_naive = np.abs(datos[2024] - real_2025).mean()
    assert mae_rec < mae_naive
    # el total anual debe capturar el crecimiento (antes quedaba por debajo del año anterior)
    assert rec.sum() > datos[2024].sum()


def test_usa_el_ultimo_año_en_el_entrenamiento_final():
    """Un salto fuerte en el último año debe reflejarse en el pronóstico."""
    datos = serie_sintetica(range(2019, 2025), crecimiento=0.0, ruido=0.0)
    datos[2024] = datos[2024] * 2
    r = pronosticar(a_excel_ancho(datos), ['Naive estacional'])
    np.testing.assert_allclose(r.pronostico_recomendado()['pronostico'].values, datos[2024])


def test_sin_negativos():
    datos = serie_sintetica(range(2019, 2025), crecimiento=-0.5)
    r = pronosticar(a_excel_ancho(datos), RAPIDOS)
    assert (r.pronosticos['pronostico'] >= 0).all()


def test_filas_desordenadas_dan_el_mismo_resultado():
    df = a_excel_ancho(serie_sintetica(range(2019, 2025)))
    a = pronosticar(df, ['Naive con crecimiento', 'SARIMA']).pronosticos
    b = pronosticar(df.sample(frac=1, random_state=1), ['Naive con crecimiento', 'SARIMA']).pronosticos
    pd.testing.assert_frame_equal(a, b)


def test_duplicados_se_suman_con_advertencia():
    df = a_excel_ancho(serie_sintetica(range(2020, 2023)))
    df = pd.concat([df, df[df['Año'] == 2022]], ignore_index=True)
    largo, adv = preparar_datos(df)
    assert any('duplicad' in a for a in adv)
    assert len(largo) == 36


def test_huecos_internos_se_interpolan():
    df = a_excel_ancho(serie_sintetica(range(2020, 2023)))
    df.loc[df['Año'] == 2021, 'Marzo'] = np.nan
    largo, adv = preparar_datos(df)
    assert largo['ventas'].notna().all() and len(largo) == 36
    assert any('interpol' in a for a in adv)


def test_falta_columna_año():
    with pytest.raises(ValueError, match='año'):
        preparar_datos(pd.DataFrame({'Artículo': ['A'], 'Enero': [1]}))


def test_encabezados_variados():
    df = pd.DataFrame({'  ARTICULO ': ['A'], 'Ano': [2024], 'ENERO': [5], 2024: [None]})
    largo, _ = preparar_datos(df)
    assert largo.iloc[0]['ventas'] == 5


def test_varios_articulos_y_poca_historia():
    df = pd.concat([a_excel_ancho(serie_sintetica(range(2019, 2025)), 'A'),
                    a_excel_ancho(serie_sintetica(range(2024, 2025)), 'NUEVO')])
    r = pronosticar(df, RAPIDOS)
    assert set(r.recomendado) == {'A', 'NUEVO'}
    assert r.recomendado['NUEVO'] == 'Naive estacional'
    ancho = ResultadoPronostico.a_formato_ancho(r.pronostico_recomendado())
    assert set(ancho['articulo']) == {'A', 'NUEVO'}


@pytest.mark.slow
def test_prophet_fechas_correctas():
    df = a_excel_ancho(serie_sintetica(range(2020, 2025)))
    r = pronosticar(df, ['Prophet'])
    assert r.pronosticos['fecha'].min() == pd.Timestamp('2025-01-01')
