import numpy as np
import pandas as pd

from convertir_a_formato import a_formato_app, main
from predictor import pronosticar

MESES_CAP = ['Enero', 'Febrero', 'Marzo', 'Abril', 'Mayo', 'Junio', 'Julio', 'Agosto',
             'Septiembre', 'Octubre', 'Noviembre', 'Diciembre']


def test_formato_largo_diario_tipo_kaggle():
    fechas = pd.date_range('2021-01-01', '2023-12-31', freq='D')
    df = pd.concat([pd.DataFrame({'date': fechas, 'store': s, 'item': i, 'sales': 1})
                    for s in (1, 2) for i in (10, 20)])
    out, avisos = a_formato_app(df)
    assert list(out.columns) == ['Artículo', 'Año'] + MESES_CAP
    assert set(out['Artículo']) == {'10', '20'} and len(out) == 6
    fila = out[(out['Artículo'] == '10') & (out['Año'] == 2022)].iloc[0]
    assert fila['Enero'] == 62 and fila['Febrero'] == 56  # 31 y 28 días × 2 tiendas


def test_superstore_detecta_subcategoria():
    df = pd.DataFrame({'Order Date': ['1/15/2020', '1/20/2020', '2/03/2020'],
                       'Category': ['Muebles'] * 3, 'Sub-Category': ['Sillas', 'Sillas', 'Mesas'],
                       'Sales': [10.5, 4.5, 7]})
    out, _ = a_formato_app(df, articulo='Sub-Category', incluir_meses_incompletos=True)
    sillas = out[out['Artículo'] == 'Sillas'].iloc[0]
    assert sillas['Enero'] == 15 and pd.isna(sillas['Febrero'])


def test_formato_ancho_tipo_fred_con_nombres():
    df = pd.DataFrame({'observation_date': pd.date_range('2020-01-01', periods=36, freq='MS'),
                       'MRTSSM448USN': np.arange(36.0), 'MRTSSM4481USN': '.'})
    df.loc[:5, 'MRTSSM4481USN'] = '7'
    out, _ = a_formato_app(df, nombres={'MRTSSM448USN': 'Ropa', 'MRTSSM4481USN': 'Calzado'})
    assert set(out['Artículo']) == {'Ropa', 'Calzado'}
    assert out[(out['Artículo'] == 'Ropa') & (out['Año'] == 2022)].iloc[0]['Diciembre'] == 35


def test_descarta_mes_final_incompleto():
    fechas = pd.date_range('2021-01-01', '2023-10-15', freq='D')
    out, avisos = a_formato_app(pd.DataFrame({'fecha': fechas, 'producto': 'A', 'ventas': 1}))
    ult = out[out['Año'] == 2023].iloc[0]
    assert ult['Septiembre'] == 30 and pd.isna(ult['Octubre'])
    assert any('incompletos' in a for a in avisos)


def test_top_n():
    fechas = pd.date_range('2021-01-01', periods=24, freq='MS')
    df = pd.DataFrame({'fecha': np.repeat(fechas, 3), 'sku': ['a', 'b', 'c'] * 24,
                       'cantidad': [1, 5, 3] * 24})
    out, _ = a_formato_app(df, top=2)
    assert set(out['Artículo']) == {'b', 'c'}


def test_cli_y_la_salida_alimenta_al_pronosticador(tmp_path):
    t = np.arange(60)
    df = pd.DataFrame({'Month': pd.date_range('2019-01-01', periods=60, freq='MS').strftime('%Y-%m'),
                       'Red': 100 + t + 30 * np.sin(2 * np.pi * t / 12),
                       'Rose': 50 + 10 * np.cos(2 * np.pi * t / 12)})
    entrada = tmp_path / 'vinos.csv'
    df.to_csv(entrada, index=False)
    assert main([str(entrada)]) == 0
    convertido = pd.read_excel(tmp_path / 'vinos_app.xlsx')
    r = pronosticar(convertido, ['Naive estacional', 'Holt-Winters (ETS)'])
    assert set(r.recomendado) == {'Red', 'Rose'} and r.año_objetivo == 2024


def test_repara_fechas_invertidas_por_excel_en_español():
    """CSV de EE. UU. (mes/día) abierto en Excel en español: las fechas con día <= 12 quedan
    como fechas con mes y día invertidos; el resto queda como texto."""
    import datetime as dt
    reales = pd.to_datetime(['2016-11-08', '2016-06-16', '2015-10-11', '2014-06-14'])
    columna = [dt.datetime(d.year, d.day, d.month) if d.day <= 12 else f'{d.month}/{d.day}/{d.year}'
               for d in reales]
    from convertir_a_formato import parsear_fechas
    fechas, aviso = parsear_fechas(pd.Series(columna, dtype=object))
    assert list(fechas) == list(reales)
    assert 'mes/día' in aviso


def test_detecta_columnas_superstore():
    from convertir_a_formato import detectar_columnas
    df = pd.DataFrame(columns=['Row ID', 'Order Date', 'Category', 'Sub-Category', 'Sales', 'Quantity'])
    assert detectar_columnas(df) == {'fecha': 'Order Date', 'articulo': 'Sub-Category', 'ventas': 'Sales'}


def test_meses_borde_con_pocos_dias_sin_venta_se_conservan():
    fechas = pd.date_range('2021-01-03', '2022-12-30', freq='D')
    out, _ = a_formato_app(pd.DataFrame({'fecha': fechas, 'producto': 'A', 'ventas': 1}))
    assert out.iloc[0]['Enero'] == 29 and out.iloc[1]['Diciembre'] == 30
