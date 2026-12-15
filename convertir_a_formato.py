"""Convierte un archivo de ventas al formato que espera la app.

Formato de salida (Excel): Artículo | Año | Enero | … | Diciembre

Formatos de entrada aceptados (.csv, .xlsx, .xls):

* **Largo**: una fila por venta o por fecha, con columnas de fecha, artículo y
  ventas. Ej.: Kaggle Superstore (Order Date, Sub-Category, Sales) o Kaggle
  Store Item (date, store, item, sales). Las ventas se suman por mes.
* **Ancho**: una columna de fecha y una columna numérica por artículo.
  Ej.: CSV de FRED (observation_date, MRTSSM448USN, …) o Australian Wines
  (Month, Fortified, Red, …).

Las columnas se detectan solas; si no, indícalas con --fecha/--articulo/--ventas.

Ejemplos:
    python convertir_a_formato.py ventas.csv
    python convertir_a_formato.py superstore.csv --articulo "Sub-Category" --salida superstore.xlsx
    python convertir_a_formato.py train.csv --top 10
    python convertir_a_formato.py fred.csv --nombres MRTSSM448USN=Ropa MRTSSM4481USN=Calzado
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from predictor import MESES, _normalizar_nombre

CANDIDATOS_FECHA = ['fecha', 'date', 'ds', 'observation_date', 'order_date', 'fecha_pedido',
                    'fecha_venta', 'invoicedate', 'month', 'mes', 'periodo', 'period']
CANDIDATOS_ARTICULO = ['articulo', 'producto', 'product', 'item', 'sku', 'codigo', 'stockcode',
                       'sub_category', 'subcategoria', 'category', 'categoria', 'product_name', 'description']
CANDIDATOS_VENTAS = ['ventas', 'sales', 'venta', 'cantidad', 'quantity', 'unidades', 'units',
                     'importe', 'monto', 'amount', 'total', 'y', 'value', 'valor']


def leer(ruta: Path, sep: str | None = None) -> pd.DataFrame:
    if ruta.suffix.lower() in ('.xlsx', '.xls'):
        return pd.read_excel(ruta)
    for codificacion in ('utf-8-sig', 'latin-1'):
        try:
            return pd.read_csv(ruta, sep=sep, engine='python', encoding=codificacion)
        except UnicodeDecodeError:
            continue
    raise ValueError(f'No se pudo leer {ruta}')


def _buscar(columnas: dict[str, str], candidatos: list[str], explicito: str | None, que: str) -> str | None:
    """Devuelve el nombre ORIGINAL de la columna."""
    if explicito:
        norm = _normalizar_nombre(explicito)
        if norm not in columnas:
            raise ValueError(f"No existe la columna de {que} '{explicito}'. Columnas: {list(columnas.values())}")
        return columnas[norm]
    for c in candidatos:
        if c in columnas:
            return columnas[c]
    return None


def a_formato_app(df: pd.DataFrame, fecha: str | None = None, articulo: str | None = None,
                  ventas: str | None = None, dayfirst: bool = False, top: int | None = None,
                  nombres: dict[str, str] | None = None,
                  incluir_meses_incompletos: bool = False) -> tuple[pd.DataFrame, list[str]]:
    avisos: list[str] = []
    df = df.dropna(how='all').dropna(axis=1, how='all')
    columnas = {_normalizar_nombre(c): c for c in df.columns}

    col_fecha = _buscar(columnas, CANDIDATOS_FECHA, fecha, 'fecha')
    if col_fecha is None:
        raise ValueError(f'No se encontró la columna de fecha; usa --fecha. Columnas: {list(df.columns)}')
    col_art = _buscar(columnas, CANDIDATOS_ARTICULO, articulo, 'artículo')
    col_ventas = _buscar(columnas, CANDIDATOS_VENTAS, ventas, 'ventas')

    fechas = pd.to_datetime(df[col_fecha], errors='coerce', dayfirst=dayfirst)
    if fechas.isna().all():
        raise ValueError(f"La columna '{col_fecha}' no contiene fechas reconocibles.")
    if fechas.isna().any():
        avisos.append(f'{int(fechas.isna().sum())} fila(s) con fecha inválida se descartaron.')

    if col_art is not None and col_ventas is not None:
        avisos.append(f"Formato largo: fecha='{col_fecha}', artículo='{col_art}', ventas='{col_ventas}'.")
        largo = pd.DataFrame({'fecha': fechas, 'articulo': df[col_art].astype(str).str.strip(),
                              'ventas': pd.to_numeric(df[col_ventas], errors='coerce')})
    else:
        numericas = [c for c in df.columns if c != col_fecha
                     and pd.to_numeric(df[c], errors='coerce').notna().any()]
        if not numericas:
            raise ValueError('No se encontraron columnas de ventas; usa --articulo y --ventas.')
        avisos.append(f"Formato ancho: fecha='{col_fecha}', artículos = {len(numericas)} columna(s).")
        tmp = df[numericas].apply(pd.to_numeric, errors='coerce').assign(fecha=fechas)
        largo = tmp.melt(id_vars='fecha', var_name='articulo', value_name='ventas')
        largo['articulo'] = largo['articulo'].astype(str)

    largo = largo.dropna(subset=['fecha'])
    if nombres:
        largo['articulo'] = largo['articulo'].replace(nombres)
    largo['mes'] = largo['fecha'].dt.to_period('M')

    # Datos diarios: el primer/último mes pueden estar incompletos y engañar al modelo.
    if not incluir_meses_incompletos:
        dias = largo.groupby('mes')['fecha'].agg(['min', 'max', 'nunique'])
        if (dias['nunique'] > 1).any():
            descartar = []
            primero, ultimo = dias.index.min(), dias.index.max()
            if dias.loc[primero, 'min'].day > 1:
                descartar.append(primero)
            if dias.loc[ultimo, 'max'].day < dias.loc[ultimo, 'max'].days_in_month:
                descartar.append(ultimo)
            if descartar:
                avisos.append('Mes(es) incompletos descartados: ' + ', '.join(str(m) for m in descartar)
                              + ' (usa --incluir-meses-incompletos para conservarlos).')
                largo = largo[~largo['mes'].isin(descartar)]

    mensual = largo.groupby(['articulo', 'mes'], as_index=False)['ventas'].sum(min_count=1)
    if top:
        totales = mensual.groupby('articulo')['ventas'].sum().nlargest(top)
        avisos.append(f'Se conservan los {len(totales)} artículos con más ventas de '
                      f"{mensual['articulo'].nunique()}.")
        mensual = mensual[mensual['articulo'].isin(totales.index)]

    mensual['Año'] = mensual['mes'].dt.year
    mensual['m'] = mensual['mes'].dt.month.map(lambda i: MESES[i - 1].capitalize())
    salida = mensual.pivot_table(index=['articulo', 'Año'], columns='m', values='ventas', aggfunc='sum')
    salida = salida.reindex(columns=[m.capitalize() for m in MESES]).reset_index()
    salida = salida.rename(columns={'articulo': 'Artículo'}).sort_values(['Artículo', 'Año'])
    salida.columns.name = None
    return salida.reset_index(drop=True), avisos


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('entrada', type=Path, help='archivo .csv, .xlsx o .xls')
    p.add_argument('--salida', type=Path, help='Excel de salida (por defecto <entrada>_app.xlsx)')
    p.add_argument('--fecha', help='nombre de la columna de fecha')
    p.add_argument('--articulo', help='nombre de la columna de artículo (formato largo)')
    p.add_argument('--ventas', help='nombre de la columna de ventas (formato largo)')
    p.add_argument('--sep', help='separador del CSV (por defecto se detecta)')
    p.add_argument('--dayfirst', action='store_true', help='fechas tipo 31/12/2024 (día primero)')
    p.add_argument('--top', type=int, help='conservar solo los N artículos con más ventas')
    p.add_argument('--nombres', nargs='*', default=[], metavar='CODIGO=NOMBRE',
                   help='renombrar artículos, ej. MRTSSM448USN=Ropa')
    p.add_argument('--incluir-meses-incompletos', action='store_true')
    a = p.parse_args(argv)

    try:
        nombres = dict(n.split('=', 1) for n in a.nombres)
        salida, avisos = a_formato_app(leer(a.entrada, a.sep), a.fecha, a.articulo, a.ventas, a.dayfirst,
                                       a.top, nombres, a.incluir_meses_incompletos)
    except (ValueError, OSError) as e:
        print(f'❌ {e}', file=sys.stderr)
        return 1

    destino = a.salida or a.entrada.with_name(a.entrada.stem + '_app.xlsx')
    salida.to_excel(destino, index=False)
    for aviso in avisos:
        print(f'• {aviso}')
    print(f"✅ {salida['Artículo'].nunique()} artículo(s), años {salida['Año'].min()}–{salida['Año'].max()} "
          f'→ {destino}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
