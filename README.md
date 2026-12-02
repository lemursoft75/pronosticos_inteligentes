# Pronóstico Inteligente de Ventas

Aplicación Streamlit que pronostica ventas mensuales por artículo, eligiendo automáticamente
el mejor modelo para cada uno mediante validación histórica (backtest).

## Uso

```bash
pip install -r requirements.txt
streamlit run ui_streamlit.py
```

Formato del Excel: columnas `Artículo`, `Año` y `Enero` … `Diciembre` (una fila por artículo y año).
El último año puede estar incompleto.

## Cómo funciona

1. **Limpieza** (`preparar_datos`): normaliza encabezados, suma duplicados artículo-año, ordena
   cronológicamente, interpola huecos internos y reporta todo como advertencias.
2. **Backtest de origen móvil**: para hasta 3 cortes, cada modelo se entrena con el pasado y pronostica
   los 12 meses siguientes. Métricas: WAPE, MAE, sesgo y MASE.
3. **Selección**: por artículo gana el menor WAPE; ante empate, el modelo más simple.
   Se incluyen referencias (*naive estacional* y *naive con crecimiento*) para garantizar que un modelo
   complejo solo se recomiende si les gana.
4. **Pronóstico final**: todos los modelos se reentrenan con **todo** el histórico y pronostican desde
   el mes siguiente al último dato hasta diciembre del año siguiente. Sin valores negativos.

Modelos: Naive estacional, Naive con crecimiento, Regresión lineal (tendencia + mes),
Holt-Winters (ETS), SARIMA, Prophet, Random Forest y XGBoost (con rezagos y pronóstico recursivo).

## Pruebas

```bash
pip install -r requirements-dev.txt
pytest            # todas
pytest -m "not slow"   # omite Prophet
```
