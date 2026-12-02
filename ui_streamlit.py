import hashlib
import io

import pandas as pd
import streamlit as st

from predictor import MESES, MODELOS, MODELOS_BASE, ResultadoPronostico, pronosticar

AUTOMATICO = "Automático (mejor modelo por artículo)"


@st.cache_data(show_spinner=False)
def leer_excel(contenido: bytes) -> pd.DataFrame:
    return pd.read_excel(io.BytesIO(contenido))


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
        1. **Carga un Excel** con columnas `Artículo`, `Año` y una columna por mes (`Enero` … `Diciembre`).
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
    archivo = st.sidebar.file_uploader("📂 1. Cargar histórico de ventas", type=["xlsx", "xls"])
    modelos_sel = st.sidebar.multiselect("Modelos a evaluar", list(MODELOS), default=list(MODELOS),
                                         help="Quitar Prophet acelera mucho el análisis con muchos artículos.")

    if not archivo:
        st.info("Carga un archivo para comenzar.")
        return

    contenido = archivo.getvalue()
    huella = hashlib.sha256(contenido).hexdigest()
    # Si cambia el archivo, se descartan los resultados anteriores.
    if st.session_state.get("huella") != huella:
        st.session_state.huella = huella
        st.session_state.pop("resultado", None)

    try:
        df = leer_excel(contenido)
    except Exception as e:  # noqa: BLE001
        st.error(f"❌ No se pudo leer el archivo: {e}")
        return

    with st.expander("📂 Datos cargados", expanded="resultado" not in st.session_state):
        st.dataframe(df, use_container_width=True)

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
