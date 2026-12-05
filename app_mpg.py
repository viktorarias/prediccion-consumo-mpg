"""App web de predicción de consumo de combustible (dataset mpg) · Análisis de Datos con IA · UPB.

Modelo: SVR (kernel RBF) dentro de un pipeline (escalado + One-Hot), seleccionado con
validación cruzada de 10 particiones, ANOVA y Tukey. Variables: peso, aceleración,
año del modelo y origen.
"""
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Consumo de combustible", page_icon="⛽", layout="centered")

MPG_A_KML = 0.425144          # 1 milla por galón (EE. UU.) = 0,425144 km/L
LB_A_KG = 0.453592
ORIGENES = {"Estados Unidos": "usa", "Europa": "europe", "Japón": "japan"}


@st.cache_resource
def cargar_modelo():
    return joblib.load("modelo_mpg.pkl")


def coma(x, d=1):
    return f"{x:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")


paquete = cargar_modelo()
modelo, columnas, met = paquete["pipeline"], paquete["columnas"], paquete["metricas_prueba"]
mae = met["MAE (mpg)"]

st.title("⛽ Predicción del consumo de combustible")
st.write("Estime el rendimiento de un vehículo a partir de su peso, aceleración, año del modelo y origen. "
         f"Modelo: **SVR** · error promedio en prueba **±{coma(mae, 2)} mpg** · R² = {coma(met['R²'], 2)}.")
st.caption("El modelo se entrenó con vehículos de los años 1970 a 1982 (dataset `mpg`); "
           "fuera de ese rango la predicción no es confiable.")

tab_uno, tab_lote = st.tabs(["Un vehículo", "Varios vehículos (CSV)"])

with tab_uno:
    c1, c2 = st.columns(2)
    peso = c1.number_input("Peso (libras)", min_value=1000, max_value=7000, value=3000, step=50)
    c1.caption(f"≈ {coma(peso * LB_A_KG, 0)} kg")
    aceleracion = c2.number_input("Aceleración de 0 a 60 mph (segundos)", min_value=5.0, max_value=30.0,
                                  value=15.0, step=0.5)
    c1, c2 = st.columns(2)
    anio = c1.slider("Año del modelo", min_value=1970, max_value=1982, value=1976)
    origen = c2.selectbox("Origen", list(ORIGENES))

    if st.button("Predecir", type="primary", use_container_width=True):
        x = pd.DataFrame([{"weight": peso, "acceleration": aceleracion,
                           "model_year": anio - 1900, "origin": ORIGENES[origen]}])[columnas]
        mpg = float(modelo.predict(x)[0])
        kml = mpg * MPG_A_KML
        st.divider()
        c1, c2, c3 = st.columns(3)
        c1.metric("Millas por galón", coma(mpg))
        c2.metric("Kilómetros por litro", coma(kml))
        c3.metric("Litros cada 100 km", coma(100 / kml))
        st.info(f"Rango probable: entre **{coma(mpg - mae)}** y **{coma(mpg + mae)} mpg** "
                f"(± el error promedio del modelo en datos que no vio).")

with tab_lote:
    st.write("Suba un CSV con las columnas `weight` (libras), `acceleration` (segundos), "
             "`model_year` (70 a 82) y `origin` (`usa`, `europe` o `japan`).")
    archivo = st.file_uploader("Archivo CSV", type="csv")
    if archivo is not None:
        datos = pd.read_csv(archivo)
        faltan = [c for c in columnas if c not in datos.columns]
        if faltan:
            st.error("Faltan columnas: " + ", ".join(faltan))
        elif datos[columnas].isna().any().any() or not datos["origin"].isin(ORIGENES.values()).all():
            st.error("Hay valores vacíos o un origen no permitido; revise el archivo.")
        else:
            resultado = datos.copy()
            resultado["mpg_predicho"] = modelo.predict(datos[columnas]).round(1)
            resultado["km_por_litro"] = (resultado["mpg_predicho"] * MPG_A_KML).round(1)
            st.metric("Vehículos evaluados", len(resultado))
            st.dataframe(resultado, use_container_width=True)
            st.download_button("Descargar resultados", resultado.to_csv(index=False).encode("utf-8"),
                               "predicciones_mpg.csv", "text/csv")

st.caption("Ejercicio de clase · Análisis de Datos con IA · UPB 2026 · Victor Arias")
