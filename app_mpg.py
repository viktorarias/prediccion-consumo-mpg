"""App web de predicción de consumo de combustible (dataset mpg) · Análisis de Datos con IA · UPB.

Modelo: Voting (Ridge + KNN + SVR) dentro de un pipeline (escalado + One-Hot), seleccionado con
validación cruzada de 10 particiones, ANOVA y Tukey. Variables: peso, aceleración
y origen. El año del modelo NO se usa: el dataset solo cubre 1970–1982 y cualquier
año actual quedaría fuera de rango.
"""
import altair as alt
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Consumo de combustible", page_icon="⛽", layout="wide")

MPG_A_KML = 0.425144          # 1 milla por galón (EE. UU.) = 0,425144 km/L
LB_A_KG = 0.453592
ORIGENES = {"Estados Unidos": "usa", "Europa": "europe", "Japón": "japan"}
NOMBRE_ORIGEN = {v: k for k, v in ORIGENES.items()}
EJEMPLOS = {
    "Compacto japonés": dict(peso=2300, aceleracion=15.0, origen="Japón"),
    "Sedán europeo": dict(peso=2800, aceleracion=15.5, origen="Europa"),
    "Sedán estadounidense": dict(peso=3600, aceleracion=13.0, origen="Estados Unidos"),
    "Camioneta grande": dict(peso=4500, aceleracion=11.0, origen="Estados Unidos"),
}


@st.cache_resource
def cargar_modelo():
    return joblib.load("modelo_mpg.pkl")


@st.cache_data
def cargar_referencia():
    datos = pd.read_csv("datos_mpg.csv")
    datos["Origen"] = datos["origin"].map(NOMBRE_ORIGEN)
    return datos


def coma(x, d=1):
    return f"{x:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def usar_ejemplo(nombre):
    for clave, valor in EJEMPLOS[nombre].items():
        st.session_state[clave] = valor


paquete = cargar_modelo()
modelo, columnas, met = paquete["pipeline"], paquete["columnas"], paquete["metricas_prueba"]
mae = met["MAE (mpg)"]
referencia = cargar_referencia()

for clave, valor in EJEMPLOS["Sedán europeo"].items():
    st.session_state.setdefault(clave, valor)

# ------------------------------------------------------------------ barra lateral
with st.sidebar:
    st.header("Sobre el modelo")
    st.markdown("**Ensamble por votación** (promedia regresión lineal, KNN y SVR), elegido entre 8 modelos "
                "con validación cruzada de 10 particiones, ANOVA y prueba de Tukey.")
    c1, c2 = st.columns(2)
    c1.metric("Error medio (MAE)", f"±{coma(mae, 2)} mpg")
    c2.metric("R²", coma(met["R²"], 2))
    c1.metric("RMSE", f"{coma(met['RMSE (mpg)'], 2)} mpg")
    c2.metric("MAPE", f"{coma(met['MAPE (%)'], 1)} %")
    st.caption("Métricas medidas en el 30 % de los datos que el modelo no usó para entrenar.")
    st.divider()
    st.markdown("**Variables de entrada:** peso, aceleración y origen. "
                "Cilindraje, desplazamiento y potencia se descartaron por ser redundantes con el peso. "
                "El **año del modelo no se usa**: los datos solo cubren 1970–1982 y un año actual "
                "quedaría fuera del rango aprendido.")
    st.info("El modelo aprendió con vehículos de 1970 a 1982. Para un carro actual, la estimación "
            "indica cómo rendiría un vehículo de ese peso con la tecnología de esa época; "
            "los motores modernos suelen rendir más.")

# ------------------------------------------------------------------ encabezado
st.title("⛽ Predicción del consumo de combustible")
st.markdown("Estime cuántos kilómetros recorre un vehículo por litro de combustible "
            "a partir de sus características básicas.")

tab_uno, tab_lote = st.tabs(["Un vehículo", "Varios vehículos (CSV)"])

# ------------------------------------------------------------------ un vehículo
with tab_uno:
    st.write("**Ejemplos rápidos:**")
    cols = st.columns(len(EJEMPLOS))
    for col, nombre in zip(cols, EJEMPLOS):
        col.button(nombre, on_click=usar_ejemplo, args=(nombre,), width="stretch")

    izq, der = st.columns([1, 1.25], gap="large")

    with izq:
        with st.container(border=True):
            st.subheader("Características del vehículo")
            peso = st.number_input("Peso (libras)", min_value=1000, max_value=7000, step=50, key="peso")
            st.caption(f"≈ {coma(peso * LB_A_KG, 0)} kg")
            aceleracion = st.number_input("Aceleración de 0 a 60 mph (segundos)", min_value=5.0,
                                          max_value=30.0, step=0.5, key="aceleracion")
            origen = st.selectbox("Origen", list(ORIGENES), key="origen")

    x = pd.DataFrame([{"weight": peso, "acceleration": aceleracion, "origin": ORIGENES[origen]}])[columnas]
    mpg = float(modelo.predict(x)[0])
    kml = mpg * MPG_A_KML
    supera = (referencia["mpg"] < mpg).mean() * 100

    with der:
        with st.container(border=True):
            st.subheader("Consumo estimado")
            c1, c2, c3 = st.columns(3)
            c1.metric("Kilómetros por litro", coma(kml))
            c2.metric("Litros cada 100 km", coma(100 / kml))
            c3.metric("Millas por galón", coma(mpg))
            st.markdown(f"Rango probable: **{coma((mpg - mae) * MPG_A_KML)} a {coma((mpg + mae) * MPG_A_KML)} km/L** "
                        f"(± el error promedio del modelo).")
            st.progress(min(supera / 100, 1.0),
                        text=f"Rinde más que el **{coma(supera, 0)} %** de los vehículos del dataset")

        with st.container(border=True):
            st.subheader("¿Dónde queda frente a los demás?")
            puntos = alt.Chart(referencia).mark_circle(size=45, opacity=0.45).encode(
                x=alt.X("weight:Q", title="Peso (libras)", scale=alt.Scale(zero=False)),
                y=alt.Y("mpg:Q", title="Millas por galón"),
                color=alt.Color("Origen:N", legend=alt.Legend(orient="bottom")),
                tooltip=[alt.Tooltip("weight:Q", title="Peso"), alt.Tooltip("mpg:Q", title="mpg"), "Origen:N"])
            consulta = alt.Chart(pd.DataFrame({"weight": [peso], "mpg": [mpg]})).mark_point(
                shape="diamond", size=320, filled=True, color="#D1495B", stroke="white", strokeWidth=1.5
            ).encode(x="weight:Q", y="mpg:Q", tooltip=[alt.Tooltip("mpg:Q", title="Predicción (mpg)", format=".1f")])
            st.altair_chart((puntos + consulta).properties(height=320), width="stretch")
            st.caption("Rombo rojo: vehículo consultado. Puntos: los 398 vehículos del dataset. "
                       "A mayor peso, menor rendimiento.")

# ------------------------------------------------------------------ lote (CSV)
with tab_lote:
    with st.container(border=True):
        st.write("Suba un CSV con las columnas `weight` (libras), `acceleration` (segundos) "
                 "y `origin` (`usa`, `europe` o `japan`).")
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
            resultado["litros_100km"] = (100 / resultado["km_por_litro"]).round(1)
            c1, c2, c3 = st.columns(3)
            c1.metric("Vehículos evaluados", len(resultado))
            c2.metric("Mejor rendimiento", f"{coma(resultado['km_por_litro'].max())} km/L")
            c3.metric("Menor rendimiento", f"{coma(resultado['km_por_litro'].min())} km/L")
            st.dataframe(resultado, width="stretch", hide_index=True)
            st.download_button("Descargar resultados", resultado.to_csv(index=False).encode("utf-8"),
                               "predicciones_mpg.csv", "text/csv")

st.caption("Ejercicio de clase · Análisis de Datos con IA · UPB 2026 · Victor Arias")
