
# Importar las librerías necesarias
import streamlit as st
import pandas as pd
import joblib
import os

# Configurar la página
st.set_page_config(
    page_title="Titanic ML",
    page_icon="🚢",
    layout="centered"
)

# Definir la ruta del modelo
MODEL_PATH = "models/titanic_model.pkl"

# Verificar que el modelo exista
if not os.path.exists(MODEL_PATH):
    st.error("No se encontró el modelo. Verifica la carpeta models.")
    st.stop()

# Cargar el modelo entrenado
model = joblib.load(MODEL_PATH)

# Mostrar el título y descripción
st.title("🚢 Titanic - Predictor de Supervivencia")
st.write("Introduce los datos de un pasajero para estimar su probabilidad de supervivencia.")

# Crear el formulario de entrada
with st.form("passenger_form"):

    # Crear dos columnas para organizar los campos
    col1, col2 = st.columns(2)

    # Primera columna: clase, sexo, edad y hermanos/cónyuge
    with col1:
        pclass = st.selectbox("Clase del pasajero", [1, 2, 3])
        sex = st.selectbox("Sexo", ["male", "female"])
        age = st.number_input("Edad", min_value=0, max_value=100, value=29, step=1)
        sibsp = st.number_input("Hermanos o cónyuge a bordo", min_value=0, max_value=10, value=0)

    # Segunda columna: padres/hijos, tarifa y puerto
    with col2:
        parch = st.number_input("Padres o hijos a bordo", min_value=0, max_value=10, value=0)
        fare = st.number_input("Precio del boleto", min_value=0.0, value=32.0)
        embarked = st.selectbox("Puerto de embarque", ["S", "C", "Q"])

    # Crear el botón que enviará los datos
    submitted = st.form_submit_button("Predecir supervivencia")

# Comprobar si el usuario envió el formulario
if submitted:

    # Crear un DataFrame con los datos introducidos
    passenger = pd.DataFrame([{
        "Pclass": pclass,
        "Sex": sex,
        "Age": age,
        "SibSp": sibsp,
        "Parch": parch,
        "Fare": fare,
        "Embarked": embarked
    }])

    # Obtener la predicción del modelo
    prediction = model.predict(passenger)[0]

    # Obtener la probabilidad estimada de cada resultado
    probabilities = model.predict_proba(passenger)[0]

    # Extraer la probabilidad de supervivencia (clase 1)
    survival_probability = probabilities[list(model.classes_).index(1)]

    # Mostrar el resultado
    st.divider()
    st.subheader("Resultado de la predicción")

    # Mostrar el resultado según la predicción
    if prediction == 1:
        st.success("El modelo estima que el pasajero habría sobrevivido.")
    else:
        st.error("El modelo estima que el pasajero no habría sobrevivido.")

    # Mostrar la probabilidad estimada
    st.metric(
        label="Probabilidad estimada de supervivencia",
        value=f"{survival_probability:.1%}"
    )
