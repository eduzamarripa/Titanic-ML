
# 🚢 Titanic - Machine Learning

Proyecto de Machine Learning que utiliza datos históricos del Titanic para predecir la probabilidad de supervivencia de un pasajero.

## 🎯 Objetivo

Desarrollar un modelo de clasificación capaz de estimar si un pasajero habría sobrevivido al hundimiento del Titanic a partir de sus características.

## 🧠 Machine Learning

Se probaron diferentes algoritmos de clasificación:

- Logistic Regression
- Random Forest
- Decision Tree
- K-Nearest Neighbors
- Gradient Boosting

Se utilizó GridSearchCV para buscar los mejores hiperparámetros y validación cruzada para evaluar los modelos.

## 📊 Variables utilizadas

- Pclass
- Sex
- Age
- SibSp
- Parch
- Fare
- Embarked

## 🛠️ Tecnologías

- Python
- Pandas
- NumPy
- Scikit-learn
- Jupyter Notebook
- Streamlit
- Joblib

## 📁 Estructura del proyecto

```text
Titanic_ML/
├── data/
│   └── titanic.csv
├── models/
│   └── titanic_model.pkl
├── notebooks/
│   └── titanic_analysis.ipynb
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## 🚀 Ejecutar localmente

Instalar las dependencias:

```bash
pip install -r requirements.txt
```

Iniciar la aplicación:

```bash
streamlit run app.py
```

## ⚠️ Nota

Las predicciones representan estimaciones del modelo y no certezas históricas.
