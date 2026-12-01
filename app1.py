import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# -------------------------------------------------
# Diabetes Prediction App
# Model: Logistic Regression pipeline from diabetes.ipynb
# Expected input columns and order:
# Pregnancies, Glucose, BloodPressure, SkinThickness,
# Insulin, BMI, DiabetesPedigreeFunction, Age
# -------------------------------------------------

st.set_page_config(
    page_title="Diabetes Prediction",
    page_icon="🩺",
    layout="centered"
)

MODEL_PATH = r"C:\Users\mahesh\OneDrive\Desktop\Deployement_demo\Logistic_model (1).pkl"

FEATURES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]

@st.cache_resource
def load_model():
    if not MODEL_PATH:
        return None
    return joblib.load(MODEL_PATH)

st.title("🩺 Diabetes Prediction")
st.write(
    "Enter the health measurements below to get a prediction from "
    "the Logistic Regression model trained in your notebook."
)

model = load_model()

if model is None:
    st.error("Model file not found: Logistic_model.pkl")
    st.info(
        "First run the model-training notebook cell containing "
        '`joblib.dump(Logistic_model, "Logistic_model.pkl")`, '
        "then copy Logistic_model.pkl into the same folder as app.py."
    )
    st.stop()

st.subheader("Enter patient details")

with st.form("diabetes_form"):
    col1, col2 = st.columns(2)

    with col1:
        pregnancies = st.number_input(
            "Pregnancies", min_value=0, max_value=20, value=1, step=1,
            help="Number of times pregnant"
        )
        glucose = st.number_input(
            "Glucose", min_value=0.0, max_value=300.0, value=120.0, step=1.0,
            help="Glucose measurement"
        )
        blood_pressure = st.number_input(
            "Blood Pressure", min_value=0.0, max_value=200.0, value=70.0, step=1.0
        )
        skin_thickness = st.number_input(
            "Skin Thickness", min_value=0.0, max_value=100.0, value=20.0, step=1.0
        )

    with col2:
        insulin = st.number_input(
            "Insulin", min_value=0.0, max_value=900.0, value=80.0, step=1.0
        )
        bmi = st.number_input(
            "BMI", min_value=0.0, max_value=100.0, value=25.0, step=0.1
        )
        dpf = st.number_input(
            "Diabetes Pedigree Function", min_value=0.0, max_value=3.0,
            value=0.5, step=0.01,
            help="Diabetes pedigree function value"
        )
        age = st.number_input(
            "Age", min_value=1, max_value=120, value=30, step=1
        )

    submitted = st.form_submit_button("Predict")

if submitted:
    input_df = pd.DataFrame([{
        "Pregnancies": pregnancies,
        "Glucose": glucose,
        "BloodPressure": blood_pressure,
        "SkinThickness": skin_thickness,
        "Insulin": insulin,
        "BMI": bmi,
        "DiabetesPedigreeFunction": dpf,
        "Age": age,
    }], columns=FEATURES)

    try:
        prediction = int(model.predict(input_df)[0])

        st.divider()
        st.subheader("Prediction result")

        if prediction == 1:
            st.error("The model predicts: Diabetes")
        else:
            st.success("The model predicts: No Diabetes")

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(input_df)[0]
            # The diabetes dataset uses 0 = No Diabetes and 1 = Diabetes.
            class_labels = list(model.classes_)
            if 1 in class_labels:
                diabetes_probability = float(probabilities[class_labels.index(1)])
                st.metric("Model-estimated diabetes probability",
                          f"{diabetes_probability:.1%}")
                st.progress(max(0.0, min(1.0, diabetes_probability)))

        with st.expander("View submitted input values"):
            st.dataframe(input_df, use_container_width=True)

        st.caption(
            "This is a machine-learning prediction, not a medical diagnosis. "
            "Do not use it to start, stop, or change treatment. Please consult "
            "a qualified healthcare professional for medical advice."
        )

    except Exception as exc:
        st.exception(exc)

st.divider()
st.caption(
    "Model details: Logistic Regression inside a scikit-learn pipeline "
    "with median imputation and StandardScaler, as implemented in the notebook."
)
