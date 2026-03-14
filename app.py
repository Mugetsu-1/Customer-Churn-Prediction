"""Streamlit dashboard for interactive churn risk assessment."""

import joblib
import numpy as np
import pandas as pd
import streamlit as st

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

from src.data_processing import engineer_features, encode_and_scale

st.set_page_config(page_title="Churn Risk Dashboard", layout="wide")

# ── Load model ──────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    model = joblib.load("models/best_model.pkl")
    artifacts = joblib.load("models/preprocessing_artifacts.pkl")
    meta = __import__("json").load(open("models/model_meta.json"))
    return model, artifacts, meta

model, artifacts, meta = load_model()

# ── Sidebar inputs ──────────────────────────────────────────────────────────
st.sidebar.header("Customer Attributes")

gender = st.sidebar.selectbox("Gender", ["Male", "Female"])
senior = st.sidebar.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x else "No")
partner = st.sidebar.selectbox("Partner", ["Yes", "No"])
dependents = st.sidebar.selectbox("Dependents", ["Yes", "No"])

tenure = st.sidebar.slider("Tenure (months)", 0, 72, 12)
monthly = st.sidebar.slider("Monthly Charges ($)", 18.0, 120.0, 70.0, step=0.5)
total = st.sidebar.slider("Total Charges ($)", 0.0, 9000.0, float(tenure * monthly), step=10.0)

phone = st.sidebar.selectbox("Phone Service", ["Yes", "No"])
multiple = st.sidebar.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
internet = st.sidebar.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
security = st.sidebar.selectbox("Online Security", ["No", "Yes", "No internet service"])
backup = st.sidebar.selectbox("Online Backup", ["No", "Yes", "No internet service"])
protection = st.sidebar.selectbox("Device Protection", ["No", "Yes", "No internet service"])
support = st.sidebar.selectbox("Tech Support", ["No", "Yes", "No internet service"])
tv = st.sidebar.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
movies = st.sidebar.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])

contract = st.sidebar.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
paperless = st.sidebar.selectbox("Paperless Billing", ["Yes", "No"])
payment = st.sidebar.selectbox("Payment Method", [
    "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)",
])

# ── Prediction ──────────────────────────────────────────────────────────────
row = pd.DataFrame([{
    "gender": gender, "SeniorCitizen": senior, "Partner": partner,
    "Dependents": dependents, "tenure": tenure, "PhoneService": phone,
    "MultipleLines": multiple, "InternetService": internet,
    "OnlineSecurity": security, "OnlineBackup": backup,
    "DeviceProtection": protection, "TechSupport": support,
    "StreamingTV": tv, "StreamingMovies": movies,
    "Contract": contract, "PaperlessBilling": paperless,
    "PaymentMethod": payment, "MonthlyCharges": monthly,
    "TotalCharges": total,
}])

row = engineer_features(row)
row, _ = encode_and_scale(row, fit=False, artifacts=artifacts)

proba = float(model.predict_proba(row)[:, 1][0])

# ── Main display ────────────────────────────────────────────────────────────
st.title("Customer Churn Risk Dashboard")
st.markdown(f"**Model:** {meta['best_model']}  |  **Test Recall:** {meta['recall_churn']}")

col1, col2, col3 = st.columns(3)
col1.metric("Churn Probability", f"{proba:.1%}")
col2.metric("Risk Level", "HIGH" if proba >= 0.7 else ("MEDIUM" if proba >= 0.4 else "LOW"))
col3.metric("Prediction", "Will Churn" if proba >= 0.5 else "Will Stay")

# Progress-bar style risk gauge
st.progress(min(proba, 1.0))

if proba >= 0.7:
    st.error("This customer is at **high risk** of churning. Consider proactive retention offers.")
elif proba >= 0.4:
    st.warning("This customer shows **moderate** churn risk. Monitor closely.")
else:
    st.success("This customer appears **stable**. Low churn risk.")

# ── Static plots ────────────────────────────────────────────────────────────
st.markdown("---")
st.subheader("Model Evaluation (Test Set)")

c1, c2 = st.columns(2)
with c1:
    st.image("static/confusion_matrices.png", caption="Confusion Matrices", use_container_width=True)
with c2:
    st.image("static/roc_curves.png", caption="ROC Curves", use_container_width=True)
