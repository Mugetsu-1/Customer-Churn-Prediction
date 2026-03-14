"""FastAPI endpoint for churn prediction."""

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

from src.data_processing import (
    BINARY_COLS, MULTI_COLS, NUMERIC_COLS,
    engineer_features, encode_and_scale,
)

app = FastAPI(title="Customer Churn Prediction API", version="1.0.0")

# Load model & preprocessing artifacts at startup
model = joblib.load("models/best_model.pkl")
artifacts = joblib.load("models/preprocessing_artifacts.pkl")


class CustomerInput(BaseModel):
    gender: str = "Male"
    SeniorCitizen: int = 0
    Partner: str = "No"
    Dependents: str = "No"
    tenure: int = 12
    PhoneService: str = "Yes"
    MultipleLines: str = "No"
    InternetService: str = "Fiber optic"
    OnlineSecurity: str = "No"
    OnlineBackup: str = "No"
    DeviceProtection: str = "No"
    TechSupport: str = "No"
    StreamingTV: str = "No"
    StreamingMovies: str = "No"
    Contract: str = "Month-to-month"
    PaperlessBilling: str = "Yes"
    PaymentMethod: str = "Electronic check"
    MonthlyCharges: float = 70.35
    TotalCharges: float = 844.20


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(customer: CustomerInput):
    """Return churn probability and binary prediction."""
    row = pd.DataFrame([customer.model_dump()])
    row = engineer_features(row)
    row, _ = encode_and_scale(row, fit=False, artifacts=artifacts)

    proba = float(model.predict_proba(row)[:, 1][0])
    prediction = int(proba >= 0.5)

    return {
        "churn_probability": round(proba, 4),
        "churn_prediction": prediction,
        "risk_level": "High" if proba >= 0.7 else ("Medium" if proba >= 0.4 else "Low"),
    }
