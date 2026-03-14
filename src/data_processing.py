"""Data loading, cleaning, feature engineering, and preprocessing pipeline."""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from imblearn.over_sampling import SMOTE


def load_and_clean(path: str) -> pd.DataFrame:
    """Load raw CSV and fix known data quality issues."""
    df = pd.read_csv(path)

    # TotalCharges has whitespace strings for 0-tenure customers
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    # Fill NaN TotalCharges with 0 (new customers with tenure=0)
    df["TotalCharges"] = df["TotalCharges"].fillna(0)

    # Encode target
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

    # Drop customerID — not a feature
    df.drop(columns=["customerID"], inplace=True)

    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create derived features that capture customer value density."""
    # Average monthly spend over lifetime
    df["AvgChargesPerMonth"] = np.where(
        df["tenure"] > 0,
        df["TotalCharges"] / df["tenure"],
        df["MonthlyCharges"],
    )
    # Tenure in years (more interpretable)
    df["TenureYears"] = df["tenure"] / 12
    return df


# Columns by encoding strategy
BINARY_COLS = [
    "gender", "Partner", "Dependents", "PhoneService", "PaperlessBilling",
]
MULTI_COLS = [
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaymentMethod",
]
NUMERIC_COLS = [
    "SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges",
    "AvgChargesPerMonth", "TenureYears",
]


def encode_and_scale(df: pd.DataFrame, fit: bool = True, artifacts: dict | None = None):
    """
    Encode categoricals + scale numerics.

    Parameters
    ----------
    fit : bool
        If True, fit new encoders/scaler and return them in `artifacts`.
        If False, re-use the provided `artifacts` dict.

    Returns
    -------
    X : pd.DataFrame   — fully numeric feature matrix
    artifacts : dict    — fitted LabelEncoders, column lists, and StandardScaler
    """
    if artifacts is None:
        artifacts = {}

    # --- Label-encode binary columns ---
    if fit:
        artifacts["label_encoders"] = {}
        for col in BINARY_COLS:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col])
            artifacts["label_encoders"][col] = le
    else:
        for col in BINARY_COLS:
            le = artifacts["label_encoders"][col]
            df[col] = le.transform(df[col])

    # --- One-hot encode multi-class columns ---
    df = pd.get_dummies(df, columns=MULTI_COLS, drop_first=True, dtype=int)

    if fit:
        artifacts["feature_columns"] = [c for c in df.columns if c != "Churn"]

    # Ensure consistent column order at inference time
    for col in artifacts["feature_columns"]:
        if col not in df.columns:
            df[col] = 0
    df = df[artifacts["feature_columns"] + (["Churn"] if "Churn" in df.columns else [])]

    # --- Scale numeric columns ---
    if fit:
        scaler = StandardScaler()
        df[NUMERIC_COLS] = scaler.fit_transform(df[NUMERIC_COLS])
        artifacts["scaler"] = scaler
    else:
        df[NUMERIC_COLS] = artifacts["scaler"].transform(df[NUMERIC_COLS])

    return df, artifacts


def prepare_data(path: str, test_size: float = 0.2, random_state: int = 42, use_smote: bool = True):
    """
    Full pipeline: load → clean → engineer → encode → split → (SMOTE).

    Returns
    -------
    X_train, X_test, y_train, y_test, artifacts
    """
    df = load_and_clean(path)
    df = engineer_features(df)
    df, artifacts = encode_and_scale(df, fit=True)

    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y,
    )

    if use_smote:
        sm = SMOTE(random_state=random_state)
        X_train, y_train = sm.fit_resample(X_train, y_train)

    return X_train, X_test, y_train, y_test, artifacts
