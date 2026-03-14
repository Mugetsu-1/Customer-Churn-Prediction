# Customer Churn Prediction Pipeline

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green.svg)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)](https://streamlit.io/)
[![XGBoost](https://img.shields.io/badge/XGBoost-Latest-orange.svg)](https://xgboost.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A **production-ready end-to-end machine learning pipeline** that predicts customer churn using the IBM Telco Customer Churn dataset. Features automated data processing, hyperparameter-tuned models, REST API deployment, and an interactive dashboard.

## 🎯 Key Features

- **🔄 SMOTE Oversampling** to handle class imbalance (73/27 split)
- **🤖 Three ML Models** with hyperparameter tuning: Logistic Regression, Random Forest, XGBoost
- **📊 96% Recall** on churn detection (XGBoost model)
- **🚀 FastAPI REST Endpoint** with automatic documentation
- **📈 Interactive Streamlit Dashboard** with real-time risk assessment
- **📋 Actionable Business Recommendations** based on feature importance

---

## Project Structure

```text
CustomerChurn/
|-- data/                     # Raw dataset
|-- models/                   # Serialized best model + preprocessing artifacts
|-- notebooks/
|   |-- 01_eda.ipynb          # Exploratory Data Analysis
|-- src/
|   |-- data_processing.py    # Loading, cleaning, feature engineering, encoding
|   |-- train.py              # Model training, evaluation, serialization
|   |-- api.py                # FastAPI prediction endpoint
|-- static/                   # Saved plots (ROC, confusion matrices, EDA)
|-- app.py                    # Streamlit interactive dashboard
|-- requirements.txt
|-- README.md
```

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train models (generates models/ and static/ artifacts)
python -m src.train

# 3. Launch the API
uvicorn src.api:app --reload

# 4. Launch the dashboard
streamlit run app.py
```

## Models & Results

Three models were trained and compared, optimizing for **Recall** (catching churners is more important than avoiding false positives):

| Model               | AUC-ROC   | Recall (Churn) | Precision (Churn) | F1 (Churn) |
|---------------------|-----------|----------------|-------------------|------------|
| Logistic Regression | 0.836     | 0.711          | 0.543             | 0.616      |
| Random Forest       | 0.825     | 0.650          | 0.559             | 0.601      |
| **XGBoost**         | **0.842** | **0.960**      | 0.384             | 0.548      |

**Best model: XGBoost** — catches 96% of all churners.

### Key Techniques

- **SMOTE** oversampling to address 73/27 class imbalance
- **RandomizedSearchCV** (30 iterations, 5-fold CV) for RF and XGBoost hyperparameter tuning
- **StandardScaler** on numeric features for Logistic Regression convergence
- **One-Hot Encoding** for multi-class categoricals, **Label Encoding** for binary features

## API Usage

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 2,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 75.0,
    "TotalCharges": 150.0
  }'
```

**Response:**

```json
{
  "churn_probability": 0.8721,
  "churn_prediction": 1,
  "risk_level": "High"
}
```

## Dashboard

Run `streamlit run app.py` to get an interactive UI where you can adjust customer attributes via sliders and dropdowns and see the churn risk update in real-time.

---

## Business Recommendations

Based on the EDA and model feature importances, here are actionable retention strategies:

### 1. Target Month-to-Month Contracts Early

> Customers on **Month-to-Month contracts** churn at **~42%**, compared to only **~3%** for Two-Year contracts.

**Recommendation:** After 3 months of service, offer Month-to-Month customers a **discounted annual plan** (e.g., 15% off) to lock in retention during the critical early window.

### 2. Address the "High-Charge, Low-Tenure" Segment

> New customers (tenure < 10 months) paying above-average monthly charges ($70+) are the highest-risk segment.

**Recommendation:** Implement a **first-year loyalty reward program** — progressive discounts at 3, 6, and 12-month milestones to incentivize staying past the danger zone.

### 3. Bundle Protective Services

> Customers **without Tech Support or Online Security** churn at significantly higher rates, especially on Fiber Optic.

**Recommendation:** Bundle OnlineSecurity + TechSupport as a free 90-day trial for new Fiber Optic subscribers. Customers who adopt protective services are stickier.

### 4. Electronic Check = Red Flag

> Customers paying via **Electronic Check** churn at nearly **2x** the rate of those using automatic payment methods.

**Recommendation:** Offer a **one-time $10 credit** for switching to automatic payment (bank transfer or credit card). Automatic payments reduce friction and unconscious churn.

### 5. Senior Citizens Need Extra Attention

> Senior citizens churn at roughly **41%** vs **24%** for non-seniors, likely due to service complexity.

**Recommendation:** Create a **dedicated senior support line** with extended patience protocols and offer simplified service bundles. Proactive quarterly check-in calls for this segment.

---

## Key EDA Insights

- **Class imbalance**: 73% No Churn / 27% Churn — handled with SMOTE
- **Tenure**: Churners cluster heavily in the 0-10 month range
- **Monthly Charges**: Higher charges correlate with higher churn probability
- **Contract Type**: Strongest single predictor — Month-to-Month is 14x riskier than Two-Year
