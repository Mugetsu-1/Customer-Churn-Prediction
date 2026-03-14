"""Train, tune, evaluate, and serialize churn prediction models."""

import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from xgboost import XGBClassifier

from src.data_processing import prepare_data

MODELS_DIR = Path("models")
STATIC_DIR = Path("static")


# ---------------------------------------------------------------------------
# 1. Model definitions & hyperparameter grids
# ---------------------------------------------------------------------------

def get_models_and_params():
    """Return dict of {name: (estimator, param_grid | None)}."""
    return {
        "LogisticRegression": (
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
            None,  # baseline — no tuning
        ),
        "RandomForest": (
            RandomForestClassifier(random_state=42),
            {
                "n_estimators": [100, 200, 300],
                "max_depth": [10, 20, 30, None],
                "min_samples_split": [2, 5, 10],
                "min_samples_leaf": [1, 2, 4],
                "class_weight": ["balanced", "balanced_subsample"],
            },
        ),
        "XGBoost": (
            XGBClassifier(
                eval_metric="logloss",
                random_state=42,
                verbosity=0,
            ),
            {
                "n_estimators": [100, 200, 300],
                "max_depth": [3, 5, 7],
                "learning_rate": [0.01, 0.05, 0.1],
                "subsample": [0.7, 0.8, 1.0],
                "colsample_bytree": [0.7, 0.8, 1.0],
                "scale_pos_weight": [1, 2, 3],
            },
        ),
    }


# ---------------------------------------------------------------------------
# 2. Training loop
# ---------------------------------------------------------------------------

def train_all(X_train, y_train, n_iter: int = 30, cv: int = 5):
    """
    Train all models.  RF and XGB get RandomizedSearchCV tuning.

    Returns dict {name: fitted_model}.
    """
    configs = get_models_and_params()
    trained = {}

    for name, (estimator, param_grid) in configs.items():
        print(f"\n>>> Training {name} ...")
        if param_grid is None:
            estimator.fit(X_train, y_train)
            trained[name] = estimator
        else:
            search = RandomizedSearchCV(
                estimator,
                param_grid,
                n_iter=n_iter,
                scoring="recall",
                cv=cv,
                random_state=42,
                n_jobs=-1,
                verbose=1,
            )
            search.fit(X_train, y_train)
            print(f"    Best params: {search.best_params_}")
            print(f"    Best recall (CV): {search.best_score_:.4f}")
            trained[name] = search.best_estimator_

    return trained


# ---------------------------------------------------------------------------
# 3. Evaluation helpers
# ---------------------------------------------------------------------------

def evaluate_all(trained: dict, X_test, y_test) -> pd.DataFrame:
    """Print classification reports and return a summary DataFrame."""
    rows = []
    for name, model in trained.items():
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, y_prob)

        report = classification_report(y_test, y_pred, output_dict=True)
        recall_1 = report["1"]["recall"]
        precision_1 = report["1"]["precision"]
        f1_1 = report["1"]["f1-score"]

        rows.append({
            "Model": name,
            "AUC-ROC": round(auc, 4),
            "Recall (Churn)": round(recall_1, 4),
            "Precision (Churn)": round(precision_1, 4),
            "F1 (Churn)": round(f1_1, 4),
        })

        print(f"\n{'='*50}")
        print(f"  {name}")
        print(f"{'='*50}")
        print(classification_report(y_test, y_pred, target_names=["No Churn", "Churn"]))

    return pd.DataFrame(rows)


def plot_confusion_matrices(trained: dict, X_test, y_test):
    """Plot side-by-side confusion matrices and save to static/."""
    n = len(trained)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5))
    if n == 1:
        axes = [axes]

    for ax, (name, model) in zip(axes, trained.items()):
        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=["No Churn", "Churn"],
                    yticklabels=["No Churn", "Churn"])
        ax.set_title(name)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    plt.tight_layout()
    plt.savefig(STATIC_DIR / "confusion_matrices.png", bbox_inches="tight")
    plt.close()


def plot_roc_curves(trained: dict, X_test, y_test):
    """Plot ROC curves for all models."""
    fig, ax = plt.subplots(figsize=(8, 6))
    for name, model in trained.items():
        y_prob = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc = roc_auc_score(y_test, y_prob)
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")

    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — Model Comparison")
    ax.legend()
    plt.tight_layout()
    plt.savefig(STATIC_DIR / "roc_curves.png", bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# 4. Serialize best model
# ---------------------------------------------------------------------------

def save_best_model(trained: dict, X_test, y_test, artifacts: dict):
    """Pick the model with the highest recall on the churn class and save it."""
    best_name, best_recall = None, -1
    for name, model in trained.items():
        y_pred = model.predict(X_test)
        report = classification_report(y_test, y_pred, output_dict=True)
        r = report["1"]["recall"]
        if r > best_recall:
            best_name, best_recall = name, r

    best_model = trained[best_name]
    MODELS_DIR.mkdir(exist_ok=True)

    joblib.dump(best_model, MODELS_DIR / "best_model.pkl")
    joblib.dump(artifacts, MODELS_DIR / "preprocessing_artifacts.pkl")

    meta = {"best_model": best_name, "recall_churn": round(best_recall, 4)}
    (MODELS_DIR / "model_meta.json").write_text(json.dumps(meta, indent=2))

    print(f"\n[OK] Best model saved: {best_name} (Recall={best_recall:.4f})")
    return best_name


# ---------------------------------------------------------------------------
# 5. Main entry-point
# ---------------------------------------------------------------------------

def main():
    DATA_PATH = "data/Telco-Customer-Churn.csv"

    print("=" * 60)
    print("  STEP 1 — Data Preparation (SMOTE enabled)")
    print("=" * 60)
    X_train, X_test, y_train, y_test, artifacts = prepare_data(DATA_PATH)
    print(f"  Train shape (after SMOTE): {X_train.shape}")
    print(f"  Test shape:                {X_test.shape}")

    print("\n" + "=" * 60)
    print("  STEP 2 — Model Training & Hyperparameter Tuning")
    print("=" * 60)
    trained = train_all(X_train, y_train)

    print("\n" + "=" * 60)
    print("  STEP 3 — Evaluation")
    print("=" * 60)
    summary = evaluate_all(trained, X_test, y_test)
    print("\n--- Summary ---")
    print(summary.to_string(index=False))

    plot_confusion_matrices(trained, X_test, y_test)
    plot_roc_curves(trained, X_test, y_test)

    print("\n" + "=" * 60)
    print("  STEP 4 — Save Best Model")
    print("=" * 60)
    save_best_model(trained, X_test, y_test, artifacts)

    return trained, summary


if __name__ == "__main__":
    main()
