import os
import json
import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from xgboost import XGBClassifier

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_PATH  = os.path.join(BASE_DIR, "data", "Final_dataset.csv")
MODEL_DIR  = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

# ── Features used (drop 'year', 'source' — not useful for prediction) ────────
CATEGORICAL = ["state", "case_type", "court_level",
               "evidence_strength", "opposite_lawyer_experience", "case_complexity"]
NUMERICAL   = ["case_duration_years", "has_documents", "num_witnesses",
               "legal_aid", "settlement_attempted", "bench_size", "num_cited_cases"]
FEATURES    = CATEGORICAL + NUMERICAL
TARGET      = "outcome"


def load_and_prepare(path):
    df = pd.read_csv(path)
    df = df[FEATURES + [TARGET]].copy()

    encoders = {}
    for col in CATEGORICAL:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        encoders[col] = le

    X = df[FEATURES]
    y = df[TARGET]
    return X, y, encoders


def evaluate(name, model, X_test, y_test):
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    metrics = {
        "model":     name,
        "accuracy":  round(accuracy_score(y_test, y_pred),  4),
        "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "recall":    round(recall_score(y_test, y_pred,    zero_division=0), 4),
        "f1":        round(f1_score(y_test, y_pred,        zero_division=0), 4),
        "roc_auc":   round(roc_auc_score(y_test, y_proba), 4),
    }
    print(f"\n── {name} ──")
    for k, v in metrics.items():
        print(f"  {k}: {v}")
    return metrics


def train():
    print("Loading data...")
    X, y, encoders = load_and_prepare(DATA_PATH)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Train: {len(X_train)} | Test: {len(X_test)}")

    # ── XGBoost ──────────────────────────────────────────────────────────────
    xgb = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        use_label_encoder=False,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )
    xgb.fit(X_train, y_train,
            eval_set=[(X_test, y_test)],
            verbose=False)

    # ── Random Forest ─────────────────────────────────────────────────────────
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)

    # ── Evaluate both ─────────────────────────────────────────────────────────
    xgb_metrics = evaluate("XGBoost",       xgb, X_test, y_test)
    rf_metrics  = evaluate("RandomForest",  rf,  X_test, y_test)

    all_metrics = [xgb_metrics, rf_metrics]
    with open(os.path.join(MODEL_DIR, "metrics.json"), "w") as f:
        json.dump(all_metrics, f, indent=2)

    # ── SHAP explainer (TreeExplainer — fast for XGBoost) ────────────────────
    print("\nBuilding SHAP explainer (this takes ~30s)...")
    explainer = shap.TreeExplainer(xgb)

    # ── Feature importance from SHAP (on 2000 test samples) ──────────────────
    sample      = X_test.sample(min(2000, len(X_test)), random_state=42)
    shap_values = explainer.shap_values(sample)
    mean_abs    = np.abs(shap_values).mean(axis=0)
    importance  = dict(zip(FEATURES, mean_abs.tolist()))

    with open(os.path.join(MODEL_DIR, "feature_importance.json"), "w") as f:
        json.dump(importance, f, indent=2)

    # ── Save everything ───────────────────────────────────────────────────────
    joblib.dump(xgb,      os.path.join(MODEL_DIR, "xgb_model.pkl"))
    joblib.dump(rf,       os.path.join(MODEL_DIR, "rf_model.pkl"))
    joblib.dump(explainer,os.path.join(MODEL_DIR, "shap_explainer.pkl"))
    joblib.dump(encoders, os.path.join(MODEL_DIR, "encoders.pkl"))

    # Save valid label lists for API validation
    label_map = {col: list(enc.classes_) for col, enc in encoders.items()}
    label_map["FEATURES"] = FEATURES
    label_map["NUMERICAL"] = NUMERICAL
    with open(os.path.join(MODEL_DIR, "label_map.json"), "w") as f:
        json.dump(label_map, f, indent=2)

    print("\n✓ All files saved to /models/")
    print("  xgb_model.pkl | rf_model.pkl | shap_explainer.pkl")
    print("  encoders.pkl  | label_map.json | metrics.json | feature_importance.json")


if __name__ == "__main__":
    train()