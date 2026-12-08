# -*- coding: utf-8 -*-
"""
STEP 3 - SIoV ML Trust Predictor (LR + RF + XGBoost)

Uses the existing SIoV vehicle trust summary and preserves the
existing dashboard-compatible prediction columns.

Models:
    1. Logistic Regression
    2. Random Forest
    3. XGBoost

Outputs:
    outputs/siov_ml_predictions.csv
    outputs/ml_model_comparison.csv
    outputs/rf_feature_importance.csv
    outputs/xgb_feature_importance.csv
    outputs/models/lr_model.pkl
    outputs/models/lr_scaler.pkl
    outputs/models/rf_model.pkl
    outputs/models/xgb_model.pkl
"""

import sys
import io
import os
import pickle
import warnings

# Keep Windows PowerShell output UTF-8 compatible.
if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(
        sys.stdout.buffer, encoding="utf-8", errors="replace"
    )

import numpy as np
import pandas as pd

from xgboost import XGBClassifier

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)

warnings.filterwarnings("ignore", category=UserWarning)

# ---------------------------------------------------------
# PROJECT PATHS
# ---------------------------------------------------------
PROJECT_DIR = r"C:\Users\shali\siov_project"
OUT_DIR = os.path.join(PROJECT_DIR, "outputs_recovery")
SUMMARY_FILE = os.path.join(PROJECT_DIR, "outputs_305_backup", "siov_vehicle_trust_summary.csv")
PREDICTION_FILE = os.path.join(OUT_DIR, "siov_ml_predictions.csv")
COMPARISON_FILE = os.path.join(OUT_DIR, "ml_model_comparison.csv")
MODELS_DIR = os.path.join(OUT_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

FEATURES = ["social_score", "avg_latency_ms", "friends_count", "sent", "recv"]
RANDOM_STATE = 42
TEST_SIZE = 0.25
N_ESTIMATORS = 200


def make_lr():
    return LogisticRegression(
        max_iter=1000, random_state=RANDOM_STATE, class_weight="balanced"
    )


def make_rf():
    return RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        max_depth=None,
        min_samples_split=2,
        random_state=RANDOM_STATE,
        class_weight="balanced",
        n_jobs=2,
    )


def make_xgb(y_train):
    counts = pd.Series(y_train).value_counts()
    negatives = int(counts.get(0, 0))
    positives = int(counts.get(1, 0))
    scale_pos_weight = negatives / positives if positives else 1.0
    return XGBClassifier(
        n_estimators=N_ESTIMATORS,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="binary:logistic",
        eval_metric="logloss",
        scale_pos_weight=scale_pos_weight,
        random_state=RANDOM_STATE,
        n_jobs=2,
        tree_method="hist",
    )


def calculate_metrics(y_true, y_pred, y_prob):
    try:
        auc = roc_auc_score(y_true, y_prob)
    except ValueError:
        auc = float("nan")
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": auc,
    }


def print_metrics(name, y_true, y_pred, y_prob):
    metrics = calculate_metrics(y_true, y_pred, y_prob)
    print("\n" + "-" * 58)
    print(name)
    print("-" * 58)
    print(f"Accuracy  : {metrics['accuracy']:.4f}")
    print(f"Precision : {metrics['precision']:.4f}")
    print(f"Recall    : {metrics['recall']:.4f}")
    print(f"F1-score  : {metrics['f1']:.4f}")
    print(f"ROC-AUC   : {metrics['roc_auc']:.4f}")
    print("\nClassification Report:")
    print(classification_report(
        y_true, y_pred, labels=[0, 1], target_names=["Trusted", "Malicious"],
        zero_division=0
    ))
    print("Confusion Matrix:")
    print(confusion_matrix(y_true, y_pred, labels=[0, 1]))
    return metrics


def save_pickle(obj, filename):
    path = os.path.join(MODELS_DIR, filename)
    with open(path, "wb") as file:
        pickle.dump(obj, file)
    return path


def run_ml():
    print("=" * 65)
    print("  SIoV ML TRUST PREDICTOR: LR + RF + XGBOOST")
    print("=" * 65)

    if not os.path.exists(SUMMARY_FILE):
        print(f"ERROR: Input file not found: {SUMMARY_FILE}")
        print("Run Step 2 first: python scripts\\step2_live_simulation.py")
        return

    df = pd.read_csv(SUMMARY_FILE)
    print(f"\nLoaded {len(df)} vehicles")
    if df.empty:
        print("ERROR: Vehicle dataset is empty.")
        return

    required = FEATURES + ["is_malicious"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        print("ERROR: Missing required columns: " + ", ".join(missing))
        return

    model_df = df[required].copy()
    model_df = model_df.replace([np.inf, -np.inf], np.nan)
    for col in FEATURES:
        model_df[col] = pd.to_numeric(model_df[col], errors="coerce")
        median = model_df[col].median()
        model_df[col] = model_df[col].fillna(0 if pd.isna(median) else median)

    model_df["is_malicious"] = pd.to_numeric(
        model_df["is_malicious"], errors="coerce"
    )
    model_df = model_df.dropna(subset=["is_malicious"])
    model_df["is_malicious"] = model_df["is_malicious"].astype(int)
    model_df = model_df[model_df["is_malicious"].isin([0, 1])]

    if model_df.empty:
        print("ERROR: No valid labelled vehicle rows remain after cleaning.")
        return

    X = model_df[FEATURES].astype(float)
    y = model_df["is_malicious"]
    class_counts = y.value_counts()
    trusted_count = int(class_counts.get(0, 0))
    malicious_count = int(class_counts.get(1, 0))
    print("\nClass distribution:")
    print(f"  Trusted   : {trusted_count}")
    print(f"  Malicious : {malicious_count}")
    if min(trusted_count, malicious_count) < 2:
        print("ERROR: Need at least two samples from each class.")
        return

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    print(f"\nTraining samples : {len(X_train)}")
    print(f"Testing samples  : {len(X_test)}")

    # Hold-out evaluation: all three algorithms use the same split.
    print("\nTraining Logistic Regression...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    lr = make_lr()
    lr.fit(X_train_scaled, y_train)
    lr_test_pred = lr.predict(X_test_scaled)
    lr_test_prob = lr.predict_proba(X_test_scaled)[:, 1]
    lr_metrics = print_metrics("LOGISTIC REGRESSION - HOLDOUT", y_test, lr_test_pred, lr_test_prob)

    print("\nTraining Random Forest...")
    rf = make_rf()
    rf.fit(X_train, y_train)
    rf_test_pred = rf.predict(X_test)
    rf_test_prob = rf.predict_proba(X_test)[:, 1]
    rf_metrics = print_metrics("RANDOM FOREST - HOLDOUT", y_test, rf_test_pred, rf_test_prob)

    print("\nTraining XGBoost...")
    xgb = make_xgb(y_train)
    xgb.fit(X_train, y_train)
    xgb_test_pred = xgb.predict(X_test)
    xgb_test_prob = xgb.predict_proba(X_test)[:, 1]
    xgb_metrics = print_metrics("XGBOOST - HOLDOUT", y_test, xgb_test_pred, xgb_test_prob)

    # Cross-validation pipelines prevent scaling leakage into validation folds.
    folds = min(5, int(y.value_counts().min()))
    cv_scores = {"Logistic Regression": [], "Random Forest": [], "XGBoost": []}
    if folds >= 2:
        print("\n" + "=" * 65)
        print(f"{folds}-FOLD STRATIFIED CROSS-VALIDATION (F1)")
        print("=" * 65)
        cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)
        models_for_cv = {
            "Logistic Regression": make_pipeline(StandardScaler(), make_lr()),
            "Random Forest": make_rf(),
            "XGBoost": make_xgb(y),
        }
        for name, estimator in models_for_cv.items():
            scores = cross_val_score(estimator, X, y, cv=cv, scoring="f1", n_jobs=1)
            cv_scores[name] = scores.tolist()
            print(f"\n{name} CV F1 scores: {np.round(scores, 4)}")
            print(f"Mean {name} CV F1: {scores.mean():.4f}")
    else:
        print("\nNot enough minority-class samples for stratified cross-validation.")

    # Generate out-of-fold probabilities for every vehicle.
    print("\nGenerating three-model out-of-fold predictions...")
    oof_lr = np.zeros(len(X), dtype=float)
    oof_rf = np.zeros(len(X), dtype=float)
    oof_xgb = np.zeros(len(X), dtype=float)

    if folds >= 2:
        oof_cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)
        for train_idx, valid_idx in oof_cv.split(X, y):
            X_fold_train, X_fold_valid = X.iloc[train_idx], X.iloc[valid_idx]
            y_fold_train = y.iloc[train_idx]

            fold_scaler = StandardScaler()
            X_fold_train_scaled = fold_scaler.fit_transform(X_fold_train)
            X_fold_valid_scaled = fold_scaler.transform(X_fold_valid)
            fold_lr = make_lr()
            fold_lr.fit(X_fold_train_scaled, y_fold_train)
            oof_lr[valid_idx] = fold_lr.predict_proba(X_fold_valid_scaled)[:, 1]

            fold_rf = make_rf()
            fold_rf.fit(X_fold_train, y_fold_train)
            oof_rf[valid_idx] = fold_rf.predict_proba(X_fold_valid)[:, 1]

            fold_xgb = make_xgb(y_fold_train)
            fold_xgb.fit(X_fold_train, y_fold_train)
            oof_xgb[valid_idx] = fold_xgb.predict_proba(X_fold_valid)[:, 1]
    else:
        # Fallback for very small datasets: use the hold-out trained models.
        oof_lr = lr.predict_proba(scaler.transform(X))[:, 1]
        oof_rf = rf.predict_proba(X)[:, 1]
        oof_xgb = xgb.predict_proba(X)[:, 1]

    ensemble_prob = (oof_lr + oof_rf + oof_xgb) / 3.0
    ensemble_label = (ensemble_prob >= 0.5).astype(int)

    oof_metrics = {
        "Logistic Regression": print_metrics(
            "LOGISTIC REGRESSION - OOF", y, (oof_lr >= 0.5).astype(int), oof_lr
        ),
        "Random Forest": print_metrics(
            "RANDOM FOREST - OOF", y, (oof_rf >= 0.5).astype(int), oof_rf
        ),
        "XGBoost": print_metrics(
            "XGBOOST - OOF", y, (oof_xgb >= 0.5).astype(int), oof_xgb
        ),
        "LR + RF + XGBoost Ensemble": print_metrics(
            "THREE-MODEL ENSEMBLE - OOF", y, ensemble_label, ensemble_prob
        ),
    }

    # Save model comparison using the same held-out test set.
    holdout_metrics = {
        "Logistic Regression": lr_metrics,
        "Random Forest": rf_metrics,
        "XGBoost": xgb_metrics,
    }
    comparison_rows = []
    for model_name, metrics in holdout_metrics.items():
        comparison_rows.append({
            "model": model_name,
            "evaluation": "75-25 stratified holdout",
            **metrics,
            "cv_mean_f1": (
                float(np.mean(cv_scores[model_name])) if cv_scores[model_name] else np.nan
            ),
        })
    for model_name, metrics in oof_metrics.items():
        comparison_rows.append({
            "model": model_name,
            "evaluation": "out-of-fold",
            **metrics,
            "cv_mean_f1": np.nan,
        })
    comparison_df = pd.DataFrame(comparison_rows)
    comparison_df.to_csv(COMPARISON_FILE, index=False)

    # Save per-vehicle predictions. Existing columns remain available to Step 4/5.
    result = df.loc[model_df.index].copy()
    result["lr_prob_malicious"] = np.round(oof_lr, 4)
    result["rf_prob_malicious"] = np.round(oof_rf, 4)
    result["xgb_prob_malicious"] = np.round(oof_xgb, 4)
    result["ml_prob_malicious"] = np.round(ensemble_prob, 4)
    result["lr_label"] = np.where(oof_lr >= 0.5, "Malicious", "Trusted")
    result["rf_label"] = np.where(oof_rf >= 0.5, "Malicious", "Trusted")
    result["xgb_label"] = np.where(oof_xgb >= 0.5, "Malicious", "Trusted")
    result["ml_label"] = np.where(ensemble_prob >= 0.5, "Malicious", "Trusted")
    # Preserve the original LR/RF agreement column for dashboard compatibility.
    result["model_agreement"] = np.where(result["lr_label"] == result["rf_label"], "Agree", "Disagree")
    result["three_model_agreement"] = np.where(
        (result["lr_label"] == result["rf_label"]) &
        (result["rf_label"] == result["xgb_label"]), "Agree", "Disagree"
    )
    result.to_csv(PREDICTION_FILE, index=False)

    # Train final deployment models on all available labelled data.
    print("\nTraining final models on all available vehicles...")
    final_scaler = StandardScaler()
    X_all_scaled = final_scaler.fit_transform(X)
    final_lr = make_lr()
    final_lr.fit(X_all_scaled, y)
    final_rf = make_rf()
    final_rf.fit(X, y)
    final_xgb = make_xgb(y)
    final_xgb.fit(X, y)

    lr_model_path = save_pickle(final_lr, "lr_model.pkl")
    scaler_path = save_pickle(final_scaler, "lr_scaler.pkl")
    rf_model_path = save_pickle(final_rf, "rf_model.pkl")
    xgb_model_path = save_pickle(final_xgb, "xgb_model.pkl")

    # Keep the existing RF feature-importance file and add XGBoost importance.
    rf_importance = pd.DataFrame({"feature": FEATURES, "importance": final_rf.feature_importances_})
    rf_importance = rf_importance.sort_values("importance", ascending=False)
    rf_importance_file = os.path.join(OUT_DIR, "rf_feature_importance.csv")
    rf_importance.to_csv(rf_importance_file, index=False)

    xgb_importance = pd.DataFrame({"feature": FEATURES, "importance": final_xgb.feature_importances_})
    xgb_importance = xgb_importance.sort_values("importance", ascending=False)
    xgb_importance_file = os.path.join(OUT_DIR, "xgb_feature_importance.csv")
    xgb_importance.to_csv(xgb_importance_file, index=False)

    predicted_trusted = int((result["ml_label"] == "Trusted").sum())
    predicted_malicious = int((result["ml_label"] == "Malicious").sum())
    lr_rf_agreement = int((result["model_agreement"] == "Agree").sum())
    all_agreement = int((result["three_model_agreement"] == "Agree").sum())

    print("\n" + "=" * 65)
    print("THREE-MODEL ML PROCESS COMPLETE")
    print("=" * 65)
    print(f"Saved predictions       : {PREDICTION_FILE}")
    print(f"Saved model comparison : {COMPARISON_FILE}")
    print(f"Predicted Trusted      : {predicted_trusted}")
    print(f"Predicted Malicious    : {predicted_malicious}")
    print(f"LR/RF Agreement        : {lr_rf_agreement}/{len(result)}")
    print(f"All-three agreement    : {all_agreement}/{len(result)}")
    print("\nSaved models:")
    for path in [lr_model_path, scaler_path, rf_model_path, xgb_model_path]:
        print(f"  {path}")
    print("\nSaved feature importance:")
    print(f"  {rf_importance_file}")
    print(f"  {xgb_importance_file}")
    print("\nDashboard-compatible columns preserved:")
    for col in [
        "lr_label", "rf_label", "ml_label", "lr_prob_malicious",
        "rf_prob_malicious", "ml_prob_malicious", "model_agreement"
    ]:
        print(f"  {col}")
    print("Additional XGBoost columns: xgb_label, xgb_prob_malicious")
    print("\nNEXT -> Review ML comparison, then update Step 6 and dashboard.")


if __name__ == "__main__":
    run_ml()
