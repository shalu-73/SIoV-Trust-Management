# -*- coding: utf-8 -*-
"""
STEP 3 - Improved SIoV ML Trust Predictor
=========================================

Models:
    1. Logistic Regression
    2. Random Forest

Purpose:
    Predict whether a vehicle is Trusted or Malicious.

Improvements:
    - Stratified train/test split
    - StandardScaler for Logistic Regression
    - Class balancing
    - Accuracy / Precision / Recall / F1
    - ROC-AUC
    - Confusion matrices
    - 5-fold out-of-fold predictions
    - LR probability
    - RF probability
    - Ensemble probability

Input:
    outputs/siov_vehicle_trust_summary.csv

Output:
    outputs/siov_ml_predictions.csv

Models:
    outputs/models/lr_model.pkl
    outputs/models/lr_scaler.pkl
    outputs/models/rf_model.pkl

The output columns are designed to remain compatible
with the existing Streamlit dashboard.
"""

import sys
import io
import os
import pickle

# ---------------------------------------------------------
# UTF-8 OUTPUT
# ---------------------------------------------------------

sys.stdout = io.TextIOWrapper(
    sys.stdout.buffer,
    encoding="utf-8",
    errors="replace"
)

# ---------------------------------------------------------
# LIBRARIES
# ---------------------------------------------------------

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score
)

from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

# ---------------------------------------------------------
# PROJECT PATHS
# ---------------------------------------------------------

PROJECT_DIR = r"C:\Users\shali\siov_project"

OUT_DIR = os.path.join(
    PROJECT_DIR,
    "outputs"
)

SUMMARY_FILE = os.path.join(
    OUT_DIR,
    "siov_vehicle_trust_summary.csv"
)

PREDICTION_FILE = os.path.join(
    OUT_DIR,
    "siov_ml_predictions.csv"
)

MODELS_DIR = os.path.join(
    OUT_DIR,
    "models"
)

os.makedirs(
    MODELS_DIR,
    exist_ok=True
)

# ---------------------------------------------------------
# FEATURES
# ---------------------------------------------------------

FEATURES = [
    "social_score",
    "avg_latency_ms",
    "friends_count",
    "sent",
    "recv"
]

# ---------------------------------------------------------
# RANDOM STATE
# ---------------------------------------------------------

RANDOM_STATE = 42


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def print_metrics(
    name,
    y_true,
    y_pred,
    y_prob
):
    """
    Print complete classification metrics.
    """

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    precision = precision_score(
        y_true,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        zero_division=0
    )

    try:
        auc = roc_auc_score(
            y_true,
            y_prob
        )
    except Exception:
        auc = float("nan")

    print()
    print("-" * 55)
    print(name)
    print("-" * 55)

    print(
        f"Accuracy  : {accuracy:.4f}"
    )

    print(
        f"Precision : {precision:.4f}"
    )

    print(
        f"Recall    : {recall:.4f}"
    )

    print(
        f"F1-score  : {f1:.4f}"
    )

    print(
        f"ROC-AUC   : {auc:.4f}"
    )

    print()
    print("Classification Report:")

    print(
        classification_report(
            y_true,
            y_pred,
            target_names=[
                "Trusted",
                "Malicious"
            ],
            zero_division=0
        )
    )

    print(
        "Confusion Matrix:"
    )

    print(
        confusion_matrix(
            y_true,
            y_pred
        )
    )

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": auc
    }


# =========================================================
# MAIN ML FUNCTION
# =========================================================

def run_ml():

    print("=" * 60)

    print(
        "  SIoV Improved ML Trust Predictor"
    )

    print("=" * 60)

    # -----------------------------------------------------
    # CHECK INPUT
    # -----------------------------------------------------

    if not os.path.exists(
        SUMMARY_FILE
    ):

        print(
            f"ERROR: File not found:"
        )

        print(
            SUMMARY_FILE
        )

        print(
            "\nRun Step 2 first:"
        )

        print(
            "python scripts\\step2_live_simulation.py"
        )

        return


    # -----------------------------------------------------
    # LOAD DATA
    # -----------------------------------------------------

    df = pd.read_csv(
        SUMMARY_FILE
    )

    print(
        f"\nLoaded {len(df)} vehicles"
    )


    if df.empty:

        print(
            "ERROR: Vehicle dataset is empty."
        )

        return


    # -----------------------------------------------------
    # CHECK REQUIRED COLUMNS
    # -----------------------------------------------------

    required_columns = (
        FEATURES
        + ["is_malicious"]
    )

    missing = [

        column

        for column
        in required_columns

        if column not in df.columns
    ]


    if missing:

        print(
            "\nERROR: Missing columns:"
        )

        for column in missing:

            print(
                f"  - {column}"
            )

        return


    # -----------------------------------------------------
    # CLEAN DATA
    # -----------------------------------------------------

    model_df = df[
        required_columns
    ].copy()


    # Replace infinite values

    model_df = model_df.replace(
        [
            np.inf,
            -np.inf
        ],
        np.nan
    )


    # Fill missing numeric values

    for column in FEATURES:

        model_df[column] = pd.to_numeric(
            model_df[column],
            errors="coerce"
        )

        model_df[column] = (
            model_df[column]
            .fillna(
                model_df[column].median()
            )
        )


    # Remove rows where target is missing

    model_df = model_df.dropna(
        subset=["is_malicious"]
    )


    # -----------------------------------------------------
    # FEATURES AND TARGET
    # -----------------------------------------------------

    X = model_df[
        FEATURES
    ]

    y = model_df[
        "is_malicious"
    ].astype(int)


    # -----------------------------------------------------
    # CLASS DISTRIBUTION
    # -----------------------------------------------------

    trusted_count = int(
        (y == 0).sum()
    )

    malicious_count = int(
        (y == 1).sum()
    )

    print()
    print(
        "Class distribution:"
    )

    print(
        f"  Trusted   : {trusted_count}"
    )

    print(
        f"  Malicious : {malicious_count}"
    )


    if trusted_count < 2:

        print(
            "ERROR: Not enough trusted vehicles."
        )

        return


    if malicious_count < 2:

        print(
            "ERROR: Not enough malicious vehicles."
        )

        return


    # =====================================================
    # TRAIN / TEST SPLIT
    # =====================================================

    X_train, X_test, y_train, y_test = (
        train_test_split(
            X,
            y,
            test_size=0.25,
            random_state=RANDOM_STATE,
            stratify=y
        )
    )


    print()
    print(
        f"Training samples : {len(X_train)}"
    )

    print(
        f"Testing samples  : {len(X_test)}"
    )


    # =====================================================
    # LOGISTIC REGRESSION
    # =====================================================

    print()
    print(
        "Training Logistic Regression..."
    )


    scaler = StandardScaler()


    X_train_scaled = scaler.fit_transform(
        X_train
    )

    X_test_scaled = scaler.transform(
        X_test
    )


    lr = LogisticRegression(

        max_iter=1000,

        random_state=RANDOM_STATE,

        class_weight="balanced"
    )


    lr.fit(
        X_train_scaled,
        y_train
    )


    lr_test_pred = lr.predict(
        X_test_scaled
    )


    lr_test_prob = lr.predict_proba(
        X_test_scaled
    )[:, 1]


    lr_metrics = print_metrics(

        "LOGISTIC REGRESSION",

        y_test,

        lr_test_pred,

        lr_test_prob
    )


    # =====================================================
    # RANDOM FOREST
    # =====================================================

    print()
    print(
        "Training Random Forest..."
    )


    rf = RandomForestClassifier(

        n_estimators=200,

        max_depth=None,

        min_samples_split=2,

        random_state=RANDOM_STATE,

        class_weight="balanced",

        n_jobs=-1
    )


    rf.fit(
        X_train,
        y_train
    )


    rf_test_pred = rf.predict(
        X_test
    )


    rf_test_prob = rf.predict_proba(
        X_test
    )[:, 1]


    rf_metrics = print_metrics(

        "RANDOM FOREST",

        y_test,

        rf_test_pred,

        rf_test_prob
    )


    # =====================================================
    # 5-FOLD CROSS VALIDATION
    # =====================================================

    print()
    print(
        "=" * 60
    )

    print(
        "5-FOLD CROSS-VALIDATION"
    )

    print(
        "=" * 60
    )


    folds = min(
        5,
        int(y.value_counts().min())
    )


    if folds >= 2:

        cv = StratifiedKFold(

            n_splits=folds,

            shuffle=True,

            random_state=RANDOM_STATE
        )


        # -------------------------------------------------
        # LR CV
        # -------------------------------------------------

        lr_cv_scores = cross_val_score(

            LogisticRegression(

                max_iter=1000,

                random_state=RANDOM_STATE,

                class_weight="balanced"
            ),

            StandardScaler().fit_transform(X),

            y,

            cv=cv,

            scoring="f1"
        )


        print(
            "\nLogistic Regression "
            "CV F1 scores:"
        )

        print(
            np.round(
                lr_cv_scores,
                4
            )
        )

        print(
            f"Mean LR CV F1: "
            f"{lr_cv_scores.mean():.4f}"
        )


        # -------------------------------------------------
        # RF CV
        # -------------------------------------------------

        rf_cv_scores = cross_val_score(

            RandomForestClassifier(

                n_estimators=200,

                random_state=RANDOM_STATE,

                class_weight="balanced",

                n_jobs=-1
            ),

            X,

            y,

            cv=cv,

            scoring="f1"
        )


        print(
            "\nRandom Forest "
            "CV F1 scores:"
        )

        print(
            np.round(
                rf_cv_scores,
                4
            )
        )

        print(
            f"Mean RF CV F1: "
            f"{rf_cv_scores.mean():.4f}"
        )


    # =====================================================
    # OUT-OF-FOLD PREDICTIONS
    # =====================================================

    print()
    print(
        "=" * 60
    )

    print(
        "Generating out-of-fold predictions..."
    )

    print(
        "=" * 60
    )


    oof_lr_prob = np.zeros(
        len(X)
    )

    oof_rf_prob = np.zeros(
        len(X)
    )


    if folds >= 2:

        cv = StratifiedKFold(

            n_splits=folds,

            shuffle=True,

            random_state=RANDOM_STATE
        )


        for train_index, test_index in cv.split(
            X,
            y
        ):

            X_cv_train = X.iloc[
                train_index
            ]

            X_cv_test = X.iloc[
                test_index
            ]

            y_cv_train = y.iloc[
                train_index
            ]


            # ---------------------------------------------
            # LR
            # ---------------------------------------------

            cv_scaler = StandardScaler()


            X_cv_train_scaled = (
                cv_scaler.fit_transform(
                    X_cv_train
                )
            )


            X_cv_test_scaled = (
                cv_scaler.transform(
                    X_cv_test
                )
            )


            cv_lr = LogisticRegression(

                max_iter=1000,

                random_state=RANDOM_STATE,

                class_weight="balanced"
            )


            cv_lr.fit(

                X_cv_train_scaled,

                y_cv_train
            )


            oof_lr_prob[
                test_index
            ] = cv_lr.predict_proba(

                X_cv_test_scaled

            )[:, 1]


            # ---------------------------------------------
            # RF
            # ---------------------------------------------

            cv_rf = RandomForestClassifier(

                n_estimators=200,

                random_state=RANDOM_STATE,

                class_weight="balanced",

                n_jobs=-1
            )


            cv_rf.fit(

                X_cv_train,

                y_cv_train
            )


            oof_rf_prob[
                test_index
            ] = cv_rf.predict_proba(

                X_cv_test

            )[:, 1]


    else:

        # Fallback when cross-validation is impossible

        oof_lr_prob = lr.predict_proba(
            scaler.transform(X)
        )[:, 1]

        oof_rf_prob = rf.predict_proba(
            X
        )[:, 1]


    # =====================================================
    # ENSEMBLE
    # =====================================================

    ensemble_prob = (

        0.50 * oof_lr_prob

        +

        0.50 * oof_rf_prob
    )


    ensemble_label = (

        ensemble_prob >= 0.50

    ).astype(int)


    # =====================================================
    # OOF METRICS
    # =====================================================

    print()
    print(
        "=" * 60
    )

    print(
        "OUT-OF-FOLD PERFORMANCE"
    )

    print(
        "=" * 60
    )


    print_metrics(

        "LOGISTIC REGRESSION - OOF",

        y,

        (oof_lr_prob >= 0.50).astype(int),

        oof_lr_prob
    )


    print_metrics(

        "RANDOM FOREST - OOF",

        y,

        (oof_rf_prob >= 0.50).astype(int),

        oof_rf_prob
    )


    print_metrics(

        "LR + RF ENSEMBLE - OOF",

        y,

        ensemble_label,

        ensemble_prob
    )


    # =====================================================
    # SAVE PREDICTIONS
    # =====================================================

    result = df.copy()


    # Align predictions with model_df rows

    result = result.loc[
        model_df.index
    ].copy()


    result[
        "lr_prob_malicious"
    ] = np.round(
        oof_lr_prob,
        4
    )


    result[
        "rf_prob_malicious"
    ] = np.round(
        oof_rf_prob,
        4
    )


    result[
        "ml_prob_malicious"
    ] = np.round(
        ensemble_prob,
        4
    )


    result[
        "lr_label"
    ] = np.where(

        oof_lr_prob >= 0.50,

        "Malicious",

        "Trusted"
    )


    result[
        "rf_label"
    ] = np.where(

        oof_rf_prob >= 0.50,

        "Malicious",

        "Trusted"
    )


    result[
        "ml_label"
    ] = np.where(

        ensemble_prob >= 0.50,

        "Malicious",

        "Trusted"
    )


    # Agreement between models

    result[
        "model_agreement"
    ] = np.where(

        result["lr_label"]
        ==
        result["rf_label"],

        "Agree",

        "Disagree"
    )


    # -----------------------------------------------------
    # SAVE CSV
    # -----------------------------------------------------

    result.to_csv(

        PREDICTION_FILE,

        index=False
    )


    # =====================================================
    # TRAIN FINAL MODELS ON ALL DATA
    # =====================================================

    print()
    print(
        "Training final models on all available vehicles..."
    )


    final_scaler = StandardScaler()


    X_scaled = final_scaler.fit_transform(
        X
    )


    final_lr = LogisticRegression(

        max_iter=1000,

        random_state=RANDOM_STATE,

        class_weight="balanced"
    )


    final_lr.fit(

        X_scaled,

        y
    )


    final_rf = RandomForestClassifier(

        n_estimators=200,

        random_state=RANDOM_STATE,

        class_weight="balanced",

        n_jobs=-1
    )


    final_rf.fit(

        X,

        y
    )


    # =====================================================
    # SAVE MODELS
    # =====================================================

    with open(

        os.path.join(
            MODELS_DIR,
            "lr_model.pkl"
        ),

        "wb"

    ) as file:

        pickle.dump(
            final_lr,
            file
        )


    with open(

        os.path.join(
            MODELS_DIR,
            "lr_scaler.pkl"
        ),

        "wb"

    ) as file:

        pickle.dump(
            final_scaler,
            file
        )


    with open(

        os.path.join(
            MODELS_DIR,
            "rf_model.pkl"
        ),

        "wb"

    ) as file:

        pickle.dump(
            final_rf,
            file
        )


    # =====================================================
    # FEATURE IMPORTANCE
    # =====================================================

    importance_df = pd.DataFrame({

        "feature":
            FEATURES,

        "importance":
            final_rf.feature_importances_
    })


    importance_df = importance_df.sort_values(

        "importance",

        ascending=False
    )


    importance_file = os.path.join(

        OUT_DIR,

        "rf_feature_importance.csv"
    )


    importance_df.to_csv(

        importance_file,

        index=False
    )


    # =====================================================
    # FINAL SUMMARY
    # =====================================================

    trusted = int(

        (
            result["ml_label"]
            ==
            "Trusted"
        ).sum()
    )


    malicious = int(

        (
            result["ml_label"]
            ==
            "Malicious"
        ).sum()
    )


    agreement = int(

        (
            result["model_agreement"]
            ==
            "Agree"
        ).sum()
    )


    print()
    print(
        "=" * 60
    )

    print(
        "ML PROCESS COMPLETE"
    )

    print(
        "=" * 60
    )


    print(
        f"\nSaved: {PREDICTION_FILE}"
    )

    print(
        f"  Predicted Trusted   : {trusted}"
    )

    print(
        f"  Predicted Malicious : {malicious}"
    )

    print(
        f"  LR/RF Agreement     : "
        f"{agreement}/{len(result)}"
    )


    print()
    print(
        "Saved models:"
    )

    print(
        f"  {os.path.join(MODELS_DIR, 'lr_model.pkl')}"
    )

    print(
        f"  {os.path.join(MODELS_DIR, 'lr_scaler.pkl')}"
    )

    print(
        f"  {os.path.join(MODELS_DIR, 'rf_model.pkl')}"
    )


    print()
    print(
        "Saved feature importance:"
    )

    print(
        f"  {importance_file}"
    )


    print()
    print(
        "Dashboard-compatible columns:"
    )

    print(
        "  lr_label"
    )

    print(
        "  rf_label"
    )

    print(
        "  ml_label"
    )

    print(
        "  lr_prob_malicious"
    )

    print(
        "  rf_prob_malicious"
    )

    print(
        "  ml_prob_malicious"
    )

    print(
        "  model_agreement"
    )


# =========================================================
# PROGRAM ENTRY
# =========================================================

if __name__ == "__main__":

    run_ml()

    print()
    print(
        "NEXT -> "
        "streamlit run scripts\\step4_dashboard.py"
    )