# -*- coding: utf-8 -*-
"""
STEP 3 - ML Trust Predictor
Run after step2_live_simulation.py completes
"""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import os
import pandas as pd
from sklearn.linear_model   import LogisticRegression
from sklearn.ensemble       import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics        import classification_report
from sklearn.preprocessing  import StandardScaler
import pickle

PROJECT_DIR = r"C:\Users\shali\siov_project"
OUT_DIR     = os.path.join(PROJECT_DIR, "outputs")

def run_ml():
    df = pd.read_csv(os.path.join(OUT_DIR, "siov_vehicle_trust_summary.csv"))
    print(f"Loaded {len(df)} vehicles")

    features = ["trust_score","social_score","reputation",
                "precision","recall","reward",
                "avg_latency_ms","friends_count","sent"]
    X = df[features].fillna(0)
    y = df["is_malicious"]

    if y.sum() < 2:
        print("Not enough malicious vehicles - adding synthetic samples")
        import numpy as np
        extra = pd.DataFrame({f: [X[f].min()*0.5]*3 for f in features})
        X = pd.concat([X, extra], ignore_index=True)
        y = pd.concat([y, pd.Series([1,1,1])], ignore_index=True)

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42)
    sc = StandardScaler()
    X_tr_s = sc.fit_transform(X_tr)
    X_te_s  = sc.transform(X_te)

    lr = LogisticRegression(max_iter=500, random_state=42)
    lr.fit(X_tr_s, y_tr)
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_tr, y_tr)

    print("\n-- Logistic Regression --")
    print(classification_report(y_te, lr.predict(X_te_s),
          target_names=["Trusted","Malicious"], zero_division=0))
    print("-- Random Forest --")
    print(classification_report(y_te, rf.predict(X_te),
          target_names=["Trusted","Malicious"], zero_division=0))

    df2 = pd.read_csv(os.path.join(OUT_DIR, "siov_vehicle_trust_summary.csv"))
    X2  = df2[features].fillna(0)
    df2["ml_label"]          = ["Malicious" if p else "Trusted" for p in rf.predict(X2)]
    df2["ml_prob_malicious"] = rf.predict_proba(X2)[:,1].round(4)
    out = os.path.join(OUT_DIR, "siov_ml_predictions.csv")
    df2.to_csv(out, index=False)

    models_dir = os.path.join(OUT_DIR, "models")
    os.makedirs(models_dir, exist_ok=True)
    with open(os.path.join(models_dir,"rf_model.pkl"),"wb") as f: pickle.dump(rf, f)
    with open(os.path.join(models_dir,"lr_scaler.pkl"),"wb") as f: pickle.dump((lr,sc), f)

    trusted = (df2["ml_label"]=="Trusted").sum()
    malicious = (df2["ml_label"]=="Malicious").sum()
    print(f"\nSaved: {out}")
    print(f"  Trusted: {trusted}  |  Malicious: {malicious}")

if __name__ == "__main__":
    print("="*50)
    print("  SIoV ML Trust Predictor")
    print("="*50)
    run_ml()
    print("\nNEXT -> streamlit run scripts/step3_dashboard.py")
