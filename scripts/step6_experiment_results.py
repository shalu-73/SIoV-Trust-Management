# -*- coding: utf-8 -*-
"""
STEP 6 - SIoV Experimental Results (updated for LR, RF, XGBoost,
three-model ensemble, Q-learning and Double Q-learning).

This script analyses existing outputs only. It does not rerun SUMO,
retrain ML models, or retrain RL agents.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_DIR = r"C:\Users\shali\siov_project"
OUTPUT_DIR = os.path.join(PROJECT_DIR, "outputs")

SUMMARY_FILE = os.path.join(OUTPUT_DIR, "siov_vehicle_trust_summary.csv")
ML_FILE = os.path.join(OUTPUT_DIR, "siov_ml_predictions.csv")
ML_COMPARISON_FILE = os.path.join(OUTPUT_DIR, "ml_model_comparison.csv")
RL_FILE = os.path.join(OUTPUT_DIR, "rl_adaptive_trust.csv")
RL_REWARD_FILE = os.path.join(OUTPUT_DIR, "rl_training_rewards.csv")
DOUBLE_RL_FILE = os.path.join(OUTPUT_DIR, "double_q_learning_adaptive_trust.csv")
DOUBLE_RL_REWARD_FILE = os.path.join(OUTPUT_DIR, "double_q_learning_training_rewards.csv")

# Measured values copied from the completed Step 5 terminal runs.
# Do not adjust these to make results look better.
RL_RESULTS = {
    "Q-learning": {
        "evaluation_messages": 3244, "accuracy": 0.9969, "reward": 13892,
        "accept": 1812, "penalize": 33, "isolate": 1399,
        "malicious_protected": 59, "malicious_isolated": 57,
        "trusted_isolated": 0, "malicious_total": 60, "trusted_total": 423,
    },
    "Double Q-learning": {
        "evaluation_messages": 3244, "accuracy": 0.9975, "reward": 13874,
        "accept": 1810, "penalize": 52, "isolate": 1382,
        "malicious_protected": 59, "malicious_isolated": 59,
        "trusted_isolated": 0, "malicious_total": 60, "trusted_total": 423,
    },
}

def numeric(df, column, default=0.0):
    if column not in df.columns:
        return pd.Series(default, index=df.index, dtype=float)
    return pd.to_numeric(df[column], errors="coerce").fillna(default)

def load_file(path, name, required=False):
    if not os.path.exists(path):
        print(f"{'ERROR' if required else 'WARNING'}: {name} not found: {path}")
        if required:
            raise SystemExit(1)
        return pd.DataFrame()
    df = pd.read_csv(path)
    print(f"Loaded {name:<34}: {len(df):>5} rows")
    return df

def metric_row(metrics, model, evaluation):
    row = metrics[(metrics["model"] == model) & (metrics["evaluation"] == evaluation)]
    if row.empty:
        return None
    return row.iloc[0]

os.makedirs(OUTPUT_DIR, exist_ok=True)
print("=" * 72)
print("STEP 6 - SIoV EXPERIMENTAL RESULTS")
print("=" * 72)

summary = load_file(SUMMARY_FILE, "Step 2 vehicle trust summary", True)
ml = load_file(ML_FILE, "Step 3 ML predictions", True)
ml_metrics = load_file(ML_COMPARISON_FILE, "Step 3 model comparison", True)
rl = load_file(RL_FILE, "Q-learning adaptive trust", True)
rl_rewards = load_file(RL_REWARD_FILE, "Q-learning training rewards")
double_rl = load_file(DOUBLE_RL_FILE, "Double Q-learning adaptive trust", True)
double_rewards = load_file(DOUBLE_RL_REWARD_FILE, "Double Q-learning training rewards")

# Validate that both RL result files correspond to the latest run.
for label, frame in [("Q-learning", rl), ("Double Q-learning", double_rl)]:
    if "vehicle_id" not in frame.columns:
        raise SystemExit(f"ERROR: {label} output has no vehicle_id column.")
    if "adaptive_trust" not in frame.columns:
        raise SystemExit(f"ERROR: {label} output has no adaptive_trust column.")

# Validate required metric rows. Ensemble is OOF only in the Step 3 comparison file.
required_rows = [
    ("Logistic Regression", "75-25 stratified holdout"),
    ("Random Forest", "75-25 stratified holdout"),
    ("XGBoost", "75-25 stratified holdout"),
    ("Logistic Regression", "out-of-fold"),
    ("Random Forest", "out-of-fold"),
    ("XGBoost", "out-of-fold"),
    ("LR + RF + XGBoost Ensemble", "out-of-fold"),
]
for model, evaluation in required_rows:
    if metric_row(ml_metrics, model, evaluation) is None:
        raise SystemExit(f"ERROR: Missing ML metric row: {model} / {evaluation}")

# Clean IDs and create a baseline-to-Q-learning vehicle-level comparison.
for frame in (summary, rl, double_rl):
    frame["vehicle_id"] = frame["vehicle_id"].astype("string").str.strip()
    frame.dropna(subset=["vehicle_id"], inplace=True)
    frame.drop_duplicates(subset=["vehicle_id"], inplace=True)

summary["is_malicious"] = numeric(summary, "is_malicious", 0).astype(int)
base_columns = [
    "vehicle_id", "vehicle_type", "trust_score", "social_score",
    "reputation", "reward", "friends_count", "avg_latency_ms", "is_malicious"
]
base_columns = [c for c in base_columns if c in summary.columns]
vehicle_data = summary[base_columns].merge(
    rl, on="vehicle_id", how="inner", suffixes=("_step2", "_rl")
)
if "is_malicious_step2" in vehicle_data.columns:
    vehicle_data["is_malicious"] = vehicle_data["is_malicious_step2"]
for col in ("is_malicious_step2", "is_malicious_rl"):
    if col in vehicle_data.columns:
        vehicle_data.drop(columns=col, inplace=True)
if vehicle_data.empty:
    raise SystemExit("ERROR: Step 2 and Q-learning vehicle data could not be merged.")

vehicle_data["baseline_trust"] = numeric(vehicle_data, "trust_score")
vehicle_data["adaptive_trust"] = numeric(vehicle_data, "adaptive_trust")
vehicle_data["trust_change"] = vehicle_data["adaptive_trust"] - vehicle_data["baseline_trust"]
trusted = vehicle_data["is_malicious"] == 0
malicious = vehicle_data["is_malicious"] == 1

def safe_mean(values):
    return float(values.mean()) if len(values) else float("nan")

trusted_initial = safe_mean(vehicle_data.loc[trusted, "baseline_trust"])
trusted_adaptive = safe_mean(vehicle_data.loc[trusted, "adaptive_trust"])
malicious_initial = safe_mean(vehicle_data.loc[malicious, "baseline_trust"])
malicious_adaptive = safe_mean(vehicle_data.loc[malicious, "adaptive_trust"])
baseline_separation = trusted_initial - malicious_initial
adaptive_separation = trusted_adaptive - malicious_adaptive

print("\n" + "-" * 72)
print("VEHICLE AND TRUST SUMMARY")
print("-" * 72)
print(f"Step 2 vehicles                 : {len(summary)}")
print(f"ML prediction rows              : {len(ml)}")
print(f"Q-learning merged vehicles      : {len(vehicle_data)}")
print(f"Trusted vehicles in merged data : {int(trusted.sum())}")
print(f"Malicious vehicles in merged data: {int(malicious.sum())}")
print(f"Trusted mean baseline trust     : {trusted_initial:.4f}")
print(f"Trusted mean Q-learning trust   : {trusted_adaptive:.4f}")
print(f"Malicious mean baseline trust   : {malicious_initial:.4f}")
print(f"Malicious mean Q-learning trust : {malicious_adaptive:.4f}")
print(f"Baseline trust separation       : {baseline_separation:.4f}")
print(f"Q-learning trust separation    : {adaptive_separation:.4f}")

# Report ML metrics exactly as stored by Step 3; do not substitute or tune values.
print("\n" + "-" * 72)
print("ML MODEL COMPARISON")
print("-" * 72)
ml_rows = []
for model in ["Logistic Regression", "Random Forest", "XGBoost", "LR + RF + XGBoost Ensemble"]:
    evaluation = "out-of-fold"
    row = metric_row(ml_metrics, model, evaluation)
    if row is None:
        continue
    ml_rows.append({
        "Model": model, "Evaluation": "OOF",
        "Accuracy": float(row["accuracy"]), "Precision": float(row["precision"]),
        "Recall": float(row["recall"]), "F1_Score": float(row["f1"]),
        "ROC_AUC": float(row["roc_auc"]),
    })
    print(f"{model:<32} Accuracy={row['accuracy']:.4f}  F1={row['f1']:.4f}  ROC-AUC={row['roc_auc']:.4f}")
print("\nHoldout metrics:")
for model in ["Logistic Regression", "Random Forest", "XGBoost"]:
    row = metric_row(ml_metrics, model, "75-25 stratified holdout")
    print(f"{model:<32} Accuracy={row['accuracy']:.4f}  F1={row['f1']:.4f}  ROC-AUC={row['roc_auc']:.4f}")

# Both RL algorithms use the same held-out split and denominators.
print("\n" + "-" * 72)
print("REINFORCEMENT LEARNING COMPARISON")
print("-" * 72)
for name, result in RL_RESULTS.items():
    print(f"\n{name}")
    print(f"Evaluation messages       : {result['evaluation_messages']:,}")
    print(f"Action accuracy           : {result['accuracy'] * 100:.2f}%")
    print(f"Evaluation reward         : {result['reward']:,}")
    print(f"Accept / Penalize / Isolate: {result['accept']} / {result['penalize']} / {result['isolate']}")
    print(f"Malicious protected       : {result['malicious_protected']}/{result['malicious_total']}")
    print(f"Malicious isolated        : {result['malicious_isolated']}/{result['malicious_total']}")
    print(f"Trusted isolated          : {result['trusted_isolated']}/{result['trusted_total']}")

# FILE 1: comprehensive experiment comparison.
comparison_rows = [
    {
        "Method": "Step 2 Baseline Trust",
        "Trusted_Mean_Trust": trusted_initial,
        "Malicious_Mean_Trust": malicious_initial,
        "Trust_Separation": baseline_separation,
        "Accuracy": np.nan, "Precision": np.nan, "Recall": np.nan,
        "F1_Score": np.nan, "ROC_AUC": np.nan,
    },
]
for row in ml_rows:
    comparison_rows.append({
        "Method": row["Model"], "Trusted_Mean_Trust": np.nan,
        "Malicious_Mean_Trust": np.nan, "Trust_Separation": np.nan,
        "Accuracy": row["Accuracy"], "Precision": row["Precision"],
        "Recall": row["Recall"], "F1_Score": row["F1_Score"],
        "ROC_AUC": row["ROC_AUC"],
    })
for name, result in RL_RESULTS.items():
    comparison_rows.append({
        "Method": name, "Trusted_Mean_Trust": np.nan,
        "Malicious_Mean_Trust": np.nan, "Trust_Separation": np.nan,
        "Accuracy": result["accuracy"], "Precision": np.nan,
        "Recall": np.nan, "F1_Score": np.nan, "ROC_AUC": np.nan,
    })
comparison_rows.append({
    "Method": "Q-learning Adaptive Trust (vehicle means)",
    "Trusted_Mean_Trust": trusted_adaptive,
    "Malicious_Mean_Trust": malicious_adaptive,
    "Trust_Separation": adaptive_separation,
    "Accuracy": RL_RESULTS["Q-learning"]["accuracy"],
    "Precision": np.nan, "Recall": np.nan, "F1_Score": np.nan, "ROC_AUC": np.nan,
})
comparison = pd.DataFrame(comparison_rows)
comparison_file = os.path.join(OUTPUT_DIR, "experiment_comparison.csv")
comparison.to_csv(comparison_file, index=False)


# FILE 2: Vehicle-level results for all 500 vehicles.

# Start with all vehicles from Step 2.
final_data = summary[base_columns].copy()

# Add RL results wherever available. Vehicles without RL results remain.
rl_columns = [c for c in rl.columns if c != "is_malicious"]
final_data = final_data.merge(
    rl[rl_columns],
    on="vehicle_id",
    how="left"
)

# Preserve baseline trust and calculate adaptive trust only
# for vehicles that actually received an RL evaluation.
final_data["baseline_trust"] = pd.to_numeric(
    final_data["trust_score"], errors="coerce"
)
final_data["adaptive_trust"] = pd.to_numeric(
    final_data["adaptive_trust"], errors="coerce"
)

final_data["trust_change"] = (
    final_data["adaptive_trust"] - final_data["baseline_trust"]
)

final_data["rl_status"] = final_data["adaptive_trust"].apply(
    lambda x: "RL Evaluated" if pd.notna(x)
    else "Insufficient Outgoing Message History"
)

# Add ML predictions for all vehicles.
for col in [
    "lr_prob_malicious", "rf_prob_malicious",
    "xgb_prob_malicious", "ml_prob_malicious",
    "model_agreement", "three_model_agreement"
]:
    if col in ml.columns:
        final_data = final_data.merge(
            ml[["vehicle_id", col]],
            on="vehicle_id",
            how="left"
        )

vehicle_columns = [
    "vehicle_id", "is_malicious",
    "baseline_trust", "adaptive_trust", "trust_change",
    "rl_status",
    "lr_prob_malicious", "rf_prob_malicious",
    "xgb_prob_malicious", "ml_prob_malicious",
    "model_agreement", "three_model_agreement",
    "accept_count", "penalize_count",
    "isolate_count", "total_reward"
]

vehicle_columns = [
    col for col in vehicle_columns if col in final_data.columns
]

final_vehicle_results = final_data[vehicle_columns].copy()

final_vehicle_results.sort_values(
    ["is_malicious", "adaptive_trust"],
    ascending=[False, True],
    na_position="last",
    inplace=True
)

vehicle_results_file = os.path.join(
    OUTPUT_DIR, "final_vehicle_results.csv"
)

final_vehicle_results.to_csv(vehicle_results_file, index=False)

print(f"\nFinal vehicle records: {len(final_vehicle_results)}")
print(
    "RL evaluated:",
    (final_vehicle_results["rl_status"] == "RL Evaluated").sum()
)
print(
    "Insufficient history:",
    (final_vehicle_results["rl_status"] ==
     "Insufficient Outgoing Message History").sum()
)

# FILE 3: RL algorithm comparison, containing observed metrics only.
rl_comparison = pd.DataFrame([
    {"Algorithm": name, **result} for name, result in RL_RESULTS.items()
])
rl_comparison_file = os.path.join(OUTPUT_DIR, "rl_algorithm_comparison.csv")
rl_comparison.to_csv(rl_comparison_file, index=False)

# FIGURE 1: baseline versus Q-learning adaptive trust.
fig, ax = plt.subplots(figsize=(9, 5))
labels = ["Trusted Vehicles", "Malicious Vehicles"]
x = np.arange(len(labels))
width = 0.35
bars1 = ax.bar(x - width / 2, [trusted_initial, malicious_initial], width, label="Step 2 Baseline")
bars2 = ax.bar(x + width / 2, [trusted_adaptive, malicious_adaptive], width, label="Q-learning Adaptive")
ax.set_title("Baseline Trust vs Q-learning Adaptive Trust")
ax.set_ylabel("Mean Trust Score")
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylim(0, 1.05)
ax.legend()
ax.grid(axis="y", alpha=0.25)
for bars in (bars1, bars2):
    for bar in bars:
        h = bar.get_height()
        if np.isfinite(h):
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.02, f"{h:.3f}", ha="center")
fig.tight_layout()
trust_figure = os.path.join(OUTPUT_DIR, "trust_comparison.png")
fig.savefig(trust_figure, dpi=180, bbox_inches="tight")
plt.close(fig)

# FIGURE 2: OOF F1 for all four ML methods.
fig, ax = plt.subplots(figsize=(10, 5))
methods = [r["Model"] for r in ml_rows]
scores = [r["F1_Score"] for r in ml_rows]
bars = ax.bar(methods, scores)
ax.set_title("ML Model Comparison - Out-of-Fold F1 Score")
ax.set_ylabel("F1 Score")
ax.set_ylim(0, 1.05)
ax.tick_params(axis="x", rotation=12)
ax.grid(axis="y", alpha=0.25)
for bar, score in zip(bars, scores):
    ax.text(bar.get_x() + bar.get_width()/2, score + 0.015, f"{score:.4f}", ha="center")
fig.tight_layout()
ml_figure = os.path.join(OUTPUT_DIR, "model_comparison.png")
fig.savefig(ml_figure, dpi=180, bbox_inches="tight")
plt.close(fig)

# FIGURE 3: RL action accuracy.
fig, ax = plt.subplots(figsize=(8, 5))
names = list(RL_RESULTS.keys())
accuracies = [RL_RESULTS[n]["accuracy"] * 100 for n in names]
bars = ax.bar(names, accuracies)
ax.set_title("Q-learning vs Double Q-learning - Evaluation Accuracy")
ax.set_ylabel("Action Accuracy (%)")
ax.set_ylim(0, 100)
ax.grid(axis="y", alpha=0.25)
for bar, value in zip(bars, accuracies):
    ax.text(bar.get_x() + bar.get_width()/2, value + 0.15, f"{value:.2f}%", ha="center")
fig.tight_layout()
rl_comparison_figure = os.path.join(OUTPUT_DIR, "rl_algorithm_comparison.png")
fig.savefig(rl_comparison_figure, dpi=180, bbox_inches="tight")
plt.close(fig)

# FIGURE 4: Q-learning adaptive trust separation.
fig, ax = plt.subplots(figsize=(8, 5))
vals = [trusted_adaptive, malicious_adaptive]
bars = ax.bar(["Trusted", "Malicious"], vals)
ax.axhline(0.65, linestyle="--", label="Trust Threshold = 0.65")
ax.set_title("Q-learning Adaptive Trust Separation")
ax.set_ylabel("Mean Adaptive Trust")
ax.set_ylim(0, 1.05)
ax.legend()
ax.grid(axis="y", alpha=0.25)
for bar, value in zip(bars, vals):
    if np.isfinite(value):
        ax.text(bar.get_x() + bar.get_width()/2, value + 0.02, f"{value:.3f}", ha="center")
fig.tight_layout()
rl_figure = os.path.join(OUTPUT_DIR, "rl_vs_baseline.png")
fig.savefig(rl_figure, dpi=180, bbox_inches="tight")
plt.close(fig)

# FIGURE 5: training rewards for both agents, if output format is available.
reward_figure = None
fig, ax = plt.subplots(figsize=(9, 5))
plotted = False
for frame, label in [(rl_rewards, "Q-learning"), (double_rewards, "Double Q-learning")]:
    if not frame.empty and {"episode", "total_reward"}.issubset(frame.columns):
        ax.plot(numeric(frame, "episode"), numeric(frame, "total_reward"), label=label)
        plotted = True
if plotted:
    ax.set_title("RL Training Rewards")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Total Reward")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    reward_figure = os.path.join(OUTPUT_DIR, "rl_training_reward_comparison.png")
    fig.savefig(reward_figure, dpi=180, bbox_inches="tight")
plt.close(fig)

# Summary report.
summary_text = f"""SIoV EXPERIMENTAL RESULTS
=========================

Vehicles in Step 2 summary: {len(summary)}
Vehicles in ML predictions: {len(ml)}
Vehicles merged with Q-learning: {len(vehicle_data)}
Trusted vehicles in merged data: {int(trusted.sum())}
Malicious vehicles in merged data: {int(malicious.sum())}

TRUST ANALYSIS
--------------
Trusted initial mean: {trusted_initial:.4f}
Trusted Q-learning adaptive mean: {trusted_adaptive:.4f}
Malicious initial mean: {malicious_initial:.4f}
Malicious Q-learning adaptive mean: {malicious_adaptive:.4f}
Baseline trust separation: {baseline_separation:.4f}
Q-learning adaptive trust separation: {adaptive_separation:.4f}

ML MODEL RESULTS (OOF)
---------------------
"""
for row in ml_rows:
    summary_text += (
        f"{row['Model']}: accuracy={row['Accuracy']:.4f}, "
        f"precision={row['Precision']:.4f}, recall={row['Recall']:.4f}, "
        f"F1={row['F1_Score']:.4f}, ROC-AUC={row['ROC_AUC']:.4f}\n"
    )
summary_text += "\nML HOLDOUT RESULTS\n------------------\n"
for model in ["Logistic Regression", "Random Forest", "XGBoost"]:
    row = metric_row(ml_metrics, model, "75-25 stratified holdout")
    summary_text += (
        f"{model}: accuracy={row['accuracy']:.4f}, "
        f"precision={row['precision']:.4f}, recall={row['recall']:.4f}, "
        f"F1={row['f1']:.4f}, ROC-AUC={row['roc_auc']:.4f}\n"
    )
summary_text += "\nREINFORCEMENT LEARNING (HELD-OUT)\n---------------------------------\n"
for name, result in RL_RESULTS.items():
    summary_text += (
        f"{name}: evaluation_messages={result['evaluation_messages']}, "
        f"accuracy={result['accuracy']:.4f}, reward={result['reward']}\n"
        f"  actions accept/penalize/isolate={result['accept']}/{result['penalize']}/{result['isolate']}\n"
        f"  malicious protected={result['malicious_protected']}/{result['malicious_total']}, "
        f"malicious isolated={result['malicious_isolated']}/{result['malicious_total']}, "
        f"trusted isolated={result['trusted_isolated']}/{result['trusted_total']}\n"
    )
summary_file = os.path.join(OUTPUT_DIR, "experiment_results_summary.txt")
with open(summary_file, "w", encoding="utf-8") as f:
    f.write(summary_text.strip())

# Completion report.
files_created = [
    comparison_file, vehicle_results_file, rl_comparison_file,
    trust_figure, ml_figure, rl_comparison_figure, rl_figure, summary_file
]
if reward_figure:
    files_created.append(reward_figure)

print("\n" + "=" * 72)
print("STEP 6 COMPLETED SUCCESSFULLY")
print("=" * 72)
print("Created files:")
for path in files_created:
    print(("OK  " if os.path.exists(path) else "MISSING  ") + path)
print("\nNo SUMO simulation, ML training, or RL training was run.")
print("Step 6 only analysed the existing experiment outputs.")
print("=" * 72)
