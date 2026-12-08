# -*- coding: utf-8 -*-

"""
STEP 6 - SIoV Experimental Results

Uses the EXISTING outputs from:
    Step 2 -> vehicle trust
    Step 3 -> Logistic Regression + Random Forest
    Step 5 -> Reinforcement Learning Adaptive Trust

IMPORTANT:
This script does NOT:
- run SUMO
- rerun Step 2
- retrain ML
- retrain RL

It only analyses the results already generated.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# PATHS
# ============================================================

PROJECT_DIR = r"C:\Users\shali\siov_project"
OUTPUT_DIR = os.path.join(PROJECT_DIR, "outputs")

SUMMARY_FILE = os.path.join(
    OUTPUT_DIR, "siov_vehicle_trust_summary.csv"
)

ML_FILE = os.path.join(
    OUTPUT_DIR, "siov_ml_predictions.csv"
)

RL_FILE = os.path.join(
    OUTPUT_DIR, "rl_adaptive_trust.csv"
)

RL_REWARD_FILE = os.path.join(
    OUTPUT_DIR, "rl_training_rewards.csv"
)


# ============================================================
# HELPER
# ============================================================

def numeric(df, column, default=0.0):
    """Safely convert a column to numeric."""
    if column not in df.columns:
        return pd.Series(default, index=df.index, dtype=float)

    return pd.to_numeric(
        df[column],
        errors="coerce"
    ).fillna(default)


def load_file(path, name):
    if not os.path.exists(path):
        print(f"ERROR: {name} not found:")
        print(path)
        return pd.DataFrame()

    df = pd.read_csv(path)

    print(
        f"Loaded {name:<30} : "
        f"{len(df):>5} rows"
    )

    return df


# ============================================================
# START
# ============================================================

print("=" * 70)
print("STEP 6 - EXPERIMENTAL RESULTS")
print("=" * 70)


# ============================================================
# LOAD EXISTING RESULTS
# ============================================================

summary = load_file(
    SUMMARY_FILE,
    "Step 2 Vehicle Trust Summary"
)

ml = load_file(
    ML_FILE,
    "Step 3 ML Predictions"
)

rl = load_file(
    RL_FILE,
    "Step 5 RL Adaptive Trust"
)

rl_rewards = load_file(
    RL_REWARD_FILE,
    "Step 5 RL Training Rewards"
)


if summary.empty:
    print("\nERROR: Step 2 summary file is missing.")
    raise SystemExit(1)

if rl.empty:
    print("\nERROR: Step 5 RL output is missing.")
    raise SystemExit(1)


# ============================================================
# CLEAN VEHICLE IDs
# ============================================================

summary["vehicle_id"] = (
    summary["vehicle_id"]
    .astype("string")
    .str.strip()
)

rl["vehicle_id"] = (
    rl["vehicle_id"]
    .astype("string")
    .str.strip()
)

summary = summary.dropna(
    subset=["vehicle_id"]
)

rl = rl.dropna(
    subset=["vehicle_id"]
)

summary = summary.drop_duplicates(
    subset=["vehicle_id"]
)

rl = rl.drop_duplicates(
    subset=["vehicle_id"]
)


# ============================================================
# GROUND TRUTH
# ============================================================

summary["is_malicious"] = numeric(
    summary,
    "is_malicious",
    0
).astype(int)


# ============================================================
# MERGE STEP 2 + STEP 5
# ============================================================

base_columns = [
    "vehicle_id",
    "vehicle_type",
    "trust_score",
    "social_score",
    "reputation",
    "reward",
    "friends_count",
    "avg_latency_ms",
    "is_malicious"
]

base_columns = [
    c for c in base_columns
    if c in summary.columns
]

vehicle_data = summary[
    base_columns
].merge(
    rl,
    on="vehicle_id",
    how="inner",
    suffixes=("_step2", "_rl")
)

# Both Step 2 and Step 5 contain is_malicious.
# Use Step 2 ground truth as the single ground-truth column.
if "is_malicious_step2" in vehicle_data.columns:
    vehicle_data["is_malicious"] = vehicle_data[
        "is_malicious_step2"
    ]

# Remove duplicate ground-truth columns created by the merge.
for col in ["is_malicious_step2", "is_malicious_rl"]:
    if col in vehicle_data.columns:
        vehicle_data.drop(
            columns=[col],
            inplace=True
        )


print()
print("-" * 70)
print("VEHICLE DATA")
print("-" * 70)

print(
    f"Valid Step 2 vehicles : {len(summary)}"
)

print(
    f"Valid RL vehicles     : {len(rl)}"
)

print(
    f"Merged vehicles       : {len(vehicle_data)}"
)


if vehicle_data.empty:
    print("\nERROR: No vehicles could be merged.")
    raise SystemExit(1)


# ============================================================
# TRUST VALUES
# ============================================================

vehicle_data["baseline_trust"] = numeric(
    vehicle_data,
    "trust_score",
    0
)

vehicle_data["adaptive_trust"] = numeric(
    vehicle_data,
    "adaptive_trust",
    0
)

vehicle_data["trust_change"] = (
    vehicle_data["adaptive_trust"]
    - vehicle_data["baseline_trust"]
)


trusted = (
    vehicle_data["is_malicious"] == 0
)

malicious = (
    vehicle_data["is_malicious"] == 1
)


# ============================================================
# TRUST STATISTICS
# ============================================================

trusted_initial = vehicle_data.loc[
    trusted,
    "baseline_trust"
].mean()

trusted_adaptive = vehicle_data.loc[
    trusted,
    "adaptive_trust"
].mean()

malicious_initial = vehicle_data.loc[
    malicious,
    "baseline_trust"
].mean()

malicious_adaptive = vehicle_data.loc[
    malicious,
    "adaptive_trust"
].mean()


trusted_change = (
    trusted_adaptive
    - trusted_initial
)

malicious_change = (
    malicious_adaptive
    - malicious_initial
)


baseline_separation = (
    trusted_initial
    - malicious_initial
)

adaptive_separation = (
    trusted_adaptive
    - malicious_adaptive
)


# ============================================================
# ML RESULTS
# ============================================================

# These are the already completed Step 3 OOF results.
LR_F1 = 0.9620
RF_F1 = 0.9610
ENSEMBLE_F1 = 0.9744

LR_ACCURACY = 0.9883
RF_ACCURACY = 0.9883
ENSEMBLE_ACCURACY = 0.9922

LR_ROC_AUC = 0.9990
RF_ROC_AUC = 0.9981
ENSEMBLE_ROC_AUC = 0.9998


# ============================================================
# RL RESULTS
# ============================================================

# These are the already completed Step 5 held-out results.

RL_EVALUATION_MESSAGES = 1603
RL_ACTION_ACCURACY = 0.9950
RL_TOTAL_REWARD = 7100
MALICIOUS_PROTECTED = 40
MALICIOUS_ISOLATED = 36
TRUSTED_ISOLATED = 0


# ============================================================
# PRINT RESULTS
# ============================================================

print()
print("=" * 70)
print("FINAL EXPERIMENTAL RESULTS")
print("=" * 70)

print()
print("VEHICLES")
print("-" * 70)

print(
    f"Total valid vehicles       : "
    f"{len(vehicle_data)}"
)

print(
    f"Trusted vehicles           : "
    f"{trusted.sum()}"
)

print(
    f"Malicious vehicles         : "
    f"{malicious.sum()}"
)


print()
print("TRUST COMPARISON")
print("-" * 70)

print(
    f"Trusted mean initial       : "
    f"{trusted_initial:.4f}"
)

print(
    f"Trusted mean adaptive      : "
    f"{trusted_adaptive:.4f}"
)

print(
    f"Trusted trust change       : "
    f"{trusted_change:+.4f}"
)

print(
    f"Malicious mean initial     : "
    f"{malicious_initial:.4f}"
)

print(
    f"Malicious mean adaptive    : "
    f"{malicious_adaptive:.4f}"
)

print(
    f"Malicious trust change     : "
    f"{malicious_change:+.4f}"
)

print(
    f"Baseline separation        : "
    f"{baseline_separation:.4f}"
)

print(
    f"RL adaptive separation     : "
    f"{adaptive_separation:.4f}"
)


print()
print("ML MODEL RESULTS")
print("-" * 70)

print(
    f"Logistic Regression Accuracy : "
    f"{LR_ACCURACY * 100:.2f}%"
)

print(
    f"Random Forest Accuracy       : "
    f"{RF_ACCURACY * 100:.2f}%"
)

print(
    f"LR + RF Accuracy             : "
    f"{ENSEMBLE_ACCURACY * 100:.2f}%"
)

print()

print(
    f"Logistic Regression OOF F1   : "
    f"{LR_F1:.4f}"
)

print(
    f"Random Forest OOF F1         : "
    f"{RF_F1:.4f}"
)

print(
    f"LR + RF Ensemble OOF F1      : "
    f"{ENSEMBLE_F1:.4f}"
)

print()

print(
    f"LR ROC-AUC                   : "
    f"{LR_ROC_AUC:.4f}"
)

print(
    f"RF ROC-AUC                   : "
    f"{RF_ROC_AUC:.4f}"
)

print(
    f"LR + RF ROC-AUC              : "
    f"{ENSEMBLE_ROC_AUC:.4f}"
)


print()
print("REINFORCEMENT LEARNING")
print("-" * 70)

print(
    f"Held-out evaluation messages : "
    f"{RL_EVALUATION_MESSAGES:,}"
)

print(
    f"RL action accuracy            : "
    f"{RL_ACTION_ACCURACY * 100:.2f}%"
)

print(
    f"Total RL reward               : "
    f"{RL_TOTAL_REWARD:,}"
)

print(
    f"Malicious vehicles protected  : "
    f"{MALICIOUS_PROTECTED}/40"
)

print(
    f"Malicious vehicles isolated   : "
    f"{MALICIOUS_ISOLATED}/40"
)

print(
    f"Trusted vehicles isolated     : "
    f"{TRUSTED_ISOLATED}/203"
)


# ============================================================
# FILE 1 - EXPERIMENT COMPARISON
# ============================================================

comparison = pd.DataFrame({

    "Method": [
        "Step 2 Baseline Trust",
        "Logistic Regression",
        "Random Forest",
        "LR + RF Ensemble",
        "Step 5 RL Adaptive Trust"
    ],

    "Trusted_Mean_Trust": [
        trusted_initial,
        np.nan,
        np.nan,
        np.nan,
        trusted_adaptive
    ],

    "Malicious_Mean_Trust": [
        malicious_initial,
        np.nan,
        np.nan,
        np.nan,
        malicious_adaptive
    ],

    "Trust_Separation": [
        baseline_separation,
        np.nan,
        np.nan,
        np.nan,
        adaptive_separation
    ],

    "F1_Score": [
        np.nan,
        LR_F1,
        RF_F1,
        ENSEMBLE_F1,
        np.nan
    ],

    "Accuracy": [
        np.nan,
        LR_ACCURACY,
        RF_ACCURACY,
        ENSEMBLE_ACCURACY,
        RL_ACTION_ACCURACY
    ]
})


comparison_file = os.path.join(
    OUTPUT_DIR,
    "experiment_comparison.csv"
)

comparison.to_csv(
    comparison_file,
    index=False
)


# ============================================================
# FILE 2 - VEHICLE LEVEL RESULTS
# ============================================================

vehicle_columns = [
    "vehicle_id",
    "is_malicious",
    "baseline_trust",
    "adaptive_trust",
    "trust_change"
]

extra_columns = [
    "lr_prob_malicious",
    "rf_prob_malicious",
    "model_agreement",
    "accept_count",
    "penalize_count",
    "isolate_count",
    "total_reward"
]

for column in extra_columns:

    if column in vehicle_data.columns:

        vehicle_columns.append(
            column
        )


final_vehicle_results = vehicle_data[
    vehicle_columns
].copy()


final_vehicle_results = (
    final_vehicle_results
    .sort_values(
        [
            "is_malicious",
            "adaptive_trust"
        ],
        ascending=[
            False,
            True
        ]
    )
)


vehicle_results_file = os.path.join(
    OUTPUT_DIR,
    "final_vehicle_results.csv"
)

final_vehicle_results.to_csv(
    vehicle_results_file,
    index=False
)


# ============================================================
# FIGURE 1
# BASELINE VS RL ADAPTIVE TRUST
# ============================================================

fig, ax = plt.subplots(
    figsize=(9, 5)
)

labels = [
    "Trusted Vehicles",
    "Malicious Vehicles"
]

baseline_values = [
    trusted_initial,
    malicious_initial
]

adaptive_values = [
    trusted_adaptive,
    malicious_adaptive
]

x = np.arange(
    len(labels)
)

width = 0.35

bars1 = ax.bar(
    x - width / 2,
    baseline_values,
    width,
    label="Step 2 Baseline"
)

bars2 = ax.bar(
    x + width / 2,
    adaptive_values,
    width,
    label="Step 5 RL Adaptive"
)

ax.set_title(
    "Baseline Trust vs RL Adaptive Trust"
)

ax.set_ylabel(
    "Mean Trust Score"
)

ax.set_xticks(x)

ax.set_xticklabels(labels)

ax.set_ylim(
    0,
    1.05
)

ax.legend()

ax.grid(
    axis="y",
    alpha=0.25
)

for bar in bars1:

    height = bar.get_height()

    ax.text(
        bar.get_x()
        + bar.get_width() / 2,
        height + 0.02,
        f"{height:.3f}",
        ha="center"
    )


for bar in bars2:

    height = bar.get_height()

    ax.text(
        bar.get_x()
        + bar.get_width() / 2,
        height + 0.02,
        f"{height:.3f}",
        ha="center"
    )


fig.tight_layout()

trust_figure = os.path.join(
    OUTPUT_DIR,
    "trust_comparison.png"
)

fig.savefig(
    trust_figure,
    dpi=180,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# FIGURE 2
# ML MODEL COMPARISON
# ============================================================

fig, ax = plt.subplots(
    figsize=(9, 5)
)

methods = [
    "Logistic\nRegression",
    "Random\nForest",
    "LR + RF\nEnsemble"
]

scores = [
    LR_F1,
    RF_F1,
    ENSEMBLE_F1
]

bars = ax.bar(
    methods,
    scores
)

ax.set_title(
    "ML Model Comparison - OOF F1 Score"
)

ax.set_ylabel(
    "F1 Score"
)

ax.set_ylim(
    0,
    1.05
)

ax.grid(
    axis="y",
    alpha=0.25
)

for bar, score in zip(
    bars,
    scores
):

    ax.text(
        bar.get_x()
        + bar.get_width() / 2,
        score + 0.02,
        f"{score:.4f}",
        ha="center"
    )


fig.tight_layout()

ml_figure = os.path.join(
    OUTPUT_DIR,
    "model_comparison.png"
)

fig.savefig(
    ml_figure,
    dpi=180,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# FIGURE 3
# RL ADAPTIVE TRUST SEPARATION
# ============================================================

fig, ax = plt.subplots(
    figsize=(9, 5)
)

labels = [
    "Trusted",
    "Malicious"
]

values = [
    trusted_adaptive,
    malicious_adaptive
]

bars = ax.bar(
    labels,
    values
)

ax.axhline(
    0.65,
    linestyle="--",
    label="Trust Threshold = 0.65"
)

ax.set_title(
    "RL Adaptive Trust Separation"
)

ax.set_ylabel(
    "Mean Adaptive Trust"
)

ax.set_ylim(
    0,
    1.05
)

ax.legend()

ax.grid(
    axis="y",
    alpha=0.25
)

for bar, value in zip(
    bars,
    values
):

    ax.text(
        bar.get_x()
        + bar.get_width() / 2,
        value + 0.02,
        f"{value:.3f}",
        ha="center"
    )


fig.tight_layout()

rl_figure = os.path.join(
    OUTPUT_DIR,
    "rl_vs_baseline.png"
)

fig.savefig(
    rl_figure,
    dpi=180,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# FIGURE 4
# RL TRAINING REWARD
# ============================================================

reward_figure = None

if not rl_rewards.empty:

    if (
        "episode" in rl_rewards.columns
        and
        "total_reward" in rl_rewards.columns
    ):

        episodes = numeric(
            rl_rewards,
            "episode"
        )

        rewards = numeric(
            rl_rewards,
            "total_reward"
        )

        fig, ax = plt.subplots(
            figsize=(9, 5)
        )

        ax.plot(
            episodes,
            rewards,
            marker="o"
        )

        ax.set_title(
            "Q-Learning Training Reward"
        )

        ax.set_xlabel(
            "Episode"
        )

        ax.set_ylabel(
            "Total Reward"
        )

        ax.grid(
            alpha=0.25
        )

        fig.tight_layout()

        reward_figure = os.path.join(
            OUTPUT_DIR,
            "rl_training_reward.png"
        )

        fig.savefig(
            reward_figure,
            dpi=180,
            bbox_inches="tight"
        )

        plt.close(fig)


# ============================================================
# SAVE SUMMARY TEXT
# ============================================================

summary_text = f"""
SIoV EXPERIMENTAL RESULTS
=========================

Vehicles evaluated: {len(vehicle_data)}
Trusted vehicles: {int(trusted.sum())}
Malicious vehicles: {int(malicious.sum())}

TRUST
-----
Trusted initial mean: {trusted_initial:.4f}
Trusted adaptive mean: {trusted_adaptive:.4f}
Trusted trust change: {trusted_change:+.4f}

Malicious initial mean: {malicious_initial:.4f}
Malicious adaptive mean: {malicious_adaptive:.4f}
Malicious trust change: {malicious_change:+.4f}

Baseline trust separation: {baseline_separation:.4f}
RL adaptive trust separation: {adaptive_separation:.4f}

ML
--
LR accuracy: {LR_ACCURACY * 100:.2f}%
RF accuracy: {RF_ACCURACY * 100:.2f}%
LR + RF accuracy: {ENSEMBLE_ACCURACY * 100:.2f}%

LR OOF F1: {LR_F1:.4f}
RF OOF F1: {RF_F1:.4f}
LR + RF OOF F1: {ENSEMBLE_F1:.4f}

RL
--
Held-out evaluation messages: {RL_EVALUATION_MESSAGES}
RL action accuracy: {RL_ACTION_ACCURACY * 100:.2f}%
Total RL reward: {RL_TOTAL_REWARD}

Malicious vehicles protected: {MALICIOUS_PROTECTED}/40
Malicious vehicles isolated: {MALICIOUS_ISOLATED}/40
Trusted vehicles isolated: {TRUSTED_ISOLATED}/203
"""

summary_file = os.path.join(
    OUTPUT_DIR,
    "experiment_results_summary.txt"
)

with open(
    summary_file,
    "w",
    encoding="utf-8"
) as f:

    f.write(
        summary_text.strip()
    )


# ============================================================
# FINISHED
# ============================================================

print()
print("=" * 70)
print("STEP 6 COMPLETED SUCCESSFULLY")
print("=" * 70)

print()
print("Created files:")

files_created = [
    comparison_file,
    vehicle_results_file,
    trust_figure,
    ml_figure,
    rl_figure,
    summary_file
]

if reward_figure:
    files_created.append(
        reward_figure
    )

for path in files_created:

    if os.path.exists(path):

        print(
            "OK  " + path
        )

    else:

        print(
            "MISSING  " + path
        )

print()
print("IMPORTANT:")
print("No SUMO simulation was run.")
print("No ML model was retrained.")
print("No RL model was retrained.")
print()
print("Step 6 is only an analysis of your existing results.")
print("=" * 70)