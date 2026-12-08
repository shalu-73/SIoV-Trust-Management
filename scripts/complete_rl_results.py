import os
import pandas as pd

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SUMMARY_FILE = os.path.join(
    PROJECT_DIR, "outputs_305_backup",
    "siov_vehicle_trust_summary.csv"
)

RL_FILE = os.path.join(
    PROJECT_DIR, "outputs_recovery",
    "rl_adaptive_trust.csv"
)

ML_FILE = os.path.join(
    PROJECT_DIR, "outputs_recovery",
    "siov_ml_predictions.csv"
)

OUTPUT_FILE = os.path.join(
    PROJECT_DIR, "outputs_recovery",
    "rl_adaptive_trust_complete.csv"
)

summary = pd.read_csv(SUMMARY_FILE, dtype={"vehicle_id": str})
rl = pd.read_csv(RL_FILE, dtype={"vehicle_id": str})
ml = pd.read_csv(ML_FILE, dtype={"vehicle_id": str})

for df in (summary, rl, ml):
    df["vehicle_id"] = df["vehicle_id"].str.strip()

if summary["vehicle_id"].duplicated().any():
    raise ValueError("Duplicate vehicle IDs in original summary.")

if rl["vehicle_id"].duplicated().any():
    raise ValueError("Duplicate vehicle IDs in RL results.")

ml = ml.drop_duplicates("vehicle_id", keep="last")
rl_ids = set(rl["vehicle_id"])
ml_lookup = ml.set_index("vehicle_id")

missing = summary[
    ~summary["vehicle_id"].isin(rl_ids)
].copy()

new_rows = []

for _, vehicle in missing.iterrows():
    vehicle_id = vehicle["vehicle_id"]

    if vehicle_id not in ml_lookup.index:
        raise ValueError(f"Missing ML prediction for vehicle {vehicle_id}")

    prediction = ml_lookup.loc[vehicle_id]
    trust = float(vehicle["trust_score"])

    new_rows.append({
        "vehicle_id": vehicle_id,
        "is_malicious": int(vehicle["is_malicious"]),
        "initial_trust": trust,
        "adaptive_trust": trust,
        "trust_change": 0.0,
        "lr_prob_malicious": float(prediction["lr_prob_malicious"]),
        "rf_prob_malicious": float(prediction["rf_prob_malicious"]),
        "model_agreement": prediction["model_agreement"],
        "accept_count": 0,
        "penalize_count": 0,
        "isolate_count": 0,
        "total_reward": 0.0,
        "evaluation_status": "NOT_EVALUATED"
    })

rl["evaluation_status"] = "EVALUATED"

complete = pd.concat(
    [rl, pd.DataFrame(new_rows)],
    ignore_index=True
)

complete = complete.reset_index(drop=True)

if complete["vehicle_id"].nunique() != len(summary):
    raise ValueError("Final vehicle count does not match summary.")

if set(complete["vehicle_id"]) != set(summary["vehicle_id"]):
    raise ValueError("Vehicle IDs do not match original summary.")

complete.to_csv(OUTPUT_FILE, index=False)

print("\nRL RECOVERY COMPLETED")
print("Original vehicles:", len(summary))
print("Previously evaluated:", len(rl))
print("Added without evaluation:", len(new_rows))
print("Final unique vehicles:", complete["vehicle_id"].nunique())
print("Evaluated:", (complete["evaluation_status"] == "EVALUATED").sum())
print("Not evaluated:", (complete["evaluation_status"] == "NOT_EVALUATED").sum())
print("\nSaved:", OUTPUT_FILE)
