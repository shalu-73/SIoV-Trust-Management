
import pandas as pd
import numpy as np
from collections import defaultdict

# ==========================================
# SIoV CLUSTERING IMPROVEMENT EXPERIMENT
# ==========================================

INPUT_FILE = "outputs/live_vehicle_data.csv"
OUTPUT_FILE = "outputs/clustering_method_comparison.csv"

CLUSTER_RADIUS = 80
TRUST_THRESHOLD = 0.65

# Load existing SUMO data
df = pd.read_csv(INPUT_FILE)

df = df.dropna(subset=["time", "vehicle_id", "x", "y", "trust"])

# Use one snapshot at a time
df["time"] = df["time"].astype(int)

print("SIoV Clustering Experiment")
print("==========================")
print("Total records:", len(df))
print("Unique vehicles:", df["vehicle_id"].nunique())
print("Timesteps:", df["time"].nunique())
print("Cluster radius:", CLUSTER_RADIUS, "metres")
print("Data loaded successfully.")



def distance_constrained_clustering(snapshot):
    """
    Groups vehicles only when each new vehicle
    is within 80 metres of every cluster member.
    """

    vehicles = snapshot.to_dict("records")

    # Sort by vehicle ID for repeatable results
    vehicles.sort(key=lambda v: str(v["vehicle_id"]))

    clusters = []

    for vehicle in vehicles:
        added = False

        for cluster in clusters:
            distances = []

            for member in cluster:
                dx = vehicle["x"] - member["x"]
                dy = vehicle["y"] - member["y"]

                distance = np.sqrt(dx**2 + dy**2)
                distances.append(distance)

            if all(d <= CLUSTER_RADIUS for d in distances):
                cluster.append(vehicle)
                added = True
                break

        if not added:
            clusters.append([vehicle])

    return clusters


def balanced_clustering(snapshot):
    """
    Balanced distance-constrained clustering.

    Maximum cluster size: 10
    Maximum pairwise distance: 80 metres
    """

    vehicles = snapshot.to_dict("records")

    vehicles.sort(
        key=lambda v: str(v["vehicle_id"])
    )

    MAX_CLUSTER_SIZE = 10
    clusters = []

    for vehicle in vehicles:

        best_cluster = None
        best_distance = float("inf")

        for cluster in clusters:

            if len(cluster) >= MAX_CLUSTER_SIZE:
                continue

            distances = []

            for member in cluster:

                dx = vehicle["x"] - member["x"]
                dy = vehicle["y"] - member["y"]

                distance = np.sqrt(dx**2 + dy**2)
                distances.append(distance)

            # Check distance against every member
            if all(d <= CLUSTER_RADIUS for d in distances):

                nearest_distance = min(distances)

                if nearest_distance < best_distance:
                    best_distance = nearest_distance
                    best_cluster = cluster

        if best_cluster is not None:
            best_cluster.append(vehicle)
        else:
            clusters.append([vehicle])

    return clusters

def evaluate_clusters(clusters, time_step, method):
    results = []

    for cluster_id, members in enumerate(clusters):

        # Select vehicle with highest trust as cluster head
        head = max(members, key=lambda v: v["trust"])

        malicious_count = sum(
            bool(v["is_malicious"]) for v in members
        )

        trusted_count = sum(
            not bool(v["is_malicious"])
            and v["trust"] >= TRUST_THRESHOLD
            for v in members
        )

        low_trust_count = sum(
            not bool(v["is_malicious"])
            and v["trust"] < TRUST_THRESHOLD
            for v in members
        )

        results.append({
            "time": time_step,
            "method": method,
            "cluster_id": cluster_id,
            "cluster_size": len(members),
            "average_trust": sum(v["trust"] for v in members) / len(members),
            "cluster_head": head["vehicle_id"],
            "head_is_malicious": bool(head["is_malicious"]),
            "trusted_count": trusted_count,
            "malicious_count": malicious_count,
            "low_trust_count": low_trust_count
        })

    return results


# ==========================================
# RUN BOTH CLUSTERING METHODS
# ==========================================

all_results = []

for time_step, snapshot in df.groupby("time"):

    # Compare at the same 30-step intervals
    if time_step % 30 != 0:
        continue

    snapshot = snapshot.copy()

    # Use only vehicles assigned to existing clusters
    snapshot = snapshot.dropna(subset=["cluster_id"]).copy()

    # Existing connected-component clusters
    old_clusters = [
        group.to_dict("records")
        for _, group in snapshot.groupby("cluster_id")
        if pd.notna(group["cluster_id"].iloc[0])
    ]

    # Improved distance-constrained clusters
    new_clusters = distance_constrained_clustering(snapshot)

    # Balanced clustering
    balanced_clusters = balanced_clustering(snapshot)

    all_results.extend(
        evaluate_clusters(old_clusters, time_step, "Existing")
    )

    all_results.extend(
        evaluate_clusters(new_clusters, time_step, "Improved")
    )

    all_results.extend(
    evaluate_clusters(balanced_clusters, time_step, "Balanced")
    )

# Save detailed comparison
results_df = pd.DataFrame(all_results)

results_df.to_csv(
    "outputs/clustering_method_comparison.csv",
    index=False
)

print("\nClustering comparison completed.")
print("Detailed results saved.")


# ==========================================
# FINAL CLUSTERING QUALITY SUMMARY
# ==========================================

summary = results_df.groupby("method").agg(
    total_clusters=("cluster_id", "count"),
    average_cluster_size=("cluster_size", "mean"),
    maximum_cluster_size=("cluster_size", "max"),
    singleton_clusters=(
        "cluster_size",
        lambda x: (x == 1).sum()
    ),
    large_clusters=(
        "cluster_size",
        lambda x: (x >= 3).sum()
    ),
    average_trust=("average_trust", "mean"),
    malicious_heads=("head_is_malicious", "sum")
).reset_index()

summary["average_cluster_size"] = summary[
    "average_cluster_size"
].round(2)

summary["average_trust"] = summary[
    "average_trust"
].round(4)

summary.to_csv(
    "outputs/clustering_quality_summary.csv",
    index=False
)

print("\n========== CLUSTERING QUALITY COMPARISON ==========")
print(summary.to_string(index=False))

print("\nFiles created:")
print("1. outputs/clustering_method_comparison.csv")
print("2. outputs/clustering_quality_summary.csv")

print("\nExperiment finished successfully.")
