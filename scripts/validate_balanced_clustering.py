
import pandas as pd
import numpy as np

INPUT_FILE = "outputs/live_vehicle_data.csv"

DETAIL_FILE = "outputs/balanced_clustering_validation.csv"
SUMMARY_FILE = "outputs/balanced_clustering_validation_summary.csv"

CLUSTER_RADIUS = 80
MAX_CLUSTER_SIZE = 10
TIME_INTERVAL = 30

# Load existing simulation data
df = pd.read_csv(INPUT_FILE)

df = df.dropna(
    subset=[
        "time",
        "vehicle_id",
        "x",
        "y",
        "trust",
        "cluster_id"
    ]
).copy()

df["time"] = df["time"].astype(int)

all_results = []

print("BALANCED CLUSTERING VALIDATION")
print("==============================")
print("Records:", len(df))
print("Vehicles:", df["vehicle_id"].nunique())

def balanced_clustering(snapshot):

    vehicles = snapshot.to_dict("records")
    vehicles.sort(key=lambda v: str(v["vehicle_id"]))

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


for time_step, snapshot in df.groupby("time"):

    if time_step % TIME_INTERVAL != 0:
        continue

    clusters = balanced_clustering(snapshot)

    for cid, members in enumerate(clusters):

        head = max(
            members,
            key=lambda v: v["trust"]
        )

        malicious_count = sum(
            int(v["is_malicious"]) for v in members
        )

        all_results.append({

            "time": time_step,
            "cluster_id": cid,
            "cluster_size": len(members),
            "cluster_head": head["vehicle_id"],
            "head_is_malicious": int(head["is_malicious"]),
            "average_trust": np.mean(
                [v["trust"] for v in members]
            ),
            "malicious_count": malicious_count

        })


# Save detailed results separately
results = pd.DataFrame(all_results)

results.to_csv(DETAIL_FILE, index=False)


# Generate summary
summary = results.groupby("time").agg(
    total_clusters=("cluster_id", "count"),
    average_cluster_size=("cluster_size", "mean"),
    maximum_cluster_size=("cluster_size", "max"),
    singleton_clusters=(
        "cluster_size",
        lambda x: (x == 1).sum()
    ),
    malicious_heads=("head_is_malicious", "sum")
).reset_index()

summary.to_csv(SUMMARY_FILE, index=False)


# Validate maximum size
max_size = results["cluster_size"].max()

# Validate every pairwise distance
distance_valid = True

for time_step, snapshot in df.groupby("time"):

    if time_step % TIME_INTERVAL != 0:
        continue

    clusters = balanced_clustering(snapshot)

    for cluster in clusters:

        for i in range(len(cluster)):
            for j in range(i + 1, len(cluster)):

                dx = cluster[i]["x"] - cluster[j]["x"]
                dy = cluster[i]["y"] - cluster[j]["y"]

                distance = np.sqrt(dx**2 + dy**2)

                if distance > CLUSTER_RADIUS:
                    distance_valid = False


print("\nVALIDATION RESULTS")
print("==================")
print("Snapshots tested:", len(summary))
print("Total clusters:", len(results))
print("Maximum cluster size:", max_size)
print("Maximum size valid:", max_size <= MAX_CLUSTER_SIZE)
print("All pairwise distances valid:", distance_valid)

print("\nSaved files:")
print(DETAIL_FILE)
print(SUMMARY_FILE)

print("\nValidation completed.")
