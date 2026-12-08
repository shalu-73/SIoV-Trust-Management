import os
import random
import numpy as np
import pandas as pd


# ============================================================
# SIoV - Reinforcement Learning Adaptive Trust
# Proper Train / Evaluation Split
# ============================================================

PROJECT_DIR = r"C:\Users\shali\siov_project"
OUTPUT_DIR = os.path.join(PROJECT_DIR, "outputs")

SUMMARY_FILE = os.path.join(
    OUTPUT_DIR,
    "siov_vehicle_trust_summary.csv"
)

MESSAGE_FILE = os.path.join(
    OUTPUT_DIR,
    "siov_messages.csv"
)

ML_FILE = os.path.join(
    OUTPUT_DIR,
    "siov_ml_predictions.csv"
)

RL_OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "double_q_learning_adaptive_trust.csv"
)

RL_QTABLE_FILE = os.path.join(
    OUTPUT_DIR,
    "double_q_learning_q_table.csv"
)

RL_TRAINING_FILE = os.path.join(
    OUTPUT_DIR,
    "double_q_learning_training_rewards.csv"
)


# ============================================================
# PARAMETERS
# ============================================================

ALPHA = 0.10
GAMMA = 0.90
EPSILON = 0.20

EPISODES = 100

ACTIONS = {
    0: "ACCEPT",
    1: "PENALIZE",
    2: "ISOLATE"
}


# ============================================================
# REPRODUCIBILITY
# ============================================================

random.seed(42)
np.random.seed(42)


# ============================================================
# HEADER
# ============================================================

print("=" * 60)
print("  SIoV Double Q-Learning Adaptive Trust")
print("  Proper Train / Evaluation Split")
print("=" * 60)


# ============================================================
# LOAD DATA
# ============================================================

print("\nLoading data...")

summary = pd.read_csv(SUMMARY_FILE)
messages = pd.read_csv(MESSAGE_FILE)
ml = pd.read_csv(ML_FILE)

print(f"Vehicles loaded : {len(summary):,}")
print(f"Messages loaded : {len(messages):,}")
print(f"ML predictions  : {len(ml):,}")


# ============================================================
# REQUIRED COLUMNS
# ============================================================

summary_required = [
    "vehicle_id",
    "trust_score",
    "social_score",
    "reputation",
    "friends_count",
    "cluster_id",
    "is_malicious",
    "avg_latency_ms"
]

message_required = [
    "time",
    "sender_id",
    "receiver_id",
    "latency_ms",
    "distance_m",
    "is_correct"
]

ml_required = [
    "vehicle_id",
    "lr_prob_malicious",
    "rf_prob_malicious",
    "ml_prob_malicious",
    "model_agreement"
]


for column in summary_required:
    if column not in summary.columns:
        raise ValueError(
            f"Missing column in vehicle summary: {column}"
        )


for column in message_required:
    if column not in messages.columns:
        raise ValueError(
            f"Missing column in messages: {column}"
        )


for column in ml_required:
    if column not in ml.columns:
        raise ValueError(
            f"Missing column in ML predictions: {column}"
        )


# ============================================================
# CLEAN VEHICLE IDs
# ============================================================

summary["vehicle_id"] = (
    summary["vehicle_id"].astype("string").str.strip()
)

ml["vehicle_id"] = (
    ml["vehicle_id"].astype("string").str.strip()
)

# Remove missing or empty vehicle IDs
summary = summary.dropna(
    subset=["vehicle_id"]
).copy()

ml = ml.dropna(
    subset=["vehicle_id"]
).copy()

summary = summary[
    summary["vehicle_id"] != ""
].copy()

ml = ml[
    ml["vehicle_id"] != ""
].copy()

# ============================================================
# PREPARE ML DATA
# ============================================================

ml_for_merge = ml[
    ml_required
].copy()

ml_for_merge = ml_for_merge.drop_duplicates(
    subset=["vehicle_id"],
    keep="last"
)


# ============================================================
# MERGE
# ============================================================

vehicles = summary.merge(
    ml_for_merge,
    on="vehicle_id",
    how="inner"
)


print(
    f"\nVehicles after ML merge : "
    f"{len(vehicles):,}"
)

print(
    f"Unique vehicle IDs      : "
    f"{vehicles['vehicle_id'].nunique():,}"
)


if len(vehicles) != vehicles[
    "vehicle_id"
].nunique():

    raise ValueError(
        "Duplicate vehicle IDs detected after merge."
    )


# ============================================================
# CLEAN NUMERIC VEHICLE DATA
# ============================================================

numeric_columns = [
    "trust_score",
    "social_score",
    "reputation",
    "friends_count",
    "cluster_id",
    "avg_latency_ms"
]

for column in numeric_columns:

    vehicles[column] = pd.to_numeric(
        vehicles[column],
        errors="coerce"
    ).fillna(0)


vehicles["is_malicious"] = pd.to_numeric(
    vehicles["is_malicious"],
    errors="coerce"
).fillna(0).astype(int)


ml_numeric_columns = [
    "lr_prob_malicious",
    "rf_prob_malicious",
    "ml_prob_malicious",
    "model_agreement"
]

for column in ml_numeric_columns:

    vehicles[column] = pd.to_numeric(
        vehicles[column],
        errors="coerce"
    ).fillna(0)


# ============================================================
# CLEAN MESSAGE DATA
# ============================================================

messages["sender_id"] = (
    messages["sender_id"].astype("string").str.strip()
)

messages["receiver_id"] = (
    messages["receiver_id"].astype("string").str.strip()
)

messages["time"] = pd.to_numeric(
    messages["time"],
    errors="coerce"
)

messages["latency_ms"] = pd.to_numeric(
    messages["latency_ms"],
    errors="coerce"
).fillna(0)

messages["distance_m"] = pd.to_numeric(
    messages["distance_m"],
    errors="coerce"
).fillna(0)

messages["is_correct"] = pd.to_numeric(
    messages["is_correct"],
    errors="coerce"
).fillna(0)

messages = messages.dropna(
    subset=["sender_id", "time"]
).copy()

messages = messages[
    (messages["sender_id"] != "") &
    (messages["receiver_id"] != "")
].copy()

messages = messages.sort_values("time")

# ============================================================
# MESSAGE GROUPS
# ============================================================

message_groups = {
    str(vehicle_id): group.reset_index(drop=True)
    for vehicle_id, group
    in messages.groupby("sender_id")
}


print(
    f"Vehicles with message activity : "
    f"{len(message_groups):,}"
)


# ============================================================
# TRAIN / EVALUATION SPLIT
# ============================================================

TRAIN_RATIO = 0.70

train_groups = {}
test_groups = {}

for vehicle_id, group in message_groups.items():

    n = len(group)

    if n < 2:

        # Not enough messages for a split.
        # Such a vehicle will not be used for
        # independent RL evaluation.
        train_groups[vehicle_id] = group
        test_groups[vehicle_id] = group.iloc[0:0].copy()

        continue


    split_index = max(
        1,
        int(n * TRAIN_RATIO)
    )

    # Keep at least one test sample
    if split_index >= n:
        split_index = n - 1


    train_groups[vehicle_id] = (
        group.iloc[:split_index]
        .reset_index(drop=True)
    )

    test_groups[vehicle_id] = (
        group.iloc[split_index:]
        .reset_index(drop=True)
    )


train_messages = sum(
    len(group)
    for group in train_groups.values()
)

test_messages = sum(
    len(group)
    for group in test_groups.values()
)


print("\nRL data split:")
print(
    f"Training messages   : "
    f"{train_messages:,}"
)

print(
    f"Evaluation messages : "
    f"{test_messages:,}"
)


# ============================================================
# VEHICLE LOOKUP
# ============================================================

vehicle_lookup = vehicles.set_index(
    "vehicle_id"
)


# ============================================================
# STATE DISCRETIZATION
# ============================================================

def discretize(value, bins):

    return int(
        np.digitize(
            value,
            bins
        )
    )


# ============================================================
# BUILD RL STATE
# ============================================================

def build_state(
    trust,
    lr_prob,
    rf_prob,
    agreement,
    latency,
    correct,
    distance
):

    trust_bin = discretize(
        trust,
        [0.30, 0.50, 0.65, 0.80, 0.90]
    )

    lr_bin = discretize(
        lr_prob,
        [0.20, 0.40, 0.60, 0.80]
    )

    rf_bin = discretize(
        rf_prob,
        [0.20, 0.40, 0.60, 0.80]
    )

    latency_bin = discretize(
        latency,
        [50, 100, 150, 250]
    )

    distance_bin = discretize(
        distance,
        [50, 100, 200, 400]
    )

    return (
        trust_bin,
        lr_bin,
        rf_bin,
        int(agreement),
        latency_bin,
        int(correct),
        distance_bin
    )


# ============================================================
# REWARD FUNCTION
# ============================================================

def calculate_reward(
    action,
    malicious,
    correct
):

    # Trusted vehicle
    if malicious == 0:

        if action == 0:
            reward = 3.0

        elif action == 1:
            reward = -2.0

        else:
            reward = -4.0


        if correct == 1 and action == 0:
            reward += 1.0


    # Malicious vehicle
    else:

        if action == 0:
            reward = -4.0

        elif action == 1:
            reward = 3.0

        else:
            reward = 5.0


        if correct == 0 and action != 0:
            reward += 1.0


    return reward


# ============================================================
# ADAPTIVE TRUST UPDATE
# ============================================================

def update_trust(
    trust,
    action,
    reward
):

    if action == 0:

        # ACCEPT
        new_trust = trust + 0.04

    elif action == 1:

        # PENALIZE
        new_trust = trust - 0.08

    else:

        # ISOLATE
        new_trust = trust - 0.18


    # Small reward-based adjustment
    new_trust += reward * 0.005


    return float(
        np.clip(
            new_trust,
            0.0,
            1.0
        )
    )


# ============================================================
# DOUBLE Q TABLES
# ============================================================

q_table_a = {}
q_table_b = {}

def get_q_values(state):
    if state not in q_table_a:
        q_table_a[state] = np.zeros(len(ACTIONS))

    if state not in q_table_b:
        q_table_b[state] = np.zeros(len(ACTIONS))

    return q_table_a[state] + q_table_b[state]


# ============================================================
# ACTION SELECTION
# ============================================================

def choose_action(
    state,
    training=True
):

    q_values = get_q_values(state)


    if training:

        if random.random() < EPSILON:

            return random.choice(
                list(ACTIONS.keys())
            )


    return int(
        np.argmax(q_values)
    )


# ============================================================
# TRAINING
# ============================================================

print("\n" + "=" * 60)
print("TRAINING DOUBLE Q-LEARNING AGENT")
print("=" * 60)


training_rewards = []


for episode in range(EPISODES):

    episode_reward = 0.0

    vehicle_ids = list(
        train_groups.keys()
    )

    random.shuffle(
        vehicle_ids
    )


    for vehicle_id in vehicle_ids:

        if vehicle_id not in vehicle_lookup.index:
            continue


        vehicle = vehicle_lookup.loc[
            vehicle_id
        ]


        current_trust = float(
            vehicle["trust_score"]
        )

        lr_prob = float(
            vehicle["lr_prob_malicious"]
        )

        rf_prob = float(
            vehicle["rf_prob_malicious"]
        )

        agreement = int(
            vehicle["model_agreement"]
        )

        # Ground truth ONLY for reward
        malicious = int(
            vehicle["is_malicious"]
        )


        group = train_groups[
            vehicle_id
        ]


        # Keep training fast
        group = group.head(50)


        for _, message in group.iterrows():

            latency = float(
                message["latency_ms"]
            )

            distance = float(
                message["distance_m"]
            )

            correct = int(
                message["is_correct"]
            )


            state = build_state(
                current_trust,
                lr_prob,
                rf_prob,
                agreement,
                latency,
                correct,
                distance
            )


            action = choose_action(
                state,
                training=True
            )


            reward = calculate_reward(
                action,
                malicious,
                correct
            )


            next_trust = update_trust(
                current_trust,
                action,
                reward
            )


            next_state = build_state(
                next_trust,
                lr_prob,
                rf_prob,
                agreement,
                latency,
                correct,
                distance
            )


            # =====================================================
            # DOUBLE Q-LEARNING UPDATE
            # =====================================================

            # Ensure both states exist in both Q-tables
            get_q_values(state)
            get_q_values(next_state)

            if random.random() < 0.5:

                # Update Q-table A
                best_next_action = int(
                    np.argmax(q_table_a[next_state])
                )

                target = (
                    reward
                    + GAMMA * q_table_b[next_state][best_next_action]
                )

                q_table_a[state][action] += ALPHA * (
                    target - q_table_a[state][action]
                )

            else:

                # Update Q-table B
                best_next_action = int(
                    np.argmax(q_table_b[next_state])
                )

                target = (
                    reward
                    + GAMMA * q_table_a[next_state][best_next_action]
                )

                q_table_b[state][action] += ALPHA * (
                    target - q_table_b[state][action]
                )


            current_trust = next_trust

            episode_reward += reward


    training_rewards.append(
        episode_reward
    )


    print(
        f"Episode {episode + 1:02d}/{EPISODES} "
        f"| Total reward = "
        f"{episode_reward:,.2f}"
    )


# ============================================================
# SAVE TRAINING REWARDS
# ============================================================

training_df = pd.DataFrame({

    "episode":
        range(
            1,
            EPISODES + 1
        ),

    "total_reward":
        training_rewards
})


training_df.to_csv(
    RL_TRAINING_FILE,
    index=False
)


# ============================================================
# INDEPENDENT EVALUATION
# ============================================================

print("\n" + "=" * 60)
print("EVALUATING RL POLICY ON HELD-OUT DATA")
print("=" * 60)


results = []


accepted = 0
penalized = 0
isolated = 0

correct_actions = 0
wrong_actions = 0

total_reward = 0.0

evaluated_messages = 0


for vehicle_id, group in test_groups.items():

    if len(group) == 0:
        continue

    if vehicle_id not in vehicle_lookup.index:
        continue


    vehicle = vehicle_lookup.loc[
        vehicle_id
    ]


    current_trust = float(
        vehicle["trust_score"]
    )

    initial_trust = current_trust


    lr_prob = float(
        vehicle["lr_prob_malicious"]
    )

    rf_prob = float(
        vehicle["rf_prob_malicious"]
    )

    agreement = int(
        vehicle["model_agreement"]
    )

    malicious = int(
        vehicle["is_malicious"]
    )


    accept_count = 0
    penalize_count = 0
    isolate_count = 0

    vehicle_reward = 0.0


    for _, message in group.iterrows():

        latency = float(
            message["latency_ms"]
        )

        distance = float(
            message["distance_m"]
        )

        correct = int(
            message["is_correct"]
        )


        state = build_state(
            current_trust,
            lr_prob,
            rf_prob,
            agreement,
            latency,
            correct,
            distance
        )


        # No exploration during evaluation
        action = choose_action(
            state,
            training=False
        )


        action_name = ACTIONS[
            action
        ]


        if action_name == "ACCEPT":
            accept_count += 1
            accepted += 1

        elif action_name == "PENALIZE":
            penalize_count += 1
            penalized += 1

        else:
            isolate_count += 1
            isolated += 1


        reward = calculate_reward(
            action,
            malicious,
            correct
        )


        current_trust = update_trust(
            current_trust,
            action,
            reward
        )


        vehicle_reward += reward
        total_reward += reward

        evaluated_messages += 1


        # Correct policy:
        #
        # Trusted vehicle -> ACCEPT
        # Malicious vehicle -> PENALIZE / ISOLATE

        if malicious == 0:

            if action == 0:
                correct_actions += 1
            else:
                wrong_actions += 1

        else:

            if action in [1, 2]:
                correct_actions += 1
            else:
                wrong_actions += 1


    results.append({

        "vehicle_id":
            str(vehicle_id),

        "is_malicious":
            malicious,

        "initial_trust":
            round(
                initial_trust,
                4
            ),

        "adaptive_trust":
            round(
                current_trust,
                4
            ),

        "trust_change":
            round(
                current_trust
                - initial_trust,
                4
            ),

        "lr_prob_malicious":
            round(
                lr_prob,
                4
            ),

        "rf_prob_malicious":
            round(
                rf_prob,
                4
            ),

        "model_agreement":
            agreement,

        "accept_count":
            accept_count,

        "penalize_count":
            penalize_count,

        "isolate_count":
            isolate_count,

        "total_reward":
            round(
                vehicle_reward,
                4
            )
    })


# ============================================================
# SAVE RL RESULTS
# ============================================================

results_df = pd.DataFrame(
    results
)


results_df.to_csv(
    RL_OUTPUT_FILE,
    index=False
)


# ============================================================
# SAVE Q TABLE
# ============================================================

q_rows = []

# Save both learned tables and their combined action values.
all_states = set(q_table_a.keys()) | set(q_table_b.keys())

for state in all_states:

    values_a = q_table_a.get(state, np.zeros(len(ACTIONS)))
    values_b = q_table_b.get(state, np.zeros(len(ACTIONS)))
    combined_values = values_a + values_b

    q_rows.append({

        "state": str(state),

        # Combined values are used by the policy during evaluation.
        "accept_q": round(float(combined_values[0]), 6),
        "penalize_q": round(float(combined_values[1]), 6),
        "isolate_q": round(float(combined_values[2]), 6),

        # Individual Double Q-learning tables are also retained.
        "accept_q_a": round(float(values_a[0]), 6),
        "penalize_q_a": round(float(values_a[1]), 6),
        "isolate_q_a": round(float(values_a[2]), 6),

        "accept_q_b": round(float(values_b[0]), 6),
        "penalize_q_b": round(float(values_b[1]), 6),
        "isolate_q_b": round(float(values_b[2]), 6)
    })


q_df = pd.DataFrame(
    q_rows
)


q_df.to_csv(
    RL_QTABLE_FILE,
    index=False
)


# ============================================================
# FINAL METRICS
# ============================================================

action_accuracy = (
    correct_actions
    / max(
        1,
        evaluated_messages
    )
)


malicious_results = results_df[
    results_df["is_malicious"] == 1
]


trusted_results = results_df[
    results_df["is_malicious"] == 0
]


malicious_isolated = (
    malicious_results[
        "isolate_count"
    ] > 0
).sum()


malicious_protected = (
    (
        malicious_results[
            "penalize_count"
        ]
        +
        malicious_results[
            "isolate_count"
        ]
    ) > 0
).sum()


trusted_isolated = (
    trusted_results[
        "isolate_count"
    ] > 0
).sum()


# ============================================================
# OUTPUT
# ============================================================

print("\n" + "=" * 60)
print("RL PROCESS COMPLETE")
print("=" * 60)


print(
    f"\nEvaluation messages : "
    f"{evaluated_messages:,}"
)


print(
    f"ACCEPT actions      : "
    f"{accepted:,}"
)


print(
    f"PENALIZE actions    : "
    f"{penalized:,}"
)


print(
    f"ISOLATE actions     : "
    f"{isolated:,}"
)


print(
    f"\nRL action accuracy  : "
    f"{action_accuracy:.4f}"
)


print(
    f"Total RL reward     : "
    f"{total_reward:,.2f}"
)


print(
    f"\nMalicious vehicles protected "
    f"(penalize/isolate): "
    f"{malicious_protected}/"
    f"{len(malicious_results)}"
)


print(
    f"Malicious vehicles isolated : "
    f"{malicious_isolated}/"
    f"{len(malicious_results)}"
)


print(
    f"Trusted vehicles isolated   : "
    f"{trusted_isolated}/"
    f"{len(trusted_results)}"
)


print("\nSaved:")


print(
    f"  {RL_OUTPUT_FILE}"
)

print(
    f"  {RL_QTABLE_FILE}"
)

print(
    f"  {RL_TRAINING_FILE}"
)


print("\nRL actions:")


for action_id, action_name in ACTIONS.items():

    print(
        f"  {action_id} = "
        f"{action_name}"
    )


print(
    "\nNEXT -> "
    "Review RL results before dashboard integration"
)