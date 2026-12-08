# -*- coding: utf-8 -*-
"""
STEP 2 - Live SIoV Simulation using TraCI
=========================================

IMPROVED VERSION

Main features:
- SUMO + TraCI
- Tracks all vehicles ever seen
- Real-time V2V communication
- Trust management
- Connected-component clustering
- Trust-aware cluster heads
- Cluster history
- Detailed cluster information
- Trusted path
- Vehicle tracking
- Malicious vehicle simulation
- CSV/JSON outputs

CLUSTERING IMPROVEMENT:
Instead of greedy clustering, vehicles are represented as a
communication graph.

If:
    A is connected to B
    B is connected to C

then A, B and C belong to the same connected cluster even if
A and C are not directly within the communication radius.

The highest-trust vehicle in each cluster becomes the cluster head.

OUTPUTS:
    outputs/siov_messages.csv
    outputs/live_vehicle_data.csv
    outputs/cluster_history.csv
    outputs/cluster_details.csv
    outputs/siov_vehicle_trust_summary.csv
    outputs/trust_history.json
"""

import sys
import io
import os
import csv
import json
import math
import random
from collections import defaultdict


# ---------------------------------------------------------
# UTF-8 OUTPUT
# ---------------------------------------------------------

sys.stdout = io.TextIOWrapper(
    sys.stdout.buffer,
    encoding="utf-8",
    errors="replace"
)


# ---------------------------------------------------------
# PROJECT PATHS
# ---------------------------------------------------------

PROJECT_DIR = r"C:\Users\shali\siov_project"

DATA_DIR = os.path.join(
    PROJECT_DIR,
    "data"
)

OUT_DIR = os.path.join(
    PROJECT_DIR,
    "outputs"
)

SUMO_CFG = os.path.join(
    DATA_DIR,
    "area.sumocfg"
)

os.makedirs(
    OUT_DIR,
    exist_ok=True
)


# ---------------------------------------------------------
# SUMO
# ---------------------------------------------------------

SUMO_HOME = os.environ.get(
    "SUMO_HOME",
    r"C:\Program Files (x86)\Eclipse\Sumo"
)

sys.path.append(
    os.path.join(SUMO_HOME, "tools")
)


# ---------------------------------------------------------
# TRACI
# ---------------------------------------------------------

try:
    import traci
    print("TraCI OK")

except ImportError:
    print("ERROR: pip install traci")
    sys.exit(1)


# ---------------------------------------------------------
# PARAMETERS
# ---------------------------------------------------------

RANGE_BT = 30
RANGE_WIFI = 100
RANGE_CELL = 500

# Communication clustering radius
CLUSTER_R = 80

# Trust threshold
TRUST_THRESH = 0.65


# ---------------------------------------------------------
# CHANNEL PARAMETERS
# ---------------------------------------------------------

LATENCY = {
    "bluetooth": 5,
    "wifi": 20,
    "cellular": 80
}

CRF = {
    "bluetooth": 0.90,
    "wifi": 0.85,
    "cellular": 0.80
}


# ---------------------------------------------------------
# MESSAGE TYPES
# ---------------------------------------------------------

MSG_TYPES = [
    "normal",
    "traffic_update",
    "emergency",
    "reroute",
    "obstacle_alert"
]

MSG_WEIGHTS = [
    0.50,
    0.25,
    0.10,
    0.08,
    0.07
]


# =========================================================
# VEHICLE STATE
# =========================================================

class VS:

    def __init__(self, vid):

        self.id = vid

        self.vtype = "car"

        # Position
        self.x = 0.0
        self.y = 0.0

        # Movement
        self.speed = 0.0

        # Road information
        self.lane = ""
        self.edge = ""

        # Initial trust
        self.trust = round(
            random.uniform(0.55, 1.0),
            3
        )

        # Malicious vehicle
        self.is_malicious = (
            random.random() < 0.12
        )

        # Classification metrics
        self.tp = 0
        self.fp = 0
        self.fn = 0

        self.incorrect = 0
        self.dropped = 0
        self.total_messages_attempted = 0

        # Communication counters
        self.sent = 0
        self.recv = 0
        self.correct = 0

        # Social information
        self.social = round(
            random.uniform(0.4, 1.0),
            3
        )

        self.reputation = round(
            random.uniform(0.5, 1.0),
            3
        )

        self.friends = set()

        self.encounters = defaultdict(int)

        # Latency
        self.total_lat = 0
        self.lat_count = 0

        # Clustering
        self.cluster_id = None
        self.cluster_head = None

        # Trusted path
        self.trusted_path = []


    # -----------------------------------------------------
    # DISTANCE
    # -----------------------------------------------------

    def dist(self, other):

        return math.sqrt(
            (self.x - other.x) ** 2 +
            (self.y - other.y) ** 2
        )


    # -----------------------------------------------------
    # CHANNEL SELECTION
    # -----------------------------------------------------

    def channel(self, distance, message_type):

        # Emergency messages prefer the nearest available
        # communication channel.

        if message_type == "emergency":

            if distance <= RANGE_BT:
                return "bluetooth"

            if distance <= RANGE_WIFI:
                return "wifi"

            if distance <= RANGE_CELL:
                return "cellular"

            return None

        # Normal messages

        if distance <= RANGE_BT:
            return "bluetooth"

        if distance <= RANGE_WIFI:
            return "wifi"

        if distance <= RANGE_CELL:
            return "cellular"

        return None


    # -----------------------------------------------------
    # SOCIAL BONUS
    # -----------------------------------------------------

    def sb(self, other_id):

        if other_id in self.friends:
            return 0.12

        if self.encounters[other_id] >= 3:
            return 0.06

        if self.encounters[other_id] >= 1:
            return 0.02

        return 0.0


    # -----------------------------------------------------
    # VEHICLE MEETING
    # -----------------------------------------------------

    def meet(self, other_id):

        self.encounters[other_id] += 1

        if self.encounters[other_id] >= 5:
            self.friends.add(other_id)


    # -----------------------------------------------------
    # TRUST UPDATE
    # -----------------------------------------------------

    def update(self, correct, channel):

        channel_reliability = CRF[channel]

        if correct:

            self.correct += 1
            self.tp += 1

            self.trust = min(
                1.0,
                self.trust +
                0.004 * channel_reliability
            )

        else:

            self.fp += 1

            penalty = (
                0.015
                if not self.is_malicious
                else 0.035
            )

            self.trust = max(
                0.0,
                self.trust - penalty
            )

        precision = (
            self.tp /
            (self.tp + self.fp)
            if (self.tp + self.fp) > 0
            else 1.0
        )

        recall = (
            self.tp /
            (self.tp + self.fn)
            if (self.tp + self.fn) > 0
            else 1.0
        )

        # Existing trust formulation retained
        self.trust = round(
            min(
                1.0,
                (precision + recall) / 2
                + self.social * 0.08
            ),
            4
        )

        self.reputation = round(
            0.7 * self.reputation
            + 0.3 * self.trust,
            4
        )


    # -----------------------------------------------------
    # REWARD
    # -----------------------------------------------------

    def reward(self):

        average_latency = (
            self.total_lat /
            max(1, self.lat_count)
        )

        latency_score = max(
            0,
            min(
                1,
                1.0 -
                average_latency / 100
            )
        )

        cluster_bonus = (
            0.05
            if self.cluster_id is not None
            else 0
        )

        friend_bonus = min(
            0.10,
            len(self.friends) * 0.01
        )

        return round(
            0.40 * self.trust
            + 0.20 * self.social
            + 0.15 * self.reputation
            + 0.15 * latency_score
            + 0.10 * (
                cluster_bonus +
                friend_bonus
            ),
            4
        )


    # -----------------------------------------------------
    # PRECISION
    # -----------------------------------------------------

    def prec(self):

        return (
            self.tp /
            (self.tp + self.fp)
            if (self.tp + self.fp) > 0
            else 1.0
        )


    # -----------------------------------------------------
    # RECALL
    # -----------------------------------------------------

    def rec(self):

        return (
            self.tp /
            (self.tp + self.fn)
            if (self.tp + self.fn) > 0
            else 1.0
        )


# =========================================================
# IMPROVED CLUSTERING
# =========================================================

def form_clusters(veh):

    """
    Connected-component clustering.

    Two vehicles are connected when their distance is
    <= CLUSTER_R.

    Example:

        A ----- B ----- C

    If A-B <= 80m and B-C <= 80m,
    then A, B and C belong to the same cluster.

    The highest-trust vehicle becomes the cluster head.
    """

    vehicles = list(veh.values())

    # -----------------------------------------------------
    # RESET CLUSTER INFORMATION
    # -----------------------------------------------------

    for vehicle in vehicles:

        vehicle.cluster_id = None
        vehicle.cluster_head = None


    # -----------------------------------------------------
    # VEHICLE LOOKUP
    # -----------------------------------------------------

    vehicle_map = {
        vehicle.id: vehicle
        for vehicle in vehicles
    }


    # -----------------------------------------------------
    # BUILD COMMUNICATION GRAPH
    # -----------------------------------------------------

    graph = {
        vehicle.id: set()
        for vehicle in vehicles
    }


    for i in range(len(vehicles)):

        for j in range(i + 1, len(vehicles)):

            v1 = vehicles[i]
            v2 = vehicles[j]

            distance = v1.dist(v2)

            if distance <= CLUSTER_R:

                graph[v1.id].add(v2.id)
                graph[v2.id].add(v1.id)


    # -----------------------------------------------------
    # FIND CONNECTED COMPONENTS USING BFS
    # -----------------------------------------------------

    visited = set()

    clusters = {}

    cluster_id = 0


    for vehicle in vehicles:

        if vehicle.id in visited:
            continue

        queue = [vehicle.id]

        visited.add(vehicle.id)

        members = []


        while queue:

            current_id = queue.pop(0)

            members.append(
                current_id
            )


            for neighbour_id in graph[current_id]:

                if neighbour_id not in visited:

                    visited.add(
                        neighbour_id
                    )

                    queue.append(
                        neighbour_id
                    )


        # -------------------------------------------------
        # STORE CLUSTER
        # -------------------------------------------------

        clusters[cluster_id] = members


        # -------------------------------------------------
        # ASSIGN CLUSTER ID
        # -------------------------------------------------

        for vehicle_id in members:

            vehicle_map[
                vehicle_id
            ].cluster_id = cluster_id


        # -------------------------------------------------
        # SELECT HIGHEST-TRUST CLUSTER HEAD
        # -------------------------------------------------

        cluster_head_id = max(
            members,
            key=lambda vehicle_id:
                vehicle_map[vehicle_id].trust
        )


        # -------------------------------------------------
        # ASSIGN CLUSTER HEAD
        # -------------------------------------------------

        for vehicle_id in members:

            vehicle_map[
                vehicle_id
            ].cluster_head = cluster_head_id


        cluster_id += 1


    return clusters


# =========================================================
# TRUSTED PATH
# =========================================================

def find_tp(src_id, veh):

    if src_id not in veh:
        return []

    source = veh[src_id]

    visited = {
        src_id
    }

    path = [
        src_id
    ]

    current = source


    # Maximum 8 hops

    for _ in range(8):

        best = None
        best_score = -1


        for vehicle_id, vehicle in veh.items():

            if vehicle_id in visited:
                continue

            distance = current.dist(
                vehicle
            )

            if distance > RANGE_WIFI:
                continue


            score = (
                vehicle.trust
                + current.sb(vehicle_id)
            )


            if (
                score >= TRUST_THRESH
                and score > best_score
            ):

                best_score = score
                best = vehicle


        if best is None:
            break


        path.append(
            best.id
        )

        visited.add(
            best.id
        )

        current = best


    return path


# =========================================================
# SAVE VEHICLE SUMMARY
# =========================================================

def save_summary(all_veh, out_dir):

    rows = []


    for vehicle in all_veh.values():

        rows.append({

            "vehicle_id":
                vehicle.id,

            "vehicle_type":
                vehicle.vtype,

            "sent":
                vehicle.sent,

            "recv":
                vehicle.recv,

            "correct":
                vehicle.correct,

            "trust_score":
                vehicle.trust,

            "social_score":
                vehicle.social,

            "reputation":
                vehicle.reputation,

            "precision":
                round(
                    vehicle.prec(),
                    4
                ),

            "recall":
                round(
                    vehicle.rec(),
                    4
                ),

            "reward":
                vehicle.reward(),

            "friends_count":
                len(vehicle.friends),

            "cluster_id":
                vehicle.cluster_id,

            "is_malicious":
                int(
                    vehicle.is_malicious
                ),

            "avg_latency_ms":
                round(
                    vehicle.total_lat /
                    max(
                        1,
                        vehicle.lat_count
                    ),
                    2
                ),

            "trusted_path_len":
                len(
                    vehicle.trusted_path
                )
        })


    rows.sort(
        key=lambda row:
            row["sent"],
        reverse=True
    )


    path = os.path.join(
        out_dir,
        "siov_vehicle_trust_summary.csv"
    )


    with open(
        path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        if rows:

            writer = csv.DictWriter(
                file,
                fieldnames=rows[0].keys()
            )

            writer.writeheader()

            writer.writerows(
                rows
            )


    return len(rows)


# =========================================================
# MAIN SIMULATION
# =========================================================

def run():

    print("=" * 60)

    print(
        "  SIoV Live Simulation "
        "(Improved Clustering)"
    )

    print("=" * 60)


    # -----------------------------------------------------
    # CHECK SUMO CONFIG
    # -----------------------------------------------------

    if not os.path.exists(
        SUMO_CFG
    ):

        print(
            f"ERROR: {SUMO_CFG} not found"
        )

        return


    # -----------------------------------------------------
    # OUTPUT FILES
    # -----------------------------------------------------

    messages_path = os.path.join(
        OUT_DIR,
        "siov_messages.csv"
    )

    live_path = os.path.join(
        OUT_DIR,
        "live_vehicle_data.csv"
    )

    cluster_history_path = os.path.join(
        OUT_DIR,
        "cluster_history.csv"
    )

    cluster_details_path = os.path.join(
        OUT_DIR,
        "cluster_details.csv"
    )


    mf = open(
        messages_path,
        "w",
        newline="",
        encoding="utf-8"
    )

    lf = open(
        live_path,
        "w",
        newline="",
        encoding="utf-8"
    )

    cf = open(
        cluster_history_path,
        "w",
        newline="",
        encoding="utf-8"
    )

    df = open(
        cluster_details_path,
        "w",
        newline="",
        encoding="utf-8"
    )


    # -----------------------------------------------------
    # MESSAGE CSV
    # -----------------------------------------------------

    mw = csv.DictWriter(
        mf,
        fieldnames=[
            "time",
            "sender_id",
            "sender_type",
            "sender_edge",
            "sender_lane",
            "sender_x",
            "sender_y",
            "sender_speed",
            "receiver_id",
            "receiver_edge",
            "msg_type",
            "channel",
            "latency_ms",
            "distance_m",
            "is_correct",
            "trust_score",
            "social_score",
            "reputation",
            "reward",
            "cluster_id",
            "on_trusted_path",
            "is_malicious"
        ]
    )

    mw.writeheader()


    # -----------------------------------------------------
    # LIVE VEHICLE CSV
    # -----------------------------------------------------

    lw = csv.DictWriter(
        lf,
        fieldnames=[
            "time",
            "vehicle_id",
            "vtype",
            "x",
            "y",
            "speed",
            "edge",
            "lane",
            "trust",
            "cluster_id",
            "is_malicious"
        ]
    )

    lw.writeheader()


    # -----------------------------------------------------
    # CLUSTER HISTORY CSV
    #
    # IMPORTANT:
    # This keeps the old format so the existing dashboard
    # remains compatible.
    # -----------------------------------------------------

    cw = csv.DictWriter(
        cf,
        fieldnames=[
            "time",
            "total_clusters",
            "large_clusters",
            "avg_size",
            "max_size"
        ]
    )

    cw.writeheader()


    # -----------------------------------------------------
    # CLUSTER DETAILS CSV
    # -----------------------------------------------------

    dw = csv.DictWriter(
        df,
        fieldnames=[
            "time",
            "cluster_id",
            "cluster_size",
            "cluster_head",
            "average_trust",
            "trusted_count",
            "malicious_count"
            "low_trust_count"
        ]
    )

    dw.writeheader()


    # -----------------------------------------------------
    # VEHICLE DICTIONARIES
    # -----------------------------------------------------

    # Vehicles currently driving
    active_veh = {}

    # Every vehicle ever seen
    all_veh = {}


    # -----------------------------------------------------
    # TRUST HISTORY
    # -----------------------------------------------------

    trust_hist = defaultdict(list)


    # -----------------------------------------------------
    # MESSAGE COUNTER
    # -----------------------------------------------------

    total_msgs = 0


    # -----------------------------------------------------
    # FIND SUMO BINARY
    # -----------------------------------------------------

    candidates = [

        os.path.join(
            SUMO_HOME,
            "bin",
            "sumo-gui.exe"
        ),

        r"C:\Program Files\Eclipse\Sumo\bin\sumo-gui.exe",

        r"C:\Sumo\bin\sumo-gui.exe",

        "sumo-gui"
    ]


    sumo_bin = next(

        (
            candidate
            for candidate in candidates
            if os.path.exists(candidate)
        ),

        "sumo-gui"
    )


    print(
        f"SUMO binary: {sumo_bin}"
    )


    # -----------------------------------------------------
    # SUMO COMMAND
    # -----------------------------------------------------

    cmd = [

        sumo_bin,

        "-c",
        SUMO_CFG,

        "--delay",
        "80",

        "--start",

        "--quit-on-end",

        "--no-warnings",

        "--ignore-route-errors",

        "--time-to-teleport",
        "60",

        "--fcd-output",
        os.path.join(
            OUT_DIR,
            "fcd.xml"
        )
    ]


    print(
        "Launching SUMO GUI..."
    )

    print(
        "Colors: "
        "Yellow=car  "
        "Orange=truck  "
        "Green=motorcycle  "
        "Red=ambulance"
    )

    print(
        "Simulation runs automatically. "
        "Data saves every 50 steps."
    )

    print("-" * 60)


    # -----------------------------------------------------
    # START TRACI
    # -----------------------------------------------------

    traci.start(
        cmd
    )

    print(
        "Connected!\n"
    )


    step = 0


    # =====================================================
    # SIMULATION LOOP
    # =====================================================

    try:

        while (
            traci.simulation
            .getMinExpectedNumber()
            > 0
        ):

            # -------------------------------------------------
            # ADVANCE SUMO
            # -------------------------------------------------

            traci.simulationStep()

            t = step


            # -------------------------------------------------
            # CURRENT VEHICLES
            # -------------------------------------------------

            vehicle_ids = list(
                traci.vehicle.getIDList()
            )


            # -------------------------------------------------
            # REGISTER NEW VEHICLES
            # -------------------------------------------------

            for vid in vehicle_ids:

                if vid not in all_veh:

                    vehicle = VS(
                        vid
                    )


                    # Get SUMO vehicle type

                    try:

                        vehicle.vtype = (
                            traci.vehicle
                            .getTypeID(vid)
                        )

                    except Exception:

                        pass


                    # Ambulances are not malicious

                    if "amb" in vid:

                        vehicle.is_malicious = False


                    all_veh[vid] = vehicle


                    # -------------------------------------------------
                    # VEHICLE COLORS
                    # -------------------------------------------------

                    try:

                        if "amb" in vid:

                            traci.vehicle.setColor(
                                vid,
                                (
                                    255,
                                    0,
                                    0,
                                    255
                                )
                            )

                        elif "truck" in vid:

                            traci.vehicle.setColor(
                                vid,
                                (
                                    255,
                                    140,
                                    0,
                                    255
                                )
                            )

                        elif "moto" in vid:

                            traci.vehicle.setColor(
                                vid,
                                (
                                    0,
                                    220,
                                    0,
                                    255
                                )
                            )

                        else:

                            traci.vehicle.setColor(
                                vid,
                                (
                                    255,
                                    220,
                                    0,
                                    255
                                )
                            )

                    except Exception:

                        pass


            # -------------------------------------------------
            # ACTIVE VEHICLES
            # -------------------------------------------------

            active_veh = {

                vid:
                all_veh[vid]

                for vid in vehicle_ids

                if vid in all_veh
            }


            if not active_veh:

                step += 1

                continue


            # -------------------------------------------------
            # READ LIVE POSITIONS
            # -------------------------------------------------

            for vid in vehicle_ids:

                if vid not in all_veh:
                    continue


                vehicle = all_veh[vid]


                try:

                    position = (
                        traci.vehicle
                        .getPosition(vid)
                    )

                    vehicle.x = position[0]
                    vehicle.y = position[1]

                    vehicle.speed = (
                        traci.vehicle
                        .getSpeed(vid)
                    )

                    vehicle.lane = (
                        traci.vehicle
                        .getLaneID(vid)
                    )

                    vehicle.edge = (
                        traci.vehicle
                        .getRoadID(vid)
                    )

                except Exception:

                    pass


            # =================================================
            # CLUSTERING
            # =================================================

            if (
                t % 30 == 0
                and active_veh
            ):

                clusters = form_clusters(
                    active_veh
                )


                # ---------------------------------------------
                # CLUSTER STATISTICS
                # ---------------------------------------------

                cluster_sizes = [
                    len(members)
                    for members in clusters.values()
                ]


                large_clusters = sum(

                    1
                    for size
                    in cluster_sizes

                    if size >= 3
                )


                average_cluster_size = (

                    sum(cluster_sizes)
                    /
                    max(
                        1,
                        len(cluster_sizes)
                    )
                )


                maximum_cluster_size = (

                    max(cluster_sizes)
                    if cluster_sizes
                    else 0
                )


                # ---------------------------------------------
                # EXISTING DASHBOARD HISTORY
                # ---------------------------------------------

                cw.writerow({

                    "time":
                        t,

                    "total_clusters":
                        len(clusters),

                    "large_clusters":
                        large_clusters,

                    "avg_size":
                        round(
                            average_cluster_size,
                            2
                        ),

                    "max_size":
                        maximum_cluster_size
                })


                # ---------------------------------------------
                # NEW DETAILED CLUSTER DATA
                # ---------------------------------------------

                for cluster_id, members in clusters.items():

                    cluster_vehicles = [

                        active_veh[vehicle_id]

                        for vehicle_id
                        in members

                        if vehicle_id in active_veh
                    ]


                    if not cluster_vehicles:
                        continue


                    # Highest-trust vehicle

                    cluster_head = max(

                        cluster_vehicles,

                        key=lambda vehicle:
                            vehicle.trust
                    )


                    # Average trust

                    average_trust = (

                        sum(
                            vehicle.trust
                            for vehicle
                            in cluster_vehicles
                        )

                        /

                        len(
                            cluster_vehicles
                        )
                    )


                    # Trusted vehicles

                    trusted_count = sum(
                        1
                        for vehicle in cluster_vehicles
                        if not vehicle.is_malicious
                        and vehicle.trust >= TRUST_THRESH
                    )

                    # Malicious vehicles
                    malicious_count = sum(
                        1
                        for vehicle in cluster_vehicles
                        if vehicle.is_malicious
                    )

                    # Low-trust vehicles (not malicious)
                    low_trust_count = sum(
                        1
                        for vehicle in cluster_vehicles
                        if not vehicle.is_malicious
                        and vehicle.trust < TRUST_THRESH
                    )



                    dw.writerow({

                        "time":
                            t,

                        "cluster_id":
                            cluster_id,

                        "cluster_size":
                            len(
                                cluster_vehicles
                            ),

                        "cluster_head":
                            cluster_head.id,

                        "average_trust":
                            round(
                                average_trust,
                                4
                            ),

                        "trusted_count":
                            trusted_count,

                        "malicious_count":
                            malicious_count,

                        "low_trust_count":
                            low_trust_count
                    })


            # =================================================
            # LIVE VEHICLE DATA
            # =================================================

            for vid, vehicle in active_veh.items():

                lw.writerow({

                    "time":
                        t,

                    "vehicle_id":
                        vid,

                    "vtype":
                        vehicle.vtype,

                    "x":
                        round(
                            vehicle.x,
                            2
                        ),

                    "y":
                        round(
                            vehicle.y,
                            2
                        ),

                    "speed":
                        round(
                            vehicle.speed,
                            2
                        ),

                    "edge":
                        vehicle.edge,

                    "lane":
                        vehicle.lane,

                    "trust":
                        vehicle.trust,

                    "cluster_id":
                        vehicle.cluster_id,

                    "is_malicious":
                        int(
                            vehicle.is_malicious
                        )
                })


            # =================================================
            # TRUSTED PATH
            # =================================================

            if (
                t % 20 == 0
                and len(active_veh) > 1
            ):

                selected_ids = random.sample(

                    list(
                        active_veh.keys()
                    ),

                    min(
                        8,
                        len(active_veh)
                    )
                )


                for vid in selected_ids:

                    all_veh[
                        vid
                    ].trusted_path = find_tp(

                        vid,
                        active_veh
                    )


            # =================================================
            # V2V COMMUNICATION
            # =================================================

            vehicles = list(
                active_veh.values()
            )

            random.shuffle(
                vehicles
            )


            for sender in vehicles:

                neighbours = [

                    (
                        vehicle,
                        sender.dist(vehicle)
                    )

                    for vehicle
                    in vehicles

                    if (
                        vehicle.id
                        != sender.id

                        and

                        sender.dist(vehicle)
                        <= RANGE_CELL
                    )
                ]


                if not neighbours:
                    continue


                # Maximum 3 receivers per sender

                selected_neighbours = random.sample(

                    neighbours,

                    min(
                        3,
                        len(neighbours)
                    )
                )


                for receiver, distance in selected_neighbours:

                    # ---------------------------------------------
                    # MESSAGE TYPE
                    # ---------------------------------------------

                    if "amb" in sender.id:

                        message_type = random.choices(

                            MSG_TYPES,

                            weights=[
                                0.05,
                                0.05,
                                0.70,
                                0.10,
                                0.10
                            ]
                        )[0]

                    else:

                        message_type = random.choices(

                            MSG_TYPES,

                            weights=MSG_WEIGHTS
                        )[0]


                    # ---------------------------------------------
                    # COMMUNICATION CHANNEL
                    # ---------------------------------------------

                    channel = sender.channel(

                        distance,
                        message_type
                    )


                    if channel is None:
                        continue


                    # ---------------------------------------------
                    # LATENCY
                    # ---------------------------------------------

                    latency = (

                        LATENCY[channel]

                        +

                        random.uniform(
                            0,
                            4
                        )
                    )


                    # ---------------------------------------------
                    # MESSAGE CORRECTNESS
                    # ---------------------------------------------

                    # MESSAGE CORRECTNESS

                sender.total_messages_attempted += 1

                if sender.is_malicious:

                    attack_mode = random.random()

                    if attack_mode < 0.55:
                        # Strong false-information behaviour
                        correct = random.random() < 0.20

                    elif attack_mode < 0.75:
                        # Moderate attack behaviour
                        correct = random.random() < 0.50

                    else:
                        # Occasional stealthy behaviour
                        correct = random.random() < 0.85

                else:

                    # Normal vehicle
                    correct = random.random() < 0.92

                if not correct:
                    sender.incorrect += 1


                    # ---------------------------------------------
                    # SOCIAL ENCOUNTER
                    # ---------------------------------------------

                    sender.meet(
                        receiver.id
                    )

                    receiver.meet(
                        sender.id
                    )


                    # ---------------------------------------------
                    # TRUST UPDATE
                    # ---------------------------------------------

                    sender.update(
                        correct,
                        channel
                    )


                    sender.sent += 1

                    receiver.recv += 1


                    sender.total_lat += (
                        latency
                    )

                    sender.lat_count += 1


                    # ---------------------------------------------
                    # TRUSTED PATH STATUS
                    # ---------------------------------------------

                    on_trusted_path = int(

                        receiver.id
                        in sender.trusted_path
                    )


                    # ---------------------------------------------
                    # SAVE MESSAGE
                    # ---------------------------------------------

                    mw.writerow({

                        "time":
                            t,

                        "sender_id":
                            sender.id,

                        "sender_type":
                            sender.vtype,

                        "sender_edge":
                            sender.edge,

                        "sender_lane":
                            sender.lane,

                        "sender_x":
                            round(
                                sender.x,
                                2
                            ),

                        "sender_y":
                            round(
                                sender.y,
                                2
                            ),

                        "sender_speed":
                            round(
                                sender.speed,
                                2
                            ),

                        "receiver_id":
                            receiver.id,

                        "receiver_edge":
                            receiver.edge,

                        "msg_type":
                            message_type,

                        "channel":
                            channel,

                        "latency_ms":
                            round(
                                latency,
                                2
                            ),

                        "distance_m":
                            round(
                                distance,
                                2
                            ),

                        "is_correct":
                            int(correct),

                        "trust_score":
                            sender.trust,

                        "social_score":
                            sender.social,

                        "reputation":
                            sender.reputation,

                        "reward":
                            sender.reward(),

                        "cluster_id":
                            sender.cluster_id,

                        "on_trusted_path":
                            on_trusted_path,

                        "is_malicious":
                            int(
                                sender.is_malicious
                            )
                    })


                    total_msgs += 1


            # =================================================
            # TRUST HISTORY
            # =================================================

            if t % 15 == 0:

                for vehicle in list(
                    active_veh.values()
                )[:25]:

                    trust_hist[
                        vehicle.id
                    ].append({

                        "time":
                            t,

                        "trust":
                            vehicle.trust,

                        "social":
                            vehicle.social,

                        "reward":
                            vehicle.reward()
                    })


            # =================================================
            # PERIODIC SAVE
            # =================================================

            if t % 50 == 0:

                number_saved = save_summary(

                    all_veh,
                    OUT_DIR
                )


                mf.flush()
                lf.flush()
                cf.flush()
                df.flush()


                average_trust = (

                    sum(
                        vehicle.trust
                        for vehicle
                        in active_veh.values()
                    )

                    /

                    len(active_veh)
                )


                average_latency = (

                    sum(

                        vehicle.total_lat
                        /
                        max(
                            1,
                            vehicle.lat_count
                        )

                        for vehicle
                        in active_veh.values()
                    )

                    /

                    len(active_veh)
                )


                print(

                    f"  t={t:4d} | "
                    f"active={len(active_veh):3d} | "
                    f"total_ever={len(all_veh):3d} | "
                    f"msgs={total_msgs:6d} | "
                    f"avg_trust={average_trust:.3f} | "
                    f"saved={number_saved} vehicles"
                )


            step += 1


    # =====================================================
    # TRACI ERROR
    # =====================================================

    except traci.exceptions.FatalTraCIError:

        print(
            "\nSUMO closed."
        )


    # =====================================================
    # USER STOP
    # =====================================================

    except KeyboardInterrupt:

        print(
            "\nStopped by user."
        )


    # =====================================================
    # OTHER ERROR
    # =====================================================

    except Exception as error:

        print(
            f"\nError: {error}"
        )

        import traceback

        traceback.print_exc()


    # =====================================================
    # CLEANUP
    # =====================================================

    finally:

        for file in [
            mf,
            lf,
            cf,
            df
        ]:

            try:
                file.close()

            except Exception:
                pass


        try:

            traci.close()

        except Exception:

            pass


    # =====================================================
    # FINAL SUMMARY
    # =====================================================

    number_saved = save_summary(

        all_veh,
        OUT_DIR
    )


    # -----------------------------------------------------
    # TRUST HISTORY
    # -----------------------------------------------------

    with open(

        os.path.join(
            OUT_DIR,
            "trust_history.json"
        ),

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(
            dict(trust_hist),
            file
        )


    # =====================================================
    # FINAL OUTPUT
    # =====================================================

    print(
        "\n" + "=" * 60
    )

    print(
        "DONE"
    )

    print(
        "=" * 60
    )

    print(
        f"  Total messages : {total_msgs:,}"
    )

    print(
        f"  Total vehicles : {len(all_veh)}"
    )


    output_files = [

        "siov_messages.csv",

        "siov_vehicle_trust_summary.csv",

        "live_vehicle_data.csv",

        "cluster_history.csv",

        "cluster_details.csv",

        "trust_history.json"
    ]


    for filename in output_files:

        filepath = os.path.join(
            OUT_DIR,
            filename
        )


        size = (

            os.path.getsize(filepath)

            if os.path.exists(filepath)

            else 0
        )


        status = (
            "OK"
            if size > 0
            else "EMPTY!"
        )


        print(

            f"  {filename}: "
            f"{size:,} bytes "
            f"{status}"
        )


    print(
        "\nNEXT: "
        "python scripts\\step3_ml_trust.py"
    )


# =========================================================
# PROGRAM ENTRY
# =========================================================

if __name__ == "__main__":

    run()