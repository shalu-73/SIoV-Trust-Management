# -*- coding: utf-8 -*-
"""
STEP 4 + STEP 5 - SIoV Full Dashboard with ML + Reinforcement Learning
Run: streamlit run scripts/step4_dashboard.py
"""
import os, json
import xml.etree.ElementTree as ET
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.cm as cm

PROJECT_DIR = r"C:\Users\shali\siov_project"
OUT_DIR = os.path.join(PROJECT_DIR, "outputs_305_backup")
RECOVERY_DIR = os.path.join(PROJECT_DIR, "outputs_recovery")
LEGACY_OUT_DIR = os.path.join(PROJECT_DIR, "outputs")

NET_FILE = os.path.join(PROJECT_DIR, "data", "area.net.xml")


@st.cache_data
def load_road_mapping():
    """Load SUMO edge names and lane IDs from the network XML."""
    edge_names = {}
    lane_to_edge = {}

    if not os.path.exists(NET_FILE):
        return edge_names, lane_to_edge

    try:
        root = ET.parse(NET_FILE).getroot()

        for edge in root.findall("edge"):
            edge_id = edge.get("id")

            # Ignore internal junction edges.
            if not edge_id or edge.get("function") == "internal":
                continue

            road_name = (edge.get("name") or "").strip()

            if not road_name:
                road_name = f"Unnamed Road (Edge: {edge_id})"

            edge_names[edge_id] = road_name

            for lane in edge.findall("lane"):
                lane_id = lane.get("id")
                if lane_id:
                    lane_to_edge[lane_id] = edge_id

    except (ET.ParseError, OSError) as error:
        st.warning(f"Could not load road mapping: {error}")

    return edge_names, lane_to_edge


EDGE_NAMES, LANE_TO_EDGE = load_road_mapping()

st.set_page_config(
    page_title="SIoV Dashboard - Tumakuru",
    page_icon="car",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
.main{background:#0e1117;}
h1,h2,h3{color:#4fc3f7!important;}
.stTabs [data-baseweb="tab"]{font-size:13px;font-weight:600;}
</style>""", unsafe_allow_html=True)

@st.cache_data(ttl=15)
def load_all():
    def safe(p):
        if not os.path.exists(p):
            return pd.DataFrame()

        try:
            return pd.read_csv(p)
        except (pd.errors.EmptyDataError, pd.errors.ParserError):
            return pd.DataFrame()
    msgs    = safe(os.path.join(OUT_DIR,"siov_messages.csv"))
    summary = safe(os.path.join(OUT_DIR,"siov_vehicle_trust_summary.csv"))
    ml = safe(os.path.join(RECOVERY_DIR, "siov_ml_predictions.csv"))
    live = safe(os.path.join(OUT_DIR, "live_vehicle_data.csv"))
    clusters = safe(os.path.join(OUT_DIR, "cluster_history.csv"))
    rl = safe(os.path.join(RECOVERY_DIR, "rl_adaptive_trust_complete.csv"))
    qtable = safe(os.path.join(RECOVERY_DIR, "rl_q_table.csv"))
    rl_rewards = safe(os.path.join(RECOVERY_DIR, "rl_training_rewards.csv"))
    double_rl = safe(os.path.join(OUT_DIR,"double_q_learning_adaptive_trust.csv"))
    double_rewards = safe(os.path.join(OUT_DIR,"double_q_learning_training_rewards.csv"))
    ml_comparison = safe(os.path.join(RECOVERY_DIR, "ml_model_comparison.csv"))
    rl_comparison = safe(os.path.join(LEGACY_OUT_DIR,"rl_algorithm_comparison.csv"))
    clustering_comparison = safe(os.path.join(PROJECT_DIR, "outputs", "clustering_method_comparison.csv"))
    
    clustering_summary = safe(os.path.join(PROJECT_DIR, "outputs", "clustering_quality_summary.csv"))
    final_results = safe(
    os.path.join(RECOVERY_DIR, "rl_adaptive_trust_complete.csv")
    )
    hist={}
    hp=os.path.join(OUT_DIR,"trust_history.json")
    if os.path.exists(hp):
        with open(hp,encoding="utf-8") as f: hist=json.load(f)
    if ml.empty and not summary.empty: ml=summary.copy()
    return (
        msgs, summary, ml, live, clusters, hist, rl, qtable, rl_rewards,
        double_rl, double_rewards, ml_comparison, rl_comparison,
        clustering_comparison, clustering_summary, final_results
   )

(
    msgs, summary, ml, live, clusters, hist, rl, qtable, rl_rewards,
    double_rl, double_rewards, ml_comparison, rl_comparison,
    clustering_comparison, clustering_summary, final_results
) = load_all()

DARK="#0e1117"; PANEL="#1a1a2e"; BORDER="#2d3250"

def dark_fig(w=8,h=4):
    fig,ax=plt.subplots(figsize=(w,h),facecolor=DARK)
    ax.set_facecolor(PANEL)
    for sp in ax.spines.values(): sp.set_edgecolor(BORDER)
    ax.tick_params(colors="white")
    return fig,ax

st.markdown("<h1 style='text-align:center'>SIoV - Social Internet of Vehicles | Tumakuru</h1>",unsafe_allow_html=True)
st.markdown("<p style='text-align:center;color:#888'>Secure & Intelligent Trust Management | Real-Time Communication Dashboard</p>",unsafe_allow_html=True)
st.markdown("---")

with st.sidebar:
    st.markdown("## Controls")
    if st.button("Refresh Data"): st.cache_data.clear(); st.rerun()
    st.markdown("---")
    if not summary.empty:
        st.metric("Total Messages",f"{len(msgs):,}")
        st.metric("Vehicles",f"{len(summary):,}")
        st.metric("Avg Trust",f"{summary['trust_score'].mean():.3f}")
        st.metric("Malicious",f"{summary['is_malicious'].sum()}")
    st.markdown("---")
    for fn in ["siov_messages.csv","siov_vehicle_trust_summary.csv","live_vehicle_data.csv","siov_ml_predictions.csv","cluster_history.csv","trust_history.json","rl_adaptive_trust.csv","rl_q_table.csv","rl_training_rewards.csv","double_q_learning_adaptive_trust.csv","double_q_learning_training_rewards.csv","ml_model_comparison.csv","rl_algorithm_comparison.csv"]:
        p=os.path.join(OUT_DIR,fn)
        st.markdown(f"{'OK' if os.path.exists(p) else 'WAIT'} `{fn}`")

if msgs.empty and summary.empty:
    st.warning("No data found. Please run step2_live_simulation.py first.")
    st.stop()

c1,c2,c3,c4,c5,c6=st.columns(6)
c1.metric("Total Messages",f"{len(msgs):,}")
c2.metric("Vehicles",f"{summary['vehicle_id'].nunique() if not summary.empty else 0:,}")
c3.metric("Avg Trust",f"{summary['trust_score'].mean():.3f}" if not summary.empty else "-")
c4.metric("Emergency",f"{(msgs['msg_type']=='emergency').sum():,}" if not msgs.empty else "-")
c5.metric("Trusted Path Msgs",f"{msgs['on_trusted_path'].sum():,}" if 'on_trusted_path' in msgs.columns else "-")
c6.metric("Malicious",f"{summary['is_malicious'].sum()}" if not summary.empty else "-")
st.markdown("---")


tabs=st.tabs([
    "Real-Time Comm",
    "Trusted Path",
    "Adaptive Trust",
    "Latency",
    "Social Factors",
    "Road Name & ID Mapping",
    "Road/Lane Lookup",
    "ML Predictions",
    "Overview",
    "Clustering Analysis"
])


# TAB 0 - REAL TIME COMMUNICATION
with tabs[0]:
    st.subheader("Real-Time Vehicle-to-Vehicle Communication")
    st.info("Every simulation timestep vehicles discover neighbours, pick best channel (BT/WiFi/Cellular) and send messages. Trust updates IMMEDIATELY after each message.")
    if msgs.empty:
        st.warning("Run step2_live_simulation.py to see live data.")
    else:
        col1,col2=st.columns(2)
        with col1:
            st.markdown("**Message Volume per Timestep**")
            mpt=msgs.groupby("time").size().reset_index(name="count")
            fig,ax=dark_fig(6,3)
            ax.plot(mpt["time"],mpt["count"],color="#4fc3f7",lw=1.5)
            ax.fill_between(mpt["time"],mpt["count"],alpha=0.2,color="#4fc3f7")
            ax.set_xlabel("Time Step",color="white"); ax.set_ylabel("Messages",color="white")
            ax.set_title("Real-Time Message Volume",color="white")
            st.pyplot(fig); plt.close()
        with col2:
            st.markdown("**Emergency vs Normal Messages**")
            emerg=msgs[msgs["msg_type"]=="emergency"].groupby("time").size()
            normal=msgs[msgs["msg_type"]=="normal"].groupby("time").size()
            fig,ax=dark_fig(6,3)
            ax.plot(emerg.index,emerg.values,"r-",lw=2,label="Emergency")
            ax.plot(normal.index,normal.values,color="#4CAF50",lw=1.2,alpha=0.8,label="Normal")
            ax.set_xlabel("Time Step",color="white"); ax.set_ylabel("Count",color="white")
            ax.legend(facecolor=PANEL,labelcolor="white")
            ax.set_title("Emergency vs Normal - Live",color="white")
            st.pyplot(fig); plt.close()

        st.markdown("**Channel Usage Over Time**")
        if "channel" in msgs.columns:
            ch_time=msgs.groupby(["time","channel"]).size().unstack(fill_value=0)
            fig,ax=dark_fig(12,3)
            ch_cols={"bluetooth":"#03A9F4","wifi":"#4CAF50","cellular":"#FF5722"}
            for ch,clr in ch_cols.items():
                if ch in ch_time.columns:
                    ax.plot(ch_time.index,ch_time[ch],color=clr,lw=1.5,label=ch.capitalize())
            ax.set_xlabel("Time Step",color="white"); ax.set_ylabel("Messages",color="white")
            ax.legend(facecolor=PANEL,labelcolor="white")
            ax.set_title("Real-Time Channel Usage",color="white")
            st.pyplot(fig); plt.close()

        if not live.empty and "trust" in live.columns:
            st.markdown("**Live Trust Score per Vehicle**")
            svids=live["vehicle_id"].unique()[:8]
            fig,ax=dark_fig(12,4)
            cmap=cm.get_cmap("tab10")
            for i,vid in enumerate(svids):
                vd=live[live["vehicle_id"]==vid].sort_values("time")
                ax.plot(vd["time"],vd["trust"],color=cmap(i),lw=1.5,label=vid,alpha=0.9)
            ax.axhline(0.65,color="red",lw=1.5,linestyle="--",label="Threshold 0.65")
            ax.set_ylim(0,1.05)
            ax.set_xlabel("Time Step",color="white"); ax.set_ylabel("Trust Score",color="white")
            ax.legend(facecolor=PANEL,labelcolor="white",fontsize=7,loc="lower right")
            ax.set_title("Live Adaptive Trust Score per Vehicle",color="white")
            st.pyplot(fig); plt.close()

        st.markdown("**Recent Messages (last 50)**")

        # ============================================================
        # RL-ENHANCED MESSAGE STATUS
        # ============================================================
        # The original Step 2 CSV contains old message-level values.
        # For dashboard display, derive malicious status from the
        # vehicle summary and trusted communication from Step 5 RL
        # adaptive trust.

        msg_view = msgs.copy()

        # Normalize IDs for safe matching
        msg_view["_sender_key"] = (
            msg_view["sender_id"]
            .astype("string")
            .str.strip()
        )

        msg_view["_receiver_key"] = (
            msg_view["receiver_id"]
            .astype("string")
            .str.strip()
        )

        summary_map = summary.copy()

        summary_map["_vehicle_key"] = (
            summary_map["vehicle_id"]
            .astype("string")
            .str.strip()
        )

        # ------------------------------------------------------------
        # Actual malicious status from vehicle summary
        # ------------------------------------------------------------
        mal_map = (
            summary_map[
                ["_vehicle_key", "is_malicious"]
            ]
            .dropna(subset=["_vehicle_key"])
            .drop_duplicates("_vehicle_key")
        )

        sender_mal_map = mal_map.rename(
            columns={
                "_vehicle_key": "_sender_key",
                "is_malicious": "_sender_malicious"
            }
        )

        msg_view = msg_view.merge(
            sender_mal_map,
            on="_sender_key",
            how="left"
        )

        msg_view["_sender_malicious"] = (
            pd.to_numeric(
                msg_view["_sender_malicious"],
                errors="coerce"
            )
            .fillna(0)
            .astype(int)
        )

        # ------------------------------------------------------------
        # Get RL adaptive trust
        # ------------------------------------------------------------
        if (
            not rl.empty
            and "vehicle_id" in rl.columns
            and "adaptive_trust" in rl.columns
        ):

            rl_map = rl[
                ["vehicle_id", "adaptive_trust"]
            ].copy()

            rl_map["_vehicle_key"] = (
                rl_map["vehicle_id"]
                .astype("string")
                .str.strip()
            )

            rl_map["adaptive_trust"] = pd.to_numeric(
                rl_map["adaptive_trust"],
                errors="coerce"
            )

            rl_map = (
                rl_map
                .dropna(subset=["_vehicle_key"])
                .drop_duplicates(
                    "_vehicle_key",
                    keep="last"
                )
            )

            # Sender RL trust
            sender_rl = rl_map.rename(
                columns={
                    "_vehicle_key": "_sender_key",
                    "adaptive_trust": "_sender_rl_trust"
                }
            )

            msg_view = msg_view.merge(
                sender_rl,
                on="_sender_key",
                how="left"
            )

            # Receiver RL trust
            receiver_rl = rl_map.rename(
                columns={
                    "_vehicle_key": "_receiver_key",
                    "adaptive_trust": "_receiver_rl_trust"
                }
            )

            msg_view = msg_view.merge(
                receiver_rl,
                on="_receiver_key",
                how="left"
            )

        else:

            msg_view["_sender_rl_trust"] = np.nan
            msg_view["_receiver_rl_trust"] = np.nan


        # ------------------------------------------------------------
        # Calculate RL trusted communication
        # ------------------------------------------------------------
        TP_THRESHOLD = 0.65

        msg_view["on_trusted_path"] = (
            (
                msg_view["_sender_rl_trust"] >= TP_THRESHOLD
            )
            &
            (
                msg_view["_receiver_rl_trust"] >= TP_THRESHOLD
            )
            &
            (
                msg_view["_sender_malicious"] == 0
            )
        ).astype(int)

        # Use actual sender malicious status
        msg_view["is_malicious"] = (
            msg_view["_sender_malicious"]
        )

        # ------------------------------------------------------------
        # Display columns
        # ------------------------------------------------------------
        show = [
            "time",
            "sender_id",
            "receiver_id",
            "msg_type",
            "channel",
            "latency_ms",
            "distance_m",
            "trust_score",
            "on_trusted_path",
            "is_malicious"
        ]

        show = [
            c for c in show
            if c in msg_view.columns
        ]

        recent_msg_view = (
            msg_view
            .tail(50)
            .sort_values(
                "time",
                ascending=False
            )
        )

        st.dataframe(
            recent_msg_view[show],
            use_container_width=True
        )

        # ------------------------------------------------------------
        # RL message statistics
        # ------------------------------------------------------------
        mc1, mc2, mc3 = st.columns(3)

        mc1.metric(
            "RL Trusted Messages",
            f"{int(msg_view['on_trusted_path'].sum()):,}"
        )

        mc2.metric(
            "Messages from Malicious Vehicles",
            f"{int(msg_view['is_malicious'].sum()):,}"
        )

        mc3.metric(
            "Total Messages",
            f"{len(msg_view):,}"
        )

# TAB 1 - TRUSTED PATH (Interactive clickable nodes)
with tabs[1]:
    st.subheader("Trusted Path - RL Adaptive Trust")

    st.markdown("""
    **Green** = RL Adaptive Trust ≥ threshold &nbsp;|&nbsp;
    **Red** = Malicious &nbsp;|&nbsp;
    **Orange** = Below threshold &nbsp;|&nbsp;
    **Gold arrows** = Trusted path &nbsp;|&nbsp;
    **Click any node** = See vehicle information
    """)

    if summary.empty:
        st.info("No data yet. Run step2_live_simulation.py first.")

    else:
        # ============================================================
        # IMPORTANT:
        # Trusted Path now uses Step 5 RL adaptive_trust.
        # Original Step 2 trust_score is retained as reference only.
        # ============================================================

        threshold = st.slider(
            "Trust Threshold",
            0.40,
            1.0,
            0.65,
            0.05,
            key="tp"
        )

        # ------------------------------------------------------------
        # Prepare vehicle data
        # ------------------------------------------------------------
        path_df = summary.copy()

        # Normalized vehicle ID for safe matching
        path_df["_vehicle_key"] = (
            path_df["vehicle_id"]
            .astype("string")
            .str.strip()
        )

        # Default to original Step 2 trust
        path_df["path_trust"] = pd.to_numeric(
            path_df["trust_score"],
            errors="coerce"
        )

        # ------------------------------------------------------------
        # Merge Step 5 RL adaptive trust
        # ------------------------------------------------------------
        if (
            not rl.empty
            and "vehicle_id" in rl.columns
            and "adaptive_trust" in rl.columns
        ):

            rl_path = rl[
                ["vehicle_id", "adaptive_trust"]
            ].copy()

            rl_path["_vehicle_key"] = (
                rl_path["vehicle_id"]
                .astype("string")
                .str.strip()
            )

            rl_path["adaptive_trust"] = pd.to_numeric(
                rl_path["adaptive_trust"],
                errors="coerce"
            )

            # Remove invalid IDs
            rl_path = rl_path.dropna(
                subset=["_vehicle_key"]
            )

            # One RL record per vehicle
            rl_path = rl_path.drop_duplicates(
                "_vehicle_key",
                keep="last"
            )

            # Merge RL adaptive trust
            path_df = path_df.merge(
                rl_path[
                    ["_vehicle_key", "adaptive_trust"]
                ],
                on="_vehicle_key",
                how="left"
            )

            # RL trust becomes the trust used for Trusted Path
            path_df["path_trust"] = (
                path_df["adaptive_trust"]
                .fillna(path_df["path_trust"])
            )

        else:
            path_df["adaptive_trust"] = np.nan

        # ------------------------------------------------------------
        # Trusted / Untrusted / Malicious classification
        # ------------------------------------------------------------

        # Malicious vehicles are always treated as malicious,
        # even if their trust happens to cross the threshold.
        mal_v = path_df[
            path_df["is_malicious"] == 1
        ].copy()

        tv = path_df[
            (path_df["path_trust"] >= threshold) &
            (path_df["is_malicious"] != 1)
        ].copy()

        uv = path_df[
            (path_df["path_trust"] < threshold) &
            (path_df["is_malicious"] != 1)
        ].copy()

        # ------------------------------------------------------------
        # Top metrics
        # ------------------------------------------------------------

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Trusted Vehicles",
            f"{len(tv):,}"
        )

        c2.metric(
            "Untrusted Vehicles",
            f"{len(uv):,}"
        )

        c3.metric(
            "Malicious Detected",
            f"{len(mal_v):,}"
        )

        if "on_trusted_path" in msgs.columns:
            c4.metric(
                "Msgs via Trusted Path",
                f"{msgs['on_trusted_path'].sum():,}"
            )
        else:
            c4.metric(
                "Trusted Coverage",
                f"{100 * len(tv) / max(1, len(path_df)):.1f}%"
            )

        st.caption(
            "Trusted Path decisions use Step 5 RL adaptive_trust "
            "when available. Original Step 2 trust_score is shown "
            "only as a reference."
        )

        # ------------------------------------------------------------
        # Interactive graph
        # ------------------------------------------------------------

        import math
        import json as _json

       # ------------------------------------------------------------
        # Select a balanced set of vehicles for the interactive graph
        # so all three categories are always visible.
        # ------------------------------------------------------------

        df_graph = summary.copy()
                # Add latest SUMO road position for each vehicle
        if not live.empty:
            latest_live = (
                live.sort_values("time")
                .drop_duplicates("vehicle_id", keep="last")
                [["vehicle_id", "edge", "lane"]]
                .copy()
            )

            latest_live["vehicle_id"] = (
                latest_live["vehicle_id"].astype(str).str.strip()
            )

            df_graph["vehicle_id"] = (
                df_graph["vehicle_id"].astype(str).str.strip()
            )

            df_graph = df_graph.merge(
                latest_live,
                on="vehicle_id",
                how="left"
            )

            df_graph["road_name"] = df_graph["edge"].map(EDGE_NAMES)

            df_graph["road_name"] = df_graph["road_name"].fillna(
                df_graph["edge"].apply(
                    lambda x: (
                        f"Unnamed Road (Edge: {x})"
                        if pd.notna(x) else "Position unavailable"
                    )
                )
            )

        else:
            df_graph["edge"] = "N/A"
            df_graph["lane"] = "N/A"
            df_graph["road_name"] = "Position unavailable"

        # Use RL adaptive trust when available
        if not rl.empty and "adaptive_trust" in rl.columns:
            rl_graph = rl[["vehicle_id", "adaptive_trust"]].copy()

            rl_graph["vehicle_id"] = (
                rl_graph["vehicle_id"]
                .astype("string")
                .str.strip()
            )

            rl_graph["adaptive_trust"] = pd.to_numeric(
                rl_graph["adaptive_trust"],
                errors="coerce"
            )

            df_graph["vehicle_id"] = (
                df_graph["vehicle_id"]
                .astype("string")
                .str.strip()
            )

            df_graph = df_graph.merge(
                rl_graph,
                on="vehicle_id",
                how="left"
            )

            df_graph["path_trust"] = df_graph["adaptive_trust"].fillna(
                df_graph["trust_score"]
            )
        else:
            df_graph["path_trust"] = df_graph["trust_score"]

        # Make malicious status numeric
        df_graph["is_malicious"] = pd.to_numeric(
            df_graph["is_malicious"],
            errors="coerce"
        ).fillna(0).astype(int)

        # Three categories
        trusted_graph = df_graph[
            (df_graph["is_malicious"] == 0) &
            (df_graph["path_trust"] >= threshold)
        ]

        below_graph = df_graph[
            (df_graph["is_malicious"] == 0) &
            (df_graph["path_trust"] < threshold)
        ]

        malicious_graph = df_graph[
            df_graph["is_malicious"] == 1
        ]

        # Keep the graph readable while guaranteeing all categories
        # are represented.
        MAX_GRAPH_NODES = 120

        trusted_n = min(50, len(trusted_graph))
        below_n = min(40, len(below_graph))
        malicious_n = min(
            MAX_GRAPH_NODES - trusted_n - below_n,
            len(malicious_graph)
        )

        df_s = pd.concat([
            trusted_graph.head(trusted_n),
            below_graph.head(below_n),
            malicious_graph.head(malicious_n)
        ], ignore_index=True)

        n = len(df_s)

        random_seed = 42

        # Spread nodes around the canvas
        _rng = np.random.default_rng(random_seed)

        angles = np.linspace(
            0,
            2 * math.pi,
            n,
            endpoint=False
        )

        radii = (
            240 +
            _rng.uniform(-70, 70, n)
        )

        node_xs = (
            400 +
            radii * np.cos(angles)
        ).tolist()

        node_ys = (
            300 +
            radii * np.sin(angles)
        ).tolist()

        nodes_data = []

        for i, (_, row) in enumerate(
            df_s.iterrows()
        ):

            # RL adaptive trust is the main trust value
            t = float(
                row.get(
                    "path_trust",
                    row.get("trust_score", 0)
                )
            )

            im = int(
                row.get(
                    "is_malicious",
                    0
                )
            )

            # Original Step 2 trust
            base_trust = float(
                row.get(
                    "trust_score",
                    0
                )
            )

            # RL adaptive trust, if available
            adaptive_raw = row.get(
                "adaptive_trust",
                np.nan
            )

            if pd.notna(adaptive_raw):
                adaptive_value = float(
                    adaptive_raw
                )
            else:
                adaptive_value = None

            # Node colour
            if im == 1:
                color = "#ef4444"
                status = "Malicious"

            elif t >= threshold:
                color = "#22c55e"
                status = "Trusted"

            else:
                color = "#f97316"
                status = "Below Threshold"

            nodes_data.append({
                "id": str(
                    row.get(
                        "vehicle_id",
                        i
                    )
                ),

                "x": round(
                    node_xs[i],
                    1
                ),

                "y": round(
                    node_ys[i],
                    1
                ),

                # Main trust used by Trusted Path
                "trust": round(
                    t,
                    4
                ),
                "path_trust": round(t, 4),
                # Original Step 2 trust
                "base_trust": round(
                    base_trust,
                    4
                ),

                # RL trust
                "adaptive_trust": (
                    round(
                        adaptive_value,
                        4
                    )
                    if adaptive_value is not None
                    else None
                ),

                "social": round(
                    float(
                        row.get(
                            "social_score",
                            0
                        )
                    ),
                    4
                ),

                "rep": round(
                    float(
                        row.get(
                            "reputation",
                            0
                        )
                    ),
                    4
                ),

                "reward": round(
                    float(
                        row.get(
                            "reward",
                            0
                        )
                    ),
                    4
                ),

                "prec": round(
                    float(
                        row.get(
                            "precision",
                            0
                        )
                    ),
                    4
                ),

                "rec": round(
                    float(
                        row.get(
                            "recall",
                            0
                        )
                    ),
                    4
                ),

                "friends": int(
                    row.get(
                        "friends_count",
                        0
                    )
                ),

                "cluster": str(
                    row.get(
                        "cluster_id",
                        "N/A"
                    )
                ),

                "vtype": str(
                    row.get(
                        "vehicle_type",
                        "car"
                    )
                ),

                "road_name": str(row.get("road_name", "Position unavailable")),
                "edge": str(row.get("edge", "N/A")),
                "lane": str(row.get("lane", "N/A")),

                "sent": int(
                    row.get(
                        "sent",
                        0
                    )
                ),

                "recv": int(
                    row.get(
                        "recv",
                        0
                    )
                ),

                "lat": round(
                    float(
                        row.get(
                            "avg_latency_ms",
                            0
                        )
                    ),
                    2
                ),

                "plen": int(
                    row.get(
                        "trusted_path_len",
                        0
                    )
                ),

                "is_mal": im,

                "color": color,

                "status": status
            })

        # ------------------------------------------------------------
        # Create edges between trusted nodes
        # ------------------------------------------------------------

        edges_data = []

        for i in range(n):

            for j in range(i + 1, n):

                ni = nodes_data[i]
                nj = nodes_data[j]

                d = math.sqrt(
                    (ni["x"] - nj["x"]) ** 2 +
                    (ni["y"] - nj["y"]) ** 2
                )

                if (
                    d < 110
                    and ni["trust"] >= threshold
                    and nj["trust"] >= threshold
                    and not ni["is_mal"]
                    and not nj["is_mal"]
                ):

                    edges_data.append({
                        "f": ni["id"],
                        "t": nj["id"]
                    })

        # ------------------------------------------------------------
        # Build trusted path from RL-trusted vehicles
        # ------------------------------------------------------------

        tp_nodes = [
            nd
            for nd in nodes_data
            if (
                nd["trust"] >= threshold
                and not nd["is_mal"]
            )
        ]

        # Use up to 6 trusted nodes for the displayed path
        tp_chain = [
            nd["id"]
            for nd in tp_nodes[:6]
        ]

        n_trusted = sum(
            1 for nd in nodes_data
            if nd["trust"] >= threshold and not nd["is_mal"]
        )

        n_below = sum(
            1 for nd in nodes_data
            if nd["trust"] < threshold and not nd["is_mal"]
        )

        n_mal = sum(
            1 for nd in nodes_data
            if nd["is_mal"]
        )

        # ------------------------------------------------------------
        # Interactive HTML
        # ------------------------------------------------------------

        html_tp = f"""
<div style="
display:flex;
width:100%;
height:580px;
background:#0a0e1a;
border-radius:10px;
overflow:hidden;
font-family:'Courier New',monospace;
">

  <!-- Canvas -->
  <div style="
  flex:1;
  position:relative;
  ">

    <canvas
      id="tpc"
      style="
      display:block;
      cursor:crosshair;
      "
    ></canvas>

    <!-- Legend -->
    <div style="
    position:absolute;
    top:10px;
    left:10px;
    background:rgba(10,14,26,0.9);
    border:1px solid #1e3a5f;
    border-radius:8px;
    padding:10px 14px;
    font-size:11px;
    color:#cbd5e1;
    ">

      <div style="
      margin:3px 0;
      display:flex;
      align-items:center;
      gap:8px;
      ">
        <div style="
        width:10px;
        height:10px;
        border-radius:50%;
        background:#22c55e;
        ">
        </div>
        RL Trusted (&ge;{threshold})
      </div>

      <div style="
      margin:3px 0;
      display:flex;
      align-items:center;
      gap:8px;
      ">
        <div style="
        width:10px;
        height:10px;
        border-radius:50%;
        background:#f97316;
        ">
        </div>
        Below Threshold
      </div>

      <div style="
      margin:3px 0;
      display:flex;
      align-items:center;
      gap:8px;
      ">
        <div style="
        width:10px;
        height:10px;
        border-radius:50%;
        background:#ef4444;
        ">
        </div>
        Malicious
      </div>

      <div style="
      margin:3px 0;
      display:flex;
      align-items:center;
      gap:8px;
      ">
        <div style="
        width:18px;
        height:3px;
        background:#eab308;
        ">
        </div>
        RL Trusted Path
      </div>

      <div style="
      margin-top:6px;
      color:#4a5568;
      font-size:10px;
      ">
        Click any node for information &rarr;
      </div>

    </div>

    <!-- Stats -->
    <div style="
    position:absolute;
    top:10px;
    right:10px;
    background:rgba(10,14,26,0.9);
    border:1px solid #1e3a5f;
    border-radius:8px;
    padding:8px 12px;
    font-size:11px;
    color:#94a3b8;
    line-height:1.9;
    ">

      Vehicles:
      <span style="
      color:#4fc3f7;
      font-weight:bold;
      ">
      {n}
      </span>
      <br>

      Trusted:
      <span style="
      color:#22c55e;
      font-weight:bold;
      ">
      {n_trusted}
      </span>
      <br>

      Below Threshold:
      <span style="
      color:#ef4444;
      font-weight:bold;
      ">
      {n_mal}
      </span>
      <br>

      Edges:
      <span style="
      color:#4fc3f7;
      font-weight:bold;
      ">
      {len(edges_data)}
      </span>

    </div>

    <!-- Buttons -->
    <div style="
    position:absolute;
    bottom:10px;
    left:10px;
    display:flex;
    gap:8px;
    ">

      <button
        onclick="resetV()"
        style="
        background:#1e3a5f;
        color:#4fc3f7;
        border:1px solid #2d5a8e;
        border-radius:6px;
        padding:5px 12px;
        font-size:11px;
        cursor:pointer;
        "
      >
        Reset
      </button>

      <button
        onclick="animTP()"
        style="
        background:#1e3a5f;
        color:#eab308;
        border:1px solid #eab308;
        border-radius:6px;
        padding:5px 12px;
        font-size:11px;
        cursor:pointer;
        "
      >
        Animate Path
      </button>

    </div>

  </div>

  <!-- Vehicle Inspector -->
  <div id="tpp" style="
  width:280px;
  background:#0f1629;
  border-left:1px solid #1e3a5f;
  padding:16px;
  overflow-y:auto;
  display:flex;
  flex-direction:column;
  gap:8px;
  ">

    <div style="
    font-size:10px;
    letter-spacing:3px;
    color:#4fc3f7;
    border-bottom:1px solid #1e3a5f;
    padding-bottom:8px;
    ">
      VEHICLE INSPECTOR
    </div>

    <div id="tpidle" style="
    color:#4a5568;
    font-size:12px;
    text-align:center;
    margin-top:30px;
    line-height:2;
    ">
      &#x2190; Click any node
      <br>
      to inspect vehicle
    </div>

    <div
      id="tpinfo"
      style="display:none;"
    ></div>

  </div>

</div>

<script>

(function(){{

const NODES = {_json.dumps(nodes_data)};
const EDGES = {_json.dumps(edges_data)};
const TP = {_json.dumps(tp_chain)};
const THR = {threshold};

const NM = {{}};

NODES.forEach(
    n => NM[n.id] = n
);

const cv = document.getElementById("tpc");
const ctx = cv.getContext("2d");

let W, H;
let ox = 0;
let oy = 0;
let sc = 1;
let sel = null;
let aStep = -1;
let aTmr = null;

let drag = false;
let ds = {{x:0,y:0}};
let so = {{x:0,y:0}};

function resize(){{

    const p = cv.parentElement;

    W = cv.width = p.clientWidth;
    H = cv.height = p.clientHeight;

    draw();
}}

window.addEventListener(
    "resize",
    resize
);

setTimeout(
    resize,
    100
);

function tx(x){{

    return x * sc + ox;

}}

function ty(y){{

    return y * sc + oy;

}}

function draw(){{

    ctx.clearRect(
        0,
        0,
        W,
        H
    );

    // Grid
    ctx.strokeStyle =
        "rgba(30,58,95,0.25)";

    ctx.lineWidth = 0.5;

    for(
        let gx = 0;
        gx < W;
        gx += 40
    ){{

        ctx.beginPath();

        ctx.moveTo(
            gx,
            0
        );

        ctx.lineTo(
            gx,
            H
        );

        ctx.stroke();

    }}

    for(
        let gy = 0;
        gy < H;
        gy += 40
    ){{

        ctx.beginPath();

        ctx.moveTo(
            0,
            gy
        );

        ctx.lineTo(
            W,
            gy
        );

        ctx.stroke();

    }}

    // Normal trusted edges
    EDGES.forEach(
        e => {{

            const a = NM[e.f];
            const b = NM[e.t];

            if(!a || !b)
                return;

            ctx.beginPath();

            ctx.moveTo(
                tx(a.x),
                ty(a.y)
            );

            ctx.lineTo(
                tx(b.x),
                ty(b.y)
            );

            ctx.strokeStyle =
                "rgba(79,195,247,0.13)";

            ctx.lineWidth = 0.8;

            ctx.stroke();

        }}
    );

    // Gold trusted path
    for(
        let i = 0;
        i < TP.length - 1;
        i++
    ){{

        const a = NM[TP[i]];
        const b = NM[TP[i + 1]];

        if(!a || !b)
            continue;

        if(
            aStep !== -1 &&
            i > aStep
        )
            continue;

        const ax2 = tx(a.x);
        const ay2 = ty(a.y);

        const bx2 = tx(b.x);
        const by2 = ty(b.y);

        ctx.save();

        ctx.shadowColor =
            "#eab308";

        ctx.shadowBlur = 14;

        ctx.beginPath();

        ctx.moveTo(
            ax2,
            ay2
        );

        ctx.lineTo(
            bx2,
            by2
        );

        ctx.strokeStyle =
            "#eab308";

        ctx.lineWidth = 2.5;

        ctx.stroke();

        const ang =
            Math.atan2(
                by2 - ay2,
                bx2 - ax2
            );

        const al =
            10 * sc;

        ctx.fillStyle =
            "#eab308";

        ctx.beginPath();

        ctx.moveTo(
            bx2,
            by2
        );

        ctx.lineTo(
            bx2 - al * Math.cos(ang - 0.4),
            by2 - al * Math.sin(ang - 0.4)
        );

        ctx.lineTo(
            bx2 - al * Math.cos(ang + 0.4),
            by2 - al * Math.sin(ang + 0.4)
        );

        ctx.closePath();

        ctx.fill();

        ctx.restore();

    }}

    // Nodes
    NODES.forEach(
        n => {{

            const x = tx(n.x);
            const y = ty(n.y);

            const r =
                (
                    sel &&
                    sel.id === n.id
                )
                ? 11 * sc
                : 7 * sc;

            if(
                sel &&
                sel.id === n.id
            ){{

                ctx.save();

                ctx.shadowColor =
                    n.color;

                ctx.shadowBlur = 22;

                ctx.beginPath();

                ctx.arc(
                    x,
                    y,
                    r + 5,
                    0,
                    Math.PI * 2
                );

                ctx.fillStyle =
                    n.color + "22";

                ctx.fill();

                ctx.restore();

            }}

            ctx.save();

            if(
                TP.includes(n.id)
            ){{

                ctx.shadowColor =
                    n.color;

                ctx.shadowBlur = 10;

            }}

            ctx.beginPath();

            ctx.arc(
                x,
                y,
                r,
                0,
                Math.PI * 2
            );

            ctx.fillStyle =
                n.color;

            ctx.fill();

            ctx.strokeStyle =
                (
                    sel &&
                    sel.id === n.id
                )
                ? "#fff"
                : "rgba(255,255,255,0.25)";

            ctx.lineWidth =
                (
                    sel &&
                    sel.id === n.id
                )
                ? 2
                : 0.5;

            ctx.stroke();

            ctx.restore();

            if(sc > 0.75){{

                ctx.fillStyle =
                    "rgba(255,255,255,0.7)";

                ctx.font =
                    `${{Math.round(7 * sc)}}px monospace`;

                ctx.textAlign =
                    "center";

                ctx.fillText(
                    n.id,
                    x,
                    y + r + 9 * sc
                );

            }}

        }}
    );

}}

cv.addEventListener(
    "click",
    e => {{

        const rc =
            cv.getBoundingClientRect();

        const mx =
            e.clientX - rc.left;

        const my =
            e.clientY - rc.top;

        let hit = null;
        let md = Infinity;

        NODES.forEach(
            n => {{

                const d =
                    Math.sqrt(
                        (mx - tx(n.x)) ** 2 +
                        (my - ty(n.y)) ** 2
                    );

                if(
                    d < 16 &&
                    d < md
                ){{

                    md = d;
                    hit = n;

                }}

            }}
        );

        sel = hit;

        if(hit)
            showInfo(hit);
        else
            hideInfo();

        draw();

    }}
);

cv.addEventListener(
    "mousedown",
    e => {{

        drag = false;

        ds = {{
            x:e.clientX,
            y:e.clientY
        }};

        so = {{
            x:ox,
            y:oy
        }};

    }}
);

cv.addEventListener(
    "mousemove",
    e => {{

        if(!drag)
            return;

        ox =
            so.x +
            (
                e.clientX -
                ds.x
            );

        oy =
            so.y +
            (
                e.clientY -
                ds.y
            );

        draw();

    }}
);

cv.addEventListener(
    "mouseup",
    () => drag = false
);

cv.addEventListener(
    "wheel",
    e => {{

        e.preventDefault();

        const f =
            e.deltaY < 0
            ? 1.1
            : 0.9;

        const rc =
            cv.getBoundingClientRect();

        const mx =
            e.clientX - rc.left;

        const my =
            e.clientY - rc.top;

        ox =
            mx -
            (mx - ox) * f;

        oy =
            my -
            (my - oy) * f;

        sc *= f;

        sc =
            Math.min(
                3,
                Math.max(
                    0.3,
                    sc
                )
            );

        draw();

    }},
    {{passive:false}}
);

window.resetV = function(){{

    sc = 1;
    ox = 0;
    oy = 0;
    sel = null;

    hideInfo();

    draw();

}};

window.animTP = function(){{

    if(aTmr){{

        clearInterval(aTmr);

        aTmr = null;
        aStep = -1;

        draw();

        return;

    }}

    if(TP.length < 2)
        return;

    aStep = 0;

    aTmr = setInterval(
        () => {{

            aStep++;

            if(
                aStep >= TP.length
            ){{

                clearInterval(
                    aTmr
                );

                aTmr = null;
                aStep = -1;

            }}

            draw();

        }},
        400
    );

}};

function bar(v,c){{

    return `
    <div style="
    background:#1a2744;
    border-radius:3px;
    height:5px;
    margin-top:2px;
    overflow:hidden;
    ">
        <div style="
        width:${{Math.round(v * 100)}}%;
        height:100%;
        background:${{c}};
        border-radius:3px;
        ">
        </div>
    </div>
    `;

}}

function tc(v){{

    return v >= 0.85
        ? "#4ade80"
        : v >= 0.65
        ? "#e2e8f0"
        : "#f87171";

}}

function row(
    label,
    val,
    extra=""
){{

    return `
    <div style="
    display:flex;
    justify-content:space-between;
    padding:5px 0;
    border-bottom:1px solid #1a2744;
    font-size:11px;
    ">

        <span style="
        color:#94a3b8;
        ">
        ${{label}}
        </span>

        <span style="
        color:${{extra || "#e2e8f0"}};
        font-weight:bold;
        ">
        ${{val}}
        </span>

    </div>
    `;

}}

function sec(label){{

    return `
    <div style="
    font-size:9px;
    letter-spacing:2px;
    color:#4a5568;
    text-transform:uppercase;
    margin-top:8px;
    ">
    ${{label}}
    </div>
    `;

}}

function showInfo(n){{

    document.getElementById(
        "tpidle"
    ).style.display = "none";

    const el =
        document.getElementById(
            "tpinfo"
        );

    el.style.display =
        "block";

    const onTP =
        TP.includes(n.id);

    const tpIdx =
        TP.indexOf(n.id);

    const scBadge =
        n.is_mal
        ? `
        <span style="
        background:#7f1d1d;
        color:#fca5a5;
        border:1px solid #ef4444;
        border-radius:12px;
        padding:2px 10px;
        font-size:10px;
        ">
        MALICIOUS
        </span>
        `
        : n.trust >= THR
        ? `
        <span style="
        background:#14532d;
        color:#4ade80;
        border:1px solid #22c55e;
        border-radius:12px;
        padding:2px 10px;
        font-size:10px;
        ">
        TRUSTED
        </span>
        `
        : `
        <span style="
        background:#7c2d12;
        color:#fdba74;
        border:1px solid #f97316;
        border-radius:12px;
        padding:2px 10px;
        font-size:10px;
        ">
        BELOW THRESHOLD
        </span>
        `;

    const tpBadge =
        onTP
        ? `
        <span style="
        background:#713f12;
        color:#fde047;
        border:1px solid #eab308;
        border-radius:12px;
        padding:2px 10px;
        font-size:10px;
        margin-left:4px;
        ">
        ON PATH
        </span>
        `
        : "";

    el.innerHTML = `

    <div style="
    background:#1e3a5f;
    border:1px solid #4fc3f7;
    border-radius:6px;
    padding:8px 12px;
    font-size:16px;
    font-weight:bold;
    color:#4fc3f7;
    letter-spacing:2px;
    ">
    Vehicle ${{n.id}}
    </div>

    <div style="
    margin:6px 0;
    ">
    ${{scBadge}}${{tpBadge}}
    </div>

    ${{sec("Identity")}}

    ${{row(
        "Type",
        "&#128663; " + n.vtype
    )}}

    ${{row(
        "Cluster",
        n.cluster
    )}}

        ${{sec("Road Position")}}

    ${{row(
        "Road Name",
        n.road_name
    )}}

    ${{row(
        "SUMO Edge ID",
        n.edge
    )}}

    ${{row(
        "Lane ID",
        n.lane
    )}}
    
    ${{onTP
        ? row(
            "Path Position",
            "Hop #" +
            (tpIdx + 1) +
            " of " +
            TP.length,
            "#fde047"
        )
        : ""
    }}

    ${{sec("Trust Metrics")}}

    ${{row(
        "RL Adaptive Trust",
        n.trust,
        tc(n.trust)
    )}}

    ${{bar(
        n.trust,
        n.trust >= THR
        ? "#22c55e"
        : "#ef4444"
    )}}

    ${{row(
        "Step 2 Base Trust",
        n.base_trust,
        "#94a3b8"
    )}}

    ${{row(
        "Precision",
        n.prec,
        tc(n.prec)
    )}}

    ${{bar(
        n.prec,
        "#4fc3f7"
    )}}

    ${{row(
        "Recall",
        n.rec,
        tc(n.rec)
    )}}

    ${{bar(
        n.rec,
        "#818cf8"
    )}}

    ${{sec("Social Factors")}}

    ${{row(
        "Social Score",
        n.social
    )}}

    ${{bar(
        n.social,
        "#a78bfa"
    )}}

    ${{row(
        "Reputation",
        n.rep
    )}}

    ${{bar(
        n.rep,
        "#f472b6"
    )}}

    ${{row(
        "Friends",
        n.friends,
        "#4ade80"
    )}}

    ${{sec(
        "Reward & Communication"
    )}}

    ${{row(
        "Reward Score",
        n.reward,
        tc(n.reward)
    )}}

    ${{bar(
        n.reward,
        "#fbbf24"
    )}}

    ${{row(
        "Msgs Sent",
        n.sent
    )}}

    ${{row(
        "Msgs Received",
        n.recv
    )}}

    ${{row(
        "Avg Latency",
        n.lat + "ms",
        n.lat < 20
        ? "#4ade80"
        : n.lat < 50
        ? "#e2e8f0"
        : "#fbbf24"
    )}}

    ${{row(
        "Path Length",
        n.plen + " hops"
    )}}

    `;

}}

function hideInfo(){{

    document.getElementById(
        "tpinfo"
    ).style.display = "none";

    document.getElementById(
        "tpidle"
    ).style.display = "block";

}}

draw();

}})();

</script>
"""

        import streamlit.components.v1 as components

        components.html(
            html_tp,
            height=590,
            scrolling=False
        )

        # ============================================================
        # TRUSTED VEHICLES FULL LIST
        # ============================================================

        st.markdown(
            "**Trusted Vehicles — Full List**"
        )

        show_cols = [
            c
            for c in [
                "vehicle_id",
                "vehicle_type",
                "path_trust",
                "trust_score",
                "adaptive_trust",
                "social_score",
                "reputation",
                "reward",
                "friends_count",
                "avg_latency_ms",
                "trusted_path_len",
                "cluster_id"
            ]
            if c in tv.columns
        ]

        if not tv.empty:

            st.dataframe(
                tv[
                    show_cols
                ].sort_values(
                    "path_trust",
                    ascending=False
                ),
                use_container_width=True,
                hide_index=True
            )

        else:

            st.warning(
                "No trusted vehicles at the selected "
                "threshold. Try lowering the threshold."
            )

# TAB 2 - ADAPTIVE TRUST
with tabs[2]:
    st.subheader("Trust History and Reinforcement Learning Adaptive Trust")

    # Existing Step 4 trust-history visualization
    if hist:
        vids=list(hist.keys())
        sel=st.multiselect("Select vehicles",vids,default=vids[:5])
        if sel:
            fig,axes=plt.subplots(1,2,figsize=(14,5),facecolor=DARK)
            for ax in axes:
                ax.set_facecolor(PANEL)
                for sp in ax.spines.values(): sp.set_edgecolor(BORDER)
                ax.tick_params(colors="white")
            cmap=cm.get_cmap("tab10")
            for i,vid in enumerate(sel):
                recs=hist[vid]
                ts=[r["time"] for r in recs]
                tr=[r["trust"] for r in recs]
                rw=[r["reward"] for r in recs]
                axes[0].plot(ts,tr,color=cmap(i),lw=1.8,marker="o",ms=3,label=vid)
                axes[1].plot(ts,rw,color=cmap(i),lw=1.8,marker="s",ms=3,label=vid)
            axes[0].axhline(0.65,color="red",ls="--",alpha=0.7,label="Threshold")
            axes[0].set_ylim(0,1.05)
            for ax,title,ylab in zip(
                axes,
                ["Historical Step 2/4 Trust Over Time","Historical Reward Over Time"],
                ["Trust Score","Reward"]
            ):
                ax.set_xlabel("Time Step",color="white")
                ax.set_ylabel("Historical Trust Score" if ylab == "Trust Score" else ylab,color="white")
                ax.set_title(title,color="white")
                ax.legend(facecolor=PANEL,labelcolor="white",fontsize=7)
            st.pyplot(fig)
            plt.close()

    # Existing Step 4 final trust distribution
    if not summary.empty:
        fig,ax=dark_fig(10,4)
        ax.hist(summary["trust_score"],bins=30,color="#4fc3f7",edgecolor=DARK,alpha=0.9)
        ax.axvline(summary["trust_score"].mean(),color="yellow",lw=2,
                   label=f"Mean={summary['trust_score'].mean():.3f}")
        ax.axvline(0.65,color="red",lw=2,ls="--",label="Threshold=0.65")
        ax.set_xlabel("Trust Score",color="white")
        ax.set_ylabel("Vehicle Count",color="white")
        ax.set_title("Original Step 2 Trust Score Distribution",color="white")
        ax.legend(facecolor=PANEL,labelcolor="white")
        st.pyplot(fig)
        plt.close()

    # Step 5: Q-learning adaptive trust
    st.markdown("---")
    st.subheader("Step 5 - Reinforcement Learning Adaptive Trust")

    if rl.empty:
        st.warning("RL recovery results not found. Check outputs_recovery/rl_adaptive_trust_complete.csv.")
    else:
        # Make numeric columns safe for plotting/display.
        rl_view = rl.copy()
        numeric_cols = [
            "initial_trust","adaptive_trust","trust_change",
            "lr_prob_malicious","rf_prob_malicious","xgb_prob_malicious",
            "ml_prob_malicious","model_agreement",
            "accept_count","penalize_count","isolate_count","total_reward",
            "is_malicious"
        ]
        for col in numeric_cols:
            if col in rl_view.columns:
                rl_view[col] = pd.to_numeric(rl_view[col], errors="coerce")

        # Metrics
        trusted_rl = rl_view[rl_view["is_malicious"] == 0] if "is_malicious" in rl_view.columns else pd.DataFrame()
        malicious_rl = rl_view[rl_view["is_malicious"] == 1] if "is_malicious" in rl_view.columns else pd.DataFrame()

        c1,c2,c3,c4,c5 = st.columns(5)
        c1.metric("RL Vehicles", f"{len(rl_view):,}")
        c2.metric("Trusted Vehicles", f"{len(trusted_rl):,}")
        c3.metric("Malicious Vehicles", f"{len(malicious_rl):,}")
        c4.metric(
            "Mean Adaptive Trust",
            f"{rl_view['adaptive_trust'].mean():.3f}"
            if "adaptive_trust" in rl_view.columns else "-"
        )
        c5.metric(
            "Mean Trust Change",
            f"{rl_view['trust_change'].mean():+.3f}"
            if "trust_change" in rl_view.columns else "-"
        )

        st.info(
            "RL uses Logistic Regression, Random Forest, and XGBoost ensemble evidence together with "
            "behaviour/context features. The policy chooses ACCEPT, PENALIZE, or "
            "ISOLATE and then updates the vehicle's adaptive trust."
        )

        # Final trust distribution must use Step 5 adaptive_trust,
        # not the original Step 2 summary trust_score.
        if "adaptive_trust" in rl_view.columns:
            rl_trust_values = rl_view["adaptive_trust"].dropna()
            if not rl_trust_values.empty:
                fig, ax = dark_fig(10, 4)
                ax.hist(
                    rl_trust_values,
                    bins=30,
                    color="#4fc3f7",
                    edgecolor=DARK,
                    alpha=0.9
                )
                ax.axvline(
                    rl_trust_values.mean(),
                    color="yellow",
                    lw=2,
                    label=f"Mean RL Adaptive Trust={rl_trust_values.mean():.3f}"
                )
                ax.axvline(
                    0.65,
                    color="red",
                    lw=2,
                    ls="--",
                    label="Threshold=0.65"
                )
                ax.set_xlabel("RL Adaptive Trust", color="white")
                ax.set_ylabel("Vehicle Count", color="white")
                ax.set_title("Final RL Adaptive Trust Distribution", color="white")
                ax.legend(facecolor=PANEL, labelcolor="white")
                st.pyplot(fig)
                plt.close()

        # Trusted vs malicious adaptive trust
        col1,col2 = st.columns(2)

        with col1:
            if not trusted_rl.empty and not malicious_rl.empty:
                fig,ax=dark_fig(7,4)
                ax.hist(
                    trusted_rl["adaptive_trust"].dropna(),
                    bins=15, alpha=0.75, label="Trusted vehicles"
                )
                ax.hist(
                    malicious_rl["adaptive_trust"].dropna(),
                    bins=15, alpha=0.75, label="Malicious vehicles"
                )
                ax.axvline(0.65,color="red",ls="--",lw=1.5,label="Threshold")
                ax.set_xlabel("RL Adaptive Trust",color="white")
                ax.set_ylabel("Vehicle Count",color="white")
                ax.set_title("RL Adaptive Trust Distribution",color="white")
                ax.legend(facecolor=PANEL,labelcolor="white")
                st.pyplot(fig)
                plt.close()

        with col2:
            action_cols = ["accept_count","penalize_count","isolate_count"]
            if all(c in rl_view.columns for c in action_cols):
                action_totals = [
                    rl_view["accept_count"].sum(),
                    rl_view["penalize_count"].sum(),
                    rl_view["isolate_count"].sum()
                ]
                fig,ax=dark_fig(7,4)
                bars=ax.bar(
                    ["ACCEPT","PENALIZE","ISOLATE"],
                    action_totals
                )
                for bar,val in zip(bars,action_totals):
                    ax.text(
                        bar.get_x()+bar.get_width()/2,
                        bar.get_height()+max(action_totals)*0.02,
                        f"{int(val):,}",
                        ha="center",color="white",fontweight="bold"
                    )
                ax.set_ylabel("Action Count",color="white")
                ax.set_title("RL Action Distribution",color="white")
                st.pyplot(fig)
                plt.close()

        # Trust comparison
        if not trusted_rl.empty and not malicious_rl.empty:
            c1,c2,c3,c4 = st.columns(4)
            c1.metric(
                "Trusted Mean Initial",
                f"{trusted_rl['initial_trust'].mean():.3f}"
            )
            c2.metric(
                "Trusted Mean Adaptive",
                f"{trusted_rl['adaptive_trust'].mean():.3f}"
            )
            c3.metric(
                "Malicious Mean Initial",
                f"{malicious_rl['initial_trust'].mean():.3f}"
            )
            c4.metric(
                "Malicious Mean Adaptive",
                f"{malicious_rl['adaptive_trust'].mean():.3f}"
            )

        # Training rewards
        if not rl_rewards.empty:
            st.markdown("**Q-Learning Training Reward**")
            rr = rl_rewards.copy()
            for col in ["episode","total_reward"]:
                if col in rr.columns:
                    rr[col] = pd.to_numeric(rr[col],errors="coerce")
            if {"episode","total_reward"}.issubset(rr.columns):
                fig,ax=dark_fig(10,4)
                ax.plot(rr["episode"],rr["total_reward"],marker="o",lw=2)
                ax.set_xlabel("Episode",color="white")
                ax.set_ylabel("Total Reward",color="white")
                ax.set_title("RL Training Reward per Episode",color="white")
                st.pyplot(fig)
                plt.close()

        # Current recovered Q-Learning results (vehicle-level aggregates).
        # Do not mix these 256-vehicle recovery results with older 483-vehicle
        # comparison figures from a different experiment.
        st.markdown("**Current Recovered Q-Learning Results — 256-Vehicle Dataset**")
        evaluated_count = (
            int(rl_view["evaluation_status"].eq("EVALUATED").sum())
            if "evaluation_status" in rl_view.columns else len(rl_view)
        )
        not_evaluated_count = (
            int(rl_view["evaluation_status"].eq("NOT_EVALUATED").sum())
            if "evaluation_status" in rl_view.columns else 0
        )
        accept_total = int(rl_view["accept_count"].fillna(0).sum()) if "accept_count" in rl_view.columns else 0
        penalize_total = int(rl_view["penalize_count"].fillna(0).sum()) if "penalize_count" in rl_view.columns else 0
        isolate_total = int(rl_view["isolate_count"].fillna(0).sum()) if "isolate_count" in rl_view.columns else 0

        e1, e2, e3, e4 = st.columns(4)
        e1.metric("Vehicles in RL Output", f"{len(rl_view):,}")
        e2.metric("Evaluated Vehicles", f"{evaluated_count:,}")
        e3.metric("Not Evaluated", f"{not_evaluated_count:,}")
        e4.metric("Total RL Reward", f"{rl_view['total_reward'].sum():,.0f}" if "total_reward" in rl_view.columns else "-")

        a1, a2, a3 = st.columns(3)
        a1.metric("ACCEPT Actions", f"{accept_total:,}")
        a2.metric("PENALIZE Actions", f"{penalize_total:,}")
        a3.metric("ISOLATE Actions", f"{isolate_total:,}")

        st.caption(
            "These are the current recovered Q-Learning vehicle-level results. "
            "Action totals are summed from per-vehicle counts. They are not "
            "the older 483-vehicle evaluation figures."
        )

        st.markdown("**Historical RL Algorithm Comparison — Separate Experiment**")
        st.caption("This comparison file is loaded from the older outputs folder. Check its vehicle count and experiment settings before comparing it directly with the current 256-vehicle recovery run.")
        if not rl_comparison.empty:
            st.dataframe(rl_comparison, use_container_width=True, hide_index=True)
        else:
            st.info("rl_algorithm_comparison.csv not found; showing the verified evaluation figures above.")

        if not double_rl.empty:
            st.markdown("**Double Q-Learning Adaptive Trust Summary**")
            dq_view = double_rl.copy()
            for col in ["adaptive_trust", "initial_trust", "trust_change", "is_malicious"]:
                if col in dq_view.columns:
                    dq_view[col] = pd.to_numeric(dq_view[col], errors="coerce")
            d1, d2, d3 = st.columns(3)
            d1.metric("Double Q Vehicles", f"{len(dq_view):,}")
            d2.metric("Mean Adaptive Trust", f"{dq_view['adaptive_trust'].mean():.3f}" if "adaptive_trust" in dq_view else "-")
            d3.metric("Malicious Vehicles", f"{int((dq_view['is_malicious'] == 1).sum())}" if "is_malicious" in dq_view else "-")

        # Compare training reward curves without changing either trained model.
        if not rl_rewards.empty or not double_rewards.empty:
            st.markdown("**Training Reward Comparison**")
            fig, ax = dark_fig(10, 4)
            for reward_df, label in [
                (rl_rewards, "Q-Learning"),
                (double_rewards, "Double Q-Learning")
            ]:
                if not reward_df.empty and {"episode", "total_reward"}.issubset(reward_df.columns):
                    plot_df = reward_df.copy()
                    plot_df["episode"] = pd.to_numeric(plot_df["episode"], errors="coerce")
                    plot_df["total_reward"] = pd.to_numeric(plot_df["total_reward"], errors="coerce")
                    ax.plot(plot_df["episode"], plot_df["total_reward"], marker="o", ms=2, lw=1.8, label=label)
            ax.set_xlabel("Episode", color="white")
            ax.set_ylabel("Total Reward", color="white")
            ax.set_title("Q-Learning vs Double Q-Learning Reward Curves (Separate Runs)", color="white")
            ax.legend(facecolor=PANEL, labelcolor="white")
            st.pyplot(fig)
            st.caption("The two reward curves come from separate saved runs; they are not a controlled same-dataset comparison.")
            plt.close()

        # Vehicle-level RL inspector
        st.markdown("**RL Vehicle Inspector**")
        valid_ids = (
            rl_view["vehicle_id"].dropna().astype(str).unique().tolist()
            if "vehicle_id" in rl_view.columns else []
        )
        if valid_ids:
            selected_vehicle = st.selectbox(
                "Select Vehicle ID",
                valid_ids,
                key="rl_vehicle_inspector"
            )
            selected = rl_view[
                rl_view["vehicle_id"].astype(str) == str(selected_vehicle)
            ]
            if not selected.empty:
                r = selected.iloc[0]
                a1,a2,a3,a4 = st.columns(4)
                a1.metric("Initial Trust", f"{float(r.get('initial_trust',0)):.4f}")
                a2.metric("Adaptive Trust", f"{float(r.get('adaptive_trust',0)):.4f}")
                a3.metric("Trust Change", f"{float(r.get('trust_change',0)):+.4f}")
                a4.metric(
                    "Actual Type",
                    "Malicious" if int(r.get("is_malicious",0)) == 1 else "Trusted"
                )

                detail_cols = [
                    "vehicle_id","initial_trust","adaptive_trust","trust_change",
                    "lr_prob_malicious","rf_prob_malicious","xgb_prob_malicious",
                    "ml_prob_malicious","model_agreement",
                    "accept_count","penalize_count","isolate_count","total_reward",
                    "is_malicious"
                ]
                detail_cols = [c for c in detail_cols if c in selected.columns]
                st.dataframe(selected[detail_cols],use_container_width=True,hide_index=True)

# TAB 3 - LATENCY
with tabs[3]:
    st.subheader("Improved Latency - Best Channel Always Selected")
    if not msgs.empty:
        c1,c2,c3=st.columns(3)
        for col,ch in zip([c1,c2,c3],["bluetooth","wifi","cellular"]):
            sub=msgs[msgs["channel"]==ch]
            col.metric(f"{ch.capitalize()} Avg",f"{sub['latency_ms'].mean():.1f} ms" if len(sub)>0 else "-",f"{len(sub):,} msgs")
        col1,col2=st.columns(2)
        with col1:
            fig,ax=dark_fig(6,4)
            chs=["bluetooth","wifi","cellular"]; avgs=[msgs[msgs["channel"]==c]["latency_ms"].mean() for c in chs]
            clrs=["#03A9F4","#4CAF50","#FF5722"]
            bars=ax.bar(chs,avgs,color=clrs,edgecolor=DARK)
            for bar,val in zip(bars,avgs):
                ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+0.3,f"{val:.1f}ms",ha="center",color="white",fontweight="bold")
            ax.set_ylabel("Avg Latency (ms)",color="white"); ax.set_title("Avg Latency by Channel",color="white")
            st.pyplot(fig); plt.close()
        with col2:
            fig,ax=dark_fig(6,4)
            sample=msgs.sample(min(2000,len(msgs)),random_state=42)
            for ch,clr in zip(chs,clrs):
                sub=sample[sample["channel"]==ch]
                ax.scatter(sub["distance_m"],sub["latency_ms"],c=clr,alpha=0.3,s=15,label=ch.capitalize())
            ax.axvline(30,color="#03A9F4",lw=1.5,ls="--",alpha=0.6)
            ax.axvline(100,color="#4CAF50",lw=1.5,ls="--",alpha=0.6)
            ax.set_xlabel("Distance (m)",color="white"); ax.set_ylabel("Latency (ms)",color="white")
            ax.set_title("Latency vs Distance",color="white"); ax.legend(facecolor=PANEL,labelcolor="white",fontsize=8)
            st.pyplot(fig); plt.close()

# TAB 4 - SOCIAL FACTORS
with tabs[4]:
    st.subheader("Social Factors - Friendship, Reputation and Reward")
    if not summary.empty:
        c1,c2,c3,c4=st.columns(4)
        c1.metric("Avg Social Score",f"{summary['social_score'].mean():.3f}")
        c2.metric("Avg Reputation",f"{summary['reputation'].mean():.3f}")
        c3.metric("Avg Friends",f"{summary['friends_count'].mean():.1f}")
        c4.metric("Avg Reward",f"{summary['reward'].mean():.3f}")
        col1,col2=st.columns(2)
        with col1:
            fig,ax=dark_fig(6,4)
            sc=ax.scatter(summary["social_score"],summary["trust_score"],c=summary["reward"],cmap="RdYlGn",alpha=0.7,s=50)
            plt.colorbar(sc,ax=ax,label="Reward").ax.tick_params(colors="white")
            ax.set_xlabel("Social Score",color="white"); ax.set_ylabel("Trust Score",color="white")
            ax.set_title("Social vs Trust (color=Reward)",color="white")
            st.pyplot(fig); plt.close()
        with col2:
            fig,ax=dark_fig(6,4)
            sc2=ax.scatter(summary["friends_count"],summary["reward"],c=summary["trust_score"],cmap="Blues",alpha=0.7,s=50)
            plt.colorbar(sc2,ax=ax,label="Trust").ax.tick_params(colors="white")
            ax.set_xlabel("Number of Friends",color="white"); ax.set_ylabel("Reward",color="white")
            ax.set_title("Friends vs Reward",color="white")
            st.pyplot(fig); plt.close()
        top20=summary.nlargest(20,"reward")[[c for c in ["vehicle_id","vehicle_type","trust_score","social_score","reputation","friends_count","reward","cluster_id","avg_latency_ms"] if c in summary.columns]]
        st.dataframe(top20,use_container_width=True)


# TAB  5 - ROAD NAME & ID MAPPING
with tabs[5]:
    st.subheader("Road Name & ID Mapping")
    st.write(
        "Search for a road by its name, SUMO edge ID, or lane ID."
    )

    mapping_rows = []

    for lane_id, edge_id in LANE_TO_EDGE.items():
        road_name = EDGE_NAMES.get(
            edge_id,
            f"Unnamed Road (Edge: {edge_id})"
        )

        mapping_rows.append({
            "Road Name": road_name,
            "SUMO Edge ID": edge_id,
            "Lane ID": lane_id
        })

    mapping_df = pd.DataFrame(mapping_rows)

    col1, col2 = st.columns(2)

    col1.metric("Road Edges", len(EDGE_NAMES))
    col2.metric("Lane IDs", len(LANE_TO_EDGE))

    search_text = st.text_input(
        "Search road name, edge ID, or lane ID",
        key="road_mapping_search"
    )

    if search_text.strip():
        search_mask = mapping_df.astype(str).apply(
            lambda column: column.str.contains(
                search_text.strip(),
                case=False,
                na=False,
                regex=False
            )
        ).any(axis=1)

        mapping_df = mapping_df[search_mask]

    mapping_df = mapping_df.sort_values(
        ["Road Name", "SUMO Edge ID", "Lane ID"]
    )

    st.dataframe(
        mapping_df,
        use_container_width=True,
        height=500
    )

# TAB 6 - ROAD/LANE LOOKUP
with tabs[6]:
    st.subheader("Road / Lane Lookup - Get Info from Vehicles on a Road")
    if msgs.empty and live.empty:
        st.info("Run step2_live_simulation.py first.")
    else:
        col_i1,col_i2=st.columns(2)
        with col_i1:
            road_input = st.text_input(
                "Enter Road Name or Edge ID:",
                placeholder="e.g. Vivekananda Road or -123456789#0",
                key="road_inp"
        )

        with col_i2:
            lane_input = st.text_input(
                "Or enter Lane ID:",
                placeholder="e.g. -123456789#0_0",
                key="lane_inp"
            )
        
        search = road_input.strip() or lane_input.strip()

        if search:
            query = search.lower()

            # Find matching edges by road name or SUMO edge ID.
            matching_edges = {
                edge_id
                for edge_id, road_name in EDGE_NAMES.items()
                if query in road_name.lower()
                or query in edge_id.lower()
            }

            # If searching by lane ID, find its corresponding edge.
            matching_lanes = {
                lane_id
                for lane_id, edge_id in LANE_TO_EDGE.items()
                if query in lane_id.lower()
            }

            matching_edges.update(
                LANE_TO_EDGE[lane_id]
                for lane_id in matching_lanes
            )

            road_msgs = pd.DataFrame()

            if not msgs.empty:
                msg_mask = pd.Series(False, index=msgs.index)

                for column in ["sender_edge", "receiver_edge"]:
                    if column in msgs.columns:
                        msg_mask |= (
                            msgs[column].astype(str).isin(matching_edges)
                            | msgs[column].astype(str).str.contains(
                                query, case=False, na=False, regex=False
                            )
                        )

                road_msgs = msgs[msg_mask]

            road_live = pd.DataFrame()

            if not live.empty:
                live_mask = pd.Series(False, index=live.index)

                if "edge" in live.columns:
                    live_mask |= (
                        live["edge"].astype(str).isin(matching_edges)
                        | live["edge"].astype(str).str.contains(
                            query, case=False, na=False, regex=False
                        )
                    )

                if "lane" in live.columns:
                    live_mask |= (
                        live["lane"].astype(str).isin(matching_lanes)
                        | live["lane"].astype(str).str.contains(
                            query, case=False, na=False, regex=False
                        )
                    )

                road_live = live[live_mask]
                
            if road_msgs.empty and road_live.empty:
                st.warning(f"No data found for: {search}")

                if not msgs.empty and "sender_edge" in msgs.columns:
                    st.markdown("**Available Edge IDs (sample):**")
                    st.dataframe(
                        pd.DataFrame({
                            "edge_id": sorted(
                                msgs["sender_edge"].dropna().unique()[:50]
                            )
                        }),
                        use_container_width=True
                    )
            else:
                n_msgs = len(road_msgs)
                n_veh = road_live["vehicle_id"].nunique() if not road_live.empty else 0
                avg_trust = road_msgs["trust_score"].mean() if not road_msgs.empty else 0
                n_emerg = (road_msgs["msg_type"] == "emergency").sum() if not road_msgs.empty else 0
                avg_lat = road_msgs["latency_ms"].mean() if not road_msgs.empty else 0
                n_mal = road_msgs["is_malicious"].sum() if not road_msgs.empty else 0

                if n_emerg > 10:
                    sug, sclr = "EMERGENCY - Clear Path Immediately!", "#F44336"
                elif n_emerg > 3 or avg_trust < 0.5:
                    sug, sclr = "WARNING - Potential Hazard / Reroute Advised", "#FF9800"
                elif n_mal > 2:
                    sug, sclr = "CAUTION - Untrusted Vehicles Detected", "#FF9800"
                else:
                    sug, sclr = "All Good - Keep Going on Current Route", "#4CAF50"

                st.markdown(
                    f"<div style='background:{sclr}25;border:2px solid {sclr};border-radius:10px;padding:15px;margin:10px 0;'><h3 style='color:{sclr};margin:0;'>Suggestion: {sug}</h3></div>",
                    unsafe_allow_html=True
                )

                c1, c2, c3, c4, c5 = st.columns(5)
                c1.metric("Messages on Road", n_msgs)
                c2.metric("Active Vehicles", n_veh)
                c3.metric("Avg Trust", f"{avg_trust:.3f}")
                c4.metric("Emergencies", n_emerg)
                c5.metric("Avg Latency", f"{avg_lat:.1f} ms")

                if not road_msgs.empty:
                    col1, col2 = st.columns(2)

                    with col1:
                        st.markdown("**Message Types**")
                        mt = road_msgs["msg_type"].value_counts()
                        fig, ax = dark_fig(5, 3)
                        ax.pie(
                            mt.values,
                            labels=mt.index,
                            autopct="%1.0f%%",
                            colors=["#4fc3f7", "#4CAF50", "#F44336", "#FF9800", "#9C27B0"][:len(mt)],
                            textprops={"color": "white"}
                        )
                        ax.set_title(f"Road: {search}", color="white")
                        st.pyplot(fig)
                        plt.close()

                    with col2:
                        st.markdown("**Channel Usage**")
                        ch = road_msgs["channel"].value_counts()
                        fig, ax = dark_fig(5, 3)
                        ax.bar(
                            ch.index,
                            ch.values,
                            color=["#03A9F4", "#4CAF50", "#FF5722"][:len(ch)],
                            edgecolor=DARK
                        )
                        ax.set_ylabel("Count", color="white")
                        ax.set_title("Channels", color="white")
                        st.pyplot(fig)
                        plt.close()

                    st.markdown("**Trust Score Over Time on This Road**")
                    rt = road_msgs.groupby("time")["trust_score"].mean().reset_index()
                    fig, ax = dark_fig(10, 3)
                    ax.plot(rt["time"], rt["trust_score"], color="#4fc3f7", lw=2)
                    ax.axhline(0.65, color="red", lw=1.5, ls="--", label="Threshold")
                    ax.fill_between(
                        rt["time"], rt["trust_score"], 0.65,
                        where=rt["trust_score"] < 0.65,
                        alpha=0.3, color="red"
                    )
                    ax.set_xlabel("Time Step", color="white")
                    ax.set_ylabel("Avg Trust", color="white")
                    ax.set_title(f"Trust on Road: {search}", color="white")
                    ax.legend(facecolor=PANEL, labelcolor="white")
                    st.pyplot(fig)
                    plt.close()

                    st.markdown("**Messages on This Road (recent 30)**")
                    show = [
                        c for c in [
                            "time", "sender_id", "receiver_id", "msg_type",
                            "channel", "latency_ms", "trust_score", "is_correct",
                            "is_malicious", "on_trusted_path"
                        ] if c in road_msgs.columns
                    ]
                    st.dataframe(
                        road_msgs[show].tail(30).sort_values("time", ascending=False),
                        use_container_width=True
                    )

                if not road_live.empty:
                    st.markdown("**Live Vehicles on This Road**")
                    last_t = road_live["time"].max()
                    cur = road_live[road_live["time"] == last_t]
                    sl = [
                        c for c in [
                            "vehicle_id", "vtype", "speed", "edge", "lane",
                            "trust", "cluster_id", "is_malicious"
                        ] if c in cur.columns
                    ]
                    st.dataframe(cur[sl], use_container_width=True)

        else:
            if not msgs.empty and "sender_edge" in msgs.columns:
                st.markdown("**All available Edge IDs in simulation (enter one above):**")
                all_e = sorted(msgs["sender_edge"].dropna().unique())
                st.dataframe(
                    pd.DataFrame({"edge_id": all_e}),
                    use_container_width=True,
                    height=300
                )


# TAB 7 - ML PREDICTIONS
with tabs[7]:
    st.subheader("ML Trust Predictions - Logistic Regression + Random Forest + XGBoost Ensemble")
    if ml.empty or "ml_label" not in ml.columns:
        st.info("Check outputs_recovery/siov_ml_predictions.csv.")
    else:
        c1,c2,c3=st.columns(3)
        c1.metric("Predicted Trusted",(ml["ml_label"]=="Trusted").sum())
        c2.metric("Predicted Malicious",(ml["ml_label"]=="Malicious").sum())
        c3.metric("Avg Malicious Prob",f"{ml['ml_prob_malicious'].mean():.3f}" if "ml_prob_malicious" in ml.columns else "-")
        col1,col2=st.columns(2)
        with col1:
            fig,ax=dark_fig(5,4); counts=ml["ml_label"].value_counts()
            ax.pie(counts.values,labels=counts.index,autopct="%1.1f%%",colors=["#4CAF50","#F44336"],textprops={"color":"white"})
            ax.set_title("ML Predictions",color="white"); st.pyplot(fig); plt.close()
        with col2:
            if "ml_prob_malicious" in ml.columns:
                fig,ax=dark_fig(5,4)
                ax.hist(ml["ml_prob_malicious"],bins=20,color="#9C27B0",edgecolor=DARK)
                ax.axvline(0.5,color="red",lw=2,ls="--",label="Decision boundary")
                ax.set_xlabel("P(Malicious)",color="white"); ax.set_title("Malicious Probability",color="white"); ax.legend(facecolor=PANEL,labelcolor="white")
                st.pyplot(fig); plt.close()
        st.markdown("**Model Performance Comparison**")
        if not ml_comparison.empty:
            st.dataframe(ml_comparison, use_container_width=True, hide_index=True)
        else:
            st.info("ml_model_comparison.csv not found. Prediction results below still use the saved ensemble output.")

        # Show available per-model prediction fields, including XGBoost.
        model_prob_cols = [
            c for c in [
                "vehicle_id", "lr_label", "lr_prob_malicious",
                "rf_label", "rf_prob_malicious",
                "xgb_label", "xgb_prob_malicious",
                "ml_label", "ml_prob_malicious", "model_agreement"
            ] if c in ml.columns
        ]
        if model_prob_cols:
            st.markdown("**Per-Vehicle Model Predictions**")
            st.dataframe(ml[model_prob_cols], use_container_width=True, hide_index=True)

        mal_cols=[c for c in ["vehicle_id","vehicle_type","trust_score","social_score","reputation","ml_prob_malicious"] if c in ml.columns]
        st.dataframe(ml[ml["ml_label"]=="Malicious"][mal_cols],use_container_width=True)


        st.markdown("---")
        st.subheader("ML + RL Decision Evidence")

        if not rl.empty:
            rl_ml = rl.copy()

            # Join the saved Step 3 ML evidence to Step 5 RL rows by vehicle ID.
            # The RL CSV contains LR/RF fields only; XGBoost and the genuine
            # three-model agreement are stored in siov_ml_predictions.csv.
            if not ml.empty and "vehicle_id" in ml.columns and "vehicle_id" in rl_ml.columns:
                evidence_cols = [
                    c for c in [
                        "vehicle_id", "xgb_prob_malicious", "xgb_label",
                        "ml_prob_malicious", "ml_label", "three_model_agreement"
                    ] if c in ml.columns
                ]
                if len(evidence_cols) > 1:
                    ml_evidence = ml[evidence_cols].copy()
                    ml_evidence["_vehicle_key"] = (
                        ml_evidence["vehicle_id"].astype("string").str.strip()
                    )
                    rl_ml["_vehicle_key"] = (
                        rl_ml["vehicle_id"].astype("string").str.strip()
                    )
                    ml_evidence = ml_evidence.dropna(
                        subset=["_vehicle_key"]
                    ).drop_duplicates("_vehicle_key", keep="last")
                    # Remove stale columns if present so the Step 3 values
                    # are used consistently after the join.
                    replace_cols = [
                        c for c in evidence_cols
                        if c != "vehicle_id" and c in rl_ml.columns
                    ]
                    if replace_cols:
                        rl_ml = rl_ml.drop(columns=replace_cols)
                    rl_ml = rl_ml.merge(
                        ml_evidence.drop(columns=["vehicle_id"]),
                        on="_vehicle_key", how="left", validate="many_to_one"
                    ).drop(columns=["_vehicle_key"])

            for col in [
                "initial_trust","adaptive_trust","trust_change",
                "lr_prob_malicious","rf_prob_malicious",
                "xgb_prob_malicious","ml_prob_malicious",
                "accept_count","penalize_count","isolate_count",
                "total_reward","is_malicious"
            ]:
                if col in rl_ml.columns:
                    rl_ml[col] = pd.to_numeric(rl_ml[col],errors="coerce")

            # three_model_agreement is a categorical Agree/Disagree field
            # from Step 3, not the numeric RL model_agreement field.
            three_agree_rate = (
                rl_ml["three_model_agreement"].astype("string").str.strip().str.lower().eq("agree").mean()
                if "three_model_agreement" in rl_ml.columns else np.nan
            )

            c1,c2,c3,c4,c5 = st.columns(5)
            c1.metric(
                "LR Mean P(Malicious)",
                f"{rl_ml['lr_prob_malicious'].mean():.3f}"
                if "lr_prob_malicious" in rl_ml.columns else "-"
            )
            c2.metric(
                "RF Mean P(Malicious)",
                f"{rl_ml['rf_prob_malicious'].mean():.3f}"
                if "rf_prob_malicious" in rl_ml.columns else "-"
            )
            c3.metric(
                "XGB Mean P(Malicious)",
                f"{rl_ml['xgb_prob_malicious'].mean():.3f}"
                if "xgb_prob_malicious" in rl_ml.columns else "-"
            )
            c4.metric(
                "3-Model Agreement",
                f"{100*three_agree_rate:.1f}%"
                if pd.notna(three_agree_rate) else "-"
            )
            c5.metric(
                "RL Mean Adaptive Trust",
                f"{rl_ml['adaptive_trust'].mean():.3f}"
                if "adaptive_trust" in rl_ml.columns else "-"
            )

            show_rl = [
                "vehicle_id","lr_prob_malicious","rf_prob_malicious",
                "xgb_prob_malicious","ml_prob_malicious","three_model_agreement","initial_trust","adaptive_trust",
                "trust_change","accept_count","penalize_count",
                "isolate_count","total_reward","is_malicious"
            ]
            show_rl = [c for c in show_rl if c in rl_ml.columns]
            st.dataframe(
                rl_ml[show_rl].sort_values(
                    "adaptive_trust",ascending=True
                ),
                use_container_width=True,
                hide_index=True
            )
        else:
            st.info("Run step5_rl_trust.py to display ML + RL evidence.")
# TAB 8 - OVERVIEW
with tabs[8]:
    st.subheader("Overview - All Vehicles")

    # RECOVERED RL EXPERIMENT RESULTS
    if not final_results.empty:
        st.markdown("### Recovered RL Experiment Results")

        total_vehicles = len(final_results)

        evaluated = (
            final_results["evaluation_status"].eq("EVALUATED").sum()
            if "evaluation_status" in final_results.columns else 0
        )

        insufficient = (
            final_results["evaluation_status"].eq("NOT_EVALUATED").sum()
            if "evaluation_status" in final_results.columns else 0
        )

        xgb_available = (
            ml["xgb_prob_malicious"].notna().sum()
            if "xgb_prob_malicious" in ml.columns else 0
        )

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Total Vehicles", f"{total_vehicles}")
        c2.metric("RL Evaluated", f"{evaluated}")
        c3.metric("Insufficient History", f"{insufficient}")
        c4.metric("XGBoost Predictions", f"{xgb_available}")

        st.markdown("**Final Vehicle Results**")
        st.dataframe(
            final_results,
            use_container_width=True,
            hide_index=True
        )

    st.markdown("---")

    if not summary.empty:
        col1,col2=st.columns(2)
        with col1:
            if not msgs.empty:
                mt=msgs["msg_type"].value_counts()
                fig,ax=dark_fig(5,4)
                ax.pie(mt.values,labels=mt.index,autopct="%1.1f%%",colors=["#4fc3f7","#4CAF50","#F44336","#FF9800","#9C27B0"][:len(mt)],textprops={"color":"white"})
                ax.set_title("Message Types",color="white"); st.pyplot(fig); plt.close()
        with col2:
            if "vehicle_type" in summary.columns:
                vt=summary["vehicle_type"].value_counts()
                fig,ax=dark_fig(5,4)
                ax.bar(vt.index,vt.values,color=["#4fc3f7","#FF9800","#4CAF50","#F44336"][:len(vt)],edgecolor=DARK)
                ax.set_title("Vehicle Types",color="white"); ax.tick_params(colors="white")
                st.pyplot(fig); plt.close()
        f_type=st.selectbox("Filter by:",["All","Trusted only","Malicious only"])
        df_show=summary.copy()
        if f_type=="Trusted only": df_show=df_show[df_show["is_malicious"]==0]
        elif f_type=="Malicious only": df_show=df_show[df_show["is_malicious"]==1]
        st.dataframe(df_show,use_container_width=True)

# TAB 9 - BALANCED CLUSTERING ANALYSIS
with tabs[9]:
    st.subheader("Balanced Clustering Analysis")
    st.info(
        "Vehicle clusters are formed using a maximum cluster size of 10 "
        "and a maximum pairwise distance of 1000 metres."
    )

    if clustering_summary.empty:
        st.warning("Clustering summary data is not available.")
    else:
        balanced = clustering_summary[
            clustering_summary["method"] == "Balanced"
        ]

        if balanced.empty:
            st.warning("Balanced clustering results not found.")
        else:
            result = balanced.iloc[0]

            # Summary metrics
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Total Clusters", int(result["total_clusters"]))
            c2.metric("Average Cluster Size", f'{result["average_cluster_size"]:.2f}')
            c3.metric("Maximum Cluster Size", int(result["maximum_cluster_size"]))
            c4.metric("Singleton Clusters", int(result["singleton_clusters"]))

            c5, c6, c7 = st.columns(3)
            c5.metric("Large Clusters", int(result["large_clusters"]))
            c6.metric("Average Trust Score", f'{result["average_trust"]:.4f}')
            c7.metric("Malicious Cluster Heads", int(result["malicious_heads"]))

            st.markdown("---")
            st.markdown("### Balanced Clustering Results")

            # Cluster size distribution
            if not clustering_comparison.empty:
                balanced_data = clustering_comparison[
                    clustering_comparison["method"] == "Balanced"
                ].copy()

                if not balanced_data.empty:
                    st.markdown("**Cluster Size Distribution**")

                    size_counts = (
                        balanced_data["cluster_size"]
                        .value_counts()
                        .sort_index()
                    )

                    fig, ax = dark_fig(10, 4)
                    ax.bar(
                        size_counts.index.astype(str),
                        size_counts.values,
                        color="#4fc3f7"
                    )
                    ax.set_xlabel("Number of Vehicles in Cluster", color="white")
                    ax.set_ylabel("Number of Clusters", color="white")
                    ax.set_title("Balanced Cluster Size Distribution", color="white")
                    ax.tick_params(colors="white")
                    st.pyplot(fig)
                    plt.close()

                    st.markdown("**Cluster Trust Distribution**")

                    fig, ax = dark_fig(10, 4)
                    ax.hist(
                        balanced_data["average_trust"].dropna(),
                        bins=15,
                        color="#4CAF50",
                        edgecolor="white"
                    )
                    ax.set_xlabel("Average Trust Score", color="white")
                    ax.set_ylabel("Number of Clusters", color="white")
                    ax.set_title("Trust Score Distribution", color="white")
                    ax.tick_params(colors="white")
                    st.pyplot(fig)
                    plt.close()

                    st.markdown("**Balanced Cluster Details**")
                    display_columns = [
                        "time", "cluster_id", "cluster_size",
                        "average_trust", "cluster_head",
                        "head_is_malicious", "trusted_count",
                        "malicious_count", "low_trust_count"
                    ]
                    display_columns = [
                        col for col in display_columns
                        if col in balanced_data.columns
                    ]

                    st.dataframe(
                        balanced_data[display_columns],
                        use_container_width=True,
                        hide_index=True
                    )
            else:
                st.warning("Balanced clustering details are not available.")
                

st.markdown("---")
st.markdown("<p style='text-align:center;color:#555;font-size:0.85rem;'>SIoV Dashboard | CSE Dept, SIT Tumakuru | Trusted Path | Clusters | ML | Reinforcement Learning | Adaptive Trust | Real-Time Comm</p>",unsafe_allow_html=True)
