# -*- coding: utf-8 -*-
"""
STEP 4 - SIoV Full Dashboard
Run: streamlit run scripts/step4_dashboard.py
"""
import os, json
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.cm as cm

PROJECT_DIR = r"C:\Users\shali\siov_project"
OUT_DIR     = os.path.join(PROJECT_DIR, "outputs")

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
    def safe(p): return pd.read_csv(p) if os.path.exists(p) else pd.DataFrame()
    msgs    = safe(os.path.join(OUT_DIR,"siov_messages.csv"))
    summary = safe(os.path.join(OUT_DIR,"siov_vehicle_trust_summary.csv"))
    ml      = safe(os.path.join(OUT_DIR,"siov_ml_predictions.csv"))
    live    = safe(os.path.join(OUT_DIR,"live_vehicle_data.csv"))
    clusters= safe(os.path.join(OUT_DIR,"cluster_history.csv"))
    hist={}
    hp=os.path.join(OUT_DIR,"trust_history.json")
    if os.path.exists(hp):
        with open(hp,encoding="utf-8") as f: hist=json.load(f)
    if ml.empty and not summary.empty: ml=summary.copy()
    return msgs,summary,ml,live,clusters,hist

msgs,summary,ml,live,clusters,hist=load_all()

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
    for fn in ["siov_messages.csv","siov_vehicle_trust_summary.csv","live_vehicle_data.csv","siov_ml_predictions.csv","cluster_history.csv","trust_history.json"]:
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

tabs=st.tabs(["Real-Time Comm","Trusted Path","Clusters","Adaptive Trust","Latency","Social Factors","Road/Lane Lookup","ML Predictions","Overview"])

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
        show=[c for c in ["time","sender_id","receiver_id","msg_type","channel","latency_ms","distance_m","trust_score","on_trusted_path","is_malicious"] if c in msgs.columns]
        st.dataframe(msgs[show].tail(50).sort_values("time",ascending=False),use_container_width=True)

# TAB 1 - TRUSTED PATH
with tabs[1]:
    st.subheader("Trusted Path - Route Only Through Trusted Vehicles")
    if summary.empty:
        st.info("No data yet.")
    else:
        threshold=st.slider("Trust Threshold",0.40,1.0,0.65,0.05,key="tp")
        tv=summary[summary["trust_score"]>=threshold]
        uv=summary[summary["trust_score"]<threshold]
        c1,c2,c3,c4=st.columns(4)
        c1.metric("Trusted",len(tv)); c2.metric("Untrusted",len(uv))
        c3.metric("Coverage",f"{100*len(tv)/max(1,len(summary)):.1f}%")
        if "on_trusted_path" in msgs.columns: c4.metric("Msgs via Trusted Path",f"{msgs['on_trusted_path'].sum():,}")

        np.random.seed(42); n=min(80,len(summary))
        xs=np.random.uniform(0,10,n); ys=np.random.uniform(0,6,n)
        trusts=summary["trust_score"].values[:n]; is_mal=summary["is_malicious"].values[:n]

        fig,ax=plt.subplots(figsize=(12,6),facecolor=DARK); ax.set_facecolor(PANEL)
        for i in range(n):
            for j in range(i+1,n):
                d=np.sqrt((xs[i]-xs[j])**2+(ys[i]-ys[j])**2)
                if d<1.8 and trusts[i]>=threshold and trusts[j]>=threshold:
                    ax.plot([xs[i],xs[j]],[ys[i],ys[j]],color="#4fc3f7",alpha=0.2,lw=1)
        nc=["#F44336" if is_mal[i] else ("#4CAF50" if trusts[i]>=threshold else "#FF9800") for i in range(n)]
        ax.scatter(xs,ys,c=nc,s=150,zorder=5,edgecolors="white",lw=0.5)
        tp_idx=[i for i in range(n) if trusts[i]>=threshold and not is_mal[i]]
        if len(tp_idx)>=4:
            for k in range(min(5,len(tp_idx)-1)):
                i,j=tp_idx[k],tp_idx[k+1]
                ax.annotate("",xy=(xs[j],ys[j]),xytext=(xs[i],ys[i]),arrowprops=dict(arrowstyle="->",color="#FFD700",lw=2.5))
        le=[mpatches.Patch(color="#4CAF50",label=f"Trusted (>={threshold})"),mpatches.Patch(color="#FF9800",label="Below threshold"),mpatches.Patch(color="#F44336",label="Malicious"),mpatches.Patch(color="#FFD700",label="Trusted Path (arrows)")]
        ax.legend(handles=le,facecolor=PANEL,labelcolor="white",loc="upper right")
        ax.set_title("Trusted Path Network Visualization",color="white",fontsize=14)
        ax.tick_params(colors="white")
        for sp in ax.spines.values(): sp.set_edgecolor(BORDER)
        st.pyplot(fig); plt.close()
        st.dataframe(tv[["vehicle_id","vehicle_type","trust_score","reputation","reward"]].head(20),use_container_width=True)

# TAB 2 - CLUSTERS
with tabs[2]:
    st.subheader("Large Cluster Analysis")
    if not clusters.empty:
        c1,c2,c3,c4=st.columns(4)
        c1.metric("Max Total Clusters",int(clusters["total_clusters"].max()))
        c2.metric("Max Large Clusters",int(clusters["large_clusters"].max()))
        c3.metric("Peak Avg Size",f"{clusters['avg_size'].max():.1f}")
        c4.metric("Peak Max Size",int(clusters["max_size"].max()))
        col1,col2=st.columns(2)
        with col1:
            fig,ax=dark_fig(6,4)
            ax.plot(clusters["time"],clusters["total_clusters"],color="#4fc3f7",lw=2,label="Total")
            ax.plot(clusters["time"],clusters["large_clusters"],color="#4CAF50",lw=2,label="Large (>=3)")
            ax.set_xlabel("Time Step",color="white"); ax.set_ylabel("Count",color="white")
            ax.legend(facecolor=PANEL,labelcolor="white"); ax.set_title("Cluster Count Over Time",color="white")
            st.pyplot(fig); plt.close()
        with col2:
            fig,ax=dark_fig(6,4)
            ax.plot(clusters["time"],clusters["avg_size"],color="#FF9800",lw=2,label="Avg Size")
            ax.plot(clusters["time"],clusters["max_size"],color="#E91E63",lw=2,label="Max Size")
            ax.set_xlabel("Time Step",color="white"); ax.set_ylabel("Vehicles",color="white")
            ax.legend(facecolor=PANEL,labelcolor="white"); ax.set_title("Cluster Size Over Time",color="white")
            st.pyplot(fig); plt.close()

# TAB 3 - ADAPTIVE TRUST
with tabs[3]:
    st.subheader("Adaptive Trust - Updates Every Timestep")
    if hist:
        vids=list(hist.keys()); sel=st.multiselect("Select vehicles",vids,default=vids[:5])
        if sel:
            fig,axes=plt.subplots(1,2,figsize=(14,5),facecolor=DARK)
            for ax in axes:
                ax.set_facecolor(PANEL)
                for sp in ax.spines.values(): sp.set_edgecolor(BORDER)
                ax.tick_params(colors="white")
            cmap=cm.get_cmap("tab10")
            for i,vid in enumerate(sel):
                recs=hist[vid]; ts=[r["time"] for r in recs]; tr=[r["trust"] for r in recs]; rw=[r["reward"] for r in recs]
                axes[0].plot(ts,tr,color=cmap(i),lw=1.8,marker="o",ms=3,label=vid)
                axes[1].plot(ts,rw,color=cmap(i),lw=1.8,marker="s",ms=3,label=vid)
            axes[0].axhline(0.65,color="red",ls="--",alpha=0.7,label="Threshold")
            axes[0].set_ylim(0,1.05)
            for ax,title,ylab in zip(axes,["Adaptive Trust Over Time","Reward Over Time"],["Trust Score","Reward"]):
                ax.set_xlabel("Time Step",color="white"); ax.set_ylabel(ylab,color="white")
                ax.set_title(title,color="white"); ax.legend(facecolor=PANEL,labelcolor="white",fontsize=7)
            st.pyplot(fig); plt.close()
    if not summary.empty:
        fig,ax=dark_fig(10,4)
        ax.hist(summary["trust_score"],bins=30,color="#4fc3f7",edgecolor=DARK,alpha=0.9)
        ax.axvline(summary["trust_score"].mean(),color="yellow",lw=2,label=f"Mean={summary['trust_score'].mean():.3f}")
        ax.axvline(0.65,color="red",lw=2,ls="--",label="Threshold=0.65")
        ax.set_xlabel("Trust Score",color="white"); ax.set_ylabel("Vehicle Count",color="white")
        ax.set_title("Final Trust Score Distribution",color="white"); ax.legend(facecolor=PANEL,labelcolor="white")
        st.pyplot(fig); plt.close()

# TAB 4 - LATENCY
with tabs[4]:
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

# TAB 5 - SOCIAL FACTORS
with tabs[5]:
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

# TAB 6 - ROAD/LANE LOOKUP
with tabs[6]:
    st.subheader("Road / Lane Lookup - Get Info from Vehicles on a Road")
    if msgs.empty and live.empty:
        st.info("Run step2_live_simulation.py first.")
    else:
        col_i1,col_i2=st.columns(2)
        with col_i1:
            road_input=st.text_input("Enter Road/Edge ID (from SUMO status bar):",placeholder="e.g. -123456789#0 or gneE0",key="road_inp")
        with col_i2:
            lane_input=st.text_input("Or enter Lane ID:",placeholder="e.g. -123456789#0_0",key="lane_inp")
        search=road_input.strip() or lane_input.strip()

        if search:
            road_msgs=pd.DataFrame()
            if not msgs.empty and "sender_edge" in msgs.columns:
                mask=(msgs["sender_edge"].astype(str).str.contains(search,na=False)|msgs["receiver_edge"].astype(str).str.contains(search,na=False))
                road_msgs=msgs[mask]
            road_live=pd.DataFrame()
            if not live.empty and "edge" in live.columns:
                road_live=live[live["edge"].astype(str).str.contains(search,na=False)|live["lane"].astype(str).str.contains(search,na=False)]

            if road_msgs.empty and road_live.empty:
                st.warning(f"No data found for: {search}")
                if not msgs.empty and "sender_edge" in msgs.columns:
                    st.markdown("**Available Edge IDs (sample):**")
                    st.dataframe(pd.DataFrame({"edge_id":sorted(msgs["sender_edge"].dropna().unique()[:50])}),use_container_width=True)
            else:
                n_msgs=len(road_msgs)
                n_veh=road_live["vehicle_id"].nunique() if not road_live.empty else 0
                avg_trust=road_msgs["trust_score"].mean() if not road_msgs.empty else 0
                n_emerg=(road_msgs["msg_type"]=="emergency").sum() if not road_msgs.empty else 0
                avg_lat=road_msgs["latency_ms"].mean() if not road_msgs.empty else 0
                n_mal=road_msgs["is_malicious"].sum() if not road_msgs.empty else 0

                if n_emerg>10: sug,sclr="EMERGENCY - Clear Path Immediately!","#F44336"
                elif n_emerg>3 or avg_trust<0.5: sug,sclr="WARNING - Potential Hazard / Reroute Advised","#FF9800"
                elif n_mal>2: sug,sclr="CAUTION - Untrusted Vehicles Detected","#FF9800"
                else: sug,sclr="All Good - Keep Going on Current Route","#4CAF50"

                st.markdown(f"<div style='background:{sclr}25;border:2px solid {sclr};border-radius:10px;padding:15px;margin:10px 0;'><h3 style='color:{sclr};margin:0;'>Suggestion: {sug}</h3></div>",unsafe_allow_html=True)
                c1,c2,c3,c4,c5=st.columns(5)
                c1.metric("Messages on Road",n_msgs); c2.metric("Active Vehicles",n_veh)
                c3.metric("Avg Trust",f"{avg_trust:.3f}"); c4.metric("Emergencies",n_emerg); c5.metric("Avg Latency",f"{avg_lat:.1f} ms")

                if not road_msgs.empty:
                    col1,col2=st.columns(2)
                    with col1:
                        st.markdown("**Message Types**")
                        mt=road_msgs["msg_type"].value_counts()
                        fig,ax=dark_fig(5,3)
                        ax.pie(mt.values,labels=mt.index,autopct="%1.0f%%",colors=["#4fc3f7","#4CAF50","#F44336","#FF9800","#9C27B0"][:len(mt)],textprops={"color":"white"})
                        ax.set_title(f"Road: {search}",color="white"); st.pyplot(fig); plt.close()
                    with col2:
                        st.markdown("**Channel Usage**")
                        ch=road_msgs["channel"].value_counts()
                        fig,ax=dark_fig(5,3)
                        ax.bar(ch.index,ch.values,color=["#03A9F4","#4CAF50","#FF5722"][:len(ch)],edgecolor=DARK)
                        ax.set_ylabel("Count",color="white"); ax.set_title("Channels",color="white")
                        st.pyplot(fig); plt.close()

                    st.markdown("**Trust Score Over Time on This Road**")
                    rt=road_msgs.groupby("time")["trust_score"].mean().reset_index()
                    fig,ax=dark_fig(10,3)
                    ax.plot(rt["time"],rt["trust_score"],color="#4fc3f7",lw=2)
                    ax.axhline(0.65,color="red",lw=1.5,ls="--",label="Threshold")
                    ax.fill_between(rt["time"],rt["trust_score"],0.65,where=rt["trust_score"]<0.65,alpha=0.3,color="red")
                    ax.set_xlabel("Time Step",color="white"); ax.set_ylabel("Avg Trust",color="white")
                    ax.set_title(f"Trust on Road: {search}",color="white"); ax.legend(facecolor=PANEL,labelcolor="white")
                    st.pyplot(fig); plt.close()

                    st.markdown("**Messages on This Road (recent 30)**")
                    show=[c for c in ["time","sender_id","receiver_id","msg_type","channel","latency_ms","trust_score","is_correct","is_malicious","on_trusted_path"] if c in road_msgs.columns]
                    st.dataframe(road_msgs[show].tail(30).sort_values("time",ascending=False),use_container_width=True)

                if not road_live.empty:
                    st.markdown("**Live Vehicles on This Road**")
                    last_t=road_live["time"].max()
                    cur=road_live[road_live["time"]==last_t]
                    sl=[c for c in ["vehicle_id","vtype","speed","edge","lane","trust","cluster_id","is_malicious"] if c in cur.columns]
                    st.dataframe(cur[sl],use_container_width=True)
        else:
            if not msgs.empty and "sender_edge" in msgs.columns:
                st.markdown("**All available Edge IDs in simulation (enter one above):**")
                all_e=sorted(msgs["sender_edge"].dropna().unique())
                st.dataframe(pd.DataFrame({"edge_id":all_e}),use_container_width=True,height=300)

# TAB 7 - ML PREDICTIONS
with tabs[7]:
    st.subheader("ML Trust Predictions - Logistic Regression + Random Forest")
    if ml.empty or "ml_label" not in ml.columns:
        st.info("Run step3_ml_trust.py first.")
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
        mal_cols=[c for c in ["vehicle_id","vehicle_type","trust_score","social_score","reputation","ml_prob_malicious"] if c in ml.columns]
        st.dataframe(ml[ml["ml_label"]=="Malicious"][mal_cols],use_container_width=True)

# TAB 8 - OVERVIEW
with tabs[8]:
    st.subheader("Overview - All Vehicles")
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

st.markdown("---")
st.markdown("<p style='text-align:center;color:#555;font-size:0.85rem;'>SIoV Dashboard | CSE Dept, SIT Tumakuru | Trusted Path | Clusters | Adaptive Trust | Latency | Social Factors | Real-Time Comm</p>",unsafe_allow_html=True)
