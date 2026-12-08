# -*- coding: utf-8 -*-
"""
STEP 2 - Live SIoV Simulation using TraCI (FIXED v3)
=====================================================
KEY FIX: Uses TWO dicts:
  active_veh = vehicles currently driving (changes every step)
  all_veh    = ALL vehicles ever seen     (never deleted)
Summary saves all_veh so you see 100+ vehicles, not just last 5
"""

import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import os, csv, json, math, random
from collections import defaultdict

PROJECT_DIR = r"C:\Users\shali\siov_project"
DATA_DIR    = os.path.join(PROJECT_DIR, "data")
OUT_DIR     = os.path.join(PROJECT_DIR, "outputs")
SUMO_CFG    = os.path.join(DATA_DIR, "area.sumocfg")
os.makedirs(OUT_DIR, exist_ok=True)

SUMO_HOME = os.environ.get("SUMO_HOME", r"C:\Program Files (x86)\Eclipse\Sumo")
sys.path += [os.path.join(SUMO_HOME, "tools")]

try:
    import traci
    print("TraCI OK")
except ImportError:
    print("ERROR: pip install traci"); sys.exit(1)

RANGE_BT=30; RANGE_WIFI=100; RANGE_CELL=500; CLUSTER_R=80; TRUST_THRESH=0.65
LATENCY={"bluetooth":5,"wifi":20,"cellular":80}
CRF={"bluetooth":0.90,"wifi":0.85,"cellular":0.80}
MSG_TYPES=["normal","traffic_update","emergency","reroute","obstacle_alert"]
MSG_WEIGHTS=[0.50,0.25,0.10,0.08,0.07]


class VS:
    def __init__(self,vid):
        self.id=vid; self.vtype="car"
        self.x=self.y=self.speed=0.0; self.lane=self.edge=""
        self.trust=round(random.uniform(0.55,1.0),3)
        self.is_malicious=random.random()<0.12
        self.tp=self.fp=self.fn=self.sent=self.recv=self.correct=0
        self.social=round(random.uniform(0.4,1.0),3)
        self.reputation=round(random.uniform(0.5,1.0),3)
        self.friends=set(); self.encounters=defaultdict(int)
        self.total_lat=self.lat_count=0
        self.cluster_id=None; self.trusted_path=[]

    def dist(self,o): return math.sqrt((self.x-o.x)**2+(self.y-o.y)**2)

    def channel(self,d,mt):
        if mt=="emergency":
            if d<=RANGE_BT: return "bluetooth"
            if d<=RANGE_WIFI: return "wifi"
            if d<=RANGE_CELL: return "cellular"
            return None
        if d<=RANGE_BT: return "bluetooth"
        if d<=RANGE_WIFI: return "wifi"
        if d<=RANGE_CELL: return "cellular"
        return None

    def sb(self,oid):
        if oid in self.friends: return 0.12
        if self.encounters[oid]>=3: return 0.06
        if self.encounters[oid]>=1: return 0.02
        return 0.0

    def meet(self,oid):
        self.encounters[oid]+=1
        if self.encounters[oid]>=5: self.friends.add(oid)

    def update(self,correct,ch):
        crf=CRF[ch]
        if correct:
            self.correct+=1; self.tp+=1
            self.trust=min(1.0,self.trust+0.004*crf)
        else:
            self.fp+=1
            self.trust=max(0.0,self.trust-(0.015 if not self.is_malicious else 0.035))
        p=self.tp/(self.tp+self.fp) if (self.tp+self.fp)>0 else 1.0
        r=self.tp/(self.tp+self.fn) if (self.tp+self.fn)>0 else 1.0
        self.trust=round(min(1.0,(p+r)/2+self.social*0.08),4)
        self.reputation=round(0.7*self.reputation+0.3*self.trust,4)

    def reward(self):
        le=max(0,min(1,1.0-(self.total_lat/max(1,self.lat_count)/100)))
        return round(0.40*self.trust+0.20*self.social+0.15*self.reputation+
                     0.15*le+0.10*((0.05 if self.cluster_id else 0)+min(0.10,len(self.friends)*0.01)),4)

    def prec(self): return self.tp/(self.tp+self.fp) if (self.tp+self.fp)>0 else 1.0
    def rec(self): return self.tp/(self.tp+self.fn) if (self.tp+self.fn)>0 else 1.0


def form_clusters(veh):
    """
    Improved SIoV clustering using connected components.

    Two vehicles are directly connected when their distance is
    <= CLUSTER_R.

    If A is connected to B and B is connected to C, all three
    vehicles belong to the same cluster.

    The highest-trust vehicle in each cluster is marked as the
    cluster head.
    """

    vl = list(veh.values())

    # Reset cluster information for currently active vehicles
    for v in vl:
        v.cluster_id = None
        v.cluster_head = None

    # Build neighbour graph
    graph = {v.id: set() for v in vl}

    for i in range(len(vl)):
        for j in range(i + 1, len(vl)):
            v1 = vl[i]
            v2 = vl[j]

            if v1.dist(v2) <= CLUSTER_R:
                graph[v1.id].add(v2.id)
                graph[v2.id].add(v1.id)

    # Find connected components using BFS
    visited = set()
    clusters = {}
    cid = 0

    vehicle_map = {v.id: v for v in vl}

    for v in vl:

        if v.id in visited:
            continue

        queue = [v.id]
        visited.add(v.id)
        members = []

        while queue:
            current_id = queue.pop(0)
            members.append(current_id)

            for neighbour_id in graph[current_id]:

                if neighbour_id not in visited:
                    visited.add(neighbour_id)
                    queue.append(neighbour_id)

        clusters[cid] = members

        # Assign cluster ID
        for vehicle_id in members:
            vehicle_map[vehicle_id].cluster_id = cid

        # Highest-trust vehicle becomes cluster head
        head_id = max(
            members,
            key=lambda vehicle_id: vehicle_map[vehicle_id].trust
        )

        for vehicle_id in members:
            vehicle_map[vehicle_id].cluster_head = head_id

        cid += 1

    return clusters
def find_tp(src_id,veh):
    if src_id not in veh: return []
    src=veh[src_id]; vis={src_id}; path=[src_id]; cur=src
    for _ in range(8):
        best=None; bsc=-1
        for vid,v in veh.items():
            if vid in vis or cur.dist(v)>RANGE_WIFI: continue
            sc=v.trust+cur.sb(vid)
            if sc>=TRUST_THRESH and sc>bsc: bsc=sc; best=v
        if best is None: break
        path.append(best.id); vis.add(best.id); cur=best
    return path


def save_summary(all_veh, out_dir):
    rows=[]
    for v in all_veh.values():
        rows.append({"vehicle_id":v.id,"vehicle_type":v.vtype,
                     "sent":v.sent,"recv":v.recv,"correct":v.correct,
                     "trust_score":v.trust,"social_score":v.social,
                     "reputation":v.reputation,
                     "precision":round(v.prec(),4),"recall":round(v.rec(),4),
                     "reward":v.reward(),"friends_count":len(v.friends),
                     "cluster_id":v.cluster_id,"is_malicious":int(v.is_malicious),
                     "avg_latency_ms":round(v.total_lat/max(1,v.lat_count),2),
                     "trusted_path_len":len(v.trusted_path)})
    rows.sort(key=lambda x:x["sent"],reverse=True)
    p=os.path.join(out_dir,"siov_vehicle_trust_summary.csv")
    with open(p,"w",newline="",encoding="utf-8") as f:
        if rows:
            w=csv.DictWriter(f,fieldnames=rows[0].keys())
            w.writeheader(); w.writerows(rows)
    return len(rows)


def run():
    print("="*60)
    print("  SIoV Live Simulation (Fixed - all vehicles tracked)")
    print("="*60)
    if not os.path.exists(SUMO_CFG):
        print(f"ERROR: {SUMO_CFG} not found"); return

    mf=open(os.path.join(OUT_DIR,"siov_messages.csv"),    "w",newline="",encoding="utf-8")
    lf=open(os.path.join(OUT_DIR,"live_vehicle_data.csv"),"w",newline="",encoding="utf-8")
    cf=open(os.path.join(OUT_DIR,"cluster_history.csv"),  "w",newline="",encoding="utf-8")

    mw=csv.DictWriter(mf,fieldnames=["time","sender_id","sender_type","sender_edge",
        "sender_lane","sender_x","sender_y","sender_speed","receiver_id","receiver_edge",
        "msg_type","channel","latency_ms","distance_m","is_correct","trust_score",
        "social_score","reputation","reward","cluster_id","on_trusted_path","is_malicious"])
    mw.writeheader()
    lw=csv.DictWriter(lf,fieldnames=["time","vehicle_id","vtype","x","y","speed",
                                      "edge","lane","trust","cluster_id","is_malicious"])
    lw.writeheader()
    cw=csv.DictWriter(cf,fieldnames=["time","total_clusters","large_clusters","avg_size","max_size"])
    cw.writeheader()

    active_veh={}   # currently in simulation
    all_veh={}      # EVERY vehicle ever seen (permanent)
    trust_hist=defaultdict(list); total_msgs=0

    candidates=[os.path.join(SUMO_HOME,"bin","sumo-gui.exe"),
                r"C:\Program Files\Eclipse\Sumo\bin\sumo-gui.exe",
                r"C:\Sumo\bin\sumo-gui.exe","sumo-gui"]
    sumo_bin=next((c for c in candidates if os.path.exists(c)),"sumo-gui")
    print(f"SUMO binary: {sumo_bin}")

    cmd=[sumo_bin,"-c",SUMO_CFG,"--delay","80","--start","--quit-on-end",
         "--no-warnings","--ignore-route-errors","--time-to-teleport","60",
         "--fcd-output",os.path.join(OUT_DIR,"fcd.xml")]

    print("Launching SUMO GUI...")
    print("Colors: Yellow=car  Orange=truck  Green=motorcycle  Red=ambulance")
    print("Simulation runs automatically. Data saves every 50 steps.")
    print("-"*60)
    traci.start(cmd)
    print("Connected!\n")

    step=0
    try:
        while traci.simulation.getMinExpectedNumber()>0:
            traci.simulationStep()
            t=step
            aids=list(traci.vehicle.getIDList())

            # Register new vehicles into BOTH dicts
            for vid in aids:
                if vid not in all_veh:
                    v=VS(vid)
                    try: v.vtype=traci.vehicle.getTypeID(vid)
                    except: pass
                    if "amb" in vid: v.is_malicious=False
                    all_veh[vid]=v
                    try:
                        if "amb" in vid:     traci.vehicle.setColor(vid,(255,0,0,255))
                        elif "truck" in vid: traci.vehicle.setColor(vid,(255,140,0,255))
                        elif "moto" in vid:  traci.vehicle.setColor(vid,(0,220,0,255))
                        else:                traci.vehicle.setColor(vid,(255,220,0,255))
                    except: pass

            # active_veh = only vehicles currently on road
            active_veh={vid:all_veh[vid] for vid in aids if vid in all_veh}
            if not active_veh: step+=1; continue

            # Read live positions
            for vid in aids:
                if vid not in all_veh: continue
                v=all_veh[vid]
                try:
                    pos=traci.vehicle.getPosition(vid)
                    v.x,v.y=pos[0],pos[1]
                    v.speed=traci.vehicle.getSpeed(vid)
                    v.lane=traci.vehicle.getLaneID(vid)
                    v.edge=traci.vehicle.getRoadID(vid)
                except: pass

            # Live data log
            for vid,v in active_veh.items():
                lw.writerow({"time":t,"vehicle_id":vid,"vtype":v.vtype,
                             "x":round(v.x,2),"y":round(v.y,2),
                             "speed":round(v.speed,2),"edge":v.edge,"lane":v.lane,
                             "trust":v.trust,"cluster_id":v.cluster_id,
                             "is_malicious":int(v.is_malicious)})

            # Clusters every 30 steps
            if t%30==0 and active_veh:
                cls=form_clusters(active_veh)
                sz=[len(m) for m in cls.values()]
                lg=sum(1 for s in sz if s>=3)
                cw.writerow({"time":t,"total_clusters":len(cls),"large_clusters":lg,
                             "avg_size":round(sum(sz)/max(1,len(sz)),2),
                             "max_size":max(sz) if sz else 0})

            # Trusted path every 20 steps
            if t%20==0 and len(active_veh)>1:
                for vid in random.sample(list(active_veh.keys()),min(8,len(active_veh))):
                    all_veh[vid].trusted_path=find_tp(vid,active_veh)

            # V2V Communication
            vl=list(active_veh.values()); random.shuffle(vl)
            for sender in vl:
                nbrs=[(v,sender.dist(v)) for v in vl
                      if v.id!=sender.id and sender.dist(v)<=RANGE_CELL]
                if not nbrs: continue
                for receiver,dist in random.sample(nbrs,min(3,len(nbrs))):
                    mt=(random.choices(MSG_TYPES,weights=[0.05,0.05,0.70,0.10,0.10])[0]
                        if "amb" in sender.id
                        else random.choices(MSG_TYPES,weights=MSG_WEIGHTS)[0])
                    ch=sender.channel(dist,mt); 
                    if ch is None: continue
                    lat=LATENCY[ch]+random.uniform(0,4)
                    ok=random.random()<(0.25 if sender.is_malicious else 0.90)
                    sender.meet(receiver.id); receiver.meet(sender.id)
                    sender.update(ok,ch)
                    sender.sent+=1; receiver.recv+=1
                    sender.total_lat+=lat; sender.lat_count+=1
                    on_tp=int(receiver.id in sender.trusted_path)
                    mw.writerow({"time":t,"sender_id":sender.id,"sender_type":sender.vtype,
                                 "sender_edge":sender.edge,"sender_lane":sender.lane,
                                 "sender_x":round(sender.x,2),"sender_y":round(sender.y,2),
                                 "sender_speed":round(sender.speed,2),
                                 "receiver_id":receiver.id,"receiver_edge":receiver.edge,
                                 "msg_type":mt,"channel":ch,"latency_ms":round(lat,2),
                                 "distance_m":round(dist,2),"is_correct":int(ok),
                                 "trust_score":sender.trust,"social_score":sender.social,
                                 "reputation":sender.reputation,"reward":sender.reward(),
                                 "cluster_id":sender.cluster_id,"on_trusted_path":on_tp,
                                 "is_malicious":int(sender.is_malicious)})
                    total_msgs+=1

            # Trust history
            if t%15==0:
                for v in list(active_veh.values())[:25]:
                    trust_hist[v.id].append({"time":t,"trust":v.trust,
                                             "social":v.social,"reward":v.reward()})

            # Save ALL vehicles every 50 steps
            if t%50==0:
                n=save_summary(all_veh,OUT_DIR)
                mf.flush(); lf.flush(); cf.flush()
                avg_t=sum(v.trust for v in active_veh.values())/len(active_veh)
                avg_l=sum(v.total_lat/max(1,v.lat_count) for v in active_veh.values())/len(active_veh)
                print(f"  t={t:4d} | active={len(active_veh):3d} | "
                      f"total_ever={len(all_veh):3d} | msgs={total_msgs:6d} | "
                      f"avg_trust={avg_t:.3f} | saved={n} vehicles")

            step+=1

    except traci.exceptions.FatalTraCIError:
        print("\nSUMO closed.")
    except KeyboardInterrupt:
        print("\nStopped by user.")
    except Exception as e:
        print(f"\nError: {e}")
        import traceback; traceback.print_exc()
    finally:
        for f in [mf,lf,cf]:
            try: f.close()
            except: pass
        try: traci.close()
        except: pass

    n=save_summary(all_veh,OUT_DIR)
    with open(os.path.join(OUT_DIR,"trust_history.json"),"w",encoding="utf-8") as f:
        json.dump(dict(trust_hist),f)

    print("\n"+"="*60)
    print("DONE")
    print("="*60)
    print(f"  Total messages : {total_msgs:,}")
    print(f"  Total vehicles : {len(all_veh)}")
    for fn in ["siov_messages.csv","siov_vehicle_trust_summary.csv",
               "live_vehicle_data.csv","cluster_history.csv","trust_history.json"]:
        fp=os.path.join(OUT_DIR,fn); sz=os.path.getsize(fp) if os.path.exists(fp) else 0
        print(f"  {fn}: {sz:,} bytes {'OK' if sz>500 else 'EMPTY!'}")
    print("\nNEXT: python scripts/step3_ml_trust.py")


if __name__=="__main__":
    run()
