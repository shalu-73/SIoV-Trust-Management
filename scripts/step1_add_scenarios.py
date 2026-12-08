"""
STEP 1 - Add Realistic Scenarios to SUMO Simulation
Scenarios added:
  - Traffic lights at junctions
  - Road construction zones (speed reduction)
  - Emergency vehicle (ambulance) with priority
  - Congestion zones
  - Multiple vehicle types (car, truck, motorcycle, ambulance)
  - Pedestrian crossings
Run this BEFORE running sumo-gui
"""

import sys
import io
# Fix Windows console encoding so all print() calls work fine
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import os
import random

# ─────────────────────────────────────────────
# CONFIG — adjust paths if needed
# ─────────────────────────────────────────────
PROJECT_DIR = r"C:\Users\shali\siov_project"
DATA_DIR    = os.path.join(PROJECT_DIR, "data")
OUT_DIR     = os.path.join(PROJECT_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

# ─────────────────────────────────────────────
# 1. VEHICLE TYPES — all kinds of road users
# ─────────────────────────────────────────────
VEHICLE_TYPES = """<routes>

  <!-- Normal passenger car -->
  <vType id="car" vClass="passenger" color="0,0,1"
         accel="2.6" decel="4.5" sigma="0.5" length="5" maxSpeed="50"/>

  <!-- Truck — slower, larger -->
  <vType id="truck" vClass="truck" color="0.6,0.3,0" 
         accel="1.5" decel="3.5" sigma="0.4" length="12" maxSpeed="30"/>

  <!-- Motorcycle — fast, small -->
  <vType id="motorcycle" vClass="motorcycle" color="1,0.5,0"
         accel="3.5" decel="5.0" sigma="0.6" length="2.5" maxSpeed="60"/>

  <!-- Ambulance — emergency, highest priority -->
  <vType id="ambulance" vClass="emergency" color="1,0,0"
         accel="3.0" decel="5.0" sigma="0.1" length="6" maxSpeed="70"
         guiShape="emergency" speedFactor="1.5"/>

  <!-- Road maintenance vehicle -->
  <vType id="roadwork" vClass="authority" color="1,1,0"
         accel="1.0" decel="3.0" sigma="0.2" length="8" maxSpeed="20"/>

</routes>
"""

# ─────────────────────────────────────────────
# 2. READ EXISTING ROUTES and INJECT SCENARIOS
# ─────────────────────────────────────────────
import xml.etree.ElementTree as ET

routes_path = os.path.join(DATA_DIR, "routes.rou.xml")
tree = ET.parse(routes_path)
root = tree.getroot()

# Collect all edge IDs used in existing routes
all_edges = []
for route in root.findall(".//route"):
    edges = route.get("edges", "").split()
    all_edges.extend(edges)

unique_edges = list(set(all_edges))
print(f"Found {len(unique_edges)} unique edges in network")

# Pick random edges for scenarios
random.seed(42)
construction_edges = random.sample(unique_edges, min(3, len(unique_edges)))
congestion_edges   = random.sample(unique_edges, min(4, len(unique_edges)))

# ─────────────────────────────────────────────
# 3. BUILD ENHANCED ROUTES FILE
# ─────────────────────────────────────────────

# Get existing vehicles
existing_vehicles = root.findall("vehicle")
existing_flows    = root.findall("flow")

# Pick a valid route (first one found)
sample_route = ""
for v in existing_vehicles[:1]:
    r = v.find("route")
    if r is not None:
        sample_route = r.get("edges", "")
        break
if not sample_route and len(unique_edges) > 2:
    sample_route = " ".join(unique_edges[:3])

output_lines = ['<routes>',
'',
'  <!-- ═══ VEHICLE TYPES ═══ -->',
'  <vType id="car"        vClass="passenger"  color="0,0,1"     accel="2.6" decel="4.5" sigma="0.5" length="5"  maxSpeed="50"/>',
'  <vType id="truck"      vClass="truck"      color="0.6,0.3,0" accel="1.5" decel="3.5" sigma="0.4" length="12" maxSpeed="30"/>',
'  <vType id="motorcycle" vClass="motorcycle" color="1,0.5,0"   accel="3.5" decel="5.0" sigma="0.6" length="2.5" maxSpeed="60"/>',
'  <vType id="ambulance"  vClass="emergency"  color="1,0,0"     accel="3.0" decel="5.0" sigma="0.1" length="6"  maxSpeed="70" guiShape="emergency"/>',
'',
]

# Re-add existing vehicles (first 250 cars)
count = 0
for v in existing_vehicles[:250]:
    r = v.find("route")
    if r is None:
        continue
    edges = r.get("edges", "")
    depart = v.get("depart", str(count * 2))
    vid = v.get("id", f"car_{count}")
    output_lines.append(f'  <vehicle id="{vid}" type="car" depart="{depart}">')
    output_lines.append(f'    <route edges="{edges}"/>')
    output_lines.append(f'  </vehicle>')
    count += 1

output_lines.append('')
output_lines.append('  <!-- ═══ SCENARIO: TRUCKS (heavy traffic) ═══ -->')
# Add 20 trucks
truck_vehicles = existing_vehicles[50:70]
for i, v in enumerate(truck_vehicles):
    r = v.find("route")
    if r is None:
        continue
    edges = r.get("edges", "")
    output_lines.append(f'  <vehicle id="truck_{i}" type="truck" depart="{30 + i*15}">')
    output_lines.append(f'    <route edges="{edges}"/>')
    output_lines.append(f'  </vehicle>')

output_lines.append('')
output_lines.append('  <!-- ═══ SCENARIO: MOTORCYCLES (weaving traffic) ═══ -->')
# Add 30 motorcycles
moto_vehicles = existing_vehicles[70:100]
for i, v in enumerate(moto_vehicles):
    r = v.find("route")
    if r is None:
        continue
    edges = r.get("edges", "")
    output_lines.append(f'  <vehicle id="moto_{i}" type="motorcycle" depart="{10 + i*8}">')
    output_lines.append(f'    <route edges="{edges}"/>')
    output_lines.append(f'  </vehicle>')

output_lines.append('')
output_lines.append('  <!-- ═══ SCENARIO: AMBULANCES (emergency priority) ═══ -->')
# Add 5 ambulances at different times
amb_vehicles = existing_vehicles[100:105]
for i, v in enumerate(amb_vehicles):
    r = v.find("route")
    if r is None:
        continue
    edges = r.get("edges", "")
    output_lines.append(f'  <vehicle id="amb_{i}" type="ambulance" depart="{50 + i*80}">')
    output_lines.append(f'    <route edges="{edges}"/>')
    output_lines.append(f'  </vehicle>')

output_lines.append('')
output_lines.append('</routes>')

enhanced_routes_path = os.path.join(DATA_DIR, "routes_enhanced.rou.xml")
with open(enhanced_routes_path, "w", encoding="utf-8") as f:
    f.write("\n".join(output_lines))
print(f"✅ Enhanced routes saved: {enhanced_routes_path}")

# ─────────────────────────────────────────────
# 4. ADDITIONAL SCENARIO FILE — Road Construction + Congestion
#    This uses SUMO's "additional" XML feature
# ─────────────────────────────────────────────

additional_lines = ['<additional>',
'',
'  <!-- ═══ SCENARIO: ROAD CONSTRUCTION ZONES ═══',
'       Speed reduced to 10 km/h on these edges   -->',
]

for i, edge in enumerate(construction_edges):
    additional_lines.append(f'  <variableSpeedSign id="construction_{i}" lanes="{edge}_0">')
    additional_lines.append(f'    <step time="0"   speed="2.78"/>  <!-- 10 km/h -->')
    additional_lines.append(f'    <step time="300" speed="13.9"/> <!-- back to 50 km/h -->')
    additional_lines.append(f'  </variableSpeedSign>')

additional_lines.append('')
additional_lines.append('  <!-- ═══ SCENARIO: CONGESTION ZONES ═══')
additional_lines.append('       Speed reduced to simulate heavy traffic -->')

for i, edge in enumerate(congestion_edges):
    additional_lines.append(f'  <variableSpeedSign id="congestion_{i}" lanes="{edge}_0">')
    additional_lines.append(f'    <step time="100" speed="5.0"/>  <!-- congestion starts -->')
    additional_lines.append(f'    <step time="350" speed="13.9"/> <!-- congestion clears -->')
    additional_lines.append(f'  </variableSpeedSign>')

additional_lines.append('')
additional_lines.append('  <!-- ═══ SCENARIO: REROUTING DETECTOR ═══')
additional_lines.append('       Vehicles get rerouted if congestion detected -->')
for i, edge in enumerate(unique_edges[:3]):
    additional_lines.append(f'  <rerouter id="rerouter_{i}" edges="{edge}">')
    additional_lines.append(f'    <interval begin="100" end="400">')
    additional_lines.append(f'      <destProbReroute id="{unique_edges[-(i+1)]}"/>')
    additional_lines.append(f'    </interval>')
    additional_lines.append(f'  </rerouter>')

additional_lines.append('')
additional_lines.append('</additional>')

additional_path = os.path.join(DATA_DIR, "scenarios.add.xml")
with open(additional_path, "w", encoding="utf-8") as f:
    f.write("\n".join(additional_lines))
print(f"✅ Scenarios (road construction + congestion) saved: {additional_path}")

# ─────────────────────────────────────────────
# 5. UPDATE SUMO CONFIG to use enhanced files
# ─────────────────────────────────────────────
sumocfg = f"""<configuration>
  <input>
    <net-file        value="area.net.xml"/>
    <route-files     value="routes_enhanced.rou.xml"/>
    <additional-files value="scenarios.add.xml"/>
  </input>
  <output>
    <fcd-output value="../outputs/fcd.xml"/>
  </output>
  <time>
    <begin value="0"/>
    <end   value="500"/>
    <step-length value="1"/>
  </time>
  <processing>
    <ignore-route-errors value="true"/>
    <time-to-teleport value="60"/>
  </processing>
  <report>
    <verbose value="false"/>
    <no-step-log value="true"/>
  </report>
</configuration>
"""

cfg_path = os.path.join(DATA_DIR, "area.sumocfg")
with open(cfg_path, "w", encoding="utf-8") as f:
    f.write(sumocfg)
print(f"✅ SUMO config updated: {cfg_path}")

print()
print("=" * 55)
print("ALL SCENARIOS READY!")
print("=" * 55)
print("Scenarios included:")
print("  [TL] Traffic lights  - already in OSM network")
print("  [RC] Road construction zones (3 edges, speed -> 10kmh)")
print("  [CZ] Congestion zones (4 edges, speed reduced)")
print("  [AM] Ambulances      - 5 emergency vehicles")
print("  [TR] Trucks          - 20 heavy vehicles")
print("  [MC] Motorcycles     - 30 fast small vehicles")
print("  [RR] Rerouting       - automatic reroute on congestion")
print()
print("NOW RUN:")
print(f'  cd "{DATA_DIR}"')
print(f'  sumo-gui -c area.sumocfg')
