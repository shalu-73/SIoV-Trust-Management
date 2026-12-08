import xml.etree.ElementTree as ET
import random
from pathlib import Path

random.seed(42)

DATA = Path("data")

existing_file = DATA / "routes_enhanced_305_backup.rou.xml"
original_file = DATA / "routes.rou.xml"
output_file = DATA / "routes_enhanced_500.xml"

# Load existing enhanced routes
tree = ET.parse(existing_file)
root = tree.getroot()

# Load original valid route templates
original_root = ET.parse(original_file).getroot()

templates = []

for vehicle in original_root.findall("vehicle"):
    route = vehicle.find("route")

    if route is not None and route.get("edges"):
        templates.append(route.get("edges"))

if not templates:
    raise RuntimeError("No valid route templates found.")

# Additional vehicles to generate
additional = {
    "car": 160,
    "truck": 10,
    "motorcycle": 20,
    "ambulance": 5
}

existing_ids = {
    vehicle.get("id")
    for vehicle in root.findall("vehicle")
}

added = 0

for vehicle_type, count in additional.items():

    for i in range(count):

        vehicle_id = f"extra_{vehicle_type}_{i}"

        if vehicle_id in existing_ids:
            raise RuntimeError(f"Duplicate ID: {vehicle_id}")

        edges = random.choice(templates)

        vehicle = ET.SubElement(
            root,
            "vehicle",
            {
                "id": vehicle_id,
                "type": vehicle_type,
                "depart": str(random.randint(300, 499))
            }
        )

        ET.SubElement(vehicle, "route", {"edges": edges})

        existing_ids.add(vehicle_id)
        added += 1

# Sort vehicles by departure time
vehicles = root.findall("vehicle")

vehicles.sort(
    key=lambda v: float(v.get("depart", 0))
)

# Remove existing vehicle elements
for vehicle in vehicles:
    root.remove(vehicle)

# Re-add vehicles in departure-time order
for vehicle in vehicles:
    root.append(vehicle)

# Save separately
tree.write(
    output_file,
    encoding="utf-8",
    xml_declaration=True
)

# Verify output
check_root = ET.parse(output_file).getroot()
vehicles = check_root.findall("vehicle")

print("Additional vehicles:", added)
print("Total vehicles:", len(vehicles))
print("Output:", output_file)
