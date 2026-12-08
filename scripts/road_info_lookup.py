import sumolib

NET_FILE = "data/area.net.xml"

net = sumolib.net.readNet(NET_FILE)

def get_road_info(edge_id):
    try:
        edge = net.getEdge(edge_id)

        road_name = edge.getName().strip()

        if not road_name:
            road_name = "Unnamed Road"

        return {
            "Road Name": road_name,
            "Edge ID": edge.getID(),
            "Road Type": edge.getType(),
            "Lane IDs": [
                lane.getID()
                for lane in edge.getLanes()
            ]
        }

    except KeyError:
        return None


if __name__ == "__main__":
    edge_id = input("Enter Edge ID: ")

    info = get_road_info(edge_id)

    if info:
        for key, value in info.items():
            print(f"{key}: {value}")
    else:
        print("Edge ID not found.")