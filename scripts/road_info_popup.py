import tkinter as tk
from tkinter import ttk, messagebox
from pathlib import Path
import sumolib

PROJECT_DIR = Path(__file__).resolve().parent.parent
NET_FILE = PROJECT_DIR / "data" / "area.net.xml"

net = sumolib.net.readNet(str(NET_FILE))

def show_info(edge_id):
    edge_id = edge_id.strip()

    if not edge_id:
        messagebox.showwarning("Missing ID", "Please enter or copy an Edge ID.")
        return

    try:
        edge = net.getEdge(edge_id)

        road_name = edge.getName().strip() or "Unnamed Road"
        lanes = ", ".join(lane.getID() for lane in edge.getLanes())

        road_name_value.config(text=road_name)
        edge_id_value.config(text=edge.getID())
        lane_id_value.config(text=lanes)
        road_type_value.config(text=edge.getType())

    except KeyError:
        messagebox.showerror("Not found", f"Edge ID not found:\n{edge_id}")

def read_clipboard():
    try:
        edge_id = root.clipboard_get().strip()
        edge_entry.delete(0, tk.END)
        edge_entry.insert(0, edge_id)
        show_info(edge_id)
    except tk.TclError:
        messagebox.showwarning(
            "Clipboard empty",
            "Copy an Edge ID from SUMO first."
        )

root = tk.Tk()
root.title("SIoV - Road Information")
root.geometry("540x370")
root.resizable(False, False)

title = ttk.Label(
    root,
    text="SIoV Road Information Viewer",
    font=("Arial", 16, "bold")
)
title.pack(pady=15)

input_frame = ttk.Frame(root, padding=10)
input_frame.pack(fill="x")

ttk.Label(input_frame, text="Enter Edge ID:").pack(anchor="w")

edge_entry = ttk.Entry(input_frame, font=("Arial", 11))
edge_entry.pack(fill="x", pady=6)

button_frame = ttk.Frame(root)
button_frame.pack(pady=8)

ttk.Button(
    button_frame,
    text="Show Information",
    command=lambda: show_info(edge_entry.get())
).pack(side="left", padx=5)

ttk.Button(
    button_frame,
    text="Read Clipboard",
    command=read_clipboard
).pack(side="left", padx=5)

details = ttk.LabelFrame(root, text="Road Details", padding=15)
details.pack(fill="both", expand=True, padx=15, pady=10)

def add_row(label, row):
    ttk.Label(
        details, text=label, font=("Arial", 10, "bold")
    ).grid(row=row, column=0, sticky="w", pady=9)

    value = ttk.Label(
        details, text="Not selected",
        font=("Arial", 10), wraplength=340
    )
    value.grid(row=row, column=1, sticky="w", padx=15, pady=9)
    return value

road_name_value = add_row("Road Name:", 0)
edge_id_value = add_row("Edge ID:", 1)
lane_id_value = add_row("Lane ID:", 2)
road_type_value = add_row("Road Type:", 3)

ttk.Label(
    root,
    text="Select a road in SUMO, copy its Edge ID, then click Read Clipboard.",
    font=("Arial", 9)
).pack(pady=5)

root.mainloop()
