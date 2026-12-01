
# ============================================================
# MULTI-BATTERY PERFORMANCE COMPARISON
# NASA Lithium-Ion Battery Aging Dataset
# ============================================================

import os
import scipy.io
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from scipy.integrate import trapezoid


# 1. PROJECT PATHS
# ============================================================

project_path = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

dataset_path = os.path.join(
    project_path, "dataset", "NASA_Battery_Data"
)

graphs_dir = os.path.join(project_path, "graphs")
reports_dir = os.path.join(project_path, "reports")

os.makedirs(graphs_dir, exist_ok=True)
os.makedirs(reports_dir, exist_ok=True)


# 2. BATTERY FILES
# ============================================================

battery_files = [
    "B0005.mat",
    "B0006.mat",
    "B0007.mat",
    "B0018.mat"
]

all_battery_data = []


# 3. PROCESS EACH BATTERY
# ============================================================

for battery_file in battery_files:

    battery_name = battery_file.replace(".mat", "")

    print("\nProcessing:", battery_name)

    file_path = os.path.join(dataset_path, battery_file)

    if not os.path.exists(file_path):
        print("File not found:", battery_file)
        continue

    data = scipy.io.loadmat(file_path)

    battery = data[battery_name]

    cycles = battery["cycle"][0, 0]

    discharge_number = 0

    for i in range(cycles.size):

        cycle = cycles[0, i]

        cycle_type = cycle["type"].item()

        if cycle_type != "discharge":
            continue

        discharge_number += 1

        measurement = cycle["data"][0, 0]

        # Extract capacity
        capacity = float(
            measurement["Capacity"].item()
        )

        # Extract electrical measurements
        voltage = measurement[
            "Voltage_measured"
        ].flatten()

        current = measurement[
            "Current_measured"
        ].flatten()

        time = measurement["Time"].flatten()

        # Select discharge measurements
        discharge_mask = current < 0

        discharge_voltage = voltage[discharge_mask]
        discharge_current = abs(current[discharge_mask])
        discharge_time = time[discharge_mask]

        # Calculate discharge energy
        power = discharge_voltage * discharge_current

        energy = trapezoid(
            power,
            x=discharge_time
        ) / 3600

        # Store results
        all_battery_data.append({
            "Battery": battery_name,
            "Cycle": discharge_number,
            "Capacity (Ah)": capacity,
            "Energy (Wh)": energy
        })

    print(
        "Discharge cycles processed:",
        discharge_number
    )


# 4. CREATE COMBINED DATAFRAME
# ============================================================

comparison_df = pd.DataFrame(all_battery_data)

if comparison_df.empty:
    raise ValueError("No discharge data was extracted.")

print("\nMULTI-BATTERY DATA")
print("----------------------------")

print(comparison_df.head(10))


# 5. CALCULATE SoH AND ENERGY RETENTION
# ============================================================

for battery_name in comparison_df["Battery"].unique():

    mask = comparison_df["Battery"] == battery_name

    initial_capacity = comparison_df.loc[
        mask, "Capacity (Ah)"
    ].iloc[0]

    initial_energy = comparison_df.loc[
        mask, "Energy (Wh)"
    ].iloc[0]

    comparison_df.loc[mask, "SoH (%)"] = (
        comparison_df.loc[mask, "Capacity (Ah)"]
        / initial_capacity
    ) * 100

    comparison_df.loc[
        mask, "Energy Retention (%)"
    ] = (
        comparison_df.loc[mask, "Energy (Wh)"]
        / initial_energy
    ) * 100


# 6. CREATE BATTERY SUMMARY
# ============================================================

summary_data = []

for battery_name in comparison_df["Battery"].unique():

    battery_df = comparison_df[
        comparison_df["Battery"] == battery_name
    ]

    initial_capacity = battery_df[
        "Capacity (Ah)"
    ].iloc[0]

    final_capacity = battery_df[
        "Capacity (Ah)"
    ].iloc[-1]

    initial_energy = battery_df[
        "Energy (Wh)"
    ].iloc[0]

    final_energy = battery_df[
        "Energy (Wh)"
    ].iloc[-1]

    final_soh = (
        final_capacity / initial_capacity
    ) * 100

    energy_retention = (
        final_energy / initial_energy
    ) * 100

    summary_data.append({

        "Battery": battery_name,

        "Discharge Cycles": len(battery_df),

        "Initial Capacity (Ah)": initial_capacity,

        "Final Capacity (Ah)": final_capacity,

        "Final SoH (%)": final_soh,

        "Capacity Loss (%)": 100 - final_soh,

        "Initial Energy (Wh)": initial_energy,

        "Final Energy (Wh)": final_energy,

        "Energy Loss (%)": 100 - energy_retention

    })


summary_df = pd.DataFrame(summary_data)

print("\nBATTERY COMPARISON SUMMARY")
print("----------------------------")

print(summary_df.round(3).to_string(index=False))


# 7. CAPACITY COMPARISON GRAPH
# ============================================================

plt.figure(figsize=(11, 6))

for battery_name, group in comparison_df.groupby("Battery"):

    plt.plot(
        group["Cycle"],
        group["Capacity (Ah)"],
        marker="o",
        markersize=2,
        linewidth=1.2,
        label=battery_name
    )

plt.xlabel("Discharge Cycle")
plt.ylabel("Capacity (Ah)")
plt.title("Capacity Degradation Comparison - NASA Batteries")

plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    os.path.join(
        graphs_dir,
        "Multi_Battery_Capacity_Comparison.png"
    ),
    dpi=300
)

plt.close()


# 8. ENERGY COMPARISON GRAPH
# ============================================================

plt.figure(figsize=(11, 6))

for battery_name, group in comparison_df.groupby("Battery"):

    plt.plot(
        group["Cycle"],
        group["Energy (Wh)"],
        marker="o",
        markersize=2,
        linewidth=1.2,
        label=battery_name
    )

plt.xlabel("Discharge Cycle")
plt.ylabel("Energy (Wh)")
plt.title("Energy Degradation Comparison - NASA Batteries")

plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    os.path.join(
        graphs_dir,
        "Multi_Battery_Energy_Comparison.png"
    ),
    dpi=300
)

plt.close()


# 9. SAVE RESULTS
# ============================================================

comparison_df.to_csv(
    os.path.join(
        reports_dir,
        "Multi_Battery_Comparison_Data.csv"
    ),
    index=False
)

summary_df.to_csv(
    os.path.join(
        reports_dir,
        "Multi_Battery_Summary.csv"
    ),
    index=False
)


# 10. FINAL OUTPUT
# ============================================================

print("\n========================================")
print("MULTI-BATTERY ANALYSIS COMPLETED")
print("========================================")

print("\nBatteries analysed:")
print(comparison_df["Battery"].unique())

print("\nResults saved in:", reports_dir)
print("Graphs saved in:", graphs_dir)

# ============================================================
# 11. NORMALISED BATTERY HEALTH COMPARISON
# ============================================================

plt.figure(figsize=(11, 6))

for battery_name, group in comparison_df.groupby("Battery"):

    plt.plot(
        group["Cycle"],
        group["SoH (%)"],
        linewidth=1.8,
        label=battery_name
    )

plt.xlabel("Discharge Cycle")
plt.ylabel("State of Health (%)")

plt.title(
    "State of Health Comparison - NASA Batteries"
)

plt.legend()
plt.grid(True)
plt.tight_layout()

soh_graph = os.path.join(
    graphs_dir,
    "Multi_Battery_SoH_Comparison.png"
)

plt.savefig(soh_graph, dpi=300)
plt.close()

print("\nSoH comparison graph saved:")
print(soh_graph)


# ============================================================
# 12. NORMALISED ENERGY RETENTION COMPARISON
# ============================================================

plt.figure(figsize=(11, 6))

for battery_name, group in comparison_df.groupby("Battery"):

    plt.plot(
        group["Cycle"],
        group["Energy Retention (%)"],
        linewidth=1.8,
        label=battery_name
    )

plt.xlabel("Discharge Cycle")
plt.ylabel("Energy Retention (%)")

plt.title(
    "Energy Retention Comparison - NASA Batteries"
)

plt.legend()
plt.grid(True)
plt.tight_layout()

retention_graph = os.path.join(
    graphs_dir,
    "Multi_Battery_Energy_Retention.png"
)

plt.savefig(retention_graph, dpi=300)
plt.close()

print("\nEnergy retention comparison graph saved:")
print(retention_graph)
