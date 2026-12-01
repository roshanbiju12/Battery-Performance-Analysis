
# ============================================================
# LITHIUM-ION BATTERY PERFORMANCE AND DEGRADATION ANALYSIS
# NASA Battery Aging Dataset - Battery B0005
# ============================================================


# 1. IMPORT LIBRARIES
# ============================================================

import os
import scipy.io
import pandas as pd
import matplotlib

# Use a non-interactive backend to save graphs without opening windows
matplotlib.use("Agg")

import matplotlib.pyplot as plt


# 2. PROJECT AND DATASET PATHS
# ============================================================

project_path = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

dataset_path = os.path.join(
    project_path, "dataset", "NASA_Battery_Data"
)

graphs_dir = os.path.join(project_path, "graphs")

os.makedirs(graphs_dir, exist_ok=True)


# 3. LOAD NASA BATTERY DATASET
# ============================================================

if not os.path.exists(dataset_path):
    raise FileNotFoundError(
        f"Dataset folder not found: {dataset_path}"
    )

print("Available dataset files:")

for file in os.listdir(dataset_path):
    print(file)

battery_file = os.path.join(dataset_path, "B0005.mat")

battery_data = scipy.io.loadmat(battery_file)

print("\nDataset loaded successfully!")

battery = battery_data["B0005"]

print("\nBattery data type:", type(battery))
print("Battery data shape:", battery.shape)
print("Battery structure:", battery.dtype)


# 4. EXTRACT AND CLASSIFY BATTERY CYCLES
# ============================================================

cycles = battery["cycle"][0, 0]

charge_count = 0
discharge_count = 0
impedance_count = 0

discharge_cycles = []

for i in range(cycles.size):

    cycle = cycles[0, i]

    cycle_type = cycle["type"].item()

    if cycle_type == "charge":
        charge_count += 1

    elif cycle_type == "discharge":
        discharge_count += 1
        discharge_cycles.append(cycle)

    elif cycle_type == "impedance":
        impedance_count += 1


print("\nCYCLE ANALYSIS")
print("----------------------------")
print("Total cycles:", cycles.size)
print("Charge cycles:", charge_count)
print("Discharge cycles:", discharge_count)
print("Impedance cycles:", impedance_count)


# 5. EXTRACT DISCHARGE CAPACITY
# ============================================================

capacity_data = []

for i, cycle in enumerate(discharge_cycles):

    measurement_data = cycle["data"][0, 0]

    capacity = measurement_data["Capacity"].item()

    capacity_data.append({
        "Cycle": i + 1,
        "Capacity (Ah)": capacity
    })


capacity_df = pd.DataFrame(capacity_data)

initial_capacity = capacity_df["Capacity (Ah)"].iloc[0]
final_capacity = capacity_df["Capacity (Ah)"].iloc[-1]

print("\nCAPACITY ANALYSIS")
print("----------------------------")

print("\nFirst 10 discharge capacity measurements:")
print(capacity_df.head(10))

print("\nTotal discharge measurements:", len(capacity_df))

print(f"Initial capacity: {initial_capacity:.4f} Ah")
print(f"Final capacity: {final_capacity:.4f} Ah")


# ============================================================
# 5A. CALCULATE DISCHARGE ENERGY
# ============================================================

from scipy.integrate import trapezoid

energy_data = []

for i, cycle in enumerate(discharge_cycles):

    measurement = cycle["data"][0, 0]

    voltage_values = measurement["Voltage_measured"].flatten()
    current_values = measurement["Current_measured"].flatten()
    time_values = measurement["Time"].flatten()

    # Select actual discharge measurements
    discharge_mask = current_values < 0

    discharge_voltage = voltage_values[discharge_mask]
    discharge_current = abs(current_values[discharge_mask])
    discharge_time = time_values[discharge_mask]

    # Calculate instantaneous electrical power
    power = discharge_voltage * discharge_current

    # Integrate power over time to obtain energy in Wh
    energy_wh = trapezoid(
        power,
        discharge_time
    ) / 3600

    energy_data.append(energy_wh)


# Add energy values to the capacity DataFrame
capacity_df["Energy (Wh)"] = energy_data

print("\nDISCHARGE ENERGY ANALYSIS")
print("----------------------------")

print(capacity_df[
    ["Cycle", "Capacity (Ah)", "Energy (Wh)"]
].head(10))

print(
    f"\nInitial discharge energy: "
    f"{energy_data[0]:.4f} Wh"
)

print(
    f"Final discharge energy: "
    f"{energy_data[-1]:.4f} Wh"
)


# ============================================================
# DISCHARGE ENERGY DEGRADATION GRAPH
# ============================================================

# Calculate energy retention
initial_energy = capacity_df["Energy (Wh)"].iloc[0]

capacity_df["Energy Retention (%)"] = (
    capacity_df["Energy (Wh)"] / initial_energy
) * 100

final_energy_retention = capacity_df["Energy Retention (%)"].iloc[-1]

energy_loss = 100 - final_energy_retention

print("\nENERGY RETENTION ANALYSIS")
print("----------------------------")
print(f"Initial energy retention: 100.00%")
print(f"Final energy retention: {final_energy_retention:.2f}%")
print(f"Energy loss: {energy_loss:.2f}%")


# Plot energy degradation
plt.figure(figsize=(10, 6))

plt.plot(
    capacity_df["Cycle"],
    capacity_df["Energy (Wh)"],
    marker="o",
    markersize=3,
    linewidth=1.5
)

plt.xlabel("Discharge Cycle")
plt.ylabel("Energy (Wh)")
plt.title("Energy Degradation of NASA Battery B0005")

plt.grid(True)
plt.tight_layout()

energy_graph = os.path.join(
    graphs_dir, "B0005_Energy_Degradation.png"
)

plt.savefig(energy_graph, dpi=300)
plt.close()

print("\nEnergy degradation graph saved:")
print(energy_graph)

# 6. CALCULATE STATE OF HEALTH (SoH)
# ============================================================

capacity_df["SoH (%)"] = (
    capacity_df["Capacity (Ah)"] / initial_capacity
) * 100

final_soh = capacity_df["SoH (%)"].iloc[-1]

capacity_loss = 100 - final_soh

print("\nBATTERY HEALTH ANALYSIS")
print("----------------------------")

print("Initial SoH: 100.00%")
print(f"Final SoH: {final_soh:.2f}%")
print(f"Capacity loss: {capacity_loss:.2f}%")


# 7. PLOT CAPACITY DEGRADATION
# ============================================================

plt.figure(figsize=(10, 6))

plt.plot(
    capacity_df["Cycle"],
    capacity_df["Capacity (Ah)"],
    marker="o",
    markersize=3,
    linewidth=1.5
)

plt.xlabel("Discharge Cycle")
plt.ylabel("Capacity (Ah)")
plt.title("Capacity Degradation of NASA Battery B0005")

plt.grid(True)
plt.tight_layout()

capacity_graph = os.path.join(
    graphs_dir, "B0005_Capacity_Degradation.png"
)

plt.savefig(capacity_graph, dpi=300)
plt.close()

print("\nCapacity degradation graph saved:")
print(capacity_graph)


# 8. EXTRACT FIRST DISCHARGE CYCLE MEASUREMENTS
# ============================================================

first_discharge = discharge_cycles[0]

measurement_data = first_discharge["data"][0, 0]

voltage = measurement_data["Voltage_measured"].flatten()

current = measurement_data["Current_measured"].flatten()

temperature = measurement_data["Temperature_measured"].flatten()

time = measurement_data["Time"].flatten()


# 9. PLOT VOLTAGE, CURRENT AND TEMPERATURE
# ============================================================

fig, (ax1, ax2, ax3) = plt.subplots(
    3, 1,
    figsize=(11, 9),
    sharex=True
)


# Voltage plot

ax1.plot(
    time,
    voltage,
    color="blue",
    linewidth=1.5
)

ax1.set_ylabel("Voltage (V)")
ax1.set_title(
    "NASA Battery B0005 - First Discharge Cycle"
)

ax1.grid(True)


# Current plot

ax2.plot(
    time,
    current,
    color="green",
    linewidth=1.5
)

ax2.set_ylabel("Current (A)")
ax2.grid(True)


# Temperature plot

ax3.plot(
    time,
    temperature,
    color="red",
    linewidth=1.5
)

ax3.set_xlabel("Time (seconds)")
ax3.set_ylabel("Temperature (°C)")
ax3.grid(True)


plt.tight_layout()

discharge_graph = os.path.join(
    graphs_dir, "B0005_Discharge_Analysis.png"
)

plt.savefig(discharge_graph, dpi=300)
plt.close(fig)

print("\nVoltage, current and temperature graph saved:")
print(discharge_graph)


# 10. PRINT DISCHARGE MEASUREMENT STATISTICS
# ============================================================

print("\nFIRST DISCHARGE CYCLE STATISTICS")
print("----------------------------")

print(f"Minimum voltage: {voltage.min():.3f} V")
print(f"Maximum voltage: {voltage.max():.3f} V")

print(f"Minimum current: {current.min():.3f} A")
print(f"Maximum current: {current.max():.3f} A")

print(f"Minimum temperature: {temperature.min():.2f} °C")
print(f"Maximum temperature: {temperature.max():.2f} °C")


# 11. FINAL PROJECT SUMMARY
# ============================================================

print("\n========================================")
print("BATTERY ANALYSIS COMPLETED SUCCESSFULLY")
print("========================================")

print("Battery analysed: B0005")
print("Total discharge cycles:", len(discharge_cycles))

print(f"Initial capacity: {initial_capacity:.4f} Ah")
print(f"Final capacity: {final_capacity:.4f} Ah")

print(f"Final State of Health: {final_soh:.2f}%")
print(f"Capacity loss: {capacity_loss:.2f}%")

print("\nAll graphs saved in:")
print(graphs_dir)

print("\n========================================")
