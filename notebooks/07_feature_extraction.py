
import os
import numpy as np
import pandas as pd
from scipy.io import loadmat

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

project_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

dataset_path = os.path.join(
    project_path, "dataset", "NASA_Battery_Data", "B0005.mat"
)

reports_dir = os.path.join(project_path, "reports")
os.makedirs(reports_dir, exist_ok=True)

# --------------------------------------------------
# 2. LOAD BATTERY DATA
# --------------------------------------------------

battery_data = loadmat(dataset_path)

battery = battery_data["B0005"]
cycles = battery["cycle"][0, 0]

print("Battery B0005 loaded successfully.")
print("Total recorded cycles:", cycles.size)

# --------------------------------------------------
# 3. EXTRACT DISCHARGE CYCLE FEATURES
# --------------------------------------------------

features = []
discharge_cycle_number = 0

for i in range(cycles.size):

    cycle = cycles[0, i]

    cycle_type = str(cycle["type"][0]).strip().lower()

    # Only process discharge cycles
    if cycle_type != "discharge":
        continue

    discharge_cycle_number += 1

    measurement_data = cycle["data"][0, 0]

    # Extract measurement arrays
    voltage = np.asarray(
        measurement_data["Voltage_measured"]
    ).flatten()

    current = np.asarray(
        measurement_data["Current_measured"]
    ).flatten()

    temperature = np.asarray(
        measurement_data["Temperature_measured"]
    ).flatten()

    time = np.asarray(
        measurement_data["Time"]
    ).flatten()

    capacity = float(
        np.asarray(
            measurement_data["Capacity"]
        ).squeeze()
    )

    # --------------------------------------------------
    # 4. CALCULATE FEATURES
    # --------------------------------------------------

    # Voltage features
    mean_voltage = np.mean(voltage)
    min_voltage = np.min(voltage)
    max_voltage = np.max(voltage)
    std_voltage = np.std(voltage)

    # Temperature features
    mean_temperature = np.mean(temperature)
    max_temperature = np.max(temperature)
    std_temperature = np.std(temperature)

    # Current features
    mean_current = np.mean(np.abs(current))
    max_current = np.max(np.abs(current))

    # Discharge duration in hours
    duration_seconds = time[-1] - time[0]
    duration_hours = duration_seconds / 3600

    # Discharge energy in Wh
    power = np.abs(voltage * current)
    energy_wh = np.trapezoid(power, time) / 3600

    # Store extracted features
    features.append({
        "Cycle": discharge_cycle_number,
        "Mean_Voltage": mean_voltage,
        "Min_Voltage": min_voltage,
        "Max_Voltage": max_voltage,
        "Std_Voltage": std_voltage,
        "Mean_Temperature": mean_temperature,
        "Max_Temperature": max_temperature,
        "Std_Temperature": std_temperature,
        "Mean_Current": mean_current,
        "Max_Current": max_current,
        "Duration_Hours": duration_hours,
        "Energy_Wh": energy_wh,
        "Capacity_Ah": capacity
    })

# --------------------------------------------------
# 5. CREATE DATAFRAME
# --------------------------------------------------

df = pd.DataFrame(features)

# Calculate SoH
initial_capacity = df["Capacity_Ah"].iloc[0]

df["SoH_Percent"] = (
    df["Capacity_Ah"] / initial_capacity
) * 100

# --------------------------------------------------
# 6. SAVE FEATURE DATASET
# --------------------------------------------------

output_path = os.path.join(
    reports_dir, "B0005_Feature_Dataset.csv"
)

df.to_csv(output_path, index=False)

# --------------------------------------------------
# 7. DISPLAY RESULTS
# --------------------------------------------------

print("\nFEATURE EXTRACTION COMPLETED")
print("--------------------------------")

print("Number of discharge cycles:", len(df))

print("\nExtracted features:")
print(df.columns.tolist())

print("\nFirst 10 rows:")
print(df.head(10).round(4).to_string(index=False))

print("\nDataset information:")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

print("\nInitial capacity:", round(initial_capacity, 4), "Ah")
print(
    "Final capacity:",
    round(df["Capacity_Ah"].iloc[-1], 4),
    "Ah"
)

print(
    "Final SoH:",
    round(df["SoH_Percent"].iloc[-1], 2),
    "%"
)

print("\nFeature dataset saved:")
print(output_path)

print("\n========================================")
print("FEATURE EXTRACTION COMPLETED")
print("========================================")
