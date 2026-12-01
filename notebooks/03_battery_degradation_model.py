
# ============================================================
# BATTERY DEGRADATION PREDICTION USING LINEAR REGRESSION
# NASA Battery B0005
# ============================================================


# 1. IMPORT LIBRARIES
# ============================================================

import os
import scipy.io
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from scipy.stats import linregress


# 2. PROJECT PATHS
# ============================================================

project_path = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

dataset_path = os.path.join(
    project_path,
    "dataset",
    "NASA_Battery_Data"
)

graphs_dir = os.path.join(
    project_path,
    "graphs"
)

reports_dir = os.path.join(
    project_path,
    "reports"
)

os.makedirs(graphs_dir, exist_ok=True)
os.makedirs(reports_dir, exist_ok=True)


# 3. LOAD B0005 DATASET
# ============================================================

battery_file = os.path.join(
    dataset_path,
    "B0005.mat"
)

battery_data = scipy.io.loadmat(battery_file)

battery = battery_data["B0005"]

cycles = battery["cycle"][0, 0]

discharge_cycles = []

for i in range(cycles.size):

    cycle = cycles[0, i]

    cycle_type = cycle["type"].item()

    if cycle_type == "discharge":
        discharge_cycles.append(cycle)


print("Battery B0005 loaded successfully.")
print("Total discharge cycles:", len(discharge_cycles))


# 4. EXTRACT CAPACITY AND CALCULATE SoH
# ============================================================

capacity_data = []

for i, cycle in enumerate(discharge_cycles):

    measurement = cycle["data"][0, 0]

    capacity = measurement["Capacity"].item()

    capacity_data.append({
        "Cycle": i + 1,
        "Capacity (Ah)": capacity
    })


df = pd.DataFrame(capacity_data)

initial_capacity = df["Capacity (Ah)"].iloc[0]

df["SoH (%)"] = (
    df["Capacity (Ah)"] / initial_capacity
) * 100


# 5. PREPARE DATA FOR LINEAR REGRESSION
# ============================================================

X = df["Cycle"].values

y = df["SoH (%)"].values

# Use the first 80% of cycles for training
split_index = int(len(df) * 0.8)

X_train = X[:split_index]
y_train = y[:split_index]

# Use the remaining 20% for testing
X_test = X[split_index:]
y_test = y[split_index:]


print("\nDATASET SPLIT")
print("----------------------------")

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))


# 6. TRAIN LINEAR REGRESSION MODEL
# ============================================================

model = linregress(X_train, y_train)

slope = model.slope
intercept = model.intercept

print("\nLINEAR REGRESSION MODEL")
print("----------------------------")

print(f"Slope: {slope:.6f}")
print(f"Intercept: {intercept:.6f}")

print(
    f"Model equation: SoH = {slope:.6f} "
    f"* Cycle + {intercept:.6f}"
)


# 7. MAKE PREDICTIONS
# ============================================================

y_train_pred = slope * X_train + intercept

y_test_pred = slope * X_test + intercept


# 8. EVALUATE MODEL PERFORMANCE
# ============================================================

mae = np.mean(np.abs(y_test - y_test_pred))

rmse = np.sqrt(
    np.mean((y_test - y_test_pred) ** 2)
)

r_squared = 1 - (
    np.sum((y_test - y_test_pred) ** 2)
    /
    np.sum((y_test - np.mean(y_test)) ** 2)
)

print("\nMODEL PERFORMANCE")
print("----------------------------")

print(f"MAE: {mae:.4f}%")
print(f"RMSE: {rmse:.4f}%")
print(f"R-squared: {r_squared:.4f}")


# 9. COMPARE ACTUAL AND PREDICTED SoH
# ============================================================

results_df = pd.DataFrame({

    "Cycle": X_test,

    "Actual SoH (%)": y_test,

    "Predicted SoH (%)": y_test_pred

})

print("\nACTUAL VS PREDICTED SoH")
print("----------------------------")

print(results_df.head(15).round(3))


# 10. PLOT ACTUAL VS PREDICTED SoH
# ============================================================

plt.figure(figsize=(11, 6))

plt.plot(
    X_train,
    y_train,
    label="Training data",
    linewidth=1.5
)

plt.plot(
    X_test,
    y_test,
    label="Actual SoH (test data)",
    linewidth=1.8
)

plt.plot(
    X_test,
    y_test_pred,
    label="Predicted SoH",
    linestyle="--",
    linewidth=2
)

plt.xlabel("Discharge Cycle")
plt.ylabel("State of Health (%)")

plt.title(
    "Linear Regression - Battery B0005 SoH Prediction"
)

plt.legend()
plt.grid(True)
plt.tight_layout()

prediction_graph = os.path.join(
    graphs_dir,
    "B0005_Linear_Regression_Prediction.png"
)

plt.savefig(prediction_graph, dpi=300)
plt.close()

print("\nPrediction graph saved:")
print(prediction_graph)


# 11. SAVE PREDICTION RESULTS
# ============================================================

results_file = os.path.join(
    reports_dir,
    "B0005_Linear_Regression_Results.csv"
)

results_df.to_csv(results_file, index=False)

print("\nPrediction results saved:")
print(results_file)


# 12. FINAL SUMMARY
# ============================================================

print("\n========================================")
print("LINEAR REGRESSION ANALYSIS COMPLETED")
print("========================================")

print("Battery: B0005")
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

print(f"MAE: {mae:.4f}%")
print(f"RMSE: {rmse:.4f}%")
print(f"R-squared: {r_squared:.4f}")

print("\n========================================")
