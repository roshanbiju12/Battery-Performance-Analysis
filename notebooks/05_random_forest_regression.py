
# ============================================================
# RANDOM FOREST REGRESSION - BATTERY B0005
# NASA Lithium-Ion Battery Aging Dataset
# ============================================================

import os
import scipy.io
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score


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


# 2. LOAD B0005 DATASET
# ============================================================

battery_file = os.path.join(dataset_path, "B0005.mat")

battery_data = scipy.io.loadmat(battery_file)

battery = battery_data["B0005"]

cycles = battery["cycle"][0, 0]

discharge_cycles = []

for i in range(cycles.size):

    cycle = cycles[0, i]

    if cycle["type"].item() == "discharge":
        discharge_cycles.append(cycle)


print("Battery B0005 loaded successfully.")
print("Total discharge cycles:", len(discharge_cycles))


# 3. EXTRACT CAPACITY AND CALCULATE SoH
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


# 4. PREPARE TRAINING AND TEST DATA
# ============================================================

X = df[["Cycle"]].values
y = df["SoH (%)"].values

split_index = int(len(df) * 0.8)

X_train = X[:split_index]
y_train = y[:split_index]

X_test = X[split_index:]
y_test = y[split_index:]


print("\nDATASET SPLIT")
print("----------------------------")

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))


# 5. CREATE RANDOM FOREST MODEL
# ============================================================

model = RandomForestRegressor(
    n_estimators=200,
    max_depth=5,
    min_samples_leaf=3,
    random_state=42
)


# 6. TRAIN THE MODEL
# ============================================================

model.fit(X_train, y_train)

print("\nRANDOM FOREST MODEL")
print("----------------------------")

print("Number of trees:", 200)
print("Maximum tree depth:", 5)
print("Model training completed.")


# 7. MAKE PREDICTIONS
# ============================================================

y_train_pred = model.predict(X_train)

y_test_pred = model.predict(X_test)


# 8. EVALUATE MODEL PERFORMANCE
# ============================================================

mae = mean_absolute_error(
    y_test,
    y_test_pred
)

rmse = np.sqrt(
    mean_squared_error(
        y_test,
        y_test_pred
    )
)

r_squared = r2_score(
    y_test,
    y_test_pred
)


print("\nMODEL PERFORMANCE")
print("----------------------------")

print(f"MAE: {mae:.4f}%")
print(f"RMSE: {rmse:.4f}%")
print(f"R-squared: {r_squared:.4f}")


# 9. ACTUAL VS PREDICTED RESULTS
# ============================================================

results_df = pd.DataFrame({

    "Cycle": X_test.flatten(),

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
    X_train.flatten(),
    y_train,
    label="Training data",
    linewidth=1.5
)

plt.plot(
    X_test.flatten(),
    y_test,
    label="Actual SoH (test data)",
    linewidth=1.8
)

plt.plot(
    X_test.flatten(),
    y_test_pred,
    label="Random Forest predicted SoH",
    linestyle="--",
    linewidth=2
)

plt.xlabel("Discharge Cycle")
plt.ylabel("State of Health (%)")

plt.title(
    "Random Forest Regression - Battery B0005 SoH Prediction"
)

plt.legend()
plt.grid(True)
plt.tight_layout()

graph_path = os.path.join(
    graphs_dir,
    "B0005_Random_Forest_Prediction.png"
)

plt.savefig(graph_path, dpi=300)
plt.close()

print("\nPrediction graph saved:")
print(graph_path)


# 11. SAVE PREDICTION RESULTS
# ============================================================

results_file = os.path.join(
    reports_dir,
    "B0005_Random_Forest_Results.csv"
)

results_df.to_csv(
    results_file,
    index=False
)

print("\nPrediction results saved:")
print(results_file)


# 12. FINAL SUMMARY
# ============================================================

print("\n========================================")
print("RANDOM FOREST ANALYSIS COMPLETED")
print("========================================")

print("Battery: B0005")
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

print(f"MAE: {mae:.4f}%")
print(f"RMSE: {rmse:.4f}%")
print(f"R-squared: {r_squared:.4f}%")

print("\n========================================")
