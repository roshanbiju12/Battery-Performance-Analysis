
import os
import numpy as np
import pandas as pd
from scipy.io import loadmat

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

project_path = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

dataset_dir = os.path.join(
    project_path, "dataset", "NASA_Battery_Data"
)

reports_dir = os.path.join(project_path, "reports")
graphs_dir = os.path.join(project_path, "graphs")

os.makedirs(reports_dir, exist_ok=True)
os.makedirs(graphs_dir, exist_ok=True)

# --------------------------------------------------
# 2. FEATURE EXTRACTION FUNCTION
# --------------------------------------------------

def extract_features(battery_id):

    file_path = os.path.join(
        dataset_dir, f"{battery_id}.mat"
    )

    battery_data = loadmat(file_path)

    battery = battery_data[battery_id]
    cycles = battery["cycle"][0, 0]

    features = []
    discharge_cycle_number = 0

    for cycle in cycles.flatten():

        cycle_type = str(
            cycle["type"][0]
        ).strip().lower()

        if cycle_type != "discharge":
            continue

        discharge_cycle_number += 1

        data = cycle["data"][0, 0]

        voltage = np.asarray(
            data["Voltage_measured"]
        ).flatten()

        current = np.asarray(
            data["Current_measured"]
        ).flatten()

        temperature = np.asarray(
            data["Temperature_measured"]
        ).flatten()

        time = np.asarray(
            data["Time"]
        ).flatten()

        capacity = float(
            np.asarray(data["Capacity"]).squeeze()
        )

        # Calculate discharge duration
        duration_hours = (
            time[-1] - time[0]
        ) / 3600

        # Calculate discharge energy
        power = np.abs(voltage * current)

        energy_wh = np.trapezoid(
            power, time
        ) / 3600

        features.append({
            "Battery": battery_id,
            "Cycle": discharge_cycle_number,
            "Energy_Wh": energy_wh,
            "Mean_Voltage": np.mean(voltage),
            "Mean_Temperature": np.mean(temperature),
            "Max_Temperature": np.max(temperature),
            "Duration_Hours": duration_hours,
            "Capacity_Ah": capacity
        })

    df = pd.DataFrame(features)

    # Calculate battery-specific SoH
    initial_capacity = df["Capacity_Ah"].iloc[0]

    df["SoH_Percent"] = (
        df["Capacity_Ah"] / initial_capacity
    ) * 100

    print(f"\nBattery {battery_id} loaded.")
    print("Discharge cycles:", len(df))
    print(
        "Initial capacity:",
        round(initial_capacity, 4), "Ah"
    )
    print(
        "Final SoH:",
        round(df["SoH_Percent"].iloc[-1], 2), "%"
    )

    return df


# --------------------------------------------------
# 3. LOAD ALL FOUR BATTERIES
# --------------------------------------------------

battery_ids = [
    "B0005",
    "B0006",
    "B0007",
    "B0018"
]

battery_datasets = {}

for battery_id in battery_ids:

    battery_datasets[battery_id] = (
        extract_features(battery_id)
    )

# Save combined feature dataset
combined_df = pd.concat(
    battery_datasets.values(),
    ignore_index=True
)

combined_df.to_csv(
    os.path.join(
        reports_dir,
        "All_Batteries_Feature_Dataset.csv"
    ),
    index=False
)

# --------------------------------------------------
# 4. DEFINE TRAINING AND TESTING BATTERIES
# --------------------------------------------------

train_df = battery_datasets["B0005"]

test_batteries = [
    "B0006",
    "B0007",
    "B0018"
]

print("\nDATASET SPLIT")
print("--------------------------------")
print("Training battery: B0005")
print("Training samples:", len(train_df))
print("Testing batteries:", test_batteries)

# --------------------------------------------------
# 5. DEFINE FEATURE GROUPS
# --------------------------------------------------

feature_groups = {

    "Energy Only": [
        "Energy_Wh"
    ],

    "All Five Features": [
        "Energy_Wh",
        "Mean_Voltage",
        "Mean_Temperature",
        "Max_Temperature",
        "Duration_Hours"
    ]
}

# --------------------------------------------------
# 6. TRAIN AND VALIDATE MODELS
# --------------------------------------------------

results = []
all_predictions = []

for model_name, selected_features in feature_groups.items():

    X_train = train_df[selected_features]
    y_train = train_df["SoH_Percent"]

    model = LinearRegression()

    model.fit(X_train, y_train)

    print("\n================================")
    print("MODEL:", model_name)
    print("================================")
    print("Training completed using B0005.")

    for battery_id in test_batteries:

        test_df = battery_datasets[battery_id]

        X_test = test_df[selected_features]
        y_test = test_df["SoH_Percent"]

        # Predict without retraining
        y_pred = model.predict(X_test)

        # Calculate performance metrics
        mae = mean_absolute_error(y_test, y_pred)

        rmse = np.sqrt(
            mean_squared_error(y_test, y_pred)
        )

        r2 = r2_score(y_test, y_pred)

        print("\nTesting battery:", battery_id)
        print("Testing samples:", len(test_df))
        print("MAE:", round(mae, 4))
        print("RMSE:", round(rmse, 4))
        print("R-squared:", round(r2, 4))

        results.append({
            "Model": model_name,
            "Training_Battery": "B0005",
            "Testing_Battery": battery_id,
            "Training_Samples": len(train_df),
            "Testing_Samples": len(test_df),
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2
        })

        predictions = pd.DataFrame({
            "Model": model_name,
            "Battery": battery_id,
            "Cycle": test_df["Cycle"].to_numpy(),
            "Actual_SoH": y_test.to_numpy(),
            "Predicted_SoH": y_pred,
            "Absolute_Error": np.abs(
                y_test.to_numpy() - y_pred
            )
        })

        all_predictions.append(predictions)

# --------------------------------------------------
# 7. CREATE RESULTS DATAFRAMES
# --------------------------------------------------

results_df = pd.DataFrame(results)

predictions_df = pd.concat(
    all_predictions,
    ignore_index=True
)

print("\n========================================")
print("CROSS-BATTERY VALIDATION RESULTS")
print("========================================")

print(
    results_df.round(4).to_string(index=False)
)

# --------------------------------------------------
# 8. SAVE RESULTS
# --------------------------------------------------

results_path = os.path.join(
    reports_dir,
    "Cross_Battery_Validation_Results.csv"
)

predictions_path = os.path.join(
    reports_dir,
    "Cross_Battery_Validation_Predictions.csv"
)

results_df.to_csv(results_path, index=False)

predictions_df.to_csv(
    predictions_path,
    index=False
)

# --------------------------------------------------
# 9. PLOT ACTUAL VS PREDICTED SOH
# --------------------------------------------------

for battery_id in test_batteries:

    plt.figure(figsize=(10, 6))

    test_df = battery_datasets[battery_id]

    plt.plot(
        test_df["Cycle"],
        test_df["SoH_Percent"],
        color="black",
        linewidth=2,
        label="Actual SoH"
    )

    for model_name in feature_groups:

        subset = predictions_df[
            (predictions_df["Battery"] == battery_id)
            &
            (predictions_df["Model"] == model_name)
        ]

        plt.plot(
            subset["Cycle"],
            subset["Predicted_SoH"],
            linestyle="--",
            label=model_name
        )

    plt.xlabel("Discharge Cycle")
    plt.ylabel("State of Health (%)")

    plt.title(
        f"Cross-Battery SoH Estimation - {battery_id}"
    )

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    graph_path = os.path.join(
        graphs_dir,
        f"{battery_id}_Cross_Battery_Prediction.png"
    )

    plt.savefig(graph_path, dpi=300)
    plt.close()

# --------------------------------------------------
# 10. COMPARE MODEL ERRORS
# --------------------------------------------------

mae_comparison = results_df.pivot(
    index="Testing_Battery",
    columns="Model",
    values="MAE"
)

ax = mae_comparison.plot(
    kind="bar",
    figsize=(10, 6)
)

ax.set_xlabel("Testing Battery")
ax.set_ylabel("MAE (percentage points)")
ax.set_title("Cross-Battery Model Performance")

plt.xticks(rotation=0)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    os.path.join(
        graphs_dir,
        "Cross_Battery_MAE_Comparison.png"
    ),
    dpi=300
)

plt.close()

# --------------------------------------------------
# 11. FINAL SUMMARY
# --------------------------------------------------

print("\nResults saved:")
print(results_path)

print("\nPredictions saved:")
print(predictions_path)

print("\nGraphs saved successfully.")

print("\n========================================")
print("CROSS-BATTERY VALIDATION COMPLETED")
print("========================================")
