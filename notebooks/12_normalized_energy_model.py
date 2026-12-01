
import os
import numpy as np
import pandas as pd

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

reports_dir = os.path.join(project_path, "reports")
graphs_dir = os.path.join(project_path, "graphs")

os.makedirs(reports_dir, exist_ok=True)
os.makedirs(graphs_dir, exist_ok=True)

input_path = os.path.join(
    reports_dir,
    "All_Batteries_Feature_Dataset.csv"
)

# --------------------------------------------------
# 2. LOAD FEATURE DATASET
# --------------------------------------------------

df = pd.read_csv(input_path)

df = df.sort_values(
    ["Battery", "Cycle"]
).reset_index(drop=True)

print("Combined feature dataset loaded.")
print("Total samples:", len(df))

# --------------------------------------------------
# 3. NORMALISE DISCHARGE ENERGY
# --------------------------------------------------

df["Initial_Energy_Wh"] = (
    df.groupby("Battery")["Energy_Wh"]
    .transform("first")
)

if (df["Initial_Energy_Wh"] <= 0).any():
    raise ValueError("Invalid initial energy.")

df["Relative_Energy_Percent"] = (
    df["Energy_Wh"] / df["Initial_Energy_Wh"]
) * 100

print("\nINITIAL BATTERY ENERGY")
print("--------------------------------")

for battery_id in df["Battery"].unique():

    subset = df[df["Battery"] == battery_id]

    print(
        battery_id,
        "| Initial energy:",
        round(subset["Energy_Wh"].iloc[0], 4),
        "Wh"
    )

# Save normalised dataset
df.to_csv(
    os.path.join(
        reports_dir,
        "All_Batteries_Normalized_Features.csv"
    ),
    index=False
)

# --------------------------------------------------
# 4. TRAINING AND TESTING DATA
# --------------------------------------------------

train_df = df[df["Battery"] == "B0005"]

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
# 5. TRAIN LINEAR REGRESSION MODELS
# --------------------------------------------------

absolute_model = LinearRegression()

absolute_model.fit(
    train_df[["Energy_Wh"]],
    train_df["SoH_Percent"]
)

normalized_model = LinearRegression()

normalized_model.fit(
    train_df[["Relative_Energy_Percent"]],
    train_df["SoH_Percent"]
)

print("\nMODEL EQUATIONS")
print("--------------------------------")

print(
    "Absolute energy slope:",
    round(absolute_model.coef_[0], 6)
)

print(
    "Absolute energy intercept:",
    round(absolute_model.intercept_, 6)
)

print(
    "Normalized energy slope:",
    round(normalized_model.coef_[0], 6)
)

print(
    "Normalized energy intercept:",
    round(normalized_model.intercept_, 6)
)

# --------------------------------------------------
# 6. CROSS-BATTERY VALIDATION
# --------------------------------------------------

results = []
all_predictions = []

for battery_id in test_batteries:

    test_df = df[df["Battery"] == battery_id]

    y_test = test_df["SoH_Percent"].to_numpy()

    # Model 1: Absolute energy regression
    absolute_pred = absolute_model.predict(
        test_df[["Energy_Wh"]]
    )

    # Model 2: Normalised energy regression
    normalized_pred = normalized_model.predict(
        test_df[["Relative_Energy_Percent"]]
    )

    # Model 3: Direct engineering baseline
    direct_pred = test_df[
        "Relative_Energy_Percent"
    ].to_numpy()

    model_predictions = {
        "Absolute Energy": absolute_pred,
        "Normalized Energy": normalized_pred,
        "Direct Energy Baseline": direct_pred
    }

    print("\n================================")
    print("TESTING BATTERY:", battery_id)
    print("================================")

    for model_name, y_pred in model_predictions.items():

        mae = mean_absolute_error(y_test, y_pred)

        rmse = np.sqrt(
            mean_squared_error(y_test, y_pred)
        )

        r2 = r2_score(y_test, y_pred)

        bias = np.mean(y_pred - y_test)

        print("\nModel:", model_name)
        print("MAE:", round(mae, 4))
        print("RMSE:", round(rmse, 4))
        print("R-squared:", round(r2, 4))
        print("Mean Bias:", round(bias, 4))

        results.append({
            "Battery": battery_id,
            "Model": model_name,
            "Samples": len(test_df),
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2,
            "Mean_Bias": bias
        })

        prediction_df = pd.DataFrame({
            "Battery": battery_id,
            "Model": model_name,
            "Cycle": test_df["Cycle"].to_numpy(),
            "Actual_SoH": y_test,
            "Predicted_SoH": y_pred,
            "Residual": y_pred - y_test,
            "Absolute_Error": np.abs(
                y_pred - y_test
            )
        })

        all_predictions.append(prediction_df)

# --------------------------------------------------
# 7. CREATE COMPARISON TABLES
# --------------------------------------------------

results_df = pd.DataFrame(results)

predictions_df = pd.concat(
    all_predictions,
    ignore_index=True
)

print("\n========================================")
print("NORMALIZED ENERGY MODEL COMPARISON")
print("========================================")

print(
    results_df.round(4).to_string(index=False)
)

average_results = (
    results_df.groupby("Model")[
        ["MAE", "RMSE", "R2"]
    ]
    .mean()
    .sort_values("MAE")
)

print("\nAVERAGE PERFORMANCE ACROSS BATTERIES")
print("--------------------------------")

print(average_results.round(4))

# --------------------------------------------------
# 8. SAVE RESULTS
# --------------------------------------------------

results_df.to_csv(
    os.path.join(
        reports_dir,
        "Normalized_Energy_Model_Results.csv"
    ),
    index=False
)

predictions_df.to_csv(
    os.path.join(
        reports_dir,
        "Normalized_Energy_Predictions.csv"
    ),
    index=False
)

average_results.to_csv(
    os.path.join(
        reports_dir,
        "Normalized_Energy_Average_Performance.csv"
    )
)

# --------------------------------------------------
# 9. PLOT ACTUAL VS PREDICTED SOH
# --------------------------------------------------

for battery_id in test_batteries:

    test_df = df[df["Battery"] == battery_id]

    plt.figure(figsize=(10, 6))

    plt.plot(
        test_df["Cycle"],
        test_df["SoH_Percent"],
        color="black",
        linewidth=2,
        label="Actual SoH"
    )

    for model_name in results_df["Model"].unique():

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
        f"Normalized Energy SoH Estimation - {battery_id}"
    )

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            graphs_dir,
            f"{battery_id}_Normalized_Energy_Prediction.png"
        ),
        dpi=300
    )

    plt.close()

# --------------------------------------------------
# 10. COMPARE MODEL ERRORS
# --------------------------------------------------

comparison = results_df.pivot(
    index="Battery",
    columns="Model",
    values="MAE"
)

ax = comparison.plot(
    kind="bar",
    figsize=(10, 6)
)

ax.set_xlabel("Testing Battery")
ax.set_ylabel("MAE (percentage points)")
ax.set_title("Normalized Energy Model Comparison")

plt.xticks(rotation=0)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    os.path.join(
        graphs_dir,
        "Normalized_Energy_MAE_Comparison.png"
    ),
    dpi=300
)

plt.close()

# --------------------------------------------------
# 11. FINAL SUMMARY
# --------------------------------------------------

print("\nResults and graphs saved successfully.")

print("\n========================================")
print("NORMALIZED ENERGY ANALYSIS COMPLETED")
print("========================================")
