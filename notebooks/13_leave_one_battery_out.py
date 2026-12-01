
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
    "All_Batteries_Normalized_Features.csv"
)

# --------------------------------------------------
# 2. LOAD DATASET
# --------------------------------------------------

df = pd.read_csv(input_path)

df = df.sort_values(
    ["Battery", "Cycle"]
).reset_index(drop=True)

battery_ids = [
    "B0005",
    "B0006",
    "B0007",
    "B0018"
]

print("Normalized feature dataset loaded.")
print("Total samples:", len(df))
print("Available batteries:", battery_ids)

# --------------------------------------------------
# 3. LEAVE-ONE-BATTERY-OUT VALIDATION
# --------------------------------------------------

results = []
all_predictions = []

for fold, test_battery in enumerate(
    battery_ids, start=1
):

    train_df = df[
        df["Battery"] != test_battery
    ]

    test_df = df[
        df["Battery"] == test_battery
    ]

    training_batteries = (
        train_df["Battery"].unique().tolist()
    )

    y_train = train_df["SoH_Percent"]
    y_test = test_df["SoH_Percent"].to_numpy()

    print("\n========================================")
    print("FOLD:", fold)
    print("========================================")

    print("Training batteries:", training_batteries)
    print("Testing battery:", test_battery)
    print("Training samples:", len(train_df))
    print("Testing samples:", len(test_df))

    # --------------------------------------------------
    # 4. TRAIN ABSOLUTE ENERGY MODEL
    # --------------------------------------------------

    absolute_model = LinearRegression()

    absolute_model.fit(
        train_df[["Energy_Wh"]],
        y_train
    )

    absolute_pred = absolute_model.predict(
        test_df[["Energy_Wh"]]
    )

    # --------------------------------------------------
    # 5. TRAIN NORMALIZED ENERGY MODEL
    # --------------------------------------------------

    normalized_model = LinearRegression()

    normalized_model.fit(
        train_df[["Relative_Energy_Percent"]],
        y_train
    )

    normalized_pred = normalized_model.predict(
        test_df[["Relative_Energy_Percent"]]
    )

    print(
        "\nNormalized model slope:",
        round(normalized_model.coef_[0], 6)
    )

    print(
        "Normalized model intercept:",
        round(normalized_model.intercept_, 6)
    )

    # --------------------------------------------------
    # 6. DIRECT ENERGY BASELINE
    # --------------------------------------------------

    direct_pred = test_df[
        "Relative_Energy_Percent"
    ].to_numpy()

    model_predictions = {
        "Absolute Energy": absolute_pred,
        "Normalized Energy": normalized_pred,
        "Direct Energy Baseline": direct_pred
    }

    # --------------------------------------------------
    # 7. EVALUATE MODELS
    # --------------------------------------------------

    for model_name, y_pred in model_predictions.items():

        mae = mean_absolute_error(
            y_test, y_pred
        )

        rmse = np.sqrt(
            mean_squared_error(y_test, y_pred)
        )

        r2 = r2_score(
            y_test, y_pred
        )

        bias = np.mean(
            y_pred - y_test
        )

        max_error = np.max(
            np.abs(y_pred - y_test)
        )

        print("\nModel:", model_name)
        print("MAE:", round(mae, 4))
        print("RMSE:", round(rmse, 4))
        print("R-squared:", round(r2, 4))
        print("Mean Bias:", round(bias, 4))
        print("Maximum Error:", round(max_error, 4))

        results.append({
            "Fold": fold,
            "Training_Batteries": ", ".join(
                training_batteries
            ),
            "Testing_Battery": test_battery,
            "Model": model_name,
            "Training_Samples": len(train_df),
            "Testing_Samples": len(test_df),
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2,
            "Mean_Bias": bias,
            "Max_Error": max_error
        })

        prediction_df = pd.DataFrame({
            "Fold": fold,
            "Battery": test_battery,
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
# 8. CREATE RESULTS DATAFRAMES
# --------------------------------------------------

results_df = pd.DataFrame(results)

predictions_df = pd.concat(
    all_predictions,
    ignore_index=True
)

print("\n========================================")
print("LEAVE-ONE-BATTERY-OUT RESULTS")
print("========================================")

display_columns = [
    "Testing_Battery",
    "Model",
    "MAE",
    "RMSE",
    "R2",
    "Mean_Bias",
    "Max_Error"
]

print(
    results_df[display_columns]
    .round(4)
    .to_string(index=False)
)

# --------------------------------------------------
# 9. AVERAGE MODEL PERFORMANCE
# --------------------------------------------------

average_results = (
    results_df.groupby("Model")
    .agg(
        Mean_MAE=("MAE", "mean"),
        Std_MAE=("MAE", "std"),
        Mean_RMSE=("RMSE", "mean"),
        Mean_R2=("R2", "mean"),
        Worst_Battery_MAE=("MAE", "max"),
        Maximum_Error=("Max_Error", "max")
    )
    .sort_values("Mean_MAE")
)

print("\n========================================")
print("AVERAGE MODEL PERFORMANCE")
print("========================================")

print(average_results.round(4).to_string())

# --------------------------------------------------
# 10. SAVE REPORTS
# --------------------------------------------------

results_df.to_csv(
    os.path.join(
        reports_dir,
        "LOBO_Validation_Results.csv"
    ),
    index=False
)

predictions_df.to_csv(
    os.path.join(
        reports_dir,
        "LOBO_Validation_Predictions.csv"
    ),
    index=False
)

average_results.to_csv(
    os.path.join(
        reports_dir,
        "LOBO_Average_Performance.csv"
    )
)

# --------------------------------------------------
# 11. COMPARE MAE ACROSS BATTERIES
# --------------------------------------------------

comparison = results_df.pivot(
    index="Testing_Battery",
    columns="Model",
    values="MAE"
)

ax = comparison.plot(
    kind="bar",
    figsize=(10, 6)
)

ax.set_xlabel("Testing Battery")
ax.set_ylabel("MAE (percentage points)")
ax.set_title("Leave-One-Battery-Out Validation")

plt.xticks(rotation=0)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    os.path.join(
        graphs_dir,
        "LOBO_MAE_Comparison.png"
    ),
    dpi=300
)

plt.close()

# --------------------------------------------------
# 12. ACTUAL VS PREDICTED SOH
# --------------------------------------------------

for battery_id in battery_ids:

    subset = predictions_df[
        (predictions_df["Battery"] == battery_id)
        &
        (predictions_df["Model"] == "Normalized Energy")
    ]

    plt.figure(figsize=(10, 6))

    plt.plot(
        subset["Cycle"],
        subset["Actual_SoH"],
        color="black",
        linewidth=2,
        label="Actual SoH"
    )

    plt.plot(
        subset["Cycle"],
        subset["Predicted_SoH"],
        linestyle="--",
        label="Predicted SoH"
    )

    plt.xlabel("Discharge Cycle")
    plt.ylabel("State of Health (%)")

    plt.title(
        f"LOBO Normalized Energy Model - {battery_id}"
    )

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            graphs_dir,
            f"{battery_id}_LOBO_Prediction.png"
        ),
        dpi=300
    )

    plt.close()

# --------------------------------------------------
# 13. FINAL SUMMARY
# --------------------------------------------------

print("\nReports and graphs saved successfully.")

print("\n========================================")
print("LEAVE-ONE-BATTERY-OUT VALIDATION COMPLETED")
print("========================================")
