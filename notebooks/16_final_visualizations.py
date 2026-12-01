
import os
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

project_path = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

reports_dir = os.path.join(project_path, "reports")

graphs_dir = os.path.join(
    project_path, "graphs", "Final_Visualizations"
)

os.makedirs(graphs_dir, exist_ok=True)

# --------------------------------------------------
# 2. LOAD DATASETS
# --------------------------------------------------

df = pd.read_csv(
    os.path.join(
        reports_dir,
        "All_Batteries_Normalized_Features.csv"
    )
)

validation = pd.read_csv(
    os.path.join(
        reports_dir,
        "LOBO_Average_Performance.csv"
    )
)

predictions = pd.read_csv(
    os.path.join(
        reports_dir,
        "LOBO_Validation_Predictions.csv"
    )
)

df = df.sort_values(["Battery", "Cycle"])

best_predictions = predictions[
    predictions["Model"] == "Normalized Energy"
].copy()

print("All datasets loaded successfully.")
print("Total discharge cycles:", len(df))

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 15,
    "axes.labelsize": 12,
    "legend.fontsize": 10
})


def save_graph(filename):

    plt.tight_layout()

    plt.savefig(
        os.path.join(graphs_dir, filename),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Graph saved:", filename)


# --------------------------------------------------
# 3. BATTERY DEGRADATION COMPARISON
# --------------------------------------------------

plt.figure(figsize=(10, 6))

for battery_id, subset in df.groupby("Battery"):

    plt.plot(
        subset["Cycle"],
        subset["SoH_Percent"],
        linewidth=2,
        label=battery_id
    )

plt.axhline(
    y=80,
    color="gray",
    linestyle="--",
    label="80% reference threshold"
)

plt.xlabel("Discharge Cycle")
plt.ylabel("State of Health (%)")
plt.title("Lithium-Ion Battery Capacity Degradation")

plt.legend()
plt.grid(alpha=0.25)

save_graph("01_Battery_Degradation.png")

# --------------------------------------------------
# 4. FINAL MODEL PERFORMANCE
# --------------------------------------------------

validation = validation.sort_values("Mean_MAE")

ax = validation.set_index("Model")[
    ["Mean_MAE", "Mean_RMSE"]
].plot(
    kind="bar",
    figsize=(10, 6)
)

ax.set_xlabel("Model")
ax.set_ylabel("Error (percentage points)")
ax.set_title("Cross-Battery Model Performance")

plt.xticks(rotation=15)
plt.grid(axis="y", alpha=0.25)

save_graph("02_Model_Performance.png")

# --------------------------------------------------
# 5. ACTUAL VS ESTIMATED SOH
# --------------------------------------------------

plt.figure(figsize=(8, 8))

for battery_id, subset in best_predictions.groupby("Battery"):

    plt.scatter(
        subset["Actual_SoH"],
        subset["Predicted_SoH"],
        s=20,
        alpha=0.6,
        label=battery_id
    )

minimum = min(
    best_predictions["Actual_SoH"].min(),
    best_predictions["Predicted_SoH"].min()
)

maximum = max(
    best_predictions["Actual_SoH"].max(),
    best_predictions["Predicted_SoH"].max()
)

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    color="black",
    linestyle="--",
    label="Perfect estimation"
)

plt.xlabel("Actual SoH (%)")
plt.ylabel("Estimated SoH (%)")
plt.title("Actual vs Estimated SoH - LOBO Validation")

plt.axis("equal")
plt.legend()
plt.grid(alpha=0.25)

save_graph("03_Actual_vs_Estimated_SoH.png")

# --------------------------------------------------
# 6. RESIDUAL ANALYSIS
# --------------------------------------------------

plt.figure(figsize=(10, 6))

for battery_id, subset in best_predictions.groupby("Battery"):

    plt.scatter(
        subset["Actual_SoH"],
        subset["Residual"],
        s=20,
        alpha=0.6,
        label=battery_id
    )

plt.axhline(
    y=0,
    color="black",
    linestyle="--"
)

plt.xlabel("Actual SoH (%)")
plt.ylabel("Residual (percentage points)")
plt.title("Residual Analysis - Normalized Energy Model")

plt.legend()
plt.grid(alpha=0.25)

save_graph("04_Residual_Analysis.png")

# --------------------------------------------------
# 7. ERROR DISTRIBUTION
# --------------------------------------------------

plt.figure(figsize=(10, 6))

plt.hist(
    best_predictions["Residual"],
    bins=30,
    edgecolor="black",
    alpha=0.75
)

mean_error = best_predictions["Residual"].mean()

plt.axvline(
    mean_error,
    color="red",
    linestyle="--",
    label=f"Mean residual: {mean_error:.4f} pp"
)

plt.axvline(
    0,
    color="black",
    linestyle=":"
)

plt.xlabel("Estimation Error (percentage points)")
plt.ylabel("Number of Discharge Cycles")
plt.title("SoH Estimation Error Distribution")

plt.legend()
plt.grid(axis="y", alpha=0.25)

save_graph("05_Error_Distribution.png")

# --------------------------------------------------
# 8. BATTERY CAPACITY SUMMARY
# --------------------------------------------------

summary = []

for battery_id, subset in df.groupby("Battery"):

    initial_capacity = subset["Capacity_Ah"].iloc[0]

    final_capacity = subset["Capacity_Ah"].iloc[-1]

    final_soh = subset["SoH_Percent"].iloc[-1]

    summary.append({
        "Battery": battery_id,
        "Discharge_Cycles": len(subset),
        "Initial_Capacity_Ah": initial_capacity,
        "Final_Capacity_Ah": final_capacity,
        "Final_SoH_Percent": final_soh,
        "Capacity_Loss_Percent": 100 - final_soh
    })

summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    os.path.join(
        reports_dir,
        "Final_Battery_Degradation_Summary.csv"
    ),
    index=False
)

ax = summary_df.set_index("Battery")[
    ["Initial_Capacity_Ah", "Final_Capacity_Ah"]
].plot(
    kind="bar",
    figsize=(10, 6)
)

ax.set_xlabel("Battery")
ax.set_ylabel("Capacity (Ah)")
ax.set_title("Initial and Final Battery Capacity")

plt.xticks(rotation=0)
plt.grid(axis="y", alpha=0.25)

save_graph("06_Battery_Capacity_Comparison.png")

# --------------------------------------------------
# 9. FINAL SUMMARY
# --------------------------------------------------

print("\nBATTERY DEGRADATION SUMMARY")
print("--------------------------------")

print(
    summary_df.round(4).to_string(index=False)
)

print("\nNORMALIZED ENERGY MODEL SUMMARY")
print("--------------------------------")

print("Validation predictions:", len(best_predictions))

print(
    "Pooled MAE:",
    round(best_predictions["Absolute_Error"].mean(), 4)
)

print(
    "Pooled RMSE:",
    round(
        np.sqrt(
            np.mean(best_predictions["Residual"] ** 2)
        ),
        4
    )
)

print(
    "Mean residual:",
    round(mean_error, 4)
)

print("\nAll final graphs saved in:")
print(graphs_dir)

print("\n========================================")
print("FINAL VISUALIZATIONS COMPLETED")
print("========================================")
