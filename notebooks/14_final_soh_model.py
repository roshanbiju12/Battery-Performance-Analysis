
import os
import json
import joblib
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

project_path = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

reports_dir = os.path.join(project_path, "reports")
graphs_dir = os.path.join(project_path, "graphs")
models_dir = os.path.join(project_path, "models")

os.makedirs(reports_dir, exist_ok=True)
os.makedirs(graphs_dir, exist_ok=True)
os.makedirs(models_dir, exist_ok=True)

input_path = os.path.join(
    reports_dir,
    "All_Batteries_Normalized_Features.csv"
)

# --------------------------------------------------
# 2. LOAD COMPLETE DATASET
# --------------------------------------------------

df = pd.read_csv(input_path)

print("Dataset loaded successfully.")
print("Total discharge cycles:", len(df))
print("Batteries:", df["Battery"].unique().tolist())

# --------------------------------------------------
# 3. DEFINE INPUT AND TARGET
# --------------------------------------------------

X = df[["Relative_Energy_Percent"]]
y = df["SoH_Percent"]

# --------------------------------------------------
# 4. TRAIN FINAL MODEL
# --------------------------------------------------

model = LinearRegression()

model.fit(X, y)

slope = float(model.coef_[0])
intercept = float(model.intercept_)

print("\nFINAL MODEL")
print("--------------------------------")

print("Model: Linear Regression")
print("Training samples:", len(df))
print("Slope:", round(slope, 6))
print("Intercept:", round(intercept, 6))

print(
    f"\nSoH = {slope:.6f} * Relative Energy "
    f"+ ({intercept:.6f})"
)

# --------------------------------------------------
# 5. SAVE TRAINED MODEL
# --------------------------------------------------

model_path = os.path.join(
    models_dir,
    "Final_SoH_Model.joblib"
)

joblib.dump(model, model_path)

print("\nModel saved:")
print(model_path)

# --------------------------------------------------
# 6. SAVE MODEL INFORMATION
# --------------------------------------------------

metadata = {
    "model": "Linear Regression",
    "input_feature": "Relative_Energy_Percent",
    "target": "SoH_Percent",
    "training_samples": len(df),
    "training_batteries": sorted(
        df["Battery"].unique().tolist()
    ),
    "slope": slope,
    "intercept": intercept,
    "validated_using": "Leave-One-Battery-Out",
    "application": "Post-discharge SoH estimation",
    "minimum_training_relative_energy": float(X.min().iloc[0]),
    "maximum_training_relative_energy": float(X.max().iloc[0])
}

metadata_path = os.path.join(
    models_dir,
    "Final_SoH_Model_Metadata.json"
)

with open(metadata_path, "w") as file:
    json.dump(metadata, file, indent=4)

# --------------------------------------------------
# 7. GENERATE FITTED VALUES
# --------------------------------------------------

df["Fitted_SoH"] = model.predict(X)

df["Residual"] = (
    df["Fitted_SoH"] - df["SoH_Percent"]
)

df["Absolute_Error"] = np.abs(
    df["Residual"]
)

df.to_csv(
    os.path.join(
        reports_dir,
        "Final_Model_Fitted_Values.csv"
    ),
    index=False
)

# --------------------------------------------------
# 8. PLOT FINAL MODEL RELATIONSHIP
# --------------------------------------------------

plt.figure(figsize=(10, 7))

for battery_id in df["Battery"].unique():

    subset = df[df["Battery"] == battery_id]

    plt.scatter(
        subset["Relative_Energy_Percent"],
        subset["SoH_Percent"],
        s=18,
        alpha=0.6,
        label=battery_id
    )

energy_range = np.linspace(
    X.min().iloc[0],
    X.max().iloc[0],
    200
)

energy_df = pd.DataFrame({
    "Relative_Energy_Percent": energy_range
})

plt.plot(
    energy_range,
    model.predict(energy_df),
    color="black",
    linewidth=2,
    label="Final Linear Regression"
)

plt.xlabel("Relative Discharge Energy (%)")
plt.ylabel("State of Health (%)")

plt.title(
    "Final Battery SoH Estimation Model"
)

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    os.path.join(
        graphs_dir,
        "Final_SoH_Model_Relationship.png"
    ),
    dpi=300
)

plt.close()

# --------------------------------------------------
# 9. LOAD SAVED MODEL AND TEST
# --------------------------------------------------

loaded_model = joblib.load(model_path)

example_energy = [100, 95, 90, 85, 80, 75, 70, 65]

example_df = pd.DataFrame({
    "Relative_Energy_Percent": example_energy
})

example_df["Estimated_SoH"] = (
    loaded_model.predict(example_df)
)

minimum_energy = metadata[
    "minimum_training_relative_energy"
]

maximum_energy = metadata[
    "maximum_training_relative_energy"
]

example_df["Outside_Training_Range"] = (
    (example_df["Relative_Energy_Percent"] < minimum_energy)
    |
    (example_df["Relative_Energy_Percent"] > maximum_energy)
)

print("\nEXAMPLE MODEL ESTIMATIONS")
print("--------------------------------")

print(
    example_df.round(4).to_string(index=False)
)

example_df.to_csv(
    os.path.join(
        reports_dir,
        "Final_Model_Example_Estimations.csv"
    ),
    index=False
)

# --------------------------------------------------
# 10. DISPLAY PREVIOUS VALIDATION RESULTS
# --------------------------------------------------

validation_path = os.path.join(
    reports_dir,
    "LOBO_Average_Performance.csv"
)

validation = pd.read_csv(validation_path)

print("\nPREVIOUS LOBO VALIDATION PERFORMANCE")
print("--------------------------------")

print(
    validation[
        validation["Model"] == "Normalized Energy"
    ].round(4).to_string(index=False)
)

# --------------------------------------------------
# 11. FINAL SUMMARY
# --------------------------------------------------

print("\nModel, metadata, reports and graph saved.")

print("\n========================================")
print("FINAL SOH MODEL TRAINING COMPLETED")
print("========================================")
