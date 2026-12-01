
import os
import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

project_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

reports_dir = os.path.join(project_path, "reports")
input_path = os.path.join(
    reports_dir, "B0005_Feature_Dataset.csv"
)

# --------------------------------------------------
# 2. LOAD DATASET
# --------------------------------------------------

df = pd.read_csv(input_path)

print("Dataset loaded successfully.")
print("Total samples:", len(df))

# --------------------------------------------------
# 3. DEFINE FEATURE GROUPS
# --------------------------------------------------

feature_groups = {
    "Energy Only": [
        "Energy_Wh"
    ],

    "Without Energy": [
        "Mean_Voltage",
        "Mean_Temperature",
        "Max_Temperature",
        "Duration_Hours"
    ],

    "All Five Features": [
        "Energy_Wh",
        "Mean_Voltage",
        "Mean_Temperature",
        "Max_Temperature",
        "Duration_Hours"
    ],

    "Cycle Only": [
        "Cycle"
    ]
}

target = df["SoH_Percent"]

# --------------------------------------------------
# 4. CHRONOLOGICAL TRAIN-TEST SPLIT
# --------------------------------------------------

split_index = int(len(df) * 0.8)

y_train = target.iloc[:split_index]
y_test = target.iloc[split_index:]

print("\nDATASET SPLIT")
print("--------------------------------")
print("Training samples:", len(y_train))
print("Testing samples:", len(y_test))

# --------------------------------------------------
# 5. TRAIN AND EVALUATE MODELS
# --------------------------------------------------

results = []
prediction_data = pd.DataFrame({
    "Cycle": df["Cycle"].iloc[split_index:].values,
    "Actual_SoH": y_test.values
})

for model_name, selected_features in feature_groups.items():

    X = df[selected_features]

    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]

    model = LinearRegression()

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)

    rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )

    r2 = r2_score(y_test, predictions)

    results.append({
        "Model": model_name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

    prediction_data[model_name.replace(" ", "_")] = predictions

    print("\nModel:", model_name)
    print("Features:", selected_features)
    print("MAE:", round(mae, 4))
    print("RMSE:", round(rmse, 4))
    print("R-squared:", round(r2, 4))

# --------------------------------------------------
# 6. SAVE RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_path = os.path.join(
    reports_dir, "B0005_Feature_Ablation_Results.csv"
)

predictions_path = os.path.join(
    reports_dir, "B0005_Feature_Ablation_Predictions.csv"
)

results_df.to_csv(results_path, index=False)
prediction_data.to_csv(predictions_path, index=False)

# --------------------------------------------------
# 7. DISPLAY FINAL COMPARISON
# --------------------------------------------------

print("\n========================================")
print("FEATURE ABLATION COMPARISON")
print("========================================")

print(results_df.round(4).to_string(index=False))

print("\nResults saved:")
print(results_path)

print("\nPredictions saved:")
print(predictions_path)

print("\n========================================")
print("FEATURE ABLATION ANALYSIS COMPLETED")
print("========================================")
