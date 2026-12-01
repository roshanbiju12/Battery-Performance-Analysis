
import os
import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

project_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

reports_dir = os.path.join(project_path, "reports")
graphs_dir = os.path.join(project_path, "graphs")

input_path = os.path.join(
    reports_dir, "B0005_Feature_Dataset.csv"
)

os.makedirs(reports_dir, exist_ok=True)
os.makedirs(graphs_dir, exist_ok=True)

# --------------------------------------------------
# 2. LOAD DATASET
# --------------------------------------------------

df = pd.read_csv(input_path)

print("Feature dataset loaded successfully.")
print("Total samples:", len(df))

# --------------------------------------------------
# 3. SELECT INPUT FEATURES AND TARGET
# --------------------------------------------------

selected_features = [
    "Energy_Wh",
    "Mean_Voltage",
    "Mean_Temperature",
    "Max_Temperature",
    "Duration_Hours"
]

X = df[selected_features]
y = df["SoH_Percent"]

# --------------------------------------------------
# 4. CHRONOLOGICAL TRAIN-TEST SPLIT
# --------------------------------------------------

split_index = int(len(df) * 0.8)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

print("\nDATASET SPLIT")
print("--------------------------------")
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

print("\nSelected input features:")
for feature in selected_features:
    print("-", feature)

# --------------------------------------------------
# 5. DEFINE MODELS
# --------------------------------------------------

models = {
    "Mean Baseline": DummyRegressor(strategy="mean"),

    "Linear Regression": LinearRegression(),

    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        max_depth=5,
        min_samples_leaf=3,
        random_state=42
    )
}

results = []
predictions = pd.DataFrame({
    "Cycle": df["Cycle"].iloc[split_index:].values,
    "Actual_SoH": y_test.values
})

# --------------------------------------------------
# 6. TRAIN AND EVALUATE MODELS
# --------------------------------------------------

for model_name, model in models.items():

    print("\nTraining:", model_name)

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)

    rmse = np.sqrt(
        mean_squared_error(y_test, y_pred)
    )

    r2 = r2_score(y_test, y_pred)

    results.append({
        "Model": model_name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

    predictions[model_name.replace(" ", "_")] = y_pred

    print("MAE:", round(mae, 4))
    print("RMSE:", round(rmse, 4))
    print("R-squared:", round(r2, 4))

# --------------------------------------------------
# 7. SAVE MODEL COMPARISON
# --------------------------------------------------

results_df = pd.DataFrame(results)

comparison_path = os.path.join(
    reports_dir, "B0005_Multi_Feature_Model_Comparison.csv"
)

results_df.to_csv(comparison_path, index=False)

# --------------------------------------------------
# 8. SAVE PREDICTIONS
# --------------------------------------------------

prediction_path = os.path.join(
    reports_dir, "B0005_Multi_Feature_Predictions.csv"
)

predictions.to_csv(prediction_path, index=False)

# --------------------------------------------------
# 9. DISPLAY FINAL RESULTS
# --------------------------------------------------

print("\n========================================")
print("MULTI-FEATURE MODEL COMPARISON")
print("========================================")

print(results_df.round(4).to_string(index=False))

print("\nActual vs predicted SoH (first 10 test cycles):")

print(
    predictions.head(10).round(3).to_string(index=False)
)

print("\nComparison report saved:")
print(comparison_path)

print("\nPrediction results saved:")
print(prediction_path)

print("\n========================================")
print("MULTI-FEATURE ANALYSIS COMPLETED")
print("========================================")
