
import os
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


# Project paths
project_path = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

reports_dir = os.path.join(project_path, "reports")
graphs_dir = os.path.join(project_path, "graphs")

os.makedirs(reports_dir, exist_ok=True)
os.makedirs(graphs_dir, exist_ok=True)


# Model performance results
comparison = pd.DataFrame({

    "Model": [
        "Linear Regression",
        "Polynomial Regression",
        "Random Forest"
    ],

    "MAE (%)": [
        1.6618,
        5.1308,
        2.7398
    ],

    "RMSE (%)": [
        2.0913,
        5.5889,
        2.9896
    ],

    "R-squared": [
        -2.0554,
        -20.8213,
        -5.2440
    ]

})


# Display comparison
print("\nMODEL PERFORMANCE COMPARISON")
print("--------------------------------")

print(comparison.to_string(index=False))


# Save comparison CSV
comparison.to_csv(
    os.path.join(
        reports_dir,
        "Model_Performance_Comparison.csv"
    ),
    index=False
)


# Plot MAE comparison
plt.figure(figsize=(9, 5))

plt.bar(
    comparison["Model"],
    comparison["MAE (%)"]
)

plt.ylabel("Mean Absolute Error (%)")
plt.title("Model Comparison - MAE")

plt.xticks(rotation=15)
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(
    os.path.join(
        graphs_dir,
        "Model_MAE_Comparison.png"
    ),
    dpi=300
)

plt.close()


# Plot RMSE comparison
plt.figure(figsize=(9, 5))

plt.bar(
    comparison["Model"],
    comparison["RMSE (%)"]
)

plt.ylabel("Root Mean Squared Error (%)")
plt.title("Model Comparison - RMSE")

plt.xticks(rotation=15)
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(
    os.path.join(
        graphs_dir,
        "Model_RMSE_Comparison.png"
    ),
    dpi=300
)

plt.close()


print("\nComparison report and graphs saved.")
print("Reports:", reports_dir)
print("Graphs:", graphs_dir)
