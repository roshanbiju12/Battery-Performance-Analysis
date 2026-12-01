
import os
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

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
# 2. LOAD FEATURE DATASET
# --------------------------------------------------

df = pd.read_csv(input_path)

print("Feature dataset loaded successfully.")
print("Dataset shape:", df.shape)

# --------------------------------------------------
# 3. CALCULATE FEATURE CORRELATIONS
# --------------------------------------------------

# Keep SoH as the target for correlation analysis.
# Exclude Capacity_Ah to avoid direct target leakage.

excluded_columns = ["Capacity_Ah"]

correlation_data = df.drop(columns=excluded_columns)

correlation_matrix = correlation_data.corr(numeric_only=True)

correlations = correlation_matrix["SoH_Percent"].drop(
    labels=["SoH_Percent"]
)

# Sort by absolute correlation strength
correlations = correlations.reindex(
    correlations.abs().sort_values(ascending=False).index
)

print("\nFEATURE CORRELATION WITH SoH")
print("--------------------------------")

print(correlations.round(4).to_string())

# --------------------------------------------------
# 4. SAVE CORRELATION RESULTS
# --------------------------------------------------

correlation_df = correlations.reset_index()

correlation_df.columns = [
    "Feature",
    "Correlation_with_SoH"
]

correlation_path = os.path.join(
    reports_dir, "B0005_Feature_Correlations.csv"
)

correlation_df.to_csv(correlation_path, index=False)

# --------------------------------------------------
# 5. CREATE CORRELATION GRAPH
# --------------------------------------------------

plt.figure(figsize=(10, 6))

plt.barh(
    correlation_df["Feature"],
    correlation_df["Correlation_with_SoH"]
)

plt.xlabel("Pearson Correlation with SoH")
plt.ylabel("Feature")

plt.title(
    "Feature Correlation with Battery State of Health"
)

plt.axvline(0, linewidth=0.8)
plt.grid(axis="x", alpha=0.3)

plt.gca().invert_yaxis()

plt.tight_layout()

graph_path = os.path.join(
    graphs_dir, "B0005_Feature_Correlation.png"
)

plt.savefig(graph_path, dpi=300)
plt.close()

# --------------------------------------------------
# 6. DISPLAY RESULTS
# --------------------------------------------------

print("\nCORRELATION ANALYSIS COMPLETED")

print("\nCorrelation report saved:")
print(correlation_path)

print("\nCorrelation graph saved:")
print(graph_path)

print("\n========================================")
print("FEATURE CORRELATION ANALYSIS COMPLETED")
print("========================================")
