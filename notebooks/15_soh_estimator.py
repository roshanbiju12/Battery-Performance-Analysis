
import os
import json
import math
import joblib
import pandas as pd

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

project_path = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

models_dir = os.path.join(project_path, "models")

model_path = os.path.join(
    models_dir, "Final_SoH_Model.joblib"
)

metadata_path = os.path.join(
    models_dir, "Final_SoH_Model_Metadata.json"
)

# --------------------------------------------------
# 2. LOAD TRAINED MODEL
# --------------------------------------------------

model = joblib.load(model_path)

with open(metadata_path, "r") as file:
    metadata = json.load(file)

minimum_energy = metadata[
    "minimum_training_relative_energy"
]

maximum_energy = metadata[
    "maximum_training_relative_energy"
]

# --------------------------------------------------
# 3. BATTERY SOH ESTIMATION FUNCTION
# --------------------------------------------------

def estimate_soh(initial_energy, current_energy):

    if not math.isfinite(initial_energy):
        raise ValueError("Initial energy must be finite.")

    if not math.isfinite(current_energy):
        raise ValueError("Current energy must be finite.")

    if initial_energy <= 0:
        raise ValueError(
            "Initial energy must be greater than zero."
        )

    if current_energy < 0:
        raise ValueError(
            "Current energy cannot be negative."
        )

    relative_energy = (
        current_energy / initial_energy
    ) * 100

    if not math.isfinite(relative_energy):
        raise ValueError("Invalid relative energy.")

    if not minimum_energy <= relative_energy <= maximum_energy:
        raise ValueError(
            "Relative energy is outside the validated "
            "model input range."
        )

    input_data = pd.DataFrame({
        "Relative_Energy_Percent": [relative_energy]
    })

    estimated_soh = float(
        model.predict(input_data)[0]
    )

    capacity_loss = 100 - estimated_soh

    return relative_energy, estimated_soh, capacity_loss


# --------------------------------------------------
# 4. INTERACTIVE APPLICATION
# --------------------------------------------------

print("\n========================================")
print("BATTERY STATE OF HEALTH ESTIMATOR")
print("========================================")

print("Model loaded successfully.")
print("Model: Normalized Energy Linear Regression")

print(
    "Training input range:",
    round(minimum_energy, 2),
    "to",
    round(maximum_energy, 2),
    "%"
)

while True:

    try:

        print("\nEnter battery discharge measurements:")

        initial_energy = float(
            input("Initial discharge energy (Wh): ")
        )

        current_energy = float(
            input("Current discharge energy (Wh): ")
        )

        relative_energy, soh, loss = estimate_soh(
            initial_energy,
            current_energy
        )

        print("\nESTIMATION RESULTS")
        print("--------------------------------")

        print(
            "Initial energy:",
            round(initial_energy, 4), "Wh"
        )

        print(
            "Current energy:",
            round(current_energy, 4), "Wh"
        )

        print(
            "Relative energy:",
            round(relative_energy, 2), "%"
        )

        print(
            "Estimated SoH:",
            round(soh, 2), "%"
        )

        print(
            "Estimated capacity loss:",
            round(loss, 2), "%"
        )

        print("\nHEALTH INDICATOR")
        print("--------------------------------")

        if soh >= 90:
            print("High retained capacity")

        elif soh >= 80:
            print("Moderate capacity degradation")

        elif soh >= 70:
            print("Significant capacity degradation")

        else:
            print("Advanced capacity degradation")

        print(
            "\nNote: These are illustrative capacity "
            "categories, not battery safety ratings."
        )

    except ValueError as error:

        print("\nError:", error)

    repeat = input(
        "\nEstimate another battery? (y/n): "
    ).strip().lower()

    if repeat != "y":
        break

print("\n========================================")
print("BATTERY SOH ESTIMATOR CLOSED")
print("========================================")
