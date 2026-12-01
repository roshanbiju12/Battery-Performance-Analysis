
# Lithium-Ion Battery Degradation Analysis and State of Health Estimation

## Project Overview

This project investigates lithium-ion battery degradation and develops a data-driven State of Health (SoH) estimation model using the NASA Battery Aging Dataset.

The project combines battery engineering, electrical and thermal data analysis, feature engineering, machine learning and cross-battery validation.

The primary objective is to develop an accurate and interpretable SoH estimator using normalized discharge energy.

## Project Objectives

- Analyze lithium-ion battery capacity degradation.
- Investigate voltage, current and temperature characteristics.
- Extract meaningful features from discharge measurements.
- Compare machine learning regression algorithms.
- Identify important indicators of battery degradation.
- Improve cross-battery model generalization.
- Develop a reusable battery SoH estimation application.

## Dataset

Source: NASA Prognostics Center of Excellence (PCoE) Battery Data Set.

[NASA Battery Dataset Repository](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/)

Four lithium-ion battery cells were investigated.

| Battery | Discharge Cycles | Initial Capacity (Ah) | Final Capacity (Ah) | Final SoH (%) |
|---|---:|---:|---:|---:|
| B0005 | 168 | 1.8565 | 1.3251 | 71.38 |
| B0006 | 168 | 2.0353 | 1.1857 | 58.25 |
| B0007 | 168 | 1.8911 | 1.4325 | 75.75 |
| B0018 | 132 | 1.8550 | 1.3411 | 72.29 |

Total discharge cycles analyzed: **636**

## Technologies Used

- Python
- NumPy
- Pandas
- SciPy
- Matplotlib
- Scikit-learn
- Joblib
- Visual Studio Code
- Git and GitHub for version control and documentation

## Methodology

1. MATLAB dataset loading and exploration
2. Battery capacity degradation analysis
3. State of Health calculation
4. Electrical and thermal data analysis
5. Machine learning regression experiments
6. Discharge feature extraction
7. Feature correlation analysis
8. Feature ablation analysis
9. Cross-battery validation
10. Discharge energy normalization
11. Leave-One-Battery-Out cross-validation
12. Final model training and serialization
13. Interactive SoH estimation application

## Engineering Calculations

### State of Health

SoH (%) = (Current Capacity / Initial Capacity) × 100

### Discharge Energy

Discharge energy is calculated by numerically integrating electrical power over the discharge duration.

Electrical Power (W) = |Voltage × Current|

Energy (Wh) = Integrated Power over Time / 3600

### Relative Discharge Energy

Relative Energy (%) = (Current Energy / Initial Energy) × 100

## Battery Degradation Analysis

![Battery Degradation](graphs/Final_Visualizations/01_Battery_Degradation.png)

Battery B0006 exhibited the greatest relative capacity degradation, while B0007 retained the highest relative capacity at the end of its recorded discharge cycles.

![Battery Capacity Comparison](graphs/Final_Visualizations/06_Battery_Capacity_Comparison.png)

## Initial Machine Learning Experiments

The initial experiments used battery B0005 with a chronological training and testing split.

Training samples: 134

Testing samples: 34

| Model | MAE (pp) | RMSE (pp) | R² |
|---|---:|---:|---:|
| Linear Regression | 1.6618 | 2.0913 | -2.0554 |
| Polynomial Regression | 5.1308 | 5.5889 | -20.8213 |
| Random Forest | 2.7398 | 2.9896 | -5.2440 |

Cycle number alone was insufficient for reliable extrapolation of battery degradation.

## Feature Engineering

The following discharge characteristics were extracted:

- Mean, minimum and maximum voltage
- Voltage standard deviation
- Mean and maximum temperature
- Temperature standard deviation
- Mean and maximum current magnitude
- Discharge duration
- Discharge energy
- Discharge capacity

Capacity was used to calculate the target SoH and was not used as a model input.

## Feature Ablation Analysis

| Feature Group | MAE (pp) | RMSE (pp) | R² |
|---|---:|---:|---:|
| Cycle Only | 1.6618 | 2.0913 | -2.0554 |
| Energy Only | 0.0425 | 0.0523 | 0.9981 |
| Without Energy | 0.3859 | 0.5331 | 0.8015 |
| All Five Features | 0.0206 | 0.0261 | 0.9995 |

Discharge energy was identified as a particularly informative individual feature for post-discharge SoH estimation.

## Cross-Battery Validation

Models trained on B0005 were evaluated on B0006, B0007 and B0018 without retraining.

Absolute discharge energy produced systematic estimation errors due in part to differences in initial battery characteristics.

Normalizing discharge energy significantly improved cross-battery performance.

| Model | Mean MAE (pp) | Mean RMSE (pp) | Mean R² |
|---|---:|---:|---:|
| Absolute Energy | 3.0051 | 3.0662 | 0.8778 |
| Direct Energy Baseline | 0.9176 | 1.1084 | 0.9873 |
| Normalized Energy | 0.2273 | 0.2729 | 0.9992 |

## Leave-One-Battery-Out Validation

Three batteries were used for training and the remaining battery was used for testing. This procedure was repeated for all four batteries.

| Model | Mean MAE (pp) | Mean RMSE (pp) | Mean R² |
|---|---:|---:|---:|
| Absolute Energy | 3.0506 | 3.0948 | 0.8891 |
| Direct Energy Baseline | 0.9058 | 1.0912 | 0.9879 |
| Normalized Energy | 0.2321 | 0.2800 | 0.9990 |

Normalized Energy Linear Regression achieved a 92.4% reduction in mean MAE compared with Absolute Energy Linear Regression.

![Model Performance](graphs/Final_Visualizations/02_Model_Performance.png)

## Final Model Performance

- Mean LOBO MAE: 0.2321 percentage points
- Mean LOBO RMSE: 0.2800 percentage points
- Mean LOBO R²: 0.9990
- Pooled MAE: 0.2294 percentage points
- Pooled RMSE: 0.3069 percentage points
- Mean residual: -0.0368 percentage points
- Maximum absolute validation error: 0.7740 percentage points
- Out-of-fold predictions: 636

![Actual vs Estimated SoH](graphs/Final_Visualizations/03_Actual_vs_Estimated_SoH.png)

### Residual Analysis

![Residual Analysis](graphs/Final_Visualizations/04_Residual_Analysis.png)

### Error Distribution

![Error Distribution](graphs/Final_Visualizations/05_Error_Distribution.png)

## Final SoH Estimation Model

The selected model is Linear Regression using normalized discharge energy.

The final model was trained using all 636 discharge cycles.

Final regression equation:

Estimated SoH (%) = 0.924077 × Relative Energy (%) + 7.002808

The trained model is saved using Joblib.

- `models/Final_SoH_Model.joblib`
- `models/Final_SoH_Model_Metadata.json`

The reported validation metrics correspond to the earlier leave-one-battery-out experiments, not independent testing of the final model fitted on all four batteries.

## Interactive Battery SoH Estimator

The project includes a command-line application that accepts initial and current discharge energy measurements.

Example:

| Parameter | Value |
|---|---:|
| Initial Energy | 7.5 Wh |
| Current Energy | 6.0 Wh |
| Relative Energy | 80.00% |
| Estimated SoH | 80.93% |
| Estimated Capacity Loss | 19.07% |

The application also checks input validity and rejects relative energy values outside the observed training range.

## Project Structure

    Battery_Performance_Analysis/
    |
    |-- dataset/
    |   |-- NASA_Battery_Data/
    |
    |-- notebooks/
    |   |-- 01–16 Python analysis scripts
    |
    |-- graphs/
    |   |-- Final_Visualizations/
    |
    |-- models/
    |   |-- Final_SoH_Model.joblib
    |   |-- Final_SoH_Model_Metadata.json
    |
    |-- reports/
    |-- README.md
    |-- requirements.txt
    |-- .gitignore

## Installation

Create a Python virtual environment:

    python -m venv .venv

Activate the environment on Windows:

    .\.venv\Scripts\Activate.ps1

Install dependencies:

    python -m pip install -r requirements.txt

## Dataset Preparation

Download the Battery Data Set from the NASA PCoE repository.

Place the following MATLAB files inside:

    dataset/NASA_Battery_Data/

Required files:

- B0005.mat
- B0006.mat
- B0007.mat
- B0018.mat

The raw dataset is excluded from this repository.

## Reproducing the Final Model

Run the following scripts in order from the project root:

    python notebooks/11_cross_battery_validation.py
    python notebooks/12_normalized_energy_model.py
    python notebooks/13_leave_one_battery_out.py
    python notebooks/14_final_soh_model.py
    python notebooks/16_final_visualizations.py

To launch the interactive estimator:

    python notebooks/15_soh_estimator.py

Earlier numbered scripts document the initial exploratory and machine learning experiments.

Only load serialized model files from trusted sources.

## Key Engineering Findings

- Cycle number alone was insufficient for accurate degradation extrapolation.
- Discharge energy was strongly associated with capacity-based SoH.
- More complex machine learning models did not necessarily provide better generalization.
- Energy normalization reduced battery-specific systematic errors.
- Normalized Energy Linear Regression achieved the lowest mean validation error among the evaluated approaches.

## Limitations

- Only four lithium-ion battery cells were investigated.
- The model requires an initial discharge energy reference.
- Complete discharge measurements are required for estimation.
- The model estimates current SoH after discharge rather than forecasting future degradation.
- Energy and capacity are derived from the same discharge process and are strongly related.
- Model development involved examining all four batteries. Consequently, LOBO validation represents internal evaluation rather than completely independent external validation.
- Performance under different battery chemistries, temperatures and operating conditions has not been established.
- The model is a research and portfolio prototype, not a certified battery management or safety system.

## Future Improvements

- Independent validation using additional battery datasets.
- Partial-discharge SoH estimation.
- Evaluation under different operating temperatures and discharge rates.
- Remaining Useful Life (RUL) forecasting.
- Investigation of battery management system integration.

## Conclusion

This project demonstrates the importance of physically meaningful feature engineering in lithium-ion battery health estimation.

A simple Linear Regression model using normalized discharge energy achieved a mean absolute error of 0.2321 percentage points across four internal battery-level validation folds.

The results highlight the potential of energy-based battery diagnostics while emphasizing the need for independent external validation before practical deployment.

## Acknowledgements

NASA Ames Research Center, Prognostics Center of Excellence, for providing the publicly available Battery Data Set used in this project.
