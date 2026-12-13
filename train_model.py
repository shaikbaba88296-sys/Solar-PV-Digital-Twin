import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from digital_twin import SolarPVDigitalTwin

print("Generating synthetic historical Solar PV dataset...")
np.random.seed(42)
n_samples = 4000

twin = SolarPVDigitalTwin(rated_power_w=5000)

# Generate realistic daytime weather & time features
hours = np.random.uniform(6, 18, n_samples)
# Bell-curve solar irradiance peaking around 12:30 PM
base_irradiance = 1000 * np.exp(-((hours - 12.5) ** 2) / (2 * 2.5 ** 2))
irradiance = np.clip(base_irradiance + np.random.normal(0, 60, n_samples), 0, 1100)
ambient_temp = 22 + 12 * np.exp(-((hours - 14.0) ** 2) / (2 * 3.5 ** 2)) + np.random.normal(0, 1.5, n_samples)

data = []
for h, irr, temp in zip(hours, irradiance, ambient_temp):
    ideal = twin.predict_ideal_output(irr, temp)
    exp_p = ideal["expected_power_w"]
    
    # Assign operating condition: 0=Normal, 1=Dust Accumulation, 2=Partial Shading, 3=Panel Fault
    condition = np.random.choice([0, 1, 2, 3], p=[0.65, 0.15, 0.12, 0.08])
    
    if condition == 0:    # Normal healthy operation
        actual_p = exp_p * np.random.uniform(0.95, 1.01)
    elif condition == 1:  # Dust (15% - 30% steady loss)
        actual_p = exp_p * np.random.uniform(0.70, 0.85)
    elif condition == 2:  # Partial Shading (35% - 60% drop)
        actual_p = exp_p * np.random.uniform(0.40, 0.65)
    else:                 # Severe Cell/Wiring Fault (>65% drop)
        actual_p = exp_p * np.random.uniform(0.05, 0.30)

    power_ratio = (actual_p / exp_p) if exp_p > 10 else 1.0
    data.append([h, irr, temp, exp_p, actual_p, power_ratio, condition])

df = pd.DataFrame(data, columns=[
    "hour", "irradiance", "ambient_temp", "expected_power", "actual_power", "power_ratio", "fault_label"
])

# 1. Train Energy Prediction Model (Predicts Expected Power from Hour, Irradiance, Ambient Temp)
X_reg = df[["hour", "irradiance", "ambient_temp"]]
y_reg = df["expected_power"]
energy_predictor = RandomForestRegressor(n_estimators=100, random_state=42)
energy_predictor.fit(X_reg, y_reg)

# 2. Train Fault Diagnosis Classifier (Detects Normal vs Dust vs Shading vs Fault)
X_clf = df[["irradiance", "ambient_temp", "expected_power", "actual_power", "power_ratio"]]
y_clf = df["fault_label"]
fault_classifier = RandomForestClassifier(n_estimators=100, random_state=42)
fault_classifier.fit(X_clf, y_clf)

# Save both trained models
joblib.dump({
    "energy_predictor": energy_predictor,
    "fault_classifier": fault_classifier
}, "solar_ai_model.pkl")

print("Success! AI models trained and saved as 'solar_ai_model.pkl'.")
