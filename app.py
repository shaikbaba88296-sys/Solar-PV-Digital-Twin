from flask import Flask, render_template, jsonify, request
import numpy as np
import joblib
from datetime import datetime
from digital_twin import SolarPVDigitalTwin

app = Flask(__name__)

# Load trained AI models & initialize Digital Twin
models = joblib.load("solar_ai_model.pkl")
energy_predictor = models["energy_predictor"]
fault_classifier = models["fault_classifier"]
twin = SolarPVDigitalTwin(rated_power_w=5000)

# Global simulation state (Controlled from Dashboard buttons)
sim_state = {
    "mode": "normal",        # normal | dust | shading | fault
    "irradiance": 850.0,     # W/m^2
    "ambient_temp": 31.0     # °C
}

FAULT_NAMES = {
    0: {"status": "Healthy / Normal", "level": "success", "advice": "System operating at optimal efficiency."},
    1: {"status": "Dust Accumulation Detected", "level": "warning", "advice": "Panel surface dust detected (~20% loss). Schedule cleaning."},
    2: {"status": "Partial Shading Alert", "level": "warning", "advice": "Shadow obstruction detected (~45% drop). Check nearby trees/objects."},
    3: {"status": "Critical Panel / Wiring Fault", "level": "danger", "advice": "Severe power drop (>70%). Inspect inverter, string fuse, or bypass diodes."}
}

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/set_mode", methods=["POST"])
def set_mode():
    data = request.json
    if "mode" in data:
        sim_state["mode"] = data["mode"]
    if "irradiance" in data:
        sim_state["irradiance"] = float(data["irradiance"])
    if "ambient_temp" in data:
        sim_state["ambient_temp"] = float(data["ambient_temp"])
    return jsonify({"ok": True, "state": sim_state})

@app.route("/api/live_data")
def live_data():
    # Add slight natural sensor fluctuations
    irr = max(0.0, sim_state["irradiance"] + np.random.normal(0, 12))
    temp = sim_state["ambient_temp"] + np.random.normal(0, 0.3)
    
    # 1. Digital Twin Ideal Calculation
    ideal = twin.predict_ideal_output(irr, temp)
    exp_p = ideal["expected_power_w"]
    exp_v = ideal["expected_voltage_v"]
    exp_i = ideal["expected_current_a"]

    # 2. Simulate Physical Solar Array Output based on selected condition
    mode = sim_state["mode"]
    if mode == "normal":
        factor = np.random.uniform(0.96, 1.00)
        v_factor = np.random.uniform(0.98, 1.01)
    elif mode == "dust":
        factor = np.random.uniform(0.75, 0.82)
        v_factor = np.random.uniform(0.96, 0.99)
    elif mode == "shading":
        factor = np.random.uniform(0.48, 0.58)
        v_factor = np.random.uniform(0.85, 0.92)
    else:  # fault
        factor = np.random.uniform(0.15, 0.25)
        v_factor = np.random.uniform(0.50, 0.70)

    act_p = round(exp_p * factor, 2)
    act_v = round(exp_v * v_factor, 2)
    act_i = round(act_p / act_v, 2) if act_v > 0 else 0.0
    act_eff = round(ideal["expected_efficiency"] * factor, 2)
    power_ratio = (act_p / exp_p) if exp_p > 10 else 1.0

    # 3. AI Fault Diagnosis Prediction
    features = np.array([[irr, temp, exp_p, act_p, power_ratio]])
    pred_code = int(fault_classifier.predict(features)[0])
    diagnosis = FAULT_NAMES[pred_code]

    # 4. 24-Hour AI Energy Forecast (6 AM to 6 PM)
    forecast_hours = list(range(6, 19))
    forecast_kw = []
    for h in forecast_hours:
        sim_irr = 980 * np.exp(-((h - 12.5) ** 2) / (2 * 2.4 ** 2))
        sim_temp = 23 + 11 * np.exp(-((h - 14.0) ** 2) / (2 * 3.5 ** 2))
        pred_w = energy_predictor.predict(np.array([[h, sim_irr, sim_temp]]))[0]
        forecast_kw.append(round(max(0, pred_w) / 1000.0, 2))

    return jsonify({
        "timestamp": datetime.now().strftime("%H:%M:%S"),
        "environment": {
            "irradiance": round(irr, 1),
            "ambient_temp": round(temp, 1),
            "cell_temp": ideal["cell_temp_c"]
        },
        "digital_twin": {
            "power_w": exp_p,
            "voltage_v": exp_v,
            "current_a": exp_i,
            "efficiency": ideal["expected_efficiency"]
        },
        "physical_panel": {
            "power_w": act_p,
            "voltage_v": act_v,
            "current_a": act_i,
            "efficiency": act_eff
        },
        "ai_diagnosis": {
            "code": pred_code,
            "status": diagnosis["status"],
            "level": diagnosis["level"],
            "advice": diagnosis["advice"],
            "health_score": round(min(100.0, power_ratio * 100), 1)
        },
        "forecast": {
            "hours": [f"{h}:00" for h in forecast_hours],
            "power_kw": forecast_kw,
            "total_daily_kwh": round(sum(forecast_kw), 2)
        }
    })

if __name__ == "__main__":
    app.run(debug=True, port=5000)