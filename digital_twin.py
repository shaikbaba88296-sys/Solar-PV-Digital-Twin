import numpy as np

class SolarPVDigitalTwin:
    """
    Physics-based Digital Twin for a 5 kW Rooftop Solar PV System.
    Calculates expected electrical parameters under given irradiance and temperature.
    """
    def __init__(self, rated_power_w=5000, temp_coeff=-0.004, ref_temp=25.0, ref_irradiance=1000.0):
        self.rated_power_w = rated_power_w
        self.temp_coeff = temp_coeff          # -0.4% power loss per °C above 25°C
        self.ref_temp = ref_temp              # STC Temperature (25°C)
        self.ref_irradiance = ref_irradiance  # STC Irradiance (1000 W/m^2)
        self.nominal_voltage = 240.0          # Nominal DC Bus / System Voltage (V)

    def calculate_cell_temperature(self, ambient_temp, irradiance, noct=45.0):
        """Estimates PV cell temperature using Nominal Operating Cell Temperature (NOCT)."""
        return ambient_temp + ((noct - 20.0) / 800.0) * irradiance

    def predict_ideal_output(self, irradiance, ambient_temp):
        """Returns ideal expected Voltage (V), Current (A), Power (W), and Efficiency (%)."""
        if irradiance <= 5.0:
            return {
                "cell_temp_c": round(ambient_temp, 2),
                "expected_voltage_v": 0.0,
                "expected_current_a": 0.0,
                "expected_power_w": 0.0,
                "expected_efficiency": 0.0
            }

        cell_temp = self.calculate_cell_temperature(ambient_temp, irradiance)
        temp_factor = 1.0 + self.temp_coeff * (cell_temp - self.ref_temp)
        
        # Ideal DC Power output
        expected_power = self.rated_power_w * (irradiance / self.ref_irradiance) * temp_factor
        expected_power = max(0.0, expected_power)

        # Voltage slightly drops with higher cell temperature
        expected_voltage = self.nominal_voltage * (1.0 - 0.0025 * (cell_temp - self.ref_temp))
        expected_current = expected_power / expected_voltage if expected_voltage > 0 else 0.0
        
        # Standard panel efficiency (~20% at STC) adjusted for temperature
        expected_eff = 20.0 * temp_factor

        return {
            "cell_temp_c": round(cell_temp, 2),
            "expected_voltage_v": round(expected_voltage, 2),
            "expected_current_a": round(expected_current, 2),
            "expected_power_w": round(expected_power, 2),
            "expected_efficiency": round(expected_eff, 2)
        }