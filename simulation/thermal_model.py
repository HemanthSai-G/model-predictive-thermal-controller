from collections import deque
from dataclasses import dataclass
import math

ABS_ZERO = -273.15


@dataclass
class ThermalModelParams:
    initial_temp_c: float = 25.0
    ambient_temp_c: float = 25.0
    heater_max_power_w: float = 2000.0
    chamber_thermal_capacity_j_per_k: float = 1500.0
    material_mass_kg: float = 0.0
    material_specific_heat_j_per_kg_k: float = 900.0
    heat_loss_coeff_w_per_k: float = 8.0
    external_heat_load_w: float = 0.0
    dead_time_s: float = 0.0
    heater_thermal_capacity_j_per_k: float = 0.0
    heater_to_chamber_coeff_w_per_k: float = 45.0


def validate_thermal_params(p):
    for k, v in p.__dict__.items():
        if not math.isfinite(v):
            raise ValueError(f"{k} must be finite")
    if p.initial_temp_c < ABS_ZERO or p.ambient_temp_c < ABS_ZERO:
        raise ValueError("temp below absolute zero")
    if p.heater_max_power_w <= 0 or p.chamber_thermal_capacity_j_per_k <= 0:
        raise ValueError("power and chamber capacity must be > 0")
    if p.material_mass_kg < 0 or p.material_specific_heat_j_per_kg_k < 0:
        raise ValueError("mass and cp cannot be negative")
    if p.material_mass_kg > 0 and p.material_specific_heat_j_per_kg_k <= 0:
        raise ValueError("cp must be > 0 when mass > 0")
    if p.heat_loss_coeff_w_per_k < 0 or p.external_heat_load_w < 0:
        raise ValueError("heat loss coeff and external load cannot be negative")
    if p.dead_time_s < 0 or p.heater_thermal_capacity_j_per_k < 0:
        raise ValueError("dead time and heater capacity cannot be negative")
    if p.heater_thermal_capacity_j_per_k > 0 and p.heater_to_chamber_coeff_w_per_k <= 0:
        raise ValueError("heater coupling coeff must be > 0")


class ThermalChamber:
    def __init__(self, params):
        validate_thermal_params(params)
        self.params = ThermalModelParams(**params.__dict__)
        self.temperature_c = float(params.initial_temp_c)
        self.heater_element_temp_c = float(params.initial_temp_c)
        self._delay_buf = None
        self._delay_dt = None

    @property
    def chamber_capacity_j_per_k(self):
        return self.params.chamber_thermal_capacity_j_per_k

    @property
    def load_capacity_j_per_k(self):
        return self.params.material_mass_kg * self.params.material_specific_heat_j_per_kg_k

    @property
    def effective_capacity_j_per_k(self):
        return self.chamber_capacity_j_per_k + self.load_capacity_j_per_k

    @property
    def thermal_time_constant_s(self):
        if self.params.heat_loss_coeff_w_per_k == 0:
            return float("inf")
        return self.effective_capacity_j_per_k / self.params.heat_loss_coeff_w_per_k

    def check_euler_stability(self, dt_s):
        if not math.isfinite(dt_s) or dt_s <= 0:
            raise ValueError("dt must be positive")
        tau = self.thermal_time_constant_s
        if math.isfinite(tau) and dt_s >= 2.0 * tau:
            raise ValueError(f"dt={dt_s} too large for Euler stability (limit {2*tau:.1f}s)")
        if self.params.heater_thermal_capacity_j_per_k > 0:
            tau_h = self.params.heater_thermal_capacity_j_per_k / self.params.heater_to_chamber_coeff_w_per_k
            if dt_s >= 2.0 * tau_h:
                raise ValueError(f"dt={dt_s} too large for heater node (limit {2*tau_h:.1f}s)")

    def reset(self):
        self.temperature_c = float(self.params.initial_temp_c)
        self.heater_element_temp_c = float(self.params.initial_temp_c)
        self._delay_buf = None
        self._delay_dt = None

    def _delayed_power(self, p_w, dt_s):
        if self.params.dead_time_s <= 0:
            return p_w
        n = max(1, int(round(self.params.dead_time_s / dt_s)))
        if self._delay_buf is None or self._delay_dt != dt_s:
            self._delay_buf = deque([0.0] * n, maxlen=n)
            self._delay_dt = dt_s
        out = self._delay_buf[0]
        self._delay_buf.append(p_w)
        return out

    def apply_sudden_load(self, added_mass_kg, added_specific_heat_j_per_kg_k, load_temp_c, added_external_heat_load_w=0.0):
        if added_mass_kg < 0 or added_external_heat_load_w < 0 or load_temp_c < ABS_ZERO:
            raise ValueError("invalid sudden load params")
        if added_mass_kg > 0 and added_specific_heat_j_per_kg_k <= 0:
            raise ValueError("added cp must be > 0")

        c_old = self.effective_capacity_j_per_k
        c_add = added_mass_kg * added_specific_heat_j_per_kg_k
        if c_add > 0:
            self.temperature_c = (c_old * self.temperature_c + c_add * load_temp_c) / (c_old + c_add)
            if self.params.material_mass_kg == 0:
                self.params.material_mass_kg = added_mass_kg
                self.params.material_specific_heat_j_per_kg_k = added_specific_heat_j_per_kg_k
            else:
                total_c_load = self.load_capacity_j_per_k + c_add
                self.params.material_mass_kg = total_c_load / self.params.material_specific_heat_j_per_kg_k
        self.params.external_heat_load_w += added_external_heat_load_w

    def step(self, heater_duty_pct, dt_s):
        self.check_euler_stability(dt_s)
        duty = min(max(float(heater_duty_pct), 0.0), 100.0)
        p_cmd = self.params.heater_max_power_w * (duty / 100.0)
        p_eff = self._delayed_power(p_cmd, dt_s)

        c_eff = self.effective_capacity_j_per_k
        q_loss = self.params.heat_loss_coeff_w_per_k * (self.temperature_c - self.params.ambient_temp_c)
        q_load = self.params.external_heat_load_w

        if self.params.heater_thermal_capacity_j_per_k > 0:
            c_h = self.params.heater_thermal_capacity_j_per_k
            h_hc = self.params.heater_to_chamber_coeff_w_per_k
            q_hc = h_hc * (self.heater_element_temp_c - self.temperature_c)
            d_th = (p_eff - q_hc) / c_h
            d_t = (q_hc - q_loss - q_load) / c_eff
            self.heater_element_temp_c += d_th * dt_s
            self.temperature_c += d_t * dt_s
        else:
            d_t = (p_eff - q_loss - q_load) / c_eff
            self.temperature_c += d_t * dt_s
            self.heater_element_temp_c = self.temperature_c

        if self.temperature_c < ABS_ZERO:
            self.temperature_c = ABS_ZERO

        return {
            "actual_temp_c": self.temperature_c,
            "heater_element_temp_c": self.heater_element_temp_c,
            "heater_duty_pct": duty,
            "p_heater_w": p_cmd,
            "p_delayed_w": p_eff,
            "q_loss_w": q_loss,
            "q_load_w": q_load,
            "c_eff_j_per_k": c_eff,
            "d_temp_dt_c_per_s": d_t,
        }
