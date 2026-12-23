from dataclasses import dataclass
import math


@dataclass
class FFPIDParams:
    heater_max_power_w: float = 2000.0
    chamber_thermal_capacity_j_per_k: float = 1500.0
    material_specific_heat_j_per_kg_k: float = 900.0
    heat_loss_coeff_w_per_k: float = 8.0
    ambient_temp_c: float = 25.0
    measured_mass_kg: float = 0.0
    # Same gains as PIDController scaled to Watts (20 W per %)
    kp_w_per_c: float = 124.8
    ki_w_per_c_s: float = 1.048
    kd_w_s_per_c: float = 240.0
    derivative_filter_alpha: float = 0.35
    ramp_power_fraction: float = 0.90


class FeedforwardPIDController:
    name = "FF+PID"

    def __init__(self, params=None):
        self.params = FFPIDParams() if params is None else FFPIDParams(**params.__dict__)
        self.reset()

    @property
    def effective_capacity_j_per_k(self):
        return self.params.chamber_thermal_capacity_j_per_k + self.params.measured_mass_kg * self.params.material_specific_heat_j_per_kg_k

    def update_measured_mass(self, new_mass_kg):
        if new_mass_kg < 0 or not math.isfinite(new_mass_kg):
            raise ValueError("mass must be >= 0")
        self.params.measured_mass_kg = float(new_mass_kg)

    def reset(self):
        self.ref_temp_c = None
        self.accumulated_error = 0.0
        self.previous_error = None
        self.filtered_error_rate = 0.0
        self.last_p_ff_w = 0.0
        self.last_p_pid_w = 0.0
        self.last_output_pct = 0.0

    def compute(self, setpoint_c, measured_temp_c, dt_s):
        if not math.isfinite(dt_s) or dt_s <= 0:
            raise ValueError("dt_s must be > 0")
        if not math.isfinite(measured_temp_c):
            self.last_p_ff_w = 0.0
            self.last_p_pid_w = 0.0
            self.last_output_pct = 0.0
            return 0.0

        c_eff = self.effective_capacity_j_per_k
        h = self.params.heat_loss_coeff_w_per_k

        if self.ref_temp_c is None:
            self.ref_temp_c = measured_temp_c
            ref_rate = 0.0
        else:
            rem = setpoint_c - self.ref_temp_c
            if abs(rem) < 1e-5:
                self.ref_temp_c = setpoint_c
                ref_rate = 0.0
            else:
                q_loss = h * (self.ref_temp_c - self.params.ambient_temp_c)
                usable = self.params.ramp_power_fraction * max(0.0, self.params.heater_max_power_w - q_loss)
                max_rate = usable / c_eff
                if rem > 0:
                    ref_rate = min(rem / dt_s, max_rate)
                else:
                    ref_rate = max(rem / dt_s, -max(0.0, q_loss) / c_eff)
                self.ref_temp_c += ref_rate * dt_s

        p_ff = c_eff * ref_rate + h * (measured_temp_c - self.params.ambient_temp_c)

        err = self.ref_temp_c - measured_temp_c
        p_w = self.params.kp_w_per_c * err
        raw_rate = 0.0 if self.previous_error is None else (err - self.previous_error) / dt_s
        a = self.params.derivative_filter_alpha
        self.filtered_error_rate = a * self.filtered_error_rate + (1.0 - a) * raw_rate
        d_w = self.params.kd_w_s_per_c * self.filtered_error_rate

        cand_int = self.accumulated_error + err * dt_s
        i_cand = self.params.ki_w_per_c_s * cand_int
        p_max = self.params.heater_max_power_w
        p_raw = p_ff + p_w + i_cand + d_w

        if (p_raw > p_max and err > 0) or (p_raw < 0 and err < 0):
            i_w = self.params.ki_w_per_c_s * self.accumulated_error
        else:
            self.accumulated_error = cand_int
            i_w = i_cand

        p_pid = p_w + i_w + d_w
        p_cmd = min(max(p_ff + p_pid, 0.0), p_max)
        duty = (p_cmd / p_max) * 100.0

        self.previous_error = err
        self.last_p_ff_w = p_ff
        self.last_p_pid_w = p_pid
        self.last_output_pct = duty
        return duty
