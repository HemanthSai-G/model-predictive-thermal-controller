from dataclasses import dataclass
import math


@dataclass
class PIDParams:
    # Tuned for 3 kg Al nominal (tau=525s, K=2.5 C/%, zeta=1.0, wn=0.0158 rad/s)
    kp: float = 6.24
    ki: float = 0.0524
    kd: float = 12.0
    output_min_pct: float = 0.0
    output_max_pct: float = 100.0
    enable_anti_windup: bool = True
    derivative_filter_alpha: float = 0.35


def validate_pid_params(p):
    for k in ("kp", "ki", "kd", "output_min_pct", "output_max_pct", "derivative_filter_alpha"):
        if not math.isfinite(getattr(p, k)):
            raise ValueError(f"{k} must be finite")
    if p.kp < 0 or p.ki < 0 or p.kd < 0:
        raise ValueError("PID gains must be >= 0")
    if p.output_min_pct >= p.output_max_pct or p.output_min_pct < 0 or p.output_max_pct > 100:
        raise ValueError("invalid PID output limits")
    if not (0.0 <= p.derivative_filter_alpha <= 1.0):
        raise ValueError("derivative_filter_alpha must be in [0, 1]")


class PIDController:
    name = "PID"

    def __init__(self, params=None):
        self.params = PIDParams() if params is None else PIDParams(**params.__dict__)
        validate_pid_params(self.params)
        self.reset()

    def reset(self):
        self.accumulated_error = 0.0
        self.previous_error = None
        self.filtered_error_rate = 0.0
        self.last_error = 0.0
        self.last_error_rate = 0.0
        self.last_p = 0.0
        self.last_i = 0.0
        self.last_d = 0.0
        self.last_output_unclamped = 0.0
        self.last_output_pct = 0.0

    def compute(self, setpoint_c, measured_temp_c, dt_s):
        if not math.isfinite(dt_s) or dt_s <= 0:
            raise ValueError("dt_s must be > 0")
        if not math.isfinite(measured_temp_c):
            self.last_output_unclamped = 0.0
            self.last_output_pct = 0.0
            return 0.0

        err = setpoint_c - measured_temp_c
        p_term = self.params.kp * err

        if self.previous_error is None:
            raw_rate = 0.0
        else:
            raw_rate = (err - self.previous_error) / dt_s

        a = self.params.derivative_filter_alpha
        self.filtered_error_rate = a * self.filtered_error_rate + (1.0 - a) * raw_rate
        d_term = self.params.kd * self.filtered_error_rate

        cand_int = self.accumulated_error + err * dt_s
        i_cand = self.params.ki * cand_int
        u_cand = p_term + i_cand + d_term

        u_min = self.params.output_min_pct
        u_max = self.params.output_max_pct
        sat_hi = u_cand > u_max and err > 0
        sat_lo = u_cand < u_min and err < 0

        if self.params.enable_anti_windup and (sat_hi or sat_lo):
            i_term = self.params.ki * self.accumulated_error
            u_raw = p_term + i_term + d_term
        else:
            self.accumulated_error = cand_int
            i_term = i_cand
            u_raw = u_cand

        u = min(max(u_raw, u_min), u_max)

        self.previous_error = err
        self.last_error = err
        self.last_error_rate = self.filtered_error_rate
        self.last_p = p_term
        self.last_i = i_term
        self.last_d = d_term
        self.last_output_unclamped = u_raw
        self.last_output_pct = u
        return u
