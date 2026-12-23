from dataclasses import dataclass
import math
import numpy as np

ERROR_LABELS = ("Negative Large", "Negative Small", "Zero", "Positive Small", "Positive Large")
RATE_LABELS = ("Decreasing", "Stable", "Increasing")
OUTPUT_LABELS = ("Large Decrease", "Small Decrease", "Zero Change", "Small Increase", "Large Increase")

SHORT_LABELS = {
    "Negative Large": "NL", "Negative Small": "NS", "Zero": "ZE",
    "Positive Small": "PS", "Positive Large": "PL",
    "Decreasing": "DEC", "Stable": "STB", "Increasing": "INC",
    "Large Decrease": "NB", "Small Decrease": "NS", "Zero Change": "ZE",
    "Small Increase": "PS", "Large Increase": "PB",
}

# Incremental PI-type rule base: output is duty change delta_u
FUZZY_RULE_BASE = {
    ("Negative Large", "Decreasing"): "Large Decrease",
    ("Negative Large", "Stable"): "Large Decrease",
    ("Negative Large", "Increasing"): "Small Decrease",
    ("Negative Small", "Decreasing"): "Large Decrease",
    ("Negative Small", "Stable"): "Small Decrease",
    ("Negative Small", "Increasing"): "Zero Change",
    ("Zero", "Decreasing"): "Small Decrease",
    ("Zero", "Stable"): "Zero Change",
    ("Zero", "Increasing"): "Small Increase",
    ("Positive Small", "Decreasing"): "Zero Change",
    ("Positive Small", "Stable"): "Small Increase",
    ("Positive Small", "Increasing"): "Large Increase",
    ("Positive Large", "Decreasing"): "Small Increase",
    ("Positive Large", "Stable"): "Large Increase",
    ("Positive Large", "Increasing"): "Large Increase",
}


@dataclass
class FuzzyParams:
    error_range_c: float = 50.0
    error_rate_range_c_per_s: float = 1.5
    max_delta_u_pct: float = 2.0
    output_grid_points: int = 201
    rate_filter_alpha: float = 0.70


@dataclass
class FuzzyDecisionDetails:
    error_c: float
    error_rate_c_per_s: float
    error_memberships: dict
    rate_memberships: dict
    active_rules: list
    output_universe: np.ndarray
    aggregated_output: np.ndarray
    delta_u_pct: float


def validate_fuzzy_params(p):
    if p.error_range_c <= 0 or p.error_rate_range_c_per_s <= 0 or p.max_delta_u_pct <= 0:
        raise ValueError("fuzzy scaling ranges must be > 0")
    if p.output_grid_points < 21 or not (0.0 <= p.rate_filter_alpha <= 1.0):
        raise ValueError("invalid fuzzy grid or filter alpha")


def triangular_mf(x, a, b, c):
    arr = np.asarray(x, dtype=float)
    y = np.zeros_like(arr)
    if b > a:
        m = (arr >= a) & (arr <= b)
        y[m] = (arr[m] - a) / (b - a)
    if c > b:
        m = (arr > b) & (arr <= c)
        y[m] = (c - arr[m]) / (c - b)
    y[arr == b] = 1.0
    return np.clip(y, 0.0, 1.0)


def trapezoidal_mf(x, a, b, c, d):
    arr = np.asarray(x, dtype=float)
    y = np.zeros_like(arr)
    if b > a:
        m = (arr > a) & (arr < b)
        y[m] = (arr[m] - a) / (b - a)
    y[(arr >= b) & (arr <= c)] = 1.0
    if d > c:
        m = (arr > c) & (arr < d)
        y[m] = (d - arr[m]) / (d - c)
    return np.clip(y, 0.0, 1.0)


class FuzzyLogicController:
    name = "Fuzzy Logic"

    def __init__(self, params=None):
        self.params = FuzzyParams() if params is None else FuzzyParams(**params.__dict__)
        validate_fuzzy_params(self.params)
        self.norm_output_universe = np.linspace(-1.0, 1.0, self.params.output_grid_points)
        self.output_universe = self.norm_output_universe * self.params.max_delta_u_pct
        z = self.norm_output_universe
        self.output_mfs = {
            "Large Decrease": trapezoidal_mf(z, -1.0, -1.0, -0.75, -0.35),
            "Small Decrease": triangular_mf(z, -0.70, -0.35, 0.0),
            "Zero Change": triangular_mf(z, -0.25, 0.0, 0.25),
            "Small Increase": triangular_mf(z, 0.0, 0.35, 0.70),
            "Large Increase": trapezoidal_mf(z, 0.35, 0.75, 1.0, 1.0),
        }
        self.reset()

    def get_error_mf_curves(self, x_values=None):
        r = self.params.error_range_c
        x = np.linspace(-r, r, 401) if x_values is None else np.asarray(x_values, dtype=float)
        en = np.clip(x / r, -1.0, 1.0)
        return x, {
            "Negative Large": trapezoidal_mf(en, -1.0, -1.0, -0.50, -0.20),
            "Negative Small": triangular_mf(en, -0.45, -0.20, 0.0),
            "Zero": triangular_mf(en, -0.15, 0.0, 0.15),
            "Positive Small": triangular_mf(en, 0.0, 0.20, 0.45),
            "Positive Large": trapezoidal_mf(en, 0.20, 0.50, 1.0, 1.0),
        }

    def get_rate_mf_curves(self, dx_values=None):
        r = self.params.error_rate_range_c_per_s
        dx = np.linspace(-r, r, 401) if dx_values is None else np.asarray(dx_values, dtype=float)
        dn = np.clip(dx / r, -1.0, 1.0)
        return dx, {
            "Decreasing": trapezoidal_mf(dn, -1.0, -1.0, -0.40, -0.08),
            "Stable": triangular_mf(dn, -0.30, 0.0, 0.30),
            "Increasing": trapezoidal_mf(dn, 0.08, 0.40, 1.0, 1.0),
        }

    def infer(self, error_c, error_rate_c_per_s):
        _, ec = self.get_error_mf_curves(np.array([error_c]))
        _, rc = self.get_rate_mf_curves(np.array([error_rate_c_per_s]))
        e_mu = {k: float(v[0]) for k, v in ec.items()}
        r_mu = {k: float(v[0]) for k, v in rc.items()}

        agg = np.zeros_like(self.norm_output_universe)
        active = []
        for (ek, rk), ok in FUZZY_RULE_BASE.items():
            strength = min(e_mu[ek], r_mu[rk])
            if strength > 0:
                agg = np.maximum(agg, np.minimum(strength, self.output_mfs[ok]))
                active.append({"error_label": ek, "rate_label": rk, "output_label": ok, "firing_strength": strength})

        area = float(np.sum(agg))
        norm_du = float(np.sum(self.norm_output_universe * agg) / area) if area > 1e-12 else 0.0
        du = norm_du * self.params.max_delta_u_pct
        return FuzzyDecisionDetails(error_c, error_rate_c_per_s, e_mu, r_mu, active, self.output_universe.copy(), agg, du)

    def reset(self):
        self.previous_error = None
        self.filtered_error_rate = 0.0
        self.accumulated_duty_pct = 0.0
        self.last_delta_u_pct = 0.0
        self.last_output_pct = 0.0
        self.last_details = None

    def compute(self, setpoint_c, measured_temp_c, dt_s):
        if not math.isfinite(dt_s) or dt_s <= 0:
            raise ValueError("dt_s must be > 0")
        if not math.isfinite(measured_temp_c):
            self.last_delta_u_pct = 0.0
            self.last_output_pct = 0.0
            self.last_details = None
            return 0.0

        err = setpoint_c - measured_temp_c
        raw_rate = 0.0 if self.previous_error is None else (err - self.previous_error) / dt_s
        a = self.params.rate_filter_alpha
        self.filtered_error_rate = a * self.filtered_error_rate + (1.0 - a) * raw_rate
        self.previous_error = err

        details = self.infer(err, self.filtered_error_rate)
        du = details.delta_u_pct * (dt_s / 0.5)
        self.accumulated_duty_pct = min(max(self.accumulated_duty_pct + du, 0.0), 100.0)

        self.last_details = details
        self.last_delta_u_pct = du
        self.last_output_pct = self.accumulated_duty_pct
        return self.accumulated_duty_pct
