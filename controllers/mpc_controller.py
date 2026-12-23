from dataclasses import dataclass
import math
import time
import numpy as np
from scipy.optimize import minimize


@dataclass
class MPCParams:
    heater_max_power_w: float = 2000.0
    chamber_thermal_capacity_j_per_k: float = 1500.0
    material_specific_heat_j_per_kg_k: float = 900.0
    heat_loss_coeff_w_per_k: float = 8.0
    ambient_temp_c: float = 25.0
    measured_mass_kg: float = 0.0
    prediction_horizon: int = 20
    control_horizon: int = 5
    update_interval_steps: int = 5
    tracking_weight_q: float = 20.0
    energy_weight_ru: float = 1e-5
    move_weight_rdu: float = 5e-5
    bias_filter_alpha: float = 0.02
    max_iter: int = 40
    ftol: float = 1e-8


def validate_mpc_params(p):
    if p.heater_max_power_w <= 0 or p.chamber_thermal_capacity_j_per_k <= 0:
        raise ValueError("power and chamber capacity must be > 0")
    if p.measured_mass_kg < 0 or p.heat_loss_coeff_w_per_k < 0:
        raise ValueError("mass and heat loss cannot be negative")
    if p.measured_mass_kg > 0 and p.material_specific_heat_j_per_kg_k <= 0:
        raise ValueError("cp must be > 0 when mass > 0")
    if p.prediction_horizon < 1 or p.control_horizon < 1 or p.control_horizon > p.prediction_horizon:
        raise ValueError("invalid MPC horizons")
    if p.update_interval_steps < 1 or not (0.0 <= p.bias_filter_alpha <= 1.0):
        raise ValueError("invalid update interval or bias filter alpha")


class ModelPredictiveController:
    name = "MPC"

    def __init__(self, params=None):
        self.params = MPCParams() if params is None else MPCParams(**params.__dict__)
        validate_mpc_params(self.params)
        self.reset()

    @property
    def effective_capacity_j_per_k(self):
        return self.params.chamber_thermal_capacity_j_per_k + self.params.measured_mass_kg * self.params.material_specific_heat_j_per_kg_k

    def update_measured_mass(self, new_mass_kg):
        if new_mass_kg < 0 or not math.isfinite(new_mass_kg):
            raise ValueError("mass must be >= 0")
        self.params.measured_mass_kg = float(new_mass_kg)
        self._cached_dt = None

    def reset(self):
        self._step = 0
        self._prev_p = 0.0
        self._prev_temp = None
        self._d_w = 0.0
        self._cached_dt = None
        self._mats = None
        self._last_sol = None
        self.last_output_pct = 0.0
        self.last_p_command_w = 0.0
        self.solver_calls = 0
        self.solver_failures = 0
        self.hit_maxiter_count = 0
        self.solve_times_ms = []
        self.iter_counts = []
        self.last_status_messages = []

    def get_optimizer_diagnostics(self):
        if not self.solve_times_ms:
            return {"calls": 0, "failures": 0, "hit_maxiter": 0, "mean_ms": 0.0,
                    "median_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0, "mean_iters": 0.0, "max_iters": 0}
        t = np.asarray(self.solve_times_ms)
        it = np.asarray(self.iter_counts)
        return {
            "calls": self.solver_calls,
            "failures": self.solver_failures,
            "hit_maxiter": self.hit_maxiter_count,
            "mean_ms": float(np.mean(t)),
            "median_ms": float(np.median(t)),
            "p95_ms": float(np.percentile(t, 95)),
            "max_ms": float(np.max(t)),
            "mean_iters": float(np.mean(it)),
            "max_iters": int(np.max(it)),
        }

    def estimate_embedded_footprint(self):
        np_ = self.params.prediction_horizon
        nc = self.params.control_horizon
        flash_floats = np_ + np_ + (np_ * nc) + (nc * nc) + (nc * nc)
        ram_floats = 5 * nc + 2 * np_ + 16
        return {
            "n_p": np_,
            "n_c": nc,
            "flash_bytes_float32": flash_floats * 4,
            "ram_bytes_float32": ram_floats * 4,
            "mads_per_pgd_iter": nc * nc + 2 * nc,
        }

    def _build_mats(self, dt_mpc):
        c_eff = self.effective_capacity_j_per_k
        h = self.params.heat_loss_coeff_w_per_k
        a = max(0.0, 1.0 - (h * dt_mpc) / c_eff)
        b = dt_mpc / c_eff
        c = (h * dt_mpc / c_eff) * self.params.ambient_temp_c

        np_ = self.params.prediction_horizon
        nc = self.params.control_horizon
        f_vec = np.zeros(np_)
        d_vec = np.zeros(np_)
        g_mat = np.zeros((np_, nc))

        a_pow = 1.0
        gsum = 0.0
        for i in range(np_):
            a_pow *= a
            f_vec[i] = a_pow
            gsum = a * gsum + 1.0
            d_vec[i] = c * gsum
            for j in range(nc):
                if j < nc - 1:
                    if i >= j:
                        g_mat[i, j] = (a ** (i - j)) * b
                elif i >= j:
                    g_mat[i, j] = sum(a ** (i - m) for m in range(j, i + 1)) * b

        self._cached_dt = dt_mpc
        self._mats = (f_vec, g_mat, d_vec)

    def _update_disturbance(self, meas_temp, dt_s):
        if self._prev_temp is not None:
            c_eff = self.effective_capacity_j_per_k
            h = self.params.heat_loss_coeff_w_per_k
            pred = self._prev_temp + (dt_s / c_eff) * (
                self._prev_p - h * (self._prev_temp - self.params.ambient_temp_c) + self._d_w
            )
            innov_w = (meas_temp - pred) * (c_eff / dt_s)
            self._d_w += self.params.bias_filter_alpha * innov_w
            lim = self.params.heater_max_power_w
            self._d_w = min(max(self._d_w, -lim), lim)
        self._prev_temp = meas_temp

    def _solve(self, sp, meas_temp, dt_mpc):
        if self._cached_dt != dt_mpc or self._mats is None:
            self._build_mats(dt_mpc)
        f_vec, g_mat, d_vec = self._mats

        np_ = self.params.prediction_horizon
        nc = self.params.control_horizon
        p_max = self.params.heater_max_power_w
        c_eff = self.effective_capacity_j_per_k
        h = self.params.heat_loss_coeff_w_per_k
        a = max(0.0, 1.0 - (h * dt_mpc) / c_eff)
        b = dt_mpc / c_eff

        d_step = b * self._d_w
        dist_vec = np.zeros(np_)
        acc = 0.0
        for i in range(np_):
            acc = a * acc + d_step
            dist_vec[i] = acc

        t_free = f_vec * meas_temp + d_vec + dist_vec
        t_ref = np.full(np_, sp)
        p_eq = min(max(h * (sp - self.params.ambient_temp_c) - self._d_w, 0.0), p_max)

        q = self.params.tracking_weight_q
        r_u = self.params.energy_weight_ru
        r_du = self.params.move_weight_rdu

        diff_mat = np.eye(nc)
        for j in range(1, nc):
            diff_mat[j, j - 1] = -1.0
        prev_off = np.zeros(nc)
        prev_off[0] = self._prev_p

        def obj(u):
            err = g_mat @ u + t_free - t_ref
            du = diff_mat @ u - prev_off
            udev = u - p_eq
            cost = q * float(err @ err) + r_u * float(udev @ udev) + r_du * float(du @ du)
            grad = 2.0 * q * (g_mat.T @ err) + 2.0 * r_u * udev + 2.0 * r_du * (diff_mat.T @ du)
            return cost, grad

        if self._last_sol is not None and len(self._last_sol) == nc:
            u0 = np.roll(self._last_sol, -1)
            u0[-1] = self._last_sol[-1]
        else:
            u0 = np.full(nc, p_eq)

        t0 = time.perf_counter()
        res = minimize(obj, u0, jac=True, method="L-BFGS-B", bounds=[(0.0, p_max)] * nc,
                       options={"maxiter": self.params.max_iter, "ftol": self.params.ftol})
        self.solve_times_ms.append((time.perf_counter() - t0) * 1000.0)
        n_it = int(getattr(res, "nit", 0))
        self.iter_counts.append(n_it)
        self.solver_calls += 1
        if n_it >= self.params.max_iter:
            self.hit_maxiter_count += 1
        if not res.success:
            self.solver_failures += 1
            self.last_status_messages.append(str(res.message))

        u_opt = np.clip(res.x, 0.0, p_max)
        self._last_sol = u_opt
        return float(u_opt[0])

    def compute(self, setpoint_c, measured_temp_c, dt_s):
        if not math.isfinite(dt_s) or dt_s <= 0:
            raise ValueError("dt_s must be > 0")
        if not math.isfinite(measured_temp_c):
            self.last_p_command_w = 0.0
            self.last_output_pct = 0.0
            return 0.0

        self._update_disturbance(measured_temp_c, dt_s)
        interval = max(1, int(self.params.update_interval_steps))
        if self._step % interval == 0:
            p_cmd = self._solve(setpoint_c, measured_temp_c, dt_s * interval)
        else:
            p_cmd = self._prev_p

        self._step += 1
        p_cmd = min(max(p_cmd, 0.0), self.params.heater_max_power_w)
        self._prev_p = p_cmd
        self.last_p_command_w = p_cmd
        self.last_output_pct = (p_cmd / self.params.heater_max_power_w) * 100.0
        return self.last_output_pct
