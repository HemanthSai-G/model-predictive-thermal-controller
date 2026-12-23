from dataclasses import dataclass
import math
import pandas as pd

from simulation.thermal_model import ThermalChamber
from simulation.sensor import ThermocoupleSensor
from controllers.pid_controller import PIDController, PIDParams
from controllers.fuzzy_controller import FuzzyLogicController, FuzzyParams
from controllers.ff_pid_controller import FeedforwardPIDController, FFPIDParams
from controllers.mpc_controller import ModelPredictiveController, MPCParams

CONTROLLER_NAMES = ("PID", "Fuzzy Logic", "FF+PID", "MPC")


@dataclass
class LoadChangeEvent:
    time_s: float
    added_mass_kg: float
    added_specific_heat_j_per_kg_k: float = 900.0
    load_temp_c: float = 25.0
    added_external_heat_load_w: float = 0.0


@dataclass
class SimulationConfig:
    setpoint_c: float
    duration_s: float
    dt_s: float
    thermal_params: object
    sensor_params: object
    load_change_event: LoadChangeEvent | None = None
    ambient_temp_fn: object = None
    nominal_thermal_params: object = None
    overtemp_trip_c: float = 160.0
    spike_reject_delta_c: float = 20.0


def validate_simulation_config(cfg):
    if not math.isfinite(cfg.setpoint_c) or cfg.setpoint_c < -273.15:
        raise ValueError("bad setpoint")
    if cfg.duration_s <= 0 or cfg.dt_s <= 0 or cfg.duration_s < cfg.dt_s:
        raise ValueError("bad duration or dt")


def build_controller(name, cfg, pid_params=None, fuzzy_params=None, mpc_params=None):
    nom = cfg.nominal_thermal_params if cfg.nominal_thermal_params is not None else cfg.thermal_params
    if name == "PID":
        return PIDController(PIDParams() if pid_params is None else pid_params)
    if name == "Fuzzy Logic":
        return FuzzyLogicController(FuzzyParams() if fuzzy_params is None else fuzzy_params)
    if name == "FF+PID":
        bp = PIDParams() if pid_params is None else pid_params
        w_per_pct = nom.heater_max_power_w / 100.0
        return FeedforwardPIDController(FFPIDParams(
            heater_max_power_w=nom.heater_max_power_w,
            chamber_thermal_capacity_j_per_k=nom.chamber_thermal_capacity_j_per_k,
            material_specific_heat_j_per_kg_k=nom.material_specific_heat_j_per_kg_k,
            heat_loss_coeff_w_per_k=nom.heat_loss_coeff_w_per_k,
            ambient_temp_c=nom.ambient_temp_c,
            measured_mass_kg=nom.material_mass_kg,
            kp_w_per_c=bp.kp * w_per_pct,
            ki_w_per_c_s=bp.ki * w_per_pct,
            kd_w_s_per_c=bp.kd * w_per_pct,
            derivative_filter_alpha=bp.derivative_filter_alpha,
        ))
    if name == "MPC":
        mp = mpc_params or MPCParams(
            heater_max_power_w=nom.heater_max_power_w,
            chamber_thermal_capacity_j_per_k=nom.chamber_thermal_capacity_j_per_k,
            material_specific_heat_j_per_kg_k=nom.material_specific_heat_j_per_kg_k,
            heat_loss_coeff_w_per_k=nom.heat_loss_coeff_w_per_k,
            ambient_temp_c=nom.ambient_temp_c,
            measured_mass_kg=nom.material_mass_kg,
        )
        return ModelPredictiveController(mp)
    raise ValueError(f"unknown controller: {name}")


def run_simulation(cfg, ctrl, ctrl_name):
    validate_simulation_config(cfg)
    chamber = ThermalChamber(cfg.thermal_params)
    chamber.check_euler_stability(cfg.dt_s)
    sensor = ThermocoupleSensor(cfg.sensor_params)
    ctrl.reset()

    n_steps = int(round(cfg.duration_s / cfg.dt_s))
    ev = cfg.load_change_event
    ev_done = False
    ot_latched = False
    last_good_t = None
    rows = []

    for k in range(n_steps + 1):
        t = round(k * cfg.dt_s, 6)
        if cfg.ambient_temp_fn is not None:
            chamber.params.ambient_temp_c = float(cfg.ambient_temp_fn(t))

        if ev is not None and not ev_done and t >= ev.time_s:
            chamber.apply_sudden_load(ev.added_mass_kg, ev.added_specific_heat_j_per_kg_k,
                                      ev.load_temp_c, ev.added_external_heat_load_w)
            if hasattr(ctrl, "update_measured_mass") and ev.added_mass_kg > 0:
                add_cap = ev.added_mass_kg * ev.added_specific_heat_j_per_kg_k
                new_m = ctrl.params.measured_mass_kg + (add_cap / ctrl.params.material_specific_heat_j_per_kg_k)
                ctrl.update_measured_mass(new_m)
            ev_done = True

        reading = sensor.read(chamber.temperature_c, t)
        is_nan = not math.isfinite(reading.measured_temp_c)
        near_load = ev_done and ev is not None and abs(t - ev.time_s) <= cfg.dt_s * 3
        is_spike = (not is_nan and reading.fault_flag == "SPIKE") or (
            not is_nan and last_good_t is not None and not near_load
            and abs(reading.measured_temp_c - last_good_t) > cfg.spike_reject_delta_c
        )

        if chamber.temperature_c >= cfg.overtemp_trip_c:
            ot_latched = True

        reason = "OK"
        if ot_latched:
            duty, cutoff, reason = 0.0, True, "OT_TRIP"
        elif is_nan:
            duty, cutoff, reason = 0.0, True, "OPEN_CIRCUIT"
        elif is_spike:
            duty, cutoff, reason = 0.0, True, "SPIKE_REJECTED"
        else:
            last_good_t = reading.measured_temp_c
            duty = ctrl.compute(cfg.setpoint_c, reading.measured_temp_c, cfg.dt_s)
            cutoff = False

        duty = min(max(float(duty), 0.0), 100.0)
        act = chamber.temperature_c
        p_h = chamber.params.heater_max_power_w * (duty / 100.0)
        q_loss = chamber.params.heat_loss_coeff_w_per_k * (act - chamber.params.ambient_temp_c)

        rows.append({
            "controller": ctrl_name,
            "time_s": t,
            "setpoint_c": cfg.setpoint_c,
            "actual_temp_c": act,
            "raw_sensor_temp_c": reading.raw_temp_c,
            "measured_temp_c": reading.measured_temp_c,
            "ambient_temp_c": chamber.params.ambient_temp_c,
            "sensor_fault": reading.fault_flag,
            "safety_cutoff": cutoff,
            "safety_reason": reason,
            "error_actual_c": cfg.setpoint_c - act,
            "heater_duty_pct": duty,
            "p_heater_w": p_h,
            "q_loss_w": q_loss,
            "q_external_w": chamber.params.external_heat_load_w,
            "c_eff_j_per_k": chamber.effective_capacity_j_per_k,
        })

        if k < n_steps:
            chamber.step(duty, cfg.dt_s)

    return pd.DataFrame(rows)


def run_selected_controllers(cfg, names=CONTROLLER_NAMES):
    dfs = {}
    ctrls = {}
    for name in names:
        c = build_controller(name, cfg)
        dfs[name] = run_simulation(cfg, c, name)
        ctrls[name] = c
    return dfs, ctrls
