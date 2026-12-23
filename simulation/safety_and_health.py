import math
import numpy as np
import pandas as pd

from simulation.thermal_model import ThermalChamber, ThermalModelParams
from simulation.sensor import ThermocoupleSensor, SensorParams
from controllers.mpc_controller import ModelPredictiveController, MPCParams


def run_dual_sensor_sim(
    fault_mode="drift",
    fault_time_s=220.0,
    mismatch_threshold_c=5.0,
    debounce_steps=3,
    duration_s=450.0,
    dt_s=0.5,
    mass_kg=2.0,
):
    """Simulate two MAX31855KASA sensors feeding their average to STM32."""
    chamber = ThermalChamber(ThermalModelParams(material_mass_kg=mass_kg))
    s_a = ThermocoupleSensor(SensorParams(noise_std_c=0.25, quantization_step_c=0.25,
                                          sampling_interval_s=dt_s, moving_average_window=3, random_seed=42))

    # Sensor B has an independent noise seed and optional fault
    b_params = SensorParams(noise_std_c=0.25, quantization_step_c=0.25, sampling_interval_s=dt_s,
                            moving_average_window=3, random_seed=99, fault_start_time_s=fault_time_s)
    if fault_mode == "open_b":
        b_params.fault_mode = "open_circuit"
    elif fault_mode == "drift_b":
        b_params.fault_mode = "drift"
        b_params.drift_rate_c_per_s = 0.25
    elif fault_mode == "jump_b":
        b_params.fault_mode = "spike"
        b_params.spike_amplitude_c = 18.0
        b_params.spike_duration_s = 300.0
    s_b = ThermocoupleSensor(b_params)

    mpc = ModelPredictiveController(MPCParams(measured_mass_kg=mass_kg))
    n = int(round(duration_s / dt_s))
    mismatch_count = 0
    fault_latched = False
    fault_msg = "OK"
    trip_time = None
    rows = []

    for k in range(n + 1):
        t = round(k * dt_s, 6)
        ra = s_a.read(chamber.temperature_c, t)
        rb = s_b.read(chamber.temperature_c, t)
        ta, tb = ra.measured_temp_c, rb.measured_temp_c

        valid_a = math.isfinite(ta)
        valid_b = math.isfinite(tb)

        if not fault_latched:
            if not valid_a or not valid_b:
                fault_latched = True
                fault_msg = "SENSOR_OPEN_CIRCUIT"
                trip_time = t
                t_used = float("nan")
            else:
                diff = abs(ta - tb)
                if diff > mismatch_threshold_c:
                    mismatch_count += 1
                    if mismatch_count >= debounce_steps:
                        fault_latched = True
                        fault_msg = "SENSOR_MISMATCH"
                        trip_time = t
                else:
                    mismatch_count = 0
                t_used = 0.5 * (ta + tb)
        else:
            diff = abs(ta - tb) if (valid_a and valid_b) else float("nan")
            t_used = float("nan")

        if not fault_latched and valid_a and valid_b:
            diff = abs(ta - tb)
            duty = mpc.compute(100.0, t_used, dt_s)
        else:
            duty = 0.0

        rows.append({
            "time_s": t,
            "actual_temp_c": chamber.temperature_c,
            "sensor_a_c": ta,
            "sensor_b_c": tb,
            "avg_temp_c": 0.5 * (ta + tb) if (valid_a and valid_b) else float("nan"),
            "diff_c": diff,
            "threshold_c": mismatch_threshold_c,
            "heater_duty_pct": duty,
            "fault_latched": fault_latched,
            "fault_status": fault_msg,
        })
        if k < n:
            chamber.step(duty, dt_s)

    return pd.DataFrame(rows), {"trip_time_s": trip_time, "fault_status": fault_msg}


def run_ssr_fault_sim(
    fault_mode="stuck_on",
    fault_time_s=240.0,
    enable_secondary_cutoff=True,
    duration_s=400.0,
    dt_s=0.5,
    mass_kg=1.0,
    p_max_w=2000.0,
):
    """Simulate an electrical sensor monitoring SSR output + secondary cutoff relay."""
    chamber = ThermalChamber(ThermalModelParams(material_mass_kg=mass_kg, heater_max_power_w=p_max_w))
    sensor = ThermocoupleSensor(SensorParams(noise_std_c=0.25, quantization_step_c=0.25,
                                             sampling_interval_s=dt_s, moving_average_window=3, random_seed=42))
    mpc = ModelPredictiveController(MPCParams(measured_mass_kg=mass_kg, heater_max_power_w=p_max_w))

    rng = np.random.default_rng(77)
    n = int(round(duration_s / dt_s))
    breaker_open = False
    trip_time = None
    status = "OK"
    mismatch_cnt = 0
    rows = []

    for k in range(n + 1):
        t = round(k * dt_s, 6)
        reading = sensor.read(chamber.temperature_c, t)
        # Turn target down to ambient at t=230s (or let STM32 stop heater) so stuck-ON is clearly visible
        sp = 100.0 if t < 230.0 else 25.0

        if not breaker_open:
            cmd_duty = mpc.compute(sp, reading.measured_temp_c, dt_s)
        else:
            cmd_duty = 0.0

        cmd_power_w = p_max_w * (cmd_duty / 100.0)

        # True SSR output power after potential hardware fault
        if breaker_open:
            actual_ssr_power_w = 0.0
        elif t >= fault_time_s and fault_mode == "stuck_on":
            actual_ssr_power_w = p_max_w  # SSR shorted ON (full power despite STM32 STOP)
        elif t >= fault_time_s and fault_mode == "open_ssr":
            actual_ssr_power_w = 0.0      # SSR failed open (no power delivered)
        else:
            actual_ssr_power_w = cmd_power_w

        # Electrical sensor reading (current/power sensor with small noise)
        sensed_power_w = max(0.0, actual_ssr_power_w + float(rng.normal(0.0, 12.0)))

        # Detect SSR mismatch:
        # 1) STM32 says OFF (<= 2% duty) but sensor sees > 150 W
        # 2) STM32 says ON (>= 20% duty) but sensor sees < 60 W
        if not breaker_open:
            stuck_on_det = (cmd_duty <= 2.0) and (sensed_power_w > 150.0)
            open_ssr_det = (cmd_duty >= 20.0) and (sensed_power_w < 60.0)
            if stuck_on_det or open_ssr_det:
                mismatch_cnt += 1
                if mismatch_cnt >= 3:
                    trip_time = t if trip_time is None else trip_time
                    status = "SSR_STUCK_ON" if stuck_on_det else "SSR_OPEN"
                    if enable_secondary_cutoff and stuck_on_det:
                        breaker_open = True
                        status = "SECONDARY_CUTOFF_TRIPPED"
                        actual_ssr_power_w = 0.0
                        sensed_power_w = 0.0
            else:
                mismatch_cnt = 0

        applied_duty = (actual_ssr_power_w / p_max_w) * 100.0
        rows.append({
            "time_s": t,
            "setpoint_c": sp,
            "actual_temp_c": chamber.temperature_c,
            "cmd_power_w": cmd_power_w,
            "actual_power_w": actual_ssr_power_w,
            "sensed_power_w": sensed_power_w,
            "breaker_open": breaker_open,
            "status": status,
        })
        if k < n:
            chamber.step(applied_duty, dt_s)

    peak_temp = float(max(r["actual_temp_c"] for r in rows))
    return pd.DataFrame(rows), {"trip_time_s": trip_time, "status": status, "peak_temp_c": peak_temp}


def health_status_label(health_pct):
    if health_pct >= 85.0:
        return "HEALTHY"
    if health_pct >= 70.0:
        return "DEGRADING — Schedule Maintenance"
    return "CRITICAL — Replace Heater"


def run_heater_health_sim(
    rated_power_w=2000.0,
    supply_voltage_v=230.0,
    total_hours=5000,
    mass_kg=3.0,
):
    """Simulate heater resistance drift over usage hours and compare heating curves."""
    r0_ohm = (supply_voltage_v ** 2) / rated_power_w

    # 1) Long-term degradation trend over operating hours (oxidation increases resistance)
    hours = np.linspace(0, total_hours, 101)
    # Typical gradual aging curve + slight acceleration late in life
    res_factor = 1.0 + 0.35 * (hours / 5000.0) + 0.25 * ((hours / 5000.0) ** 2)
    r_ohm = r0_ohm * res_factor
    p_actual_max = (supply_voltage_v ** 2) / r_ohm
    health_pct = (p_actual_max / rated_power_w) * 100.0

    # Add small measurement noise to show online-monitored health
    rng = np.random.default_rng(11)
    health_meas = np.clip(health_pct + rng.normal(0.0, 0.6, size=len(hours)), 0.0, 100.0)
    statuses = [health_status_label(h) for h in health_pct]

    trend_df = pd.DataFrame({
        "hours": hours,
        "resistance_ohm": r_ohm,
        "max_power_w": p_actual_max,
        "health_pct": health_pct,
        "health_measured_pct": health_meas,
        "status": statuses,
    })

    # 2) Heating response comparison at 100% (new), 80% (degrading), 60% (critical)
    curve_dfs = {}
    curve_summary = []
    for label, frac in [("100% New (2000 W)", 1.00), ("80% Degraded (1600 W)", 0.80), ("60% Critical (1200 W)", 0.60)]:
        p_true = rated_power_w * frac
        ch = ThermalChamber(ThermalModelParams(material_mass_kg=mass_kg, heater_max_power_w=p_true))
        sn = ThermocoupleSensor(SensorParams(noise_std_c=0.25, quantization_step_c=0.25,
                                             sampling_interval_s=0.5, moving_average_window=3, random_seed=42))
        # Controller still assumes original rated heater power (2000 W)
        mpc = ModelPredictiveController(MPCParams(measured_mass_kg=mass_kg, heater_max_power_w=rated_power_w))
        rows = []
        n = 1200
        for k in range(n + 1):
            t = round(k * 0.5, 6)
            rd = sn.read(ch.temperature_c, t)
            duty = mpc.compute(100.0, rd.measured_temp_c, 0.5)
            p_delivered = p_true * (duty / 100.0)
            # Online health estimate: ratio of delivered power to commanded power (when duty >= 15%)
            est_h = (p_delivered / (rated_power_w * duty / 100.0) * 100.0) if duty >= 15.0 else float("nan")
            rows.append({
                "time_s": t,
                "actual_temp_c": ch.temperature_c,
                "setpoint_c": 100.0,
                "heater_duty_pct": duty,
                "delivered_power_w": p_delivered,
                "est_health_pct": est_h,
            })
            if k < n:
                ch.step(duty, 0.5)
        df = pd.DataFrame(rows)
        curve_dfs[label] = df

        # Time to reach 98 C
        reached = df[df["actual_temp_c"] >= 98.0]
        t98 = float(reached["time_s"].iloc[0]) if not reached.empty else None
        est_avg = float(df["est_health_pct"].dropna().mean())
        curve_summary.append({
            "Heater Condition": label,
            "Actual P_max (W)": round(p_true, 0),
            "R_heater (Ω)": round((supply_voltage_v ** 2) / p_true, 2),
            "Estimated Health (%)": round(est_avg, 1),
            "Time to 98 °C (s)": round(t98, 1) if t98 is not None else None,
            "Maintenance Status": health_status_label(est_avg),
        })

    return trend_df, curve_dfs, pd.DataFrame(curve_summary)
