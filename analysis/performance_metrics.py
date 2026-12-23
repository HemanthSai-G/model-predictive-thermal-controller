from dataclasses import dataclass
import math
import numpy as np
import pandas as pd

DEFAULT_SETTLING_BAND_PCT = 2.0


@dataclass
class PerformanceMetrics:
    controller_name: str
    rise_time_s: float | None
    overshoot_pct: float
    overshoot_c: float
    settling_time_s: float | None
    settling_band_c: float
    steady_state_error_signed_c: float
    steady_state_error_abs_c: float
    iae_c_s: float
    ise_c2_s: float
    energy_kj: float
    energy_wh: float
    tv_duty_pct: float
    tv_per_min_pct: float
    saturation_pct: float


def _cross_time(t, y, target, rising):
    for i in range(1, len(y)):
        hit = (y[i - 1] < target <= y[i]) if rising else (y[i - 1] > target >= y[i])
        if hit:
            dy = y[i] - y[i - 1]
            if abs(dy) < 1e-12:
                return float(t[i])
            return float(t[i - 1] + ((target - y[i - 1]) / dy) * (t[i] - t[i - 1]))
    return None


def compute_metrics(df, controller_name=None, settling_band_pct=DEFAULT_SETTLING_BAND_PCT):
    if df.empty:
        raise ValueError("empty dataframe")
    name = controller_name if controller_name is not None else str(df["controller"].iloc[0])
    t = df["time_s"].to_numpy(dtype=float)
    temp = df["actual_temp_c"].to_numpy(dtype=float)
    sp = df["setpoint_c"].to_numpy(dtype=float)
    p_h = df["p_heater_w"].to_numpy(dtype=float)
    duty = df["heater_duty_pct"].to_numpy(dtype=float)
    err = sp - temp

    t0 = float(temp[0])
    sp_end = float(sp[-1])
    step = sp_end - t0
    abs_step = abs(step)

    rise_s = None
    if abs_step > 1e-6:
        rising = step > 0
        t10 = _cross_time(t, temp, t0 + 0.1 * step, rising)
        t90 = _cross_time(t, temp, t0 + 0.9 * step, rising)
        if t10 is not None and t90 is not None and t90 >= t10:
            rise_s = t90 - t10

    if step > 1e-6:
        os_c = max(0.0, float(np.max(temp) - sp_end))
        os_pct = (os_c / step) * 100.0
    elif step < -1e-6:
        os_c = max(0.0, float(sp_end - np.min(temp)))
        os_pct = (os_c / abs_step) * 100.0
    else:
        os_c, os_pct = 0.0, 0.0

    band = (settling_band_pct / 100.0) * abs_step if abs_step > 1e-6 else 0.5
    ok = np.abs(temp - sp_end) <= band
    settle_s = None
    if bool(ok[-1]):
        bad = np.where(~ok)[0]
        settle_s = float(t[0]) if len(bad) == 0 else float(t[int(bad[-1]) + 1])

    tail = err[max(0, int(len(err) * 0.9)):]
    iae = float(np.trapezoid(np.abs(err), t))
    ise = float(np.trapezoid(err ** 2, t))
    energy_j = float(np.trapezoid(p_h, t))

    if len(duty) > 1:
        tv = float(np.sum(np.abs(np.diff(duty))))
        tv_min = tv / max((float(t[-1] - t[0])) / 60.0, 1e-9)
    else:
        tv, tv_min = 0.0, 0.0

    sat_pct = float(np.mean((duty <= 0.01) | (duty >= 99.99)) * 100.0)

    return PerformanceMetrics(
        controller_name=name,
        rise_time_s=rise_s,
        overshoot_pct=os_pct,
        overshoot_c=os_c,
        settling_time_s=settle_s,
        settling_band_c=band,
        steady_state_error_signed_c=float(np.mean(tail)),
        steady_state_error_abs_c=float(np.mean(np.abs(tail))),
        iae_c_s=iae,
        ise_c2_s=ise,
        energy_kj=energy_j / 1000.0,
        energy_wh=energy_j / 3600.0,
        tv_duty_pct=tv,
        tv_per_min_pct=tv_min,
        saturation_pct=sat_pct,
    )


def metrics_to_display_table(metrics_list):
    rows = []
    for m in metrics_list:
        rise = f"{m.rise_time_s:.1f} s" if m.rise_time_s is not None and math.isfinite(m.rise_time_s) else "Did not reach"
        settle = f"{m.settling_time_s:.1f} s" if m.settling_time_s is not None and math.isfinite(m.settling_time_s) else "Did not settle"
        rows.append({
            "Controller": m.controller_name,
            "Rise Time": rise,
            "Overshoot (%)": f"{m.overshoot_pct:.2f}%",
            "Settling Time": settle,
            "SS Error (°C)": f"{m.steady_state_error_signed_c:+.2f}",
            "IAE (°C·s)": f"{m.iae_c_s:.0f}",
            "ISE (°C²·s)": f"{m.ise_c2_s:.0f}",
            "TV(u) (%)": f"{m.tv_duty_pct:.0f}",
            "Energy (kJ / Wh)": f"{m.energy_kj:.1f} / {m.energy_wh:.1f}",
            "Sat (%)": f"{m.saturation_pct:.1f}%",
        })
    return pd.DataFrame(rows)
