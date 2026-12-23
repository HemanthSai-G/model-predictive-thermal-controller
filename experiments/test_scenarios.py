from dataclasses import dataclass
import math
from pathlib import Path
import sys
import numpy as np
import pandas as pd

# Allow running directly as: python experiments/test_scenarios.py
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from simulation.thermal_model import ThermalModelParams
from simulation.sensor import SensorParams
from simulation.simulation_engine import CONTROLLER_NAMES, LoadChangeEvent, SimulationConfig, run_selected_controllers
from analysis.performance_metrics import compute_metrics

RESULTS_DIR = ROOT_DIR / "results"


@dataclass
class ScenarioDefinition:
    scenario_id: str
    name: str
    description: str
    config: SimulationConfig


def get_default_sensor_params():
    return SensorParams(
        calibration_offset_c=0.0,
        noise_std_c=0.25,
        quantization_step_c=0.25,
        sampling_interval_s=0.5,
        moving_average_window=3,
        fault_mode="none",
        random_seed=42,
    )


def get_scenarios():
    sensor = get_default_sensor_params()
    return [
        ScenarioDefinition(
            "01_light_load", "1. Light Material Load (1 kg)",
            "1.0 kg aluminum (C_eff = 2400 J/K), 25 °C → 100 °C, 600 s.",
            SimulationConfig(100.0, 600.0, 0.5, ThermalModelParams(material_mass_kg=1.0), sensor),
        ),
        ScenarioDefinition(
            "02_medium_load", "2. Medium Material Load (3 kg, PID nominal)",
            "3.0 kg aluminum (C_eff = 4200 J/K), 25 °C → 100 °C, 600 s.",
            SimulationConfig(100.0, 600.0, 0.5, ThermalModelParams(material_mass_kg=3.0), sensor),
        ),
        ScenarioDefinition(
            "03_heavy_load", "3. Heavy Material Load (5 kg)",
            "5.0 kg aluminum (C_eff = 6000 J/K), 25 °C → 100 °C, 900 s.",
            SimulationConfig(100.0, 900.0, 0.5, ThermalModelParams(material_mass_kg=5.0), sensor),
        ),
        ScenarioDefinition(
            "04_sudden_load_change", "4. Sudden Cold-Load Insertion (+3 kg @ 250 s)",
            "Starts with 1.0 kg Al; +3.0 kg cold Al (25 °C) inserted at t = 250 s.",
            SimulationConfig(
                100.0, 900.0, 0.5, ThermalModelParams(material_mass_kg=1.0), sensor,
                load_change_event=LoadChangeEvent(250.0, 3.0, 900.0, 25.0, 0.0),
            ),
        ),
        ScenarioDefinition(
            "05_ambient_variation", "5. Ambient Temperature Variation",
            "3.0 kg Al, T_amb(t) = 25 + 12·sin(2πt/600) °C, 900 s.",
            SimulationConfig(
                100.0, 900.0, 0.5, ThermalModelParams(material_mass_kg=3.0), sensor,
                ambient_temp_fn=lambda t: 25.0 + 12.0 * math.sin(2.0 * math.pi * t / 600.0),
            ),
        ),
        ScenarioDefinition(
            "06_model_uncertainty", "6. Thermal Model Uncertainty (+25% C_eff, +31.25% h)",
            "True plant: C_chamber=2100 (+40%), cp=1050 (+16.7%), C_eff=5250 (+25%), h=10.5 (+31.25%).",
            SimulationConfig(
                100.0, 900.0, 0.5,
                ThermalModelParams(chamber_thermal_capacity_j_per_k=2100.0, material_mass_kg=3.0,
                                   material_specific_heat_j_per_kg_k=1050.0, heat_loss_coeff_w_per_k=10.5),
                sensor,
                nominal_thermal_params=ThermalModelParams(chamber_thermal_capacity_j_per_k=1500.0, material_mass_kg=3.0,
                                                          material_specific_heat_j_per_kg_k=900.0, heat_loss_coeff_w_per_k=8.0),
            ),
        ),
        ScenarioDefinition(
            "07_unmodeled_dynamics", "7. Unmodeled Dynamics (6 s Dead Time + 2nd-Order Heater Lag)",
            "Plant adds 6 s dead time + heater block mass (C_h=250 J/K, h_hc=45 W/K) on 3 kg load.",
            SimulationConfig(
                100.0, 750.0, 0.5,
                ThermalModelParams(material_mass_kg=3.0, dead_time_s=6.0,
                                   heater_thermal_capacity_j_per_k=250.0, heater_to_chamber_coeff_w_per_k=45.0),
                sensor,
                nominal_thermal_params=ThermalModelParams(material_mass_kg=3.0),
            ),
        ),
        ScenarioDefinition(
            "08_fault_safety_interlock", "8. Sensor Open-Circuit Fault & Safety Cutoff",
            "1.0 kg load; MAX31855KASA open-TC (NaN) at t = 350 s triggers 0% heater cutoff.",
            SimulationConfig(
                100.0, 500.0, 0.5, ThermalModelParams(material_mass_kg=1.0),
                SensorParams(noise_std_c=0.25, quantization_step_c=0.25, sampling_interval_s=0.5,
                             moving_average_window=3, fault_mode="open_circuit", fault_start_time_s=350.0, random_seed=42),
            ),
        ),
    ]


def run_all_scenarios(save_csv=True, output_dir=RESULTS_DIR):
    rows = []
    solve_ms, iters = [], []
    calls = fails = hit_max = 0
    fp = {}

    if save_csv:
        output_dir.mkdir(parents=True, exist_ok=True)

    for sc in get_scenarios():
        dfs, ctrls = run_selected_controllers(sc.config, CONTROLLER_NAMES)
        if save_csv:
            pd.concat(dfs.values(), ignore_index=True).to_csv(output_dir / f"{sc.scenario_id}.csv", index=False)

        mpc = ctrls["MPC"]
        solve_ms.extend(mpc.solve_times_ms)
        iters.extend(mpc.iter_counts)
        calls += mpc.solver_calls
        fails += mpc.solver_failures
        hit_max += mpc.hit_maxiter_count
        fp = mpc.estimate_embedded_footprint()

        for name, df in dfs.items():
            m = compute_metrics(df, name)
            rows.append({
                "Scenario": sc.name,
                "Controller": name,
                "Rise Time (s)": round(m.rise_time_s, 1) if m.rise_time_s is not None else None,
                "Overshoot (%)": round(m.overshoot_pct, 2),
                "Settling Time (s)": round(m.settling_time_s, 1) if m.settling_time_s is not None else None,
                "SS Error (C)": round(m.steady_state_error_signed_c, 2),
                "IAE (C*s)": round(m.iae_c_s, 0),
                "ISE (C^2*s)": round(m.ise_c2_s, 0),
                "TV(u) (%)": round(m.tv_duty_pct, 0),
                "Energy (kJ)": round(m.energy_kj, 1),
                "Energy (Wh)": round(m.energy_wh, 2),
                "Sat (%)": round(m.saturation_pct, 1),
            })

    summary = pd.DataFrame(rows)
    if save_csv:
        summary.to_csv(output_dir / "scenario_summary.csv", index=False)

    t_arr = np.asarray(solve_ms, dtype=float)
    i_arr = np.asarray(iters, dtype=int)
    diag = {
        "total_calls": calls,
        "failures": fails,
        "hit_maxiter": hit_max,
        "mean_ms": float(np.mean(t_arr)) if len(t_arr) else 0.0,
        "median_ms": float(np.median(t_arr)) if len(t_arr) else 0.0,
        "p95_ms": float(np.percentile(t_arr, 95)) if len(t_arr) else 0.0,
        "max_ms": float(np.max(t_arr)) if len(t_arr) else 0.0,
        "mean_iters": float(np.mean(i_arr)) if len(i_arr) else 0.0,
        "max_iters": int(np.max(i_arr)) if len(i_arr) else 0,
        "embedded_footprint": fp,
    }
    return summary, diag


def main():
    summary, diag = run_all_scenarios(save_csv=True)
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 160)
    print(summary.to_string(index=False))
    print("\nMPC Diagnostics:", diag)


if __name__ == "__main__":
    main()
