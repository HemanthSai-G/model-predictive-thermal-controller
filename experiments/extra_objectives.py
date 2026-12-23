from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from simulation.safety_and_health import run_dual_sensor_sim, run_ssr_fault_sim, run_heater_health_sim

RESULTS_DIR = ROOT_DIR / "results"
PLOT_DIR = RESULTS_DIR / "ppt_plots"


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    # Objective 2: Dual Redundant Sensors
    dual_drift, info_drift = run_dual_sensor_sim(fault_mode="drift_b", fault_time_s=220.0)
    dual_open, info_open = run_dual_sensor_sim(fault_mode="open_b", fault_time_s=220.0)
    dual_drift.to_csv(RESULTS_DIR / "obj2_dual_sensor_drift.csv", index=False)
    print("=== Objective 2: Dual Redundant Sensors ===")
    print("  Drift Fault B :", info_drift)
    print("  Open Fault B  :", info_open)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.2))
    ax1.plot(dual_drift["time_s"], dual_drift["sensor_a_c"], label="Sensor A (Healthy)", linewidth=1.8)
    ax1.plot(dual_drift["time_s"], dual_drift["sensor_b_c"], label="Sensor B (Drifting +0.25 C/s)", linewidth=1.8, linestyle="--")
    ax1.plot(dual_drift["time_s"], dual_drift["avg_temp_c"], label="Average (A+B)/2", linewidth=1.6, color="black", alpha=0.7)
    ax1.axvline(220.0, color="#d62728", linestyle=":", linewidth=1.4, label="Fault starts (220 s)")
    if info_drift["trip_time_s"] is not None:
        ax1.axvline(info_drift["trip_time_s"], color="#9467bd", linestyle="-.", linewidth=1.5, label=f"Trip ({info_drift['trip_time_s']:.1f} s)")
    ax1.set_title("Dual Sensor Readings (MAX31855KASA A & B)")
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Temperature (°C)")
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(fontsize=8)

    ax2.plot(dual_drift["time_s"], dual_drift["diff_c"], color="#d62728", linewidth=1.8, label="|Sensor A - Sensor B|")
    ax2.axhline(5.0, color="black", linestyle="--", linewidth=1.3, label="Mismatch threshold (5.0 °C)")
    ax2.set_title("Sensor Discrepancy & Fault Detection")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("|T_A - T_B| (°C)")
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "fig5_dual_sensor_fault.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Objective 3: SSR Output Monitor + Secondary Cutoff Circuit
    ssr_prot, info_prot = run_ssr_fault_sim(fault_mode="stuck_on", fault_time_s=240.0, enable_secondary_cutoff=True)
    ssr_noprot, info_noprot = run_ssr_fault_sim(fault_mode="stuck_on", fault_time_s=240.0, enable_secondary_cutoff=False)
    ssr_open, info_open_ssr = run_ssr_fault_sim(fault_mode="open_ssr", fault_time_s=100.0, enable_secondary_cutoff=True)
    ssr_prot.to_csv(RESULTS_DIR / "obj3_ssr_protected.csv", index=False)
    print("\n=== Objective 3: SSR Output Sensor & Secondary Cutoff ===")
    print("  Stuck-ON WITH secondary cutoff    :", info_prot)
    print("  Stuck-ON WITHOUT secondary cutoff :", info_noprot)
    print("  Open SSR detection                :", info_open_ssr)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.2))
    ax1.plot(ssr_noprot["time_s"], ssr_noprot["actual_temp_c"], color="#d62728", linewidth=2.0, label="Without Secondary Cutoff (Runaway)")
    ax1.plot(ssr_prot["time_s"], ssr_prot["actual_temp_c"], color="#2ca02c", linewidth=2.1, label="With Secondary Cutoff (Safe)")
    ax1.axvline(240.0, color="black", linestyle=":", linewidth=1.4, label="SSR shorts ON (240 s)")
    ax1.set_title("Chamber Temperature During SSR Stuck-ON Fault")
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Temperature (°C)")
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(fontsize=8.5)

    ax2.plot(ssr_prot["time_s"], ssr_prot["cmd_power_w"], color="#1f77b4", linewidth=1.8, label="STM32 Commanded Power (W)")
    ax2.plot(ssr_prot["time_s"], ssr_prot["sensed_power_w"], color="#ff7f0e", linewidth=1.5, label="Sensed SSR Output (W)")
    if info_prot["trip_time_s"] is not None:
        ax2.axvline(info_prot["trip_time_s"], color="#2ca02c", linestyle="-.", linewidth=1.5, label=f"Breaker Trip ({info_prot['trip_time_s']:.1f} s)")
    ax2.set_title("SSR Electrical Sensor & Secondary Cutoff Action")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Power (W)")
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "fig6_ssr_secondary_cutoff.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Objective 4: Heater Degradation & Health Monitoring
    trend_df, curve_dfs, curve_summary = run_heater_health_sim()
    trend_df.to_csv(RESULTS_DIR / "obj4_heater_health_trend.csv", index=False)
    curve_summary.to_csv(RESULTS_DIR / "obj4_heater_health_summary.csv", index=False)
    print("\n=== Objective 4: Heater Degradation & Health Monitoring ===")
    print(curve_summary.to_string(index=False))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.2))
    ax1.plot(trend_df["hours"], trend_df["health_measured_pct"], color="#1f77b4", alpha=0.55, linewidth=1.2, label="Monitored Health (%)")
    ax1.plot(trend_df["hours"], trend_df["health_pct"], color="#111111", linewidth=2.0, label="True Heater Health (%)")
    ax1.axhspan(85, 102, color="#2ca02c", alpha=0.10, label="Healthy (85-100%)")
    ax1.axhspan(70, 85, color="#ff7f0e", alpha=0.12, label="Degrading (70-85%)")
    ax1.axhspan(50, 70, color="#d62728", alpha=0.10, label="Critical (<70%)")
    ax1.set_title("Heater Health Index Over Operating Hours")
    ax1.set_xlabel("Operating Usage (hours)")
    ax1.set_ylabel("Heater Health (%)")
    ax1.set_ylim(55, 102)
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(fontsize=7.5, loc="lower left")

    for (label, cdf), clr in zip(curve_dfs.items(), ["#2ca02c", "#ff7f0e", "#d62728"]):
        ax2.plot(cdf["time_s"], cdf["actual_temp_c"], color=clr, linewidth=2.0, label=label)
    ax2.axhline(100.0, color="black", linestyle="--", linewidth=1.2, label="Target (100 °C)")
    ax2.set_title("Heating Impact of Heater Degradation (3 kg Al)")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Temperature (°C)")
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "fig7_heater_health_degradation.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved 3 extra 300 DPI PPT plots to: {PLOT_DIR}")


if __name__ == "__main__":
    main()
