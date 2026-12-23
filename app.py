import matplotlib.pyplot as plt
import streamlit as st

from simulation.thermal_model import ThermalModelParams
from simulation.sensor import SensorParams
from simulation.simulation_engine import LoadChangeEvent, SimulationConfig, run_selected_controllers
from simulation.safety_and_health import run_dual_sensor_sim, run_ssr_fault_sim, run_heater_health_sim
from analysis.performance_metrics import compute_metrics, metrics_to_display_table
from experiments.test_scenarios import get_scenarios

MATERIALS = {
    "Aluminum (900 J/(kg·K))": 900.0,
    "Steel (500 J/(kg·K))": 500.0,
    "Copper (385 J/(kg·K))": 385.0,
    "Water (4184 J/(kg·K))": 4184.0,
    "Custom": 900.0,
}

COLORS = {"PID": "#1f77b4", "Fuzzy Logic": "#ff7f0e", "FF+PID": "#9467bd", "MPC": "#2ca02c"}
C_CHAMBER = 1500.0
H_LOSS = 8.0
DT = 0.5


def plot_temp(dfs, title):
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    for name, df in dfs.items():
        ax.plot(df["time_s"], df["actual_temp_c"], color=COLORS.get(name, "#333333"),
                linewidth=2.2 if name == "MPC" else 1.8, label=name)
    first = next(iter(dfs.values()))
    sp = float(first["setpoint_c"].iloc[-1])
    ax.plot(first["time_s"], first["setpoint_c"], "k--", linewidth=1.3, label="Target")
    ax.axhspan(sp - 1.5, sp + 1.5, color="#2ca02c", alpha=0.07, label="±1.5 °C band")
    ax.set_title(title)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Actual Temperature (°C)")
    ax.grid(True, linestyle=":", alpha=0.65)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    return fig


def plot_duty(dfs):
    fig, ax = plt.subplots(figsize=(9.5, 3.4))
    for name, df in dfs.items():
        ax.plot(df["time_s"], df["heater_duty_pct"], color=COLORS.get(name, "#333333"),
                linewidth=1.8 if name == "MPC" else 1.3, alpha=0.88, label=name)
    ax.set_title("Control Signal u(t) — Heater Duty")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Heater Duty (%)")
    ax.set_ylim(-3, 105)
    ax.grid(True, linestyle=":", alpha=0.65)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    return fig


def render_load_tab():
    scenarios = get_scenarios()
    labels = ["Custom Configuration"] + [s.name for s in scenarios]
    choice = st.selectbox("Test Scenario", options=labels, index=0)

    if choice != "Custom Configuration":
        sc = next(s for s in scenarios if s.name == choice)
        st.info(f"**{sc.name}**: {sc.description}")
        cfg = sc.config
        plot_title = sc.name
    else:
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            sp = st.number_input("Target Temperature (°C)", 25.0, 155.0, 100.0, 5.0)
            t_init = st.number_input("Initial Temperature (°C)", 0.0, 150.0, 25.0, 1.0)
        with c2:
            t_amb = st.number_input("Ambient Temperature (°C)", 0.0, 60.0, 25.0, 1.0)
            p_max = st.number_input("Max Heater Power (W)", 200.0, 10000.0, 2000.0, 100.0)
        with c3:
            mass = st.number_input("Material Weight (kg)", 0.0, 20.0, 3.0, 0.5)
            mat = st.selectbox("Material Type", list(MATERIALS.keys()), index=0)
        with c4:
            cp = st.number_input("Specific Heat cp (J/(kg·K))", 100.0, 5000.0, MATERIALS[mat], 50.0, disabled=(mat != "Custom"))
            dur = st.number_input("Simulation Duration (s)", 100, 1800, 600, 50)

        q1, q2, q3 = st.columns(3)
        with q1:
            cold_load = st.checkbox("Add +3 kg Cold Load @ 250 s", value=False)
        with q2:
            dead_time = st.checkbox("Add 6 s Unmodeled Dead Time", value=False)
        with q3:
            lag_2nd = st.checkbox("Add 2nd-Order Heater Lag", value=False)

        load_ev = LoadChangeEvent(250.0, 3.0, cp, t_amb) if cold_load else None
        cfg = SimulationConfig(
            setpoint_c=float(sp),
            duration_s=float(dur),
            dt_s=DT,
            thermal_params=ThermalModelParams(
                initial_temp_c=float(t_init), ambient_temp_c=float(t_amb), heater_max_power_w=float(p_max),
                chamber_thermal_capacity_j_per_k=C_CHAMBER, material_mass_kg=float(mass),
                material_specific_heat_j_per_kg_k=float(cp), heat_loss_coeff_w_per_k=H_LOSS,
                dead_time_s=6.0 if dead_time else 0.0,
                heater_thermal_capacity_j_per_k=250.0 if lag_2nd else 0.0,
                heater_to_chamber_coeff_w_per_k=45.0,
            ),
            nominal_thermal_params=ThermalModelParams(
                initial_temp_c=float(t_init), ambient_temp_c=float(t_amb), heater_max_power_w=float(p_max),
                chamber_thermal_capacity_j_per_k=C_CHAMBER, material_mass_kg=float(mass),
                material_specific_heat_j_per_kg_k=float(cp), heat_loss_coeff_w_per_k=H_LOSS,
            ),
            sensor_params=SensorParams(noise_std_c=0.25, quantization_step_c=0.25, sampling_interval_s=DT,
                                       moving_average_window=3, random_seed=42),
            load_change_event=load_ev,
        )
        plot_title = f"Custom ({mass:.1f} kg, SP={sp:.0f} °C)"

    cards = [
        ("PID", "PID", "Pole-placed at 3 kg nominal, anti-windup."),
        ("Fuzzy Logic", "PI-Fuzzy", "Incremental Mamdani FLC (delta_u output)."),
        ("FF+PID", "FF+PID", "Model feedforward + PID baseline."),
        ("MPC", "MPC", "Receding-horizon QP + disturbance estimator."),
    ]
    selected = []
    cols = st.columns(4)
    for col, (key, title, desc) in zip(cols, cards):
        with col:
            with st.container(border=True):
                st.markdown(f"**{title}**")
                st.caption(desc)
                if st.checkbox(f"Include {key}", value=True, key=f"chk_{key}"):
                    selected.append(key)

    if st.button("Run Load Management Simulation", type="primary"):
        if not selected:
            st.warning("Pick at least one controller.")
        else:
            with st.spinner("Running..."):
                dfs, ctrls = run_selected_controllers(cfg, selected)
                metrics = [compute_metrics(df, name) for name, df in dfs.items()]
                diag = ctrls["MPC"].get_optimizer_diagnostics() if "MPC" in ctrls else None
                st.session_state.res = {"dfs": dfs, "table": metrics_to_display_table(metrics),
                                        "title": plot_title, "diag": diag}

    if "res" not in st.session_state:
        st.info("Configure inputs, select controllers, and click Run.")
        return

    res = st.session_state.res
    fig_t = plot_temp(res["dfs"], res["title"])
    st.pyplot(fig_t)
    plt.close(fig_t)
    fig_u = plot_duty(res["dfs"])
    st.pyplot(fig_u)
    plt.close(fig_u)
    st.table(res["table"].set_index("Controller"))
    if res["diag"] is not None:
        d = res["diag"]
        st.caption(
            f"MPC solver: {d['calls']} calls, {d['failures']} failures, {d['hit_maxiter']} hit maxiter | "
            f"mean {d['mean_ms']:.2f} ms, max {d['max_ms']:.2f} ms | iters mean {d['mean_iters']:.1f}"
        )


def render_dual_sensor_tab():
    st.write("Two MAX31855KASA sensors feed `(T_A + T_B) / 2` to STM32. If readings diverge beyond the threshold (or one opens), a sensor-failure alert triggers safe `0%` shutdown.")
    c1, c2, c3 = st.columns(3)
    with c1:
        fmode = st.selectbox("Sensor B Fault Mode", ["drift_b", "jump_b", "open_b", "none"], index=0)
    with c2:
        thresh = st.number_input("Mismatch Threshold (°C)", 1.0, 20.0, 5.0, 0.5)
    with c3:
        ftime = st.number_input("Fault Start Time (s)", 50.0, 400.0, 220.0, 10.0)

    if st.button("Run Dual Sensor Simulation", type="primary"):
        df, info = run_dual_sensor_sim(fault_mode=fmode, fault_time_s=float(ftime), mismatch_threshold_c=float(thresh))
        st.session_state.dual_res = (df, info, float(thresh))

    if "dual_res" not in st.session_state:
        st.info("Click Run Dual Sensor Simulation to inspect redundancy fault detection.")
        return

    df, info, th = st.session_state.dual_res
    if info["trip_time_s"] is not None:
        st.error(f"ALERT: {info['fault_status']} detected at t = {info['trip_time_s']:.1f} s — Heater forced to 0%.")
    else:
        st.success("Both sensors agreed throughout the run. No fault detected.")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.0))
    ax1.plot(df["time_s"], df["sensor_a_c"], label="Sensor A", linewidth=1.8)
    ax1.plot(df["time_s"], df["sensor_b_c"], label="Sensor B", linewidth=1.8, linestyle="--")
    ax1.plot(df["time_s"], df["avg_temp_c"], label="Average (A+B)/2", color="black", alpha=0.7, linewidth=1.4)
    if info["trip_time_s"] is not None:
        ax1.axvline(info["trip_time_s"], color="#9467bd", linestyle="-.", label=f"Trip ({info['trip_time_s']:.1f} s)")
    ax1.set_title("Sensor A, Sensor B & Average")
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Temperature (°C)")
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(fontsize=8)

    ax2.plot(df["time_s"], df["diff_c"], color="#d62728", linewidth=1.8, label="|T_A - T_B|")
    ax2.axhline(th, color="black", linestyle="--", label=f"Threshold ({th:.1f} °C)")
    ax2.set_title("Difference |T_A - T_B|")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Difference (°C)")
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(fontsize=8)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def render_ssr_tab():
    st.write("An electrical current/power sensor monitors the SSR output. If STM32 commands STOP but power keeps flowing, the secondary cutoff relay opens automatically to prevent thermal runaway.")
    c1, c2 = st.columns(2)
    with c1:
        fmode = st.selectbox("SSR Fault Mode", ["stuck_on", "open_ssr", "none"], index=0)
    with c2:
        ftime = st.number_input("SSR Fault Time (s)", 50.0, 350.0, 240.0, 10.0)

    if st.button("Run SSR Protection Simulation", type="primary"):
        df_prot, info_prot = run_ssr_fault_sim(fault_mode=fmode, fault_time_s=float(ftime), enable_secondary_cutoff=True)
        df_no, info_no = run_ssr_fault_sim(fault_mode=fmode, fault_time_s=float(ftime), enable_secondary_cutoff=False)
        st.session_state.ssr_res = (df_prot, info_prot, df_no, info_no, fmode)

    if "ssr_res" not in st.session_state:
        st.info("Click Run SSR Protection Simulation to compare protected vs unprotected SSR failure.")
        return

    df_prot, info_prot, df_no, info_no, mode = st.session_state.ssr_res
    if info_prot["status"] == "SECONDARY_CUTOFF_TRIPPED":
        st.error(
            f"SSR STUCK-ON detected at t = {info_prot['trip_time_s']:.1f} s! "
            f"Secondary cutoff tripped — Peak temp: **{info_prot['peak_temp_c']:.1f} °C** "
            f"(vs **{info_no['peak_temp_c']:.1f} °C** without secondary cutoff)."
        )
    elif info_prot["status"] == "SSR_OPEN":
        st.warning(f"SSR FAILED OPEN detected at t = {info_prot['trip_time_s']:.1f} s — maintenance alert raised.")
    else:
        st.success("SSR followed STM32 commands normally.")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.0))
    if mode == "stuck_on":
        ax1.plot(df_no["time_s"], df_no["actual_temp_c"], color="#d62728", linewidth=2.0, label="Without Secondary Cutoff")
    ax1.plot(df_prot["time_s"], df_prot["actual_temp_c"], color="#2ca02c", linewidth=2.1, label="With Secondary Cutoff")
    ax1.set_title("Chamber Temperature")
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Temperature (°C)")
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(fontsize=8.5)

    ax2.plot(df_prot["time_s"], df_prot["cmd_power_w"], color="#1f77b4", linewidth=1.8, label="STM32 Command (W)")
    ax2.plot(df_prot["time_s"], df_prot["sensed_power_w"], color="#ff7f0e", linewidth=1.5, label="Sensed SSR Output (W)")
    if info_prot["trip_time_s"] is not None:
        ax2.axvline(info_prot["trip_time_s"], color="#2ca02c", linestyle="-.", label=f"Trip ({info_prot['trip_time_s']:.1f} s)")
    ax2.set_title("Commanded vs. Sensed SSR Power")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Power (W)")
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(fontsize=8.5)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def render_health_tab():
    st.write("Stores original rated heater power (`2000 W`, `R0 = 26.45 Ω` at `230 V`) and compares delivered output over usage to display heater health and schedule maintenance early.")
    if st.button("Run Heater Health Simulation", type="primary") or "health_res" in st.session_state:
        if "health_res" not in st.session_state:
            st.session_state.health_res = run_heater_health_sim()
        trend_df, curve_dfs, summary_df = st.session_state.health_res

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.0))
        ax1.plot(trend_df["hours"], trend_df["health_measured_pct"], color="#1f77b4", alpha=0.55, linewidth=1.2, label="Monitored Health (%)")
        ax1.plot(trend_df["hours"], trend_df["health_pct"], color="black", linewidth=2.0, label="True Health (%)")
        ax1.axhspan(85, 102, color="#2ca02c", alpha=0.10, label="Healthy (85-100%)")
        ax1.axhspan(70, 85, color="#ff7f0e", alpha=0.12, label="Degrading (70-85%)")
        ax1.axhspan(50, 70, color="#d62728", alpha=0.10, label="Critical (<70%)")
        ax1.set_title("Heater Health Over Operating Hours")
        ax1.set_xlabel("Usage (hours)")
        ax1.set_ylabel("Health (%)")
        ax1.set_ylim(55, 102)
        ax1.grid(True, linestyle=":", alpha=0.6)
        ax1.legend(fontsize=7.5, loc="lower left")

        for (label, cdf), clr in zip(curve_dfs.items(), ["#2ca02c", "#ff7f0e", "#d62728"]):
            ax2.plot(cdf["time_s"], cdf["actual_temp_c"], color=clr, linewidth=2.0, label=label)
        ax2.axhline(100.0, color="black", linestyle="--", linewidth=1.1, label="Target (100 °C)")
        ax2.set_title("Heating Response vs. Heater Degradation")
        ax2.set_xlabel("Time (s)")
        ax2.set_ylabel("Temperature (°C)")
        ax2.grid(True, linestyle=":", alpha=0.6)
        ax2.legend(fontsize=8)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.subheader("Maintenance Health Summary")
        st.table(summary_df.set_index("Heater Condition"))
    else:
        st.info("Click Run Heater Health Simulation to view aging trend and maintenance alerts.")


def main():
    st.set_page_config(page_title="Model Predictive Thermal Controller", layout="wide")
    st.title("Smart Industrial Temperature Controller")
    st.caption("MAX31855KASA (0.25 °C/LSB) | STM32F030C8Tx | All 4 Project Objectives")

    tab1, tab2, tab3, tab4 = st.tabs([
        "1. Load Management",
        "2. Dual Sensor Redundancy",
        "3. SSR Fault & Cutoff",
        "4. Heater Health Monitoring",
    ])
    with tab1:
        render_load_tab()
    with tab2:
        render_dual_sensor_tab()
    with tab3:
        render_ssr_tab()
    with tab4:
        render_health_tab()


if __name__ == "__main__":
    main()
