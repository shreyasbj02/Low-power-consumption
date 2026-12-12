import itertools
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import psutil

st.set_page_config(page_title="SmartChip Power, VLSI & Predictive Guard", layout="wide")

st.title("⚡ SmartChip: Intelligent Semiconductor Power & Thermal Optimizer")
st.markdown(
    "Deadline-Aware DVFS + 4-Block VLSI Techniques (**Clock Gating, Operand Isolation, Power Gating, Multi-Vt**) + "
    "**DPM** + Software-Modeled Arduino USB & Cooling Circuit + **Predictive Early-Warning Guard & Silicon Twins**."
)

# --- SILICON CLASS PROFILES (DEFAULT MATCHES PS 08 GUIDE EXACTLY) ---
SILICON_PROFILES = {
    "PS 08 Reference SoC (Default)": {"c_eff": 1.5e-9, "leak0": 0.40, "r_th": 8.0, "t_max": 85, "bat_wh": 15.0},
    "Edge Wearable / IoT SoC (Passive)": {"c_eff": 0.8e-9, "leak0": 0.18, "r_th": 14.0, "t_max": 65, "bat_wh": 2.2},
    "Smartphone Flagship AP": {"c_eff": 1.6e-9, "leak0": 0.45, "r_th": 8.5, "t_max": 85, "bat_wh": 18.5},
    "Edge AI / Jetson-Class Accelerator": {"c_eff": 2.3e-9, "leak0": 0.65, "r_th": 5.0, "t_max": 95, "bat_wh": 45.0},
}

F_GRID = np.round(np.arange(0.4, 2.41, 0.1), 2)
LEAK_K = 0.02
F_MEM = 1.0

WORKLOADS = {
    "Video playback": (6.0, 0.40, 10.0),
    "Web browsing": (3.0, 0.50, 2.5),
    "Gaming burst": (8.0, 0.20, 5.0),
    "AI inference": (10.0, 0.10, 6.0),
}

BLOCKS = {
    "CPU core": (0.40, 0.35, 0.5),
    "Accelerator": (0.30, 0.30, 0.7),
    "Cache + memory": (0.20, 0.25, 0.1),
    "I/O misc": (0.10, 0.10, 0.1),
}

UTIL = {
    "Video playback": {"CPU core": 0.6, "Accelerator": 0.8, "Cache + memory": 0.5, "I/O misc": 0.3},
    "Web browsing": {"CPU core": 0.5, "Accelerator": 0.0, "Cache + memory": 0.5, "I/O misc": 0.4},
    "Gaming burst": {"CPU core": 0.9, "Accelerator": 0.9, "Cache + memory": 0.7, "I/O misc": 0.2},
    "AI inference": {"CPU core": 0.2, "Accelerator": 1.0, "Cache + memory": 0.6, "I/O misc": 0.0},
}

A_CLK, A_CLK_GATED = 0.35, 0.03
A_DATA, A_DATA_ISO = 0.35, 0.02
CG_OVERHEAD, OI_OVERHEAD = 0.01, 0.03
PG_LEAK_LEFT = 0.05
HVT_LEAK, HVT_FMAX = 0.5, 1.6

TECHS = ("clock_gating", "operand_isolation", "power_gating", "multi_vt")
NICE_TECH = {
    "clock_gating": "Clock gating",
    "operand_isolation": "Operand isolation",
    "power_gating": "Power gating",
    "multi_vt": "Multi-Vt cells",
}

def voltage(f):
    return 0.55 + 0.225 * f

def chip_state(f, t_amb=25.0, r_th=8.0, c_eff=1.5e-9, leak0=0.40):
    v = voltage(f)
    p_dyn = c_eff * (v ** 2) * f * 1e9
    temp = float(t_amb)
    for _ in range(100):
        p_leak = leak0 * v * np.exp(LEAK_K * (temp - 25.0))
        new_t = float(min(t_amb + r_th * (p_dyn + p_leak), 200.0))
        if abs(new_t - temp) < 1e-6:
            temp = new_t
            break
        temp = new_t
    return float(p_dyn), float(p_leak), float(temp)

def thermal_runaway_index(f, temp, r_th=8.0, leak0=0.40):
    """Dimensionless stability loop gain: R_th * dP_leak/dT (< 1.0 is thermally stable)."""
    v = voltage(f)
    dp_dt = leak0 * v * LEAK_K * np.exp(LEAK_K * (temp - 25.0))
    return round(float(r_th * dp_dt), 3)

def run_task(name, f, t_amb=25.0, r_th=8.0, c_eff=1.5e-9, leak0=0.40):
    work, mem, deadline = WORKLOADS[name]
    p_dyn, p_leak, temp = chip_state(f, t_amb, r_th, c_eff=c_eff, leak0=leak0)
    time_s = float(work * ((1.0 - mem) / f + mem / F_MEM))
    power = float(p_dyn + p_leak)
    energy = float(power * time_s)
    return {
        "f": float(f),
        "v": round(float(voltage(f)), 3),
        "power": round(power, 3),
        "temp": round(temp, 2),
        "time": round(time_s, 2),
        "energy": round(energy, 2),
        "meets_deadline": bool(time_s <= deadline),
        "deadline": float(deadline),
    }

def optimize_workload(name, t_amb=25.0, t_max=85.0, r_th=8.0, c_eff=1.5e-9, leak0=0.40):
    rows = [run_task(name, f, t_amb=t_amb, r_th=r_th, c_eff=c_eff, leak0=leak0) for f in F_GRID]
    table = pd.DataFrame(rows)
    table["safe_temp"] = table["temp"] <= t_max
    table["feasible"] = table["meets_deadline"] & table["safe_temp"]
    ok = table[table["feasible"]]
    best = ok.loc[ok["energy"].idxmin()] if len(ok) > 0 else None
    baseline = table.iloc[-1]
    return best, table, baseline

def chip_state_v2(f, workload, techs=(), t_amb=25.0, r_th=8.0, c_eff=1.5e-9, leak0=0.40):
    v = voltage(f)
    leak_scale = HVT_LEAK if "multi_vt" in techs else 1.0
    clk_idle = A_CLK_GATED if "clock_gating" in techs else A_CLK
    data_idle = A_DATA_ISO if "operand_isolation" in techs else A_DATA

    dyn, leak_share = {}, {}
    for b, (cap, lk, d) in BLOCKS.items():
        u = UTIL[workload][b]
        off = ("power_gating" in techs) and (u == 0.0)
        idle = (1.0 - d) * clk_idle + d * data_idle
        extra = 0.0
        if "clock_gating" in techs:
            extra += CG_OVERHEAD
        if "operand_isolation" in techs:
            extra += OI_OVERHEAD * d
        activity = 0.0 if off else (u + (1.0 - u) * idle + extra)
        dyn[b] = float(c_eff * cap * (v ** 2) * f * 1e9 * activity)
        leak_share[b] = lk * (PG_LEAK_LEFT if off else 1.0)

    temp = float(t_amb)
    leak = {}
    for _ in range(100):
        leak = {b: float(leak0 * s * leak_scale * v * np.exp(LEAK_K * (temp - 25.0))) for b, s in leak_share.items()}
        new_t = float(min(t_amb + r_th * (sum(dyn.values()) + sum(leak.values())), 200.0))
        if abs(new_t - temp) < 1e-6:
            temp = new_t
            break
        temp = new_t
    return dyn, leak, temp

def evaluate_v2(workload, f, techs=(), t_amb=25.0, r_th=8.0, c_eff=1.5e-9, leak0=0.40):
    work, mem, deadline = WORKLOADS[workload]
    dyn, leak, temp = chip_state_v2(f, workload, techs=techs, t_amb=t_amb, r_th=r_th, c_eff=c_eff, leak0=leak0)
    power = float(sum(dyn.values()) + sum(leak.values()))
    time_s = float(work * ((1.0 - mem) / f + mem / F_MEM))
    f_ok = bool(f <= HVT_FMAX) if "multi_vt" in techs else True
    return {
        "f": float(f),
        "v": round(float(voltage(f)), 3),
        "techs": "+".join(techs) if techs else "none",
        "power": round(power, 3),
        "temp": round(temp, 2),
        "time": round(time_s, 2),
        "energy": round(power * time_s, 2),
        "meets_deadline": bool(time_s <= deadline),
        "f_ok": f_ok,
    }

def optimize_v2(workload, allowed=TECHS, t_amb=25.0, t_max=85.0, r_th=8.0, c_eff=1.5e-9, leak0=0.40):
    combos = [c for n in range(len(allowed) + 1) for c in itertools.combinations(allowed, n)]
    df = pd.DataFrame([
        evaluate_v2(workload, f, techs=c, t_amb=t_amb, r_th=r_th, c_eff=c_eff, leak0=leak0)
        for c in combos for f in F_GRID
    ])
    df["feasible"] = df["meets_deadline"] & (df["temp"] <= t_max) & df["f_ok"]
    ok = df[df["feasible"]]
    best = ok.loc[ok["energy"].idxmin()] if len(ok) > 0 else None
    dvfs_only = df[(df["techs"] == "none") & df["feasible"]]
    dvfs_best = dvfs_only.loc[dvfs_only["energy"].idxmin()] if len(dvfs_only) > 0 else None
    base = df[(df["techs"] == "none") & (df["f"] == F_GRID[-1])].iloc[0]
    return best, dvfs_best, base, df

def break_even_ms(block, f=1.5, e_wake_mj=2.0, leak0=0.40):
    p_leak = leak0 * BLOCKS[block][1] * voltage(f) * np.exp(LEAK_K * 25.0)
    return float(e_wake_mj / max(p_leak * (1.0 - PG_LEAK_LEFT), 1e-6))

# --- DPM MODEL (PS 08 GUIDE) ---
def make_gaps(n=200, seed=3):
    rng = np.random.default_rng(seed)
    n_short = int(n * 0.7)
    short = rng.lognormal(np.log(0.08), 0.5, n_short)
    long = rng.lognormal(np.log(5.0), 0.8, n - n_short)
    gaps = np.concatenate([short, long])
    rng.shuffle(gaps)
    return gaps

def break_even_s(p_idle, p_sleep, e_wake):
    return float(e_wake / max(p_idle - p_sleep, 1e-6))

def run_dpm_policy(gaps, timeout, p_idle, p_sleep, e_wake, t_wake):
    energy, wakes = 0.0, 0
    for g in gaps:
        if np.isinf(timeout) or g <= timeout:
            energy += p_idle * g
        else:
            energy += p_idle * timeout + p_sleep * (g - timeout) + e_wake
            wakes += 1
    return float(energy), int(wakes), round(float(wakes * t_wake), 2)

def oracle_dpm(gaps, p_idle, p_sleep, e_wake, t_wake):
    energy, wakes = 0.0, 0
    for g in gaps:
        sleep_cost = p_sleep * g + e_wake
        awake_cost = p_idle * g
        if sleep_cost < awake_cost:
            energy += sleep_cost
            wakes += 1
        else:
            energy += awake_cost
    return float(energy), int(wakes), round(float(wakes * t_wake), 2)

def compare_dpm_policies(gaps, p_idle=0.30, p_sleep=0.02, e_wake=0.10, t_wake=0.02, timeout=0.5):
    tbe = break_even_s(p_idle, p_sleep, e_wake)
    scan = [round(float(x), 2) for x in np.arange(0.0, 5.01, 0.05)]
    curve = pd.Series({t: run_dpm_policy(gaps, t, p_idle, p_sleep, e_wake, t_wake)[0] for t in scan})
    best_t = float(curve.idxmin())
    policy_defs = [
        ("Never sleep", float("inf")),
        ("Sleep immediately", 0.0),
        (f"Your timeout ({timeout:.2f} s)", timeout),
        (f"Break-even timeout ({tbe:.2f} s)", tbe),
        (f"Best timeout found ({best_t:.2f} s)", best_t),
    ]
    out = []
    for label, t_val in policy_defs:
        e, w, d = run_dpm_policy(gaps, t_val, p_idle, p_sleep, e_wake, t_wake)
        out.append((label, e, w, d))
    e_or, w_or, d_or = oracle_dpm(gaps, p_idle, p_sleep, e_wake, t_wake)
    out.append(("Ideal (knows the future)", e_or, w_or, d_or))
    table = pd.DataFrame(out, columns=["policy", "idle energy (J)", "wake-ups", "total wake delay (s)"])
    never_e = max(float(table.loc[0, "idle energy (J)"]), 1e-6)
    table["saved vs never sleep"] = ((1.0 - table["idle energy (J)"] / never_e) * 100.0).round(0).astype(int).astype(str) + "%"
    return table, curve, tbe

# --- SOFTWARE-SIMULATED ARDUINO USB & CIRCUIT MODEL WITH FULL VLSI TECHNIQUES + FAULT MODES ---
def discover_virtual_ports(attached=True):
    if not attached:
        return []
    return [
        {
            "port": "COM3",
            "board": "Arduino Uno R3 (Software USB-CDC Model)",
            "baud": 115200,
            "sensors": ["INA219 (0x40)", "LM35 (A0, 1.1V ref)", "47Ω Heater + IRLZ44N (D9)", "220Ω / 10kΩ", "5V Fan + 1N4007 (D10)"],
            "status": "Detected & Handshake OK (Simulated)",
        },
        {
            "port": "COM7",
            "board": "Virtual Target Bridge (Software Telemetry)",
            "baud": 115200,
            "sensors": ["INA219 (0x41)", "LM35 (A1)"],
            "status": "Standby Ready (Simulated)",
        },
    ]

def simulate_arduino_usb_circuit(
    target_dev, workload_name, dvfs_enabled, dvfs_f, active_techs,
    base_duty_pct, amb_c, shunt_mohm, fan_mode, manual_fan_pct, spike, tick,
    port_name="COM3", c_eff=1.5e-9, leak0=0.40, hw_fault_mode="Normal Hardware Operation"
):
    rng = np.random.default_rng(tick)

    eff_f = min(dvfs_f, HVT_FMAX) if ("multi_vt" in active_techs and dvfs_enabled) else (dvfs_f if dvfs_enabled else 2.4)
    dyn_none, leak_none, _ = chip_state_v2(2.4, workload_name, techs=(), t_amb=amb_c, r_th=8.0, c_eff=c_eff, leak0=leak0)
    p_ref = max(sum(dyn_none.values()) + sum(leak_none.values()), 1e-6)

    dyn_opt, leak_opt, _ = chip_state_v2(eff_f, workload_name, techs=active_techs, t_amb=amb_c, r_th=8.0, c_eff=c_eff, leak0=leak0)
    p_opt = sum(dyn_opt.values()) + sum(leak_opt.values())

    tech_scale = float(np.clip(p_opt / p_ref, 0.12, 1.0)) if (dvfs_enabled or len(active_techs) > 0) else 1.0
    effective_duty_pct = round(base_duty_pct * tech_scale, 1)

    safety_tripped = False
    if hw_fault_mode == "Over-Temp >85°C Firmware Safety Latch":
        effective_duty_pct = 0.0
        safety_tripped = True

    rail_v = round(float(5.0 + rng.normal(0, 0.01)), 3)
    unopt_ma = (base_duty_pct / 100.0) * 106.4 + (80.0 if spike else 0.0)
    opt_ma = 0.0 if safety_tripped else ((effective_duty_pct / 100.0) * 106.4 + (80.0 if spike else 0.0))

    current_ma = round(float(max(0.0, opt_ma + rng.normal(0, 1.5))), 1)
    unopt_power_w = round(rail_v * (unopt_ma / 1000.0), 3)
    target_power_w = round(rail_v * (current_ma / 1000.0), 3)
    shunt_drop_mv = round(current_ma * (shunt_mohm / 1000.0), 2)

    true_raw_temp_c = amb_c + (target_power_w * 68.0) + (6.0 if spike else 0.0) + float(rng.normal(0, 0.2))
    if hw_fault_mode == "Over-Temp >85°C Firmware Safety Latch":
        true_raw_temp_c = 86.4

    # Loose LM35 sensor reads artificially lower due to air gap
    sensed_raw_temp_c = round(amb_c + 0.52 * (true_raw_temp_c - amb_c), 1) if hw_fault_mode == "Loose LM35 Thermal Tape (Sensor Lag)" else round(true_raw_temp_c, 1)

    if fan_mode == "Auto Thermal PWM":
        fan_pwm = 100 if sensed_raw_temp_c >= 55.0 or safety_tripped else 0
    elif fan_mode == "Manual Fan Override":
        fan_pwm = int(manual_fan_pct)
    else:
        fan_pwm = 0

    fan_rpm = int(round((fan_pwm / 100.0) * 3800))
    cooled_temp_c = round(max(amb_c, sensed_raw_temp_c - (fan_pwm / 100.0) * 14.0), 1)
    tech_tag = ("DVFS+" if dvfs_enabled else "") + ("+".join([t.upper()[:3] for t in active_techs]) if active_techs else ("NONE" if not dvfs_enabled else "ONLY"))

    if safety_tripped:
        usb_packet = f"SIM_USB [{port_name} @ 115200bps] | # stopped: over-temperature (LM35={true_raw_temp_c:.1f}C > 85.0C) | D9_PWM=0.0% | FAN=100%"
    else:
        usb_packet = (
            f"SIM_USB [{port_name} @ 115200bps] | TECH={tech_tag} | D9_PWM={effective_duty_pct}% | "
            f"V={rail_v}V | I={current_ma}mA | P={target_power_w}W | LM35={cooled_temp_c}C | FAN={fan_pwm}%"
        )
    return {
        "effective_f": round(eff_f, 2),
        "effective_duty_pct": effective_duty_pct,
        "rail_v": rail_v,
        "current_ma": current_ma,
        "shunt_drop_mv": shunt_drop_mv,
        "unopt_power_w": unopt_power_w,
        "target_power_w": target_power_w,
        "power_saved_pct": round((1.0 - target_power_w / max(unopt_power_w, 1e-6)) * 100.0, 1),
        "raw_temp_c": round(true_raw_temp_c, 1),
        "cooled_temp_c": cooled_temp_c,
        "fan_pwm": fan_pwm,
        "fan_rpm": fan_rpm,
        "usb_packet": usb_packet,
        "safety_tripped": safety_tripped,
    }

# --- PREDICTIVE EARLY-WARNING ENGINE (OPTIONAL MODULE + CLOSED-LOOP MITIGATION TRAJECTORY) ---
def generate_predictive_history(scenario, window_mins=5, sample_sec=10, t_amb=25.0, t_limit=80.0, p_limit=5.0, seed=42):
    rng = np.random.default_rng(seed)
    n_pts = int((window_mins * 60) / sample_sec) + 1
    mins_ago = np.linspace(-window_mins, 0.0, n_pts)
    progress = np.linspace(0.0, 1.0, n_pts)

    if scenario == "Gradual Thermal Creep (Early Overheat Warning)":
        load_pct = 55.0 + 28.0 * progress + rng.normal(0, 1.5, n_pts)
        clock_ghz = np.round(1.5 + 0.5 * progress, 2)
        power_w = 2.6 + 1.5 * (progress ** 1.15) + rng.normal(0, 0.05, n_pts)
        temp_c = (t_amb + 20.0) + (t_limit - t_amb - 26.5) * (progress ** 1.2) + rng.normal(0, 0.25, n_pts)
    elif scenario == "Sudden Power Ramp (Early Overpower Warning)":
        load_pct = 40.0 + 48.0 * (progress ** 1.5) + rng.normal(0, 1.8, n_pts)
        clock_ghz = np.round(1.3 + 0.9 * (progress ** 1.4), 2)
        power_w = 2.2 + (p_limit - 2.75) * (progress ** 1.55) + rng.normal(0, 0.06, n_pts)
        temp_c = (t_amb + 18.0) + 22.0 * (progress ** 1.4) + rng.normal(0, 0.25, n_pts)
    elif scenario == "Cooling Degradation / Blocked Airflow":
        load_pct = 62.0 + rng.normal(0, 1.5, n_pts)
        clock_ghz = np.full(n_pts, 1.8)
        power_w = 3.1 + 0.20 * progress + rng.normal(0, 0.04, n_pts)
        temp_c = (t_amb + 22.0) + (t_limit - t_amb - 27.0) * progress + rng.normal(0, 0.2, n_pts)
    elif scenario == "Dual Creep (Both Overheat & Overpower Incoming)":
        load_pct = 50.0 + 42.0 * (progress ** 1.25) + rng.normal(0, 1.5, n_pts)
        clock_ghz = np.round(1.4 + 0.8 * progress, 2)
        power_w = 2.4 + (p_limit - 2.9) * (progress ** 1.3) + rng.normal(0, 0.05, n_pts)
        temp_c = (t_amb + 21.0) + (t_limit - t_amb - 26.0) * (progress ** 1.25) + rng.normal(0, 0.25, n_pts)
    else:
        load_pct = 45.0 + 4.0 * np.sin(progress * 4 * np.pi) + rng.normal(0, 1.5, n_pts)
        clock_ghz = np.full(n_pts, 1.4)
        power_w = 2.1 + 0.12 * np.sin(progress * 4 * np.pi) + rng.normal(0, 0.04, n_pts)
        temp_c = (t_amb + 22.0) + 0.8 * np.sin(progress * 3 * np.pi) + rng.normal(0, 0.2, n_pts)

    return pd.DataFrame({
        "minutes_rel": np.round(mins_ago, 2),
        "load_pct": np.clip(np.round(load_pct, 1), 5, 100),
        "clock_ghz": np.clip(clock_ghz, 0.4, 2.4),
        "voltage_v": np.round(voltage(clock_ghz), 3),
        "power_w": np.clip(np.round(power_w, 3), 0.2, 25.0),
        "temp_c": np.clip(np.round(temp_c, 2), t_amb, 150.0),
    })

def analyze_and_forecast_trend(hist_df, analysis_mins, horizon_mins, t_limit, p_limit, mitigated_target_p=2.2, mitigated_target_t=55.0, sample_sec=10):
    recent = hist_df[hist_df["minutes_rel"] >= -analysis_mins].copy()
    if len(recent) < 3:
        recent = hist_df.tail(3).copy()

    t_vals = recent["minutes_rel"].to_numpy()
    temp_vals = recent["temp_c"].to_numpy()
    pow_vals = recent["power_w"].to_numpy()

    temp_slope, _ = np.polyfit(t_vals, temp_vals, 1)
    pow_slope, _ = np.polyfit(t_vals, pow_vals, 1)

    mid = len(recent) // 2
    if mid >= 2:
        temp_accel = np.polyfit(t_vals[mid:], temp_vals[mid:], 1)[0] - np.polyfit(t_vals[:mid], temp_vals[:mid], 1)[0]
        pow_accel = np.polyfit(t_vals[mid:], pow_vals[mid:], 1)[0] - np.polyfit(t_vals[:mid], pow_vals[:mid], 1)[0]
    else:
        temp_accel, pow_accel = 0.0, 0.0

    cur_temp, cur_pow = float(temp_vals[-1]), float(pow_vals[-1])
    n_fut = int((horizon_mins * 60) / sample_sec) + 1
    fut_mins = np.linspace(0.0, horizon_mins, n_fut)

    eff_temp_rate = temp_slope + 0.35 * max(0.0, temp_accel)
    eff_pow_rate = pow_slope + 0.35 * max(0.0, pow_accel)

    pred_temp = cur_temp + eff_temp_rate * fut_mins
    pred_pow = cur_pow + eff_pow_rate * fut_mins

    # Closed-loop RC decay trajectory when pre-emptive DVFS + VLSI mitigation engages at t=0
    tau_min = 1.2
    mit_temp = mitigated_target_t + (cur_temp - mitigated_target_t) * np.exp(-fut_mins / tau_min)
    mit_pow = mitigated_target_p + (cur_pow - mitigated_target_p) * np.exp(-fut_mins / 0.25)

    ttf_temp = 0.0 if cur_temp >= t_limit else ((t_limit - cur_temp) / eff_temp_rate if eff_temp_rate > 0.05 else float("inf"))
    ttf_pow = 0.0 if cur_pow >= p_limit else ((p_limit - cur_pow) / eff_pow_rate if eff_pow_rate > 0.02 else float("inf"))

    return {
        "cur_temp": cur_temp,
        "cur_pow": cur_pow,
        "temp_slope": round(float(temp_slope), 2),
        "pow_slope": round(float(pow_slope), 3),
        "pred_temp_end": round(float(pred_temp[-1]), 1),
        "pred_pow_end": round(float(pred_pow[-1]), 2),
        "mit_temp_end": round(float(mit_temp[-1]), 1),
        "mit_pow_end": round(float(mit_pow[-1]), 2),
        "ttf_temp_min": round(float(ttf_temp), 2) if np.isfinite(ttf_temp) else None,
        "ttf_pow_min": round(float(ttf_pow), 2) if np.isfinite(ttf_pow) else None,
        "forecast_df": pd.DataFrame({
            "minutes_rel": np.round(fut_mins, 2),
            "pred_temp_c": np.round(pred_temp, 2),
            "pred_power_w": np.round(pred_pow, 3),
            "mit_temp_c": np.round(mit_temp, 2),
            "mit_power_w": np.round(mit_pow, 3),
        }),
    }

# --- SESSION STATE ---
if "proto_tick" not in st.session_state:
    st.session_state.proto_tick = 1
if "hw_detected" not in st.session_state:
    st.session_state.hw_detected = True
if "scan_count" not in st.session_state:
    st.session_state.scan_count = 1
if "pred_step" not in st.session_state:
    st.session_state.pred_step = 0

# --- SIDEBAR CONTROLS ---
st.sidebar.header("1. Silicon Class & Workload")
profile_name = st.sidebar.selectbox("Silicon Class Preset", list(SILICON_PROFILES.keys()), index=0)
prof = SILICON_PROFILES[profile_name]
C_EFF = prof["c_eff"]
LEAK0 = prof["leak0"]

workload_name = st.sidebar.selectbox("Workload", list(WORKLOADS.keys()), index=1)
work_gc, mem_share, deadline_s = WORKLOADS[workload_name]
st.sidebar.caption(f"{work_gc} G-cycles | {mem_share:.0%} memory-bound | Deadline: {deadline_s} s")

telemetry_src = st.sidebar.radio(
    "Telemetry Input",
    ["Manual / Guide Conditions", "Software USB Circuit Model", "Live Laptop CPU (psutil)"]
)

st.sidebar.header("2. Active VLSI Techniques (Shared)")
use_dvfs_circuit = st.sidebar.checkbox("DVFS (Dynamic Voltage & Freq Scaling)", value=True)
shared_techs = tuple(
    k for k in TECHS
    if st.sidebar.checkbox(NICE_TECH[k], value=True, key=f"sb_tech_{k}")
)

hw_proto = None
detected_port = None
temp_from_usb = None
hw_fault_mode = "Normal Hardware Operation"

if telemetry_src == "Software USB Circuit Model":
    st.sidebar.subheader("Software USB Auto-Detect")
    cable_on = st.sidebar.checkbox("Virtual USB Cable Connected", value=True)
    if st.sidebar.button("🔍 Scan & Auto-Detect USB"):
        st.session_state.scan_count += 1
        st.session_state.proto_tick += 1
        st.session_state.hw_detected = cable_on

    ports = discover_virtual_ports(cable_on and st.session_state.hw_detected)
    if ports:
        labels = [f"{p['port']} — {p['board']}" for p in ports]
        pick = st.sidebar.selectbox("Detected Port", labels, index=0)
        detected_port = ports[labels.index(pick)]
        st.sidebar.success(f"Linked: {detected_port['port']} ({detected_port['status']})")
    else:
        st.sidebar.warning("No virtual USB port detected.")

    if st.sidebar.button("📡 Poll USB Packet"):
        st.session_state.proto_tick += 1

    target_dev = st.sidebar.selectbox("Target Device", ["External Edge AI Board", "USB Compute Target", "Secondary MCU"])
    duty_pct = st.sidebar.slider("Base Heater Duty Cycle (%)", 0, 100, 80)
    spike_on = st.sidebar.checkbox("🔥 Inject Thermal / Current Spike", value=False)
    hw_fault_mode = st.sidebar.selectbox(
        "Bench Fault / Safety Mode",
        ["Normal Hardware Operation", "Loose LM35 Thermal Tape (Sensor Lag)", "Over-Temp >85°C Firmware Safety Latch"]
    )
    amb_base = st.sidebar.slider("Room / Ambient Temp (°C)", 15, 50, 25)
    shunt_mohm = st.sidebar.select_slider("INA219 Shunt Resistor (mΩ)", options=[50, 100, 200], value=100)
    fan_mode = st.sidebar.radio("Fan Control (Software)", ["Auto Thermal PWM", "Manual Fan Override", "Force Off"])
    manual_fan = st.sidebar.slider("Manual Fan Duty (%)", 0, 100, 100) if fan_mode == "Manual Fan Override" else 0
    t_amb = amb_base

elif telemetry_src == "Live Laptop CPU (psutil)":
    st.sidebar.button("🔄 Refresh Laptop CPU")
    cpu_now = psutil.cpu_percent(interval=0.2)
    freq_now = psutil.cpu_freq()
    clk_str = f"{round(freq_now.current / 1000, 2)} GHz" if freq_now else "N/A"
    st.sidebar.info(f"Laptop CPU: {cpu_now}% | Clock: {clk_str}")
    t_amb = st.sidebar.slider("Ambient Temperature (°C)", 15, 50, 25)
else:
    t_amb = st.sidebar.slider("Ambient Temperature (°C)", 15, 50, 25)

st.sidebar.header("3. Thermal & Policy Constraints")
t_max = st.sidebar.slider("Temperature Limit (°C)", 40, 100, int(prof["t_max"]))
r_th = st.sidebar.slider("Thermal Resistance R_th (K/W)", 4.0, 16.0, float(prof["r_th"]), step=0.5)
opt_mode = st.sidebar.select_slider(
    "Operating Mode",
    options=["Max Battery (Eco)", "Intelligent Balanced", "Max Performance"],
    value="Intelligent Balanced"
)

st.sidebar.header("4. Optional Early-Warning Module")
enable_predictive_guard = st.sidebar.checkbox("🔮 Enable Predictive Overheat & Overpower Guard", value=False)

if enable_predictive_guard:
    pred_scenario = st.sidebar.selectbox(
        "Predictive Scenario",
        [
            "Gradual Thermal Creep (Early Overheat Warning)",
            "Sudden Power Ramp (Early Overpower Warning)",
            "Cooling Degradation / Blocked Airflow",
            "Dual Creep (Both Overheat & Overpower Incoming)",
            "Normal Steady Workload (Safe)",
        ]
    )
    overlay_mitigation = st.sidebar.checkbox("⚡ Overlay Closed-Loop Mitigated Curve", value=True)
    pred_window_mins = st.sidebar.slider("History Buffer Window (min)", 3, 10, 5)
    pred_lookback_mins = st.sidebar.slider("Trend Analysis Lookback (min)", 1.0, float(pred_window_mins), min(3.0, float(pred_window_mins)), step=0.5)
    pred_horizon_mins = st.sidebar.slider("Forecast Horizon (min)", 1.0, 5.0, 3.0, step=0.5)
    pred_p_limit = st.sidebar.slider("Predictive Power Budget (W)", 2.0, 12.0, 4.5, step=0.5)
    pb1, pb2 = st.sidebar.columns(2)
    if pb1.button("⏩ Step +10s"):
        st.session_state.pred_step += 1
    if pb2.button("🔄 Reset Trend"):
        st.session_state.pred_step = 0

effective_t_max = t_max - 5.0 if opt_mode == "Max Battery (Eco)" else t_max

best_pre, _, _ = optimize_workload(workload_name, t_amb=t_amb, t_max=effective_t_max, r_th=r_th, c_eff=C_EFF, leak0=LEAK0)
opt_f_for_circuit = float(best_pre["f"]) if best_pre is not None else 1.5

if telemetry_src == "Software USB Circuit Model" and detected_port is not None:
    hw_proto = simulate_arduino_usb_circuit(
        target_dev=target_dev,
        workload_name=workload_name,
        dvfs_enabled=use_dvfs_circuit,
        dvfs_f=opt_f_for_circuit,
        active_techs=shared_techs,
        base_duty_pct=duty_pct,
        amb_c=t_amb,
        shunt_mohm=shunt_mohm,
        fan_mode=fan_mode,
        manual_fan_pct=manual_fan,
        spike=spike_on,
        tick=st.session_state.proto_tick,
        port_name=detected_port["port"],
        c_eff=C_EFF,
        leak0=LEAK0,
        hw_fault_mode=hw_fault_mode,
    )
    temp_from_usb = hw_proto["cooled_temp_c"]

effective_t_amb = temp_from_usb if temp_from_usb is not None else t_amb

best_single, speed_table, base_single = optimize_workload(
    workload_name, t_amb=effective_t_amb, t_max=effective_t_max, r_th=r_th, c_eff=C_EFF, leak0=LEAK0
)
best_v2, dvfs_v2, base_v2, grid_v2 = optimize_v2(
    workload_name, allowed=TECHS, t_amb=effective_t_amb, t_max=effective_t_max, r_th=r_th, c_eff=C_EFF, leak0=LEAK0
)

# --- TABS ---
tab_labels = [
    "📊 Real-Time Optimizer & VLSI",
    "🔌 Arduino USB & Cooling Circuit",
    "🕒 24-Hour & DPM Simulation",
    "📄 Export & Summary",
]
if enable_predictive_guard:
    tab_labels.insert(1, "🔮 Predictive Overheat/Overpower Guard")

tabs = st.tabs(tab_labels)
tab1 = tabs[0]
if enable_predictive_guard:
    tab_pred, tab2, tab3, tab4 = tabs[1], tabs[2], tabs[3], tabs[4]
else:
    tab_pred, tab2, tab3, tab4 = None, tabs[1], tabs[2], tabs[3]

with tab1:
    if best_single is None:
        st.error(
            f"❌ **Infeasible for `{workload_name}` (DVFS alone):** No clock speed meets both the `{deadline_s} s` deadline "
            f"and `{effective_t_max:.1f}°C` temperature limit at `{effective_t_amb:.1f}°C` ambient."
        )
    else:
        saved_vs_max = round((1.0 - best_single["energy"] / max(base_single["energy"], 1e-6)) * 100, 1)
        st.success(
            f"✅ **DVFS Optimum ({opt_mode} | {profile_name}):** Slowest legal clock `{best_single['f']:.1f} GHz` "
            f"(`{best_single['v']:.2f} V`) finishes in `{best_single['time']:.2f} s` (≤ `{deadline_s} s`) at `{best_single['temp']:.1f}°C`."
        )
        c1, c2, c3, c4 = st.columns(4)
        c1.info(f"**Optimal Clock & Voltage**\n### {best_single['f']:.1f} GHz | {best_single['v']:.2f} V\n*(Max: {base_single['f']:.1f} GHz)*")
        c2.info(f"**Active Power (DVFS)**\n### {best_single['power']:.2f} W\n*(Max speed: {base_single['power']:.2f} W)*")
        c3.info(f"**Steady Temperature**\n### {best_single['temp']:.1f} °C\n*(Limit: {effective_t_max:.1f} °C)*")
        c4.info(f"**Task Energy Saved**\n### {saved_vs_max}%\n*({best_single['energy']:.1f} J vs {base_single['energy']:.1f} J)*")

    st.subheader("All 5 VLSI Techniques: Live Evaluation on Current Workload")
    eval_f = float(best_v2["f"]) if best_v2 is not None else (float(best_single["f"]) if best_single is not None else 1.5)
    if opt_mode == "Max Performance":
        eval_f = min(eval_f + 0.3, float(F_GRID[-1]))

    ev_active = evaluate_v2(workload_name, eval_f if use_dvfs_circuit else 2.4, techs=shared_techs, t_amb=effective_t_amb, r_th=r_th, c_eff=C_EFF, leak0=LEAK0)
    ev_none = evaluate_v2(workload_name, 2.4, techs=(), t_amb=effective_t_amb, r_th=r_th, c_eff=C_EFF, leak0=LEAK0)
    combo_saved = round((1.0 - ev_active["energy"] / max(ev_none["energy"], 1e-6)) * 100, 1)
    runaway_idx = thermal_runaway_index(ev_active["f"], ev_active["temp"], r_th=r_th, leak0=LEAK0)

    t1, t2, t3, t4, t5 = st.columns(5)
    t1.metric("Active Techniques", f"{('DVFS + ' if use_dvfs_circuit else '')}{len(shared_techs)} VLSI")
    t2.metric(f"Combined Power @ {ev_active['f']:.1f} GHz", f"{ev_active['power']:.2f} W", f"vs {ev_none['power']:.2f} W unopt")
    t3.metric("Combined Energy", f"{ev_active['energy']:.1f} J", f"-{combo_saved}% saved", delta_color="inverse")
    t4.metric("Chip Temp & Time", f"{ev_active['temp']:.1f} °C", f"{ev_active['time']:.2f} s / {deadline_s} s")
    t5.metric("Thermal Stability Gain", f"{runaway_idx:.3f}", "Stable (< 1.0)" if runaway_idx < 1.0 else "Runaway Risk!")

    if "multi_vt" in shared_techs and not ev_active["f_ok"]:
        st.warning(f"Multi-Vt high-threshold cells cap clock at `{HVT_FMAX:.1f} GHz` (current `{ev_active['f']:.1f} GHz` exceeds cap).")

    if best_v2 is not None:
        st.info(
            f"**Global Search Best (336 combinations):** `{best_v2['techs']}` + DVFS at `{best_v2['f']:.1f} GHz` "
            f"→ `{best_v2['energy']:.1f} J` (`{best_v2['temp']:.1f}°C`)."
        )

    dyn_b, leak_b, _ = chip_state_v2(ev_active["f"], workload_name, techs=shared_techs, t_amb=effective_t_amb, r_th=r_th, c_eff=C_EFF, leak0=LEAK0)
    block_df = pd.DataFrame({
        "Block": list(BLOCKS.keys()),
        "Dynamic Power (W)": [round(dyn_b[b], 3) for b in BLOCKS],
        "Leakage Power (W)": [round(leak_b[b], 3) for b in BLOCKS],
        "Total Block Power (W)": [round(dyn_b[b] + leak_b[b], 3) for b in BLOCKS],
        "Break-Even Idle (ms)": [round(break_even_ms(b, f=ev_active["f"], leak0=LEAK0), 1) for b in BLOCKS],
    })
    st.dataframe(block_df, use_container_width=True)

    with st.expander("View Full DVFS Clock Speed Sweep Table", expanded=False):
        st.dataframe(speed_table[["f", "v", "power", "temp", "time", "energy", "meets_deadline", "safe_temp", "feasible"]], use_container_width=True)

with tab2:
    st.subheader("🔌 Arduino USB & Cooling Circuit (With All 5 VLSI Techniques + Fault Safety)")
    st.caption(
        "Every active technique (**DVFS, Clock Gating, Operand Isolation, Power Gating, Multi-Vt**) "
        "dynamically scales the Arduino D9 PWM duty cycle, INA219 current/power, and LM35 thermal rise."
    )

    active_list_display = (["DVFS"] if use_dvfs_circuit else []) + [NICE_TECH[k] for k in shared_techs]
    st.info(f"**Engaged on Circuit:** `{', '.join(active_list_display) if active_list_display else 'None (100% Unoptimized Baseline)'}` | **Bench Mode:** `{hw_fault_mode}`")

    if detected_port is not None and hw_proto is not None:
        if hw_proto.get("safety_tripped"):
            st.error("🚨 **FIRMWARE EMERGENCY CUT-OFF TRIGGERED:** LM35 exceeded `85.0°C` — Arduino forced `D9` heater PWM to `0%` and fan to `100%`.")
        elif hw_fault_mode == "Loose LM35 Thermal Tape (Sensor Lag)":
            st.warning(f"⚠️ **Sensor Contact Warning:** LM35 reads `{hw_proto['cooled_temp_c']}°C` due to air gap while true heater surface is `{hw_proto['raw_temp_c']}°C`.")
        else:
            st.success(f"🔌 **Virtual Link Active:** `{detected_port['port']}` — `{detected_port['board']}` (Scan #{st.session_state.scan_count})")

        p1, p2, p3, p4, p5 = st.columns(5)
        p1.metric("Effective D9 PWM", f"{hw_proto['effective_duty_pct']}%", f"Base: {duty_pct}%")
        p2.metric("INA219 Power", f"{hw_proto['target_power_w']} W", f"-{hw_proto['power_saved_pct']}% vs unopt", delta_color="inverse")
        p3.metric("INA219 Current", f"{hw_proto['current_ma']} mA", f"{hw_proto['rail_v']} V rail")
        p4.metric("LM35 Temp (Cooled)", f"{hw_proto['cooled_temp_c']} °C", f"True Raw: {hw_proto['raw_temp_c']} °C", delta_color="inverse")
        p5.metric("Fan Output (D10)", f"{hw_proto['fan_pwm']}%", f"{hw_proto['fan_rpm']} RPM")

        st.code(hw_proto["usb_packet"], language="text")

        st.subheader("Per-Technique Electrical & Thermal Impact on Arduino Bench")
        tech_rows = []
        scenarios_circuit = [
            ("Baseline (No DVFS, No VLSI)", False, ()),
            ("+ DVFS Only", True, ()),
            ("+ DVFS + Clock Gating", True, ("clock_gating",)),
            ("+ DVFS + Clock Gating + Operand Isolation", True, ("clock_gating", "operand_isolation")),
            ("+ DVFS + CG + OI + Power Gating", True, ("clock_gating", "operand_isolation", "power_gating")),
            ("+ All 5 Techniques (incl. Multi-Vt)", True, TECHS),
        ]
        for label, d_flag, t_tuple in scenarios_circuit:
            sim_r = simulate_arduino_usb_circuit(
                target_dev, workload_name, d_flag, opt_f_for_circuit, t_tuple,
                duty_pct, t_amb, shunt_mohm, fan_mode, manual_fan, spike_on, 1, detected_port["port"],
                c_eff=C_EFF, leak0=LEAK0, hw_fault_mode="Normal Hardware Operation"
            )
            tech_rows.append({
                "Configuration": label,
                "Clock (GHz)": sim_r["effective_f"],
                "D9 Duty (%)": sim_r["effective_duty_pct"],
                "INA219 Current (mA)": sim_r["current_ma"],
                "INA219 Power (W)": sim_r["target_power_w"],
                "LM35 Temp (°C)": sim_r["cooled_temp_c"],
                "Fan PWM (%)": sim_r["fan_pwm"],
            })
        st.dataframe(pd.DataFrame(tech_rows), use_container_width=True)
    else:
        st.warning("Select **Software USB Circuit Model** under *1. Silicon Class & Workload* in the sidebar to inspect live circuit telemetry.")

if enable_predictive_guard and tab_pred is not None:
    with tab_pred:
        st.subheader("🔮 Predictive Overheat & Overpower Detection (Multi-Minute History + Closed-Loop Curve)")
        st.caption(
            f"Analyzes the previous `{pred_lookback_mins:.1f}` minutes of telemetry to detect rising temperature/power trends "
            f"and warn before breaching `{effective_t_max:.1f}°C` or `{pred_p_limit:.1f} W`."
        )

        sample_sec = 10
        total_gen_mins = pred_window_mins + (st.session_state.pred_step * sample_sec) / 60.0
        full_pred_df = generate_predictive_history(
            scenario=pred_scenario,
            window_mins=max(pred_window_mins, int(np.ceil(total_gen_mins))),
            sample_sec=sample_sec,
            t_amb=effective_t_amb,
            t_limit=effective_t_max,
            p_limit=pred_p_limit,
            seed=42,
        )
        n_keep = int((pred_window_mins * 60) / sample_sec) + 1
        end_idx = min(len(full_pred_df), n_keep + st.session_state.pred_step)
        start_idx = max(0, end_idx - n_keep)
        hist_df = full_pred_df.iloc[start_idx:end_idx].copy().reset_index(drop=True)
        hist_df["minutes_rel"] = np.round(np.linspace(-pred_window_mins, 0.0, len(hist_df)), 2)

        cur_f_pred = float(hist_df["clock_ghz"].iloc[-1])
        rec_f_pred = max(0.5, round(cur_f_pred - 0.5, 1))
        mit_dyn, mit_leak, mit_t_steady = chip_state_v2(
            rec_f_pred, workload_name, techs=("clock_gating", "operand_isolation", "power_gating"),
            t_amb=effective_t_amb, r_th=r_th, c_eff=C_EFF, leak0=LEAK0
        )
        mit_p_steady = float(sum(mit_dyn.values()) + sum(mit_leak.values()))

        pred_res = analyze_and_forecast_trend(
            hist_df=hist_df,
            analysis_mins=pred_lookback_mins,
            horizon_mins=pred_horizon_mins,
            t_limit=effective_t_max,
            p_limit=pred_p_limit,
            mitigated_target_p=mit_p_steady,
            mitigated_target_t=float(mit_t_steady),
            sample_sec=sample_sec,
        )

        already_oh = pred_res["cur_temp"] >= effective_t_max
        will_oh = (pred_res["ttf_temp_min"] is not None) and (pred_res["ttf_temp_min"] <= pred_horizon_mins) and not already_oh
        already_op = pred_res["cur_pow"] >= pred_p_limit
        will_op = (pred_res["ttf_pow_min"] is not None) and (pred_res["ttf_pow_min"] <= pred_horizon_mins) and not already_op

        ac1, ac2 = st.columns(2)
        with ac1:
            if already_oh:
                st.error(f"🚨 **ACTIVE OVERHEAT:** Temp `{pred_res['cur_temp']}°C` reached limit `{effective_t_max:.1f}°C`!")
            elif will_oh:
                m_left = pred_res["ttf_temp_min"]
                st.warning(
                    f"⚠️ **EARLY OVERHEAT WARNING — Breach in {m_left:.1f} min (~{int(round(m_left*60))}s):**\n\n"
                    f"Current temp is still safe (`{pred_res['cur_temp']}°C < {effective_t_max:.1f}°C`), rising at **`+{pred_res['temp_slope']}°C/min`** "
                    f"→ projected **`{pred_res['pred_temp_end']}°C`** in `{pred_horizon_mins:.1f}` min."
                )
            else:
                st.success(f"✅ **Thermal Trend Safe:** `{pred_res['cur_temp']}°C` ({pred_res['temp_slope']:+.2f}°C/min) → `{pred_res['pred_temp_end']}°C` projected.")

        with ac2:
            if already_op:
                st.error(f"🚨 **ACTIVE OVERPOWER:** Power `{pred_res['cur_pow']} W` exceeded budget `{pred_p_limit:.1f} W`!")
            elif will_op:
                m_left = pred_res["ttf_pow_min"]
                st.warning(
                    f"⚠️ **EARLY OVERPOWER WARNING — Breach in {m_left:.1f} min (~{int(round(m_left*60))}s):**\n\n"
                    f"Current power is still within budget (`{pred_res['cur_pow']} W < {pred_p_limit:.1f} W`), rising at **`+{pred_res['pow_slope']} W/min`** "
                    f"→ projected **`{pred_res['pred_pow_end']} W`** in `{pred_horizon_mins:.1f}` min."
                )
            else:
                st.success(f"✅ **Power Trend Safe:** `{pred_res['cur_pow']} W` ({pred_res['pow_slope']:+.3f} W/min) → `{pred_res['pred_pow_end']} W` projected.")

        pm1, pm2, pm3, pm4 = st.columns(4)
        pm1.metric("Current Temp", f"{pred_res['cur_temp']} °C", f"Slope: {pred_res['temp_slope']:+.2f} °C/min")
        pm2.metric(
            "Est. Overheat Breach",
            f"In {pred_res['ttf_temp_min']:.1f} min" if pred_res["ttf_temp_min"] is not None else "Safe",
            f"Mitigated +{pred_horizon_mins:.0f}m: {pred_res['mit_temp_end']}°C",
            delta_color="inverse",
        )
        pm3.metric("Current Power", f"{pred_res['cur_pow']} W", f"Slope: {pred_res['pow_slope']:+.3f} W/min")
        pm4.metric(
            "Est. Overpower Breach",
            f"In {pred_res['ttf_pow_min']:.1f} min" if pred_res["ttf_pow_min"] is not None else "Safe",
            f"Mitigated +{pred_horizon_mins:.0f}m: {pred_res['mit_pow_end']} W",
            delta_color="inverse",
        )

        fig_pred = make_subplots(
            rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.10,
            subplot_titles=(
                f"Temperature History (Past {pred_window_mins}m) & Forecast (+{pred_horizon_mins:.0f}m)",
                f"Power History (Past {pred_window_mins}m) & Forecast (+{pred_horizon_mins:.0f}m)",
            ),
        )
        fig_pred.add_trace(go.Scatter(x=hist_df["minutes_rel"], y=hist_df["temp_c"], mode="lines+markers", name="Measured Temp (°C)", line=dict(color="#1f77b4", width=2.5)), row=1, col=1)
        fig_pred.add_trace(go.Scatter(x=pred_res["forecast_df"]["minutes_rel"], y=pred_res["forecast_df"]["pred_temp_c"], mode="lines", name="Unmitigated Forecast Temp", line=dict(color="#ff7f0e", width=3, dash="dash")), row=1, col=1)
        if overlay_mitigation:
            fig_pred.add_trace(go.Scatter(x=pred_res["forecast_df"]["minutes_rel"], y=pred_res["forecast_df"]["mit_temp_c"], mode="lines", name="Closed-Loop Mitigated Temp", line=dict(color="#17becf", width=3)), row=1, col=1)
        fig_pred.add_hline(y=effective_t_max, line_dash="dot", line_color="red", annotation_text=f"Overheat Limit ({effective_t_max:.1f}°C)", row=1, col=1)

        fig_pred.add_trace(go.Scatter(x=hist_df["minutes_rel"], y=hist_df["power_w"], mode="lines+markers", name="Measured Power (W)", line=dict(color="#2ca02c", width=2.5)), row=2, col=1)
        fig_pred.add_trace(go.Scatter(x=pred_res["forecast_df"]["minutes_rel"], y=pred_res["forecast_df"]["pred_power_w"], mode="lines", name="Unmitigated Forecast Power", line=dict(color="#d62728", width=3, dash="dash")), row=2, col=1)
        if overlay_mitigation:
            fig_pred.add_trace(go.Scatter(x=pred_res["forecast_df"]["minutes_rel"], y=pred_res["forecast_df"]["mit_power_w"], mode="lines", name="Closed-Loop Mitigated Power", line=dict(color="#17becf", width=3)), row=2, col=1)
        fig_pred.add_hline(y=pred_p_limit, line_dash="dot", line_color="red", annotation_text=f"Overpower Limit ({pred_p_limit:.1f} W)", row=2, col=1)

        fig_pred.add_vline(x=0.0, line_width=2, line_dash="dash", line_color="gray", annotation_text="NOW", row=1, col=1)
        fig_pred.add_vline(x=0.0, line_width=2, line_dash="dash", line_color="gray", row=2, col=1)
        fig_pred.update_xaxes(title_text="Minutes Relative to Now (Negative = Past History, Positive = Forecast)", row=2, col=1)
        fig_pred.update_layout(height=550, hovermode="x unified", legend=dict(orientation="h", y=1.06))
        st.plotly_chart(fig_pred, use_container_width=True)

        if already_oh or will_oh or already_op or will_op:
            st.info(
                f"🛡️ **Pre-Emptive Mitigation Recommendation:** Step clock down from `{cur_f_pred:.2f} GHz` $\\rightarrow$ **`{rec_f_pred:.2f} GHz`** "
                f"and activate **`Clock Gating + Operand Isolation + Power Gating`** at `t = 0` to stabilize power at **`{mit_p_steady:.2f} W`** "
                f"and temperature at **`{mit_t_steady:.1f}°C`** before limits are crossed."
            )

with tab3:
    st.subheader("Typical Day Energy, Battery Impact & Dynamic Power Management (DPM)")
    d_cols = st.columns(len(WORKLOADS))
    defaults = [6, 40, 8, 10]
    day_plan = {
        w_name: d_cols[i].number_input(f"{w_name} / day", 0, 100, defaults[i], key=f"day_{w_name}")
        for i, w_name in enumerate(WORKLOADS)
    }

    opt_j, base_j, bad_workloads = 0.0, 0.0, []
    peak_base_t, peak_opt_t = effective_t_amb, effective_t_amb
    for w_name, count in day_plan.items():
        b_item, _, base_item = optimize_workload(w_name, t_amb=effective_t_amb, t_max=effective_t_max, r_th=r_th, c_eff=C_EFF, leak0=LEAK0)
        base_j += count * float(base_item["energy"])
        if count > 0:
            peak_base_t = max(peak_base_t, float(base_item["temp"]))
        if b_item is None:
            bad_workloads.append(w_name)
        else:
            opt_j += count * float(b_item["energy"])
            if count > 0:
                peak_opt_t = max(peak_opt_t, float(b_item["temp"]))

    if bad_workloads:
        st.warning(f"Infeasible workloads under current limits: {', '.join(bad_workloads)}")
    day_saved_pct = round((1.0 - opt_j / max(base_j, 1e-6)) * 100, 1) if not bad_workloads else 0.0

    # Translate energy savings & peak temperature drop into battery runtime & Arrhenius lifetime factor
    bat_joules = prof["bat_wh"] * 3600.0
    cycles_per_charge_base = bat_joules / max(base_j, 1.0)
    cycles_per_charge_opt = bat_joules / max(opt_j, 1.0)
    battery_gain_pct = round((cycles_per_charge_opt / max(cycles_per_charge_base, 1e-6) - 1.0) * 100.0, 1) if not bad_workloads else 0.0
    temp_drop = max(0.0, peak_base_t - peak_opt_t)
    lifetime_multiplier = round(2.0 ** (temp_drop / 10.0), 2)

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Daily Energy (Max Speed)", f"{base_j:.1f} J")
    k2.metric("Daily Energy (Optimized)", f"{opt_j:.1f} J", f"-{day_saved_pct}%" if not bad_workloads else "Partial", delta_color="inverse")
    k3.metric(f"Battery Runtime ({prof['bat_wh']} Wh)", f"+{battery_gain_pct}%", "Extra active cycles/charge")
    k4.metric("Silicon Lifetime Gain", f"{lifetime_multiplier}x", f"-{temp_drop:.1f}°C peak junction")
    k5.metric("Break-Even Idle Threshold", f"{break_even_s(0.30, 0.02, 0.10):.2f} s", "0.30W idle, 0.02W sleep, 0.10J wake")

    st.subheader("DPM Idle-Gap Policy Comparison (200 Mixed Idle Gaps)")
    dc1, dc2, dc3, dc4 = st.columns(4)
    p_idle = dc1.slider("Idle Power, Awake (mW)", 100, 600, 300) / 1000.0
    p_sleep = dc2.slider("Sleep Power (mW)", 5, 100, 20) / 1000.0
    e_wake = dc3.slider("Wake-Up Energy (mJ)", 10, 300, 100) / 1000.0
    user_timeout = dc4.slider("Custom Timeout (s)", 0.0, 5.0, 0.5, step=0.05)

    dpm_table, dpm_curve, tbe_s = compare_dpm_policies(
        make_gaps(), p_idle=p_idle, p_sleep=p_sleep, e_wake=e_wake, t_wake=0.02, timeout=user_timeout
    )
    st.metric("Calculated Break-Even Time", f"{tbe_s:.2f} s", "Sleep only when idle gap exceeds this threshold")
    st.dataframe(dpm_table.round(2), use_container_width=True)

    fig_dpm = go.Figure()
    fig_dpm.add_trace(go.Scatter(x=dpm_curve.index, y=dpm_curve.values, mode="lines", name="Idle Energy vs. Timeout (J)"))
    fig_dpm.update_layout(title="DPM Idle Energy Across Timeout Thresholds", xaxis_title="Timeout (s)", yaxis_title="Idle Energy (J)", height=320)
    st.plotly_chart(fig_dpm, use_container_width=True)

with tab4:
    st.subheader("Export Optimization & DPM Summary")
    exp_df = speed_table[["f", "v", "power", "temp", "time", "energy", "feasible"]].copy()
    exp_df.insert(0, "Workload", workload_name)
    exp_df.insert(0, "Silicon Profile", profile_name)
    st.dataframe(exp_df, use_container_width=True)
    st.download_button(
        label="📥 Download Workload Sweep CSV",
        data=exp_df.to_csv(index=False).encode("utf-8"),
        file_name="smartchip_ps08_sweep.csv",
        mime="text/csv",
    )