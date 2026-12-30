"""模型失配鲁棒性基准：单因素扫描、配平/阶跃、蒙特卡洛统计与 LESO 跟踪诊断。"""

import argparse
import csv
import io
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

from config import TailsitterConfig
from environment.hover_plant import default_wind_settings
from main_sim import main

OUTPUT = Path(__file__).resolve().parent / "results" / "ModelMismatch"
CONTROLLERS = ("adrc", "iros2018", "pid", "indi", "indi_est")
STYLES = {
    "adrc": ("ADRC", "#0072B2", "-", "o"),
    "iros2018": ("IROS 2018", "#E69F00", "--", "s"),
    "pid": ("PID", "#D55E00", "-.", "^"),
    "indi": ("INDI (full sensors)", "#009E73", "-", "D"),
    "indi_est": ("INDI-Est", "#882255", (0, (3, 3)), "v"),
}
MODERATE_NOISE = (0.004, 0.025, 0.05, 0.30, 0.005)
EXTREME_NOISE = (0.0045, 0.028, 0.075, 0.40, 0.0075)
INERTIA_SWEEP = (0.50, 0.70, 1.00, 1.30, 1.60)
FLAP_SWEEP = (0.55, 0.75, 1.00, 1.30, 1.60)
TW_PAIRS = ((0.75, 1.20), (0.88, 1.10), (1.00, 1.00), (1.15, 0.90), (1.30, 0.85))
NOMINAL_C_LT_DELTA = 0.345908


def _apply_noise(cfg, noise, cutoff_hz=25.0):
    (
        cfg.sensor_pos_noise_std,
        cfg.sensor_vel_noise_std,
        cfg.sensor_gyro_noise_std,
        cfg.sensor_acc_noise_std,
        cfg.sensor_att_noise_std,
    ) = noise
    cfg.sensor_att_noise_cutoff_hz = cutoff_hz


def _base_composite_cfg(noise=MODERATE_NOISE):
    cfg = default_wind_settings("composite")
    cfg.control_rate_hz = 500
    _apply_noise(cfg, noise, cutoff_hz=25.0)
    return cfg


def _rms_rate(samples, dt):
    if dt.size == 0:
        return np.nan
    values = samples.reshape(len(dt) + 1, -1)
    rate = np.diff(values, axis=0) / dt[:, None]
    return float(np.sqrt(np.mean(rate**2)))


def build_oat_specs():
    """构建单因素灵敏度扫描工况列表 (Suite A)。"""
    specs = []
    for scale in INERTIA_SWEEP:
        cfg = _base_composite_cfg()
        cfg.plant_inertia_scale = scale
        specs.append({
            "suite": "oat_inertia",
            "case": f"J={scale:.2f}",
            "param": scale,
            "trajectory": "hover",
            "duration": 12.0,
            "seed": 42,
            "cfg": cfg,
        })
    for scale in FLAP_SWEEP:
        cfg = _base_composite_cfg()
        cfg.plant_flap_effectiveness_scale = scale
        cfg.plant_motor_time_constant = 0.050
        cfg.plant_servo_time_constant = 0.045
        specs.append({
            "suite": "oat_flap",
            "case": f"flap={scale:.2f}",
            "param": scale,
            "trajectory": "hover",
            "duration": 12.0,
            "seed": 42,
            "cfg": cfg,
        })
    for c_t, m_s in TW_PAIRS:
        cfg = _base_composite_cfg()
        cfg.plant_c_T_scale = c_t
        cfg.plant_mass_scale = m_s
        specs.append({
            "suite": "oat_tw",
            "case": f"cT={c_t:.2f},m={m_s:.2f}",
            "param": c_t / m_s,
            "trajectory": "hover",
            "duration": 12.0,
            "seed": 42,
            "cfg": cfg,
        })
    return specs


def build_trim_step_specs():
    """构建静配平偏置/回程/延迟与阶跃跟踪综合工况 (Suite B)。"""
    cfg_h1 = _base_composite_cfg()
    cfg_h1.plant_mass_scale = 1.15
    cfg_h1.plant_c_T_scale = [0.90, 0.84]
    cfg_h1.plant_c_mu_T = 0.008
    cfg_h1.plant_flap_bias_rad = np.deg2rad([1.5, -2.0])
    cfg_h1.plant_flap_hysteresis_rad = np.deg2rad([0.82, 1.98])
    cfg_h1.plant_actuator_delay_steps = 3
    cfg_h1.plant_flap_effectiveness_scale = 0.80

    cfg_h2 = _base_composite_cfg()
    cfg_h2.plant_flap_bias_rad = np.deg2rad([1.5, -2.0])
    cfg_h2.plant_flap_hysteresis_rad = np.deg2rad([0.82, 1.98])
    cfg_h2.plant_actuator_delay_steps = 3
    cfg_h2.plant_inertia_scale = 0.70
    cfg_h2.plant_flap_effectiveness_scale = 0.75
    cfg_h2.plant_motor_time_constant = 0.055
    cfg_h2.plant_servo_time_constant = 0.045

    return [
        {
            "suite": "trim_step",
            "case": "H1_trim_hyst_delay",
            "param": 0.0,
            "trajectory": "hover",
            "duration": 15.0,
            "seed": 42,
            "cfg": cfg_h1,
        },
        {
            "suite": "trim_step",
            "case": "H2_step_mismatch",
            "param": 1.0,
            "trajectory": "hover-step",
            "duration": 15.0,
            "seed": 42,
            "cfg": cfg_h2,
        },
    ]


def build_mc_specs(n_samples):
    """构建辩识不确定度与极端边界两组配对蒙特卡洛样本 (Suite C)。"""
    specs = []
    for idx in range(n_samples):
        seed = 100 + idx
        rng_id = np.random.default_rng(np.random.SeedSequence([2026, 1, seed]))
        cfg_id = _base_composite_cfg(MODERATE_NOISE)
        cfg_id.plant_mass_scale = float(rng_id.uniform(0.97, 1.03))
        j_xx = float(rng_id.uniform(0.02338, 0.03105))
        j_yy = float(rng_id.uniform(0.01116, 0.01281))
        j_zz = float(rng_id.uniform(0.03528, 0.04240))
        j_13 = float(rng_id.uniform(0.000201, 0.000313))
        cfg_id.plant_inertia_matrix = np.array([
            [j_xx, 0.0, j_13],
            [0.0, j_yy, 0.0],
            [j_13, 0.0, j_zz],
        ])
        c_t_base = float(rng_id.uniform(0.90, 1.10))
        asym = float(rng_id.uniform(-0.03, 0.03))
        cfg_id.plant_c_T_scale = np.array([c_t_base * (1.0 + asym), c_t_base * (1.0 - asym)])
        cfg_id.plant_c_DT = float(rng_id.uniform(0.0165, 0.0360))
        cfg_id.plant_c_LT_scale = float(rng_id.uniform(0.80, 1.20))
        cfg_id.plant_flap_effectiveness_scale = float(
            rng_id.uniform(0.304 / NOMINAL_C_LT_DELTA, 0.380 / NOMINAL_C_LT_DELTA)
        )
        cfg_id.plant_c_mu_T = float(rng_id.uniform(-0.0015, 0.0010))
        cfg_id.plant_flap_bias_rad = np.deg2rad(rng_id.uniform(-0.8, 0.8, size=2))
        cfg_id.plant_flap_hysteresis_rad = np.deg2rad([0.82, 1.98])
        cfg_id.plant_motor_time_constant = float(rng_id.uniform(0.0349, 0.0505))
        cfg_id.plant_servo_time_constant = float(rng_id.uniform(0.015, 0.040))
        cfg_id.plant_servo_rate_max = np.array([9.30, 7.21])
        cfg_id.plant_actuator_delay_steps = int(rng_id.integers(2, 4))
        specs.append({
            "suite": "mc_identified",
            "case": f"id_{idx:02d}",
            "param": float(idx),
            "trajectory": "hover",
            "duration": 12.0,
            "seed": seed,
            "cfg": cfg_id,
        })

        rng_ex = np.random.default_rng(np.random.SeedSequence([2026, 2, seed]))
        cfg_ex = _base_composite_cfg(EXTREME_NOISE)
        cfg_ex.plant_mass_scale = float(rng_ex.uniform(0.82, 1.22))
        cfg_ex.plant_inertia_scale = rng_ex.uniform(0.55, 1.45, size=3)
        c_t_base = float(rng_ex.uniform(0.78, 1.25))
        asym = float(rng_ex.uniform(-0.06, 0.06))
        cfg_ex.plant_c_T_scale = np.array([c_t_base * (1.0 + asym), c_t_base * (1.0 - asym)])
        cfg_ex.plant_c_LT_scale = float(rng_ex.uniform(0.65, 1.35))
        cfg_ex.plant_c_LV_scale = float(rng_ex.uniform(0.70, 1.30))
        cfg_ex.plant_c_DT = float(rng_ex.uniform(0.0, 0.055))
        cfg_ex.plant_flap_effectiveness_scale = float(rng_ex.uniform(0.62, 1.38))
        cfg_ex.plant_c_mu_T = float(rng_ex.uniform(-0.008, 0.008))
        cfg_ex.plant_flap_bias_rad = np.deg2rad(rng_ex.uniform(-2.0, 2.0, size=2))
        cfg_ex.plant_flap_hysteresis_rad = np.deg2rad(rng_ex.uniform(0.5, 2.2, size=2))
        cfg_ex.plant_motor_time_constant = float(rng_ex.uniform(0.032, 0.062))
        cfg_ex.plant_servo_time_constant = float(rng_ex.uniform(0.022, 0.052))
        cfg_ex.plant_actuator_delay_steps = int(rng_ex.integers(1, 4))
        specs.append({
            "suite": "mc_extreme",
            "case": f"ex_{idx:02d}",
            "param": float(idx),
            "trajectory": "hover",
            "duration": 12.0,
            "seed": seed,
            "cfg": cfg_ex,
        })
    return specs


def run_job(job):
    """执行单个 (工况, 控制器) 仿真并返回指标；H1 ADRC 同时返回 LESO 轨迹。"""
    spec, controller = job
    cfg = spec["cfg"]
    cfg.indi_use_actuator_model = controller == "indi_est"
    capture_leso = spec["case"] == "H1_trim_hyst_delay" and controller == "adrc"
    leso_data = None
    with TemporaryDirectory() as folder:
        path = Path(folder) / "flight.npz"
        with redirect_stdout(io.StringIO()):
            result = main(
                spec["trajectory"],
                controller="indi" if controller == "indi_est" else controller,
                wind="composite",
                config=cfg,
                duration=spec["duration"],
                seed=spec["seed"],
                log_path=path,
                show_plot=False,
            )
        with np.load(path) as log:
            time = log["time"]
            finite = result["finite"] and all(
                np.isfinite(values).all()
                for values in log.values()
                if values.dtype.kind in "fc"
            )
            dt = np.diff(time)
            err = log["position"] - log["position_ref"]
            pos_err = np.linalg.norm(err, axis=1)
            horiz = np.linalg.norm(err[:, :2], axis=1)
            tilt = log["tilt_deg"]
            max_h = float(horiz.max())
            peak_tilt = float(tilt.max())
            metrics = {
                "rmse_m": float(result["rms_position_error"]),
                "max_horizontal_m": max_h,
                "peak_tilt_deg": peak_tilt,
                "tilt_rate_rms_deg_s": _rms_rate(tilt, dt),
                "flap_rate_rms_deg_s": _rms_rate(log["flap_deg"], dt),
                "rotor_rate_rms_rad_s2": _rms_rate(log["rotor_speed"], dt),
                "flap_sat_pct": float(100.0 * log["flap_saturated"].mean()),
                "motor_sat_pct": float(100.0 * log["motor_saturated"].mean()),
                "final_pos_err_m": float(pos_err[-min(len(pos_err), 250):].mean()),
            }
            if capture_leso:
                leso_data = {
                    "time": time.copy(),
                    "d_acc_true": log["d_acc_true"].copy(),
                    "d_acc_est": log["d_acc_est"].copy(),
                    "d_moment_true": log["d_moment_true"].copy(),
                    "d_moment_est": log["d_moment_est"].copy(),
                }
    ok = (
        finite
        and np.isfinite(list(metrics.values())).all()
        and max_h <= 5.0
        and peak_tilt <= 100.0
    )
    row = {
        "suite": spec["suite"],
        "case": spec["case"],
        "param": spec["param"],
        "seed": spec["seed"],
        "controller": controller,
        "status": "ok" if ok else "diverged",
        **metrics,
    }
    return row, leso_data


def summarize_mc(rows):
    """按 (suite, controller) 统计存活率、RMSE 分位数与舵速中位数。"""
    summary = []
    for suite in ("mc_identified", "mc_extreme"):
        for ctrl in CONTROLLERS:
            group = [r for r in rows if r["suite"] == suite and r["controller"] == ctrl]
            if not group:
                continue
            ok_group = [r for r in group if r["status"] == "ok"]
            if ok_group:
                rmse = np.array([r["rmse_m"] for r in ok_group])
                max_h = np.array([r["max_horizontal_m"] for r in ok_group])
                fr = np.array([r["flap_rate_rms_deg_s"] for r in ok_group])
                fs = np.array([r["flap_sat_pct"] for r in ok_group])
                rmse_med, rmse_p95, rmse_max = (
                    float(np.median(rmse)),
                    float(np.percentile(rmse, 95)),
                    float(np.max(rmse)),
                )
                max_h_p95 = float(np.percentile(max_h, 95))
                fr_med = float(np.median(fr))
                fs_med = float(np.median(fs))
            else:
                rmse_med = rmse_p95 = rmse_max = max_h_p95 = fr_med = fs_med = np.nan
            summary.append({
                "suite": suite,
                "controller": ctrl,
                "n_total": len(group),
                "n_ok": len(ok_group),
                "survival_pct": 100.0 * len(ok_group) / len(group),
                "rmse_median": rmse_med,
                "rmse_p95": rmse_p95,
                "rmse_max": rmse_max,
                "max_horiz_p95": max_h_p95,
                "flap_rate_median": fr_med,
                "flap_sat_median": fs_med,
            })
    return summary


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_oat(rows, show):
    """绘制 2x3 单因素灵敏度图：上行位置 RMSE，下行舵面角速率 RMS。"""
    fig, axes = plt.subplots(2, 3, figsize=(12.2, 6.8), sharex="col")
    suites = (
        ("oat_inertia", "Inertia scale (× nominal)", "A1  Inertia mismatch"),
        ("oat_flap", "Flap effectiveness scale", "A2  Flap & actuator lag"),
        ("oat_tw", "Thrust-to-weight ratio (c_T / m)", "A3  Thrust / mass ratio"),
    )
    for col, (suite, xlabel, title) in enumerate(suites):
        ax_err, ax_fr = axes[0, col], axes[1, col]
        for ctrl in CONTROLLERS:
            pts = sorted(
                (r for r in rows if r["suite"] == suite and r["controller"] == ctrl),
                key=lambda r: r["param"],
            )
            if not pts:
                continue
            xs = np.array([r["param"] for r in pts])
            ys_err = np.array([r["rmse_m"] for r in pts])
            ys_fr = np.array([r["flap_rate_rms_deg_s"] for r in pts])
            ok = np.array([r["status"] == "ok" for r in pts])
            label, color, style, marker = STYLES[ctrl]
            ax_err.plot(
                xs, ys_err, label=label, color=color, linestyle=style,
                marker=marker, markersize=5, linewidth=1.6,
            )
            ax_fr.plot(
                xs, ys_fr, label=label, color=color, linestyle=style,
                marker=marker, markersize=5, linewidth=1.6,
            )
            if not np.all(ok):
                ax_err.scatter(
                    xs[~ok], ys_err[~ok], facecolors="none", edgecolors=color,
                    s=70, linewidths=1.5, zorder=5,
                )
        ax_err.axvline(1.0, color="0.7", linestyle=":", linewidth=1.0, zorder=0)
        ax_fr.axvline(1.0, color="0.7", linestyle=":", linewidth=1.0, zorder=0)
        ax_err.set_title(title, loc="left", fontsize=10, fontweight="bold")
        top = max(0.5, float(ax_err.get_ylim()[1]))
        if top > 1.5:
            ax_err.set_yscale("symlog", linthresh=0.5)
            ticks = [t for t in (0, 0.1, 0.2, 0.3, 0.5, 1, 2, 5, 10, 20, 50) if t <= top * 1.1]
            ax_err.set_yticks(ticks)
            ax_err.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
        ax_err.set_ylim(0, top * 1.05)
        ax_fr.set_ylim(bottom=0)
        ax_fr.set_xlabel(xlabel)
        ax_err.grid(axis="y", alpha=0.25)
        ax_fr.grid(axis="y", alpha=0.25)
        ax_err.spines[["top", "right"]].set_visible(False)
        ax_fr.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel("Position RMSE (m)")
    axes[1, 0].set_ylabel("Flap rate RMS (°/s)")
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper center", ncol=5, frameon=False,
    )
    fig.text(
        0.5, 0.015,
        "Hollow rings mark diverged runs (max horiz > 5 m or tilt > 100°). "
        "Vertical dotted lines indicate nominal = 1.0.",
        ha="center", fontsize=8.8,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    fig.savefig(OUTPUT / "oat_sensitivity.png", dpi=240)
    if not show:
        plt.close(fig)


def plot_monte_carlo(rows, mc_summary, show):
    """绘制 2x2 蒙特卡洛与综合工况对比图。"""
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.6))
    labels = [STYLES[c][0].replace(" (full sensors)", "") for c in CONTROLLERS]
    colors = [STYLES[c][1] for c in CONTROLLERS]

    # (0, 0) mc_identified boxplot
    ax = axes[0, 0]
    data_id = []
    surv_id = []
    for ctrl in CONTROLLERS:
        vals = [
            r["rmse_m"] for r in rows
            if r["suite"] == "mc_identified" and r["controller"] == ctrl and r["status"] == "ok"
        ]
        all_n = sum(1 for r in rows if r["suite"] == "mc_identified" and r["controller"] == ctrl)
        data_id.append(vals if vals else [np.nan])
        surv_id.append(f"{len(vals)}/{all_n}")
    bp = ax.boxplot(
        data_id, patch_artist=True, tick_labels=labels,
        widths=0.58, medianprops={"color": "black", "linewidth": 1.4},
    )
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.65)
    top = ax.get_ylim()[1]
    ax.set_ylim(0, top * 1.16)
    for i, s in enumerate(surv_id, start=1):
        ax.text(i, top * 1.04, s, ha="center", va="bottom", fontsize=7.8, color="0.25")
    ax.set_title("C1  Identified uncertainty RMSE (ok/total)", loc="left", fontsize=10, fontweight="bold")
    ax.set_ylabel("Position RMSE (m)")
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)

    # (0, 1) mc_extreme ECDF
    ax = axes[0, 1]
    for ctrl in CONTROLLERS:
        grp = [r for r in rows if r["suite"] == "mc_extreme" and r["controller"] == ctrl]
        ok_vals = np.sort([r["rmse_m"] for r in grp if r["status"] == "ok"])
        label, color, style, _ = STYLES[ctrl]
        n = max(1, len(grp))
        if ok_vals.size > 0:
            xs = np.concatenate(([ok_vals[0]], ok_vals))
            ys = np.concatenate(([0.0], np.arange(1, ok_vals.size + 1) / n * 100.0))
            ax.step(xs, ys, where="post", label=f"{label} ({len(ok_vals)}/{n})",
                    color=color, linestyle=style, linewidth=1.8)
        else:
            ax.plot([], [], label=f"{label} (0/{n})", color=color, linestyle=style)
    ax.set_xlim(0.08, 1.2)
    ax.set_ylim(0, 105)
    ax.set_xlabel("Position RMSE (m)")
    ax.set_ylabel("Cumulative survival (%)")
    ax.set_title("C2  Extreme mismatch ECDF", loc="left", fontsize=10, fontweight="bold")
    ax.legend(fontsize=7.8, loc="lower right", frameon=True, framealpha=0.9)
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)

    # (1, 0) H1 / H2 grouped bars
    ax = axes[1, 0]
    cases = ("H1_trim_hyst_delay", "H2_step_mismatch")
    x = np.arange(len(cases))
    width = 0.15
    for idx, ctrl in enumerate(CONTROLLERS):
        offset = (idx - 2) * width
        vals = []
        oks = []
        for case in cases:
            match = [r for r in rows if r["suite"] == "trim_step" and r["case"] == case and r["controller"] == ctrl]
            vals.append(match[0]["rmse_m"] if match else np.nan)
            oks.append(match[0]["status"] == "ok" if match else False)
        bars = ax.bar(
            x + offset, vals, width=width * 0.92,
            color=STYLES[ctrl][1], label=STYLES[ctrl][0], alpha=0.85,
        )
        for bar, ok, val in zip(bars, oks, vals):
            if not ok and np.isfinite(val):
                bar.set_hatch("//")
                bar.set_edgecolor("black")
            if np.isfinite(val):
                ax.text(
                    bar.get_x() + bar.get_width() / 2, val + 0.012,
                    f"{val:.2f}" if ok else "DIV",
                    ha="center", va="bottom", fontsize=6.6, rotation=90,
                )
    ax.set_xticks(x)
    ax.set_xticklabels(["H1: Trim + hyst + delay", "H2: Hover-step + mismatch"])
    ax.set_ylabel("Position RMSE (m)")
    ax.set_ylim(0, max(0.65, float(ax.get_ylim()[1]) * 1.25))
    ax.set_title("B   Static trim / backlash / delay scenarios", loc="left", fontsize=10, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)

    # (1, 1) mc_extreme Pareto scatter (flap rate vs RMSE)
    ax = axes[1, 1]
    for ctrl in CONTROLLERS:
        pts = [
            r for r in rows
            if r["suite"] == "mc_extreme" and r["controller"] == ctrl and r["status"] == "ok"
        ]
        if not pts:
            continue
        fr = [r["flap_rate_rms_deg_s"] for r in pts]
        rm = [r["rmse_m"] for r in pts]
        label, color, _, marker = STYLES[ctrl]
        ax.scatter(fr, rm, color=color, marker=marker, s=26, alpha=0.65, label=label)
        ax.scatter(
            [np.median(fr)], [np.median(rm)], color=color, marker="*",
            s=140, edgecolors="black", linewidths=0.7, zorder=6,
        )
    ax.set_xlabel("Flap rate RMS (°/s)")
    ax.set_ylabel("Position RMSE (m)")
    ax.set_title("C3  Extreme mismatch control-effort Pareto", loc="left", fontsize=10, fontweight="bold")
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    fig.savefig(OUTPUT / "monte_carlo_robustness.png", dpi=240)
    if not show:
        plt.close(fig)


def plot_leso_tracking(leso_data, show):
    """绘制 H1 复合静态失配下 ADRC LESO 的总扰动真值与估计曲线 (3x2)。"""
    fig, axes = plt.subplots(3, 2, figsize=(11.2, 7.2), sharex=True)
    t = leso_data["time"]
    acc_labels = ("North (m/s²)", "East (m/s²)", "Down (m/s²)")
    mom_labels = ("Roll (N·m)", "Pitch (N·m)", "Yaw (N·m)")
    for i in range(3):
        ax_a = axes[i, 0]
        true_a = leso_data["d_acc_true"][:, i]
        est_a = leso_data["d_acc_est"][:, i]
        rmse_a = float(np.sqrt(np.mean((est_a - true_a) ** 2)))
        ax_a.axvspan(3, 5, color="0.93", zorder=0)
        ax_a.plot(t, true_a, color="#222222", linewidth=1.3, label="True")
        ax_a.plot(t, est_a, color="#0072B2", linestyle="--", linewidth=1.3, label="LESO est")
        ax_a.set_ylabel(acc_labels[i])
        ax_a.set_title(f"Acc dist RMSE = {rmse_a:.3f} m/s²", loc="right", fontsize=8.5)
        ax_a.grid(axis="y", alpha=0.25)
        ax_a.spines[["top", "right"]].set_visible(False)

        ax_m = axes[i, 1]
        true_m = leso_data["d_moment_true"][:, i]
        est_m = leso_data["d_moment_est"][:, i]
        rmse_m = float(np.sqrt(np.mean((est_m - true_m) ** 2)))
        ax_m.axvspan(3, 5, color="0.93", zorder=0)
        ax_m.plot(t, true_m, color="#222222", linewidth=1.3, label="True")
        ax_m.plot(t, est_m, color="#D55E00", linestyle="--", linewidth=1.3, label="LESO est")
        ax_m.set_ylabel(mom_labels[i])
        ax_m.set_title(f"Moment dist RMSE = {rmse_m:.4f} N·m", loc="right", fontsize=8.5)
        ax_m.grid(axis="y", alpha=0.25)
        ax_m.spines[["top", "right"]].set_visible(False)

    axes[0, 0].legend(loc="upper right", fontsize=8, frameon=True)
    axes[0, 1].legend(loc="upper right", fontsize=8, frameon=True)
    axes[0, 0].set_xlim(0, float(t[-1]))
    axes[-1, 0].set_xlabel("Time (s)")
    axes[-1, 1].set_xlabel("Time (s)")
    fig.suptitle(
        "H1_trim_hyst_delay — ADRC LESO lumped disturbance tracking (shading: 3–5 s gust)",
        fontsize=11, fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(OUTPUT / "leso_mismatch_tracking.png", dpi=240)
    if not show:
        plt.close(fig)


def main_cli():
    parser = argparse.ArgumentParser(description="模型失配鲁棒性基准测试")
    parser.add_argument("--no-show", action="store_true", help="保存图像但不弹窗")
    parser.add_argument("--mc-samples", type=int, default=20, help="每组蒙特卡洛样本数")
    parser.add_argument("--workers", type=int, default=4, help="并行进程数")
    args = parser.parse_args()

    OUTPUT.mkdir(parents=True, exist_ok=True)
    specs = build_oat_specs() + build_trim_step_specs() + build_mc_specs(args.mc_samples)
    jobs = [(spec, ctrl) for spec in specs for ctrl in CONTROLLERS]
    print(f"运行 {len(specs)} 个工况 × {len(CONTROLLERS)} 个控制器 = {len(jobs)} 次仿真 (workers={args.workers})...")

    rows = []
    leso_data = None
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        for row, leso in pool.map(run_job, jobs):
            rows.append(row)
            if leso is not None:
                leso_data = leso

    mc_summary = summarize_mc(rows)
    write_csv(OUTPUT / "mismatch_metrics.csv", rows)
    write_csv(OUTPUT / "mc_summary.csv", mc_summary)
    plot_oat(rows, not args.no_show)
    plot_monte_carlo(rows, mc_summary, not args.no_show)
    if leso_data is not None:
        plot_leso_tracking(leso_data, not args.no_show)

    print("\n=== Monte Carlo Summary ===")
    for s in mc_summary:
        print(
            f"{s['suite']:14s} | {s['controller']:9s} | "
            f"surv={s['n_ok']:2d}/{s['n_total']:2d} ({s['survival_pct']:5.1f}%) | "
            f"med={s['rmse_median']:.3f} p95={s['rmse_p95']:.3f} max={s['rmse_max']:.3f} m | "
            f"fr_med={s['flap_rate_median']:.1f} °/s | sat_med={s['flap_sat_median']:.2f}%"
        )
    print("\n=== H1 / H2 Scenarios ===")
    for r in rows:
        if r["suite"] == "trim_step":
            print(
                f"{r['case']:20s} | {r['controller']:9s} | {r['status']:8s} | "
                f"RMSE={r['rmse_m']:.3f} m | maxH={r['max_horizontal_m']:.3f} m | "
                f"fr={r['flap_rate_rms_deg_s']:.1f} °/s | sat={r['flap_sat_pct']:.2f}%"
            )
    print(f"\n输出已保存到 {OUTPUT}")


if __name__ == "__main__":
    main_cli()
