"""实机硬件约束下控制频率扫描、多速率对比与瓶颈消融测试。

硬件对象：微空 55A 四合一 AM32 电调（双向 DShot300）、T-MOTOR F60 PRO V KV1750
电机（4S + APC 7x5E 桨）、50 Hz 标准三线 PWM 舵机（无角度反馈）。
"""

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

from environment.hover_plant import default_wind_settings, hardware_preset_settings
from main_sim import main

OUTPUT = Path(__file__).resolve().parent / "results" / "HardwareLimits"
CONTROLLERS = ("adrc", "iros2018", "pid", "indi_hw", "indi_est")
STYLES = {
    "adrc": ("ADRC", "#0072B2", "-", "o"),
    "iros2018": ("IROS 2018", "#E69F00", "--", "s"),
    "pid": ("PID", "#D55E00", "-.", "^"),
    "indi_hw": ("INDI-HW (eRPM+model)", "#009E73", "-", "D"),
    "indi_est": ("INDI-Est (model only)", "#882255", (0, (3, 3)), "v"),
}
RATES = (50, 100, 125, 200, 250, 333, 400, 500, 800, 1000)
MULTIRATE_PAIRS = (
    (50, 50),
    (50, 200),
    (50, 250),
    (50, 400),
    (100, 200),
    (100, 400),
    (100, 500),
    (250, 250),
    (400, 400),
    (500, 500),
)
NOMINAL_NOISE = (0.004, 0.025, 0.06, 0.35, 0.006)
VIB_NOISE = (0.005, 0.03, 0.10, 0.50, 0.010)


def _apply_noise(cfg, noise, cutoff_hz=25.0):
    (
        cfg.sensor_pos_noise_std,
        cfg.sensor_vel_noise_std,
        cfg.sensor_gyro_noise_std,
        cfg.sensor_acc_noise_std,
        cfg.sensor_att_noise_std,
    ) = noise
    cfg.sensor_att_noise_cutoff_hz = cutoff_hz


def _harsh_hw_cfg(erpm_round_robin=4):
    cfg = hardware_preset_settings(
        "composite", voltage_sag=True, erpm_round_robin=erpm_round_robin
    )
    cfg.plant_flap_effectiveness_scale = 0.65
    cfg.plant_inertia_scale = 0.85
    cfg.plant_mass_scale = 1.08
    _apply_noise(cfg, VIB_NOISE, cutoff_hz=25.0)
    return cfg


def build_jobs():
    """构建 Suite A/B/C/D 全部仿真任务列表。"""
    jobs = []
    # Suite A: 标称 4S 硬件全频点扫描
    for rate in RATES:
        for ctrl in CONTROLLERS:
            cfg = hardware_preset_settings(
                "composite", voltage_sag=False, erpm_round_robin=4
            )
            cfg.control_rate_hz = float(rate)
            _apply_noise(cfg, NOMINAL_NOISE, cutoff_hz=25.0)
            jobs.append({
                "suite": "freq_nominal",
                "case": f"{rate}Hz",
                "rate_hz": rate,
                "outer_hz": rate,
                "controller": ctrl,
                "cfg": cfg,
            })

    # Suite B: 4S 压降 + 振动噪声 + 舵效/惯量/质量失配全频点扫描
    for rate in RATES:
        for ctrl in CONTROLLERS:
            cfg = _harsh_hw_cfg(erpm_round_robin=4)
            cfg.control_rate_hz = float(rate)
            jobs.append({
                "suite": "freq_harsh_4s_sag",
                "case": f"{rate}Hz",
                "rate_hz": rate,
                "outer_hz": rate,
                "controller": ctrl,
                "cfg": cfg,
            })

    # Suite C: 多速率 (outer_hz, inner_hz)
    for outer_hz, inner_hz in MULTIRATE_PAIRS:
        divider = inner_hz // outer_hz
        for ctrl in CONTROLLERS:
            cfg = _harsh_hw_cfg(erpm_round_robin=4)
            cfg.control_rate_hz = float(inner_hz)
            cfg.outer_loop_divider = int(divider)
            jobs.append({
                "suite": "multirate",
                "case": f"{outer_hz}/{inner_hz}",
                "rate_hz": inner_hz,
                "outer_hz": outer_hz,
                "controller": ctrl,
                "cfg": cfg,
            })

    # Suite D: 400 Hz 硬件瓶颈消融（对应当前 PX4 2.5 ms 周期）
    ablation_names = (
        "D1_ideal_actuators",
        "D2_esc_motor_4s_only",
        "D3_full_user_hw_50hz",
        "D4_per_frame_400hz_erpm",
        "D5_upgrade_333hz_servo",
    )
    for name in ablation_names:
        for ctrl in CONTROLLERS:
            if name == "D1_ideal_actuators":
                cfg = default_wind_settings("composite")
                cfg.plant_flap_effectiveness_scale = 0.65
                cfg.plant_inertia_scale = 0.85
                cfg.plant_mass_scale = 1.08
                cfg.plant_min_physics_rate_hz = 1000.0
                cfg.plant_sync_noise_clock_hz = 2000.0
                _apply_noise(cfg, VIB_NOISE, cutoff_hz=25.0)
                force_full_sensor_indi = ctrl == "indi_hw"
            elif name == "D2_esc_motor_4s_only":
                cfg = _harsh_hw_cfg(erpm_round_robin=4)
                cfg.plant_servo_pwm_hz = None
                cfg.plant_servo_pwm_step_rad = 0.0
                cfg.plant_servo_delay_s = 0.0
                cfg.plant_servo_time_constant = None
                cfg.plant_servo_rate_max = None
                cfg.plant_flap_hysteresis_rad = np.zeros(2)
                cfg.plant_flap_bias_rad = np.zeros(2)
                force_full_sensor_indi = False
            elif name == "D3_full_user_hw_50hz":
                cfg = _harsh_hw_cfg(erpm_round_robin=4)
                force_full_sensor_indi = False
            elif name == "D4_per_frame_400hz_erpm":
                cfg = _harsh_hw_cfg(erpm_round_robin=1)
                force_full_sensor_indi = False
            else:
                cfg = _harsh_hw_cfg(erpm_round_robin=4)
                cfg.plant_servo_pwm_hz = 333.0
                cfg.plant_servo_delay_s = 0.0005
                force_full_sensor_indi = False
            cfg.control_rate_hz = 400.0
            jobs.append({
                "suite": "ablation_400hz",
                "case": name,
                "rate_hz": 400,
                "outer_hz": 400,
                "controller": ctrl,
                "cfg": cfg,
                "force_full_sensor_indi": force_full_sensor_indi,
            })
    return jobs


def run_job(job):
    """执行单个仿真任务并返回指标字典。"""
    ctrl = job["controller"]
    cfg = job["cfg"]
    if ctrl == "indi_est":
        base_ctrl = "indi"
        cfg.indi_use_actuator_model = True
        cfg.indi_use_flap_model = False
    elif ctrl == "indi_hw":
        base_ctrl = "indi"
        cfg.indi_use_actuator_model = False
        cfg.indi_use_flap_model = not job.get("force_full_sensor_indi", False)
    else:
        base_ctrl = ctrl
        cfg.indi_use_actuator_model = False
        cfg.indi_use_flap_model = False

    with TemporaryDirectory() as folder:
        path = Path(folder) / "flight.npz"
        with redirect_stdout(io.StringIO()):
            result = main(
                "hover",
                controller=base_ctrl,
                wind="composite",
                config=cfg,
                duration=12.0,
                seed=42,
                log_path=path,
                show_plot=False,
            )
        with np.load(path) as log:
            finite = result["finite"] and all(
                np.isfinite(values).all()
                for values in log.values()
                if values.dtype.kind in "fc"
            )
            err = log["position"] - log["position_ref"]
            horiz = np.linalg.norm(err[:, :2], axis=1)
            max_h = float(horiz.max())
            peak_tilt = float(log["tilt_deg"].max())
            flap_sat = float(100.0 * log["flap_saturated"].mean())
            motor_sat = float(100.0 * log["motor_saturated"].mean())
    rmse = float(result["rms_position_error"])
    phys_fr = float(result["phys_flap_rate_rms_deg_s"])
    phys_rr = float(result["phys_rotor_rate_rms_rad_s2"])
    ok = (
        finite
        and np.isfinite([rmse, max_h, peak_tilt, phys_fr, phys_rr]).all()
        and max_h <= 5.0
        and peak_tilt <= 100.0
    )
    return {
        "suite": job["suite"],
        "case": job["case"],
        "rate_hz": job["rate_hz"],
        "outer_hz": job["outer_hz"],
        "controller": ctrl,
        "status": "ok" if ok else "diverged",
        "rmse_m": rmse,
        "max_horizontal_m": max_h,
        "peak_tilt_deg": peak_tilt,
        "phys_flap_rate_rms_deg_s": phys_fr,
        "phys_rotor_rate_rms_rad_s2": phys_rr,
        "flap_sat_pct": flap_sat,
        "motor_sat_pct": motor_sat,
    }


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_frequency_sweep(rows, show):
    """绘制 2x2 频率扫描图：上行位置 RMSE，下行物理舵面角速率 RMS。"""
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.2), sharex="col")
    suites = (
        ("freq_nominal", "A   Nominal 4S + 50 Hz servo + Bidir DShot300"),
        ("freq_harsh_4s_sag", "B   4S sag + vibration + model mismatch"),
    )
    for col, (suite, title) in enumerate(suites):
        ax_e, ax_f = axes[0, col], axes[1, col]
        for ctrl in CONTROLLERS:
            pts = sorted(
                (r for r in rows if r["suite"] == suite and r["controller"] == ctrl),
                key=lambda r: r["rate_hz"],
            )
            xs = np.array([r["rate_hz"] for r in pts], dtype=float)
            ye = np.array([r["rmse_m"] for r in pts], dtype=float)
            yf = np.array([r["phys_flap_rate_rms_deg_s"] for r in pts], dtype=float)
            ok = np.array([r["status"] == "ok" for r in pts])
            label, color, style, marker = STYLES[ctrl]
            ax_e.plot(
                xs, ye, label=label, color=color, linestyle=style,
                marker=marker, markersize=4.8, linewidth=1.6,
            )
            ax_f.plot(
                xs, yf, label=label, color=color, linestyle=style,
                marker=marker, markersize=4.8, linewidth=1.6,
            )
            if not np.all(ok):
                ax_e.scatter(
                    xs[~ok], ye[~ok], facecolors="none", edgecolors=color,
                    s=72, linewidths=1.6, zorder=5,
                )
        for mark_hz in (250, 400, 500):
            ax_e.axvline(mark_hz, color="0.72", linestyle=":", linewidth=1.0, zorder=0)
            ax_f.axvline(mark_hz, color="0.72", linestyle=":", linewidth=1.0, zorder=0)
        ax_e.set_xscale("log")
        ax_f.set_xscale("log")
        ax_f.set_xticks(RATES)
        ax_f.get_xaxis().set_major_formatter(FuncFormatter(lambda x, _: f"{int(x)}"))
        ax_f.set_xticklabels([str(r) for r in RATES], fontsize=8.0)
        top = max(0.5, float(ax_e.get_ylim()[1]))
        if top > 1.2:
            ax_e.set_yscale("symlog", linthresh=0.4)
            ticks = [t for t in (0, 0.1, 0.2, 0.3, 0.4, 1, 2, 5, 10, 20, 50) if t <= top * 1.1]
            ax_e.set_yticks(ticks)
            ax_e.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
        ax_e.set_ylim(0, top * 1.08)
        ax_f.set_ylim(bottom=0)
        ax_e.set_title(title, loc="left", fontsize=10, fontweight="bold")
        ax_f.set_xlabel("Control loop frequency (Hz)")
        ax_e.grid(axis="y", alpha=0.25)
        ax_f.grid(axis="y", alpha=0.25)
        ax_e.spines[["top", "right"]].set_visible(False)
        ax_f.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel("Position RMSE (m)")
    axes[1, 0].set_ylabel("Physical flap rate RMS (°/s)")
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper center", ncol=5, frameon=False,
    )
    fig.text(
        0.5, 0.015,
        "Dotted lines mark 50 Hz servo harmonics (250 / 400 / 500 Hz). "
        "Hollow rings denote diverged runs (max horiz > 5 m or tilt > 100°).",
        ha="center", fontsize=8.8,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    fig.savefig(OUTPUT / "frequency_sweep.png", dpi=240)
    if not show:
        plt.close(fig)


def plot_multirate_and_ablation(rows, show):
    """绘制 1x2 多速率外/内环对比图与 400 Hz 硬件瓶颈消融柱状图。"""
    fig, (ax_mr, ax_ab) = plt.subplots(1, 2, figsize=(13.2, 5.2))

    # Left: Multi-rate comparison
    mr_labels = [f"{o}/{i}" for o, i in MULTIRATE_PAIRS]
    x = np.arange(len(mr_labels))
    width = 0.16
    for idx, ctrl in enumerate(CONTROLLERS):
        offset = (idx - 2) * width
        vals, oks = [], []
        for lbl in mr_labels:
            match = [r for r in rows if r["suite"] == "multirate" and r["case"] == lbl and r["controller"] == ctrl]
            vals.append(min(match[0]["rmse_m"], 2.0) if match else np.nan)
            oks.append(match[0]["status"] == "ok" if match else False)
        bars = ax_mr.bar(
            x + offset, vals, width=width * 0.9,
            color=STYLES[ctrl][1], label=STYLES[ctrl][0], alpha=0.88,
        )
        for bar, ok in zip(bars, oks):
            if not ok:
                bar.set_hatch("//")
                bar.set_edgecolor("black")
                ax_mr.text(
                    bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.03,
                    "D", ha="center", va="bottom", fontsize=5.8, fontweight="bold",
                )
    ax_mr.set_xticks(x)
    ax_mr.set_xticklabels(mr_labels, rotation=28, ha="right", fontsize=8.5)
    ax_mr.set_xlabel("Outer / Inner loop frequency (Hz)")
    ax_mr.set_ylabel("Position RMSE (m, capped at 2.0)")
    ax_mr.set_ylim(0, 2.25)
    ax_mr.set_title("C   Multi-rate outer / inner loop (harsh 4S HW)", loc="left", fontsize=10, fontweight="bold")
    ax_mr.grid(axis="y", alpha=0.25)
    ax_mr.spines[["top", "right"]].set_visible(False)

    # Right: 400 Hz Hardware Ablation
    ab_cases = (
        ("D1_ideal_actuators", "D1\nIdeal"),
        ("D2_esc_motor_4s_only", "D2\nESC+4S"),
        ("D3_full_user_hw_50hz", "D3\nFull 50Hz"),
        ("D4_per_frame_400hz_erpm", "D4\n400Hz eRPM"),
        ("D5_upgrade_333hz_servo", "D5\n333Hz Servo"),
    )
    xa = np.arange(len(ab_cases))
    for idx, ctrl in enumerate(CONTROLLERS):
        offset = (idx - 2) * width
        vals, oks = [], []
        for key, _ in ab_cases:
            match = [r for r in rows if r["suite"] == "ablation_400hz" and r["case"] == key and r["controller"] == ctrl]
            vals.append(min(match[0]["rmse_m"], 2.0) if match else np.nan)
            oks.append(match[0]["status"] == "ok" if match else False)
        bars = ax_ab.bar(
            xa + offset, vals, width=width * 0.9,
            color=STYLES[ctrl][1], label=STYLES[ctrl][0], alpha=0.88,
        )
        for bar, ok, val in zip(bars, oks, vals):
            if not ok:
                bar.set_hatch("//")
                bar.set_edgecolor("black")
            ax_ab.text(
                bar.get_x() + bar.get_width() / 2, val + 0.015,
                f"{val:.2f}" if ok else "DIV",
                ha="center", va="bottom", fontsize=5.8, rotation=90,
            )
    ax_ab.set_xticks(xa)
    ax_ab.set_xticklabels([lbl for _, lbl in ab_cases], fontsize=8.5)
    ax_ab.set_xlabel("Hardware configuration at 400 Hz")
    ax_ab.set_ylabel("Position RMSE (m)")
    ax_ab.set_ylim(0, max(0.50, float(ax_ab.get_ylim()[1]) * 1.25))
    ax_ab.set_title("D   400 Hz hardware bottleneck ablation", loc="left", fontsize=10, fontweight="bold")
    ax_ab.grid(axis="y", alpha=0.25)
    ax_ab.spines[["top", "right"]].set_visible(False)

    fig.legend(
        *ax_mr.get_legend_handles_labels(),
        loc="upper center", ncol=5, frameon=False,
    )
    fig.tight_layout(rect=(0, 0.0, 1, 0.92))
    fig.savefig(OUTPUT / "multirate_and_ablation.png", dpi=240)
    if not show:
        plt.close(fig)


def main_cli():
    parser = argparse.ArgumentParser(description="实机硬件约束下控制频率基准测试")
    parser.add_argument("--no-show", action="store_true", help="保存图像但不弹窗")
    parser.add_argument("--workers", type=int, default=4, help="并行进程数")
    args = parser.parse_args()

    OUTPUT.mkdir(parents=True, exist_ok=True)
    jobs = build_jobs()
    print(f"运行 {len(jobs)} 次硬件约束仿真 (workers={args.workers})...")
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        rows = list(pool.map(run_job, jobs))

    write_csv(OUTPUT / "hardware_freq_metrics.csv", rows)
    plot_frequency_sweep(rows, not args.no_show)
    plot_multirate_and_ablation(rows, not args.no_show)

    for suite in ("freq_nominal", "freq_harsh_4s_sag", "multirate", "ablation_400hz"):
        print(f"\n=== {suite} ===")
        cases = []
        for r in rows:
            if r["suite"] == suite and r["case"] not in cases:
                cases.append(r["case"])
        for c in cases:
            items = [r for r in rows if r["suite"] == suite and r["case"] == c]
            line = " | ".join(
                f"{r['controller']}={r['rmse_m']:.3f}{'!' if r['status']!='ok' else ''}"
                f"(fr:{r['phys_flap_rate_rms_deg_s']:.0f})"
                for r in items
            )
            print(f"{c:24s}: {line}")
    print(f"\n输出已保存到 {OUTPUT}")


if __name__ == "__main__":
    main_cli()
