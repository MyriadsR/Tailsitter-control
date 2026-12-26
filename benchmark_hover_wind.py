"""悬停抗风对比。所有控制器共享初始配平、风样本及执行器动态。"""

import argparse
import csv
import io
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import numpy as np

from environment.hover_plant import WIND_NAMES, default_wind_settings
from environment.wind import OneCosineGustWind
from main_sim import main

COMPARISON_WINDS = (*WIND_NAMES[1:], "gust_span", "composite_noisy")
POSITION_RATIOS = (4.5, 5.25, 6.0)
ATTITUDE_RATIOS = (2.4, 2.55, 2.75)

OUTPUT = Path(__file__).resolve().parent / "results" / "HoverWindADRC"


def run_case(case):
    """运行给定轨迹、风场、控制器及观测带宽比，返回指标、时间 (s) 与水平误差 (m)。"""
    trajectory, wind, controller, ratio_pos, ratio_att = case
    profile = "composite" if wind == "composite_noisy" else wind
    cfg = default_wind_settings("const_span" if wind == "gust_span" else profile)
    if wind == "composite_noisy":
        cfg.sensor_pos_noise_std = 0.003
        cfg.sensor_vel_noise_std = 0.02
        cfg.sensor_gyro_noise_std = 0.02
        cfg.sensor_acc_noise_std = 0.15
        cfg.sensor_att_noise_std = 0.003
        cfg.sensor_att_noise_cutoff_hz = 25.0
    if controller == "indi_est":
        cfg.indi_use_actuator_model = True
    if ratio_pos:
        cfg.adrc_pos_omega_o = cfg.adrc_pos_omega_c * ratio_pos
        cfg.adrc_att_omega_o = cfg.adrc_att_omega_c * ratio_att
    with TemporaryDirectory() as folder:
        path = Path(folder) / "run.npz"
        if wind == "gust_span":
            profile = OneCosineGustWind([0, 6, 0], 3, 2)
        with redirect_stdout(io.StringIO()):
            result = main(
                trajectory,
                controller="indi" if controller == "indi_est" else controller,
                wind=profile,
                config=cfg,
                log_path=path,
                show_plot=False,
            )
        with np.load(path) as log:
            if not result["finite"] or not all(
                np.isfinite(log[k]).all() for k in log if log[k].dtype.kind in "fc"
            ):
                raise ArithmeticError(f"非有限仿真结果 {case}")
            error = log["position"] - log["position_ref"]
            horizontal = np.linalg.norm(error[:, :2], axis=1)
            dt = np.diff(log["time"])

            def rms_rate(key):
                samples = log[key].reshape(len(dt) + 1, -1)
                rate = np.diff(samples, axis=0) / dt[:, None]
                return np.sqrt(np.mean(rate**2))

            row = {
                "trajectory": trajectory,
                "wind": wind,
                "controller": controller,
                "suite": "sweep" if ratio_pos else "comparison",
                "position_ratio": round(
                    float(np.mean(cfg.adrc_pos_omega_o / cfg.adrc_pos_omega_c)),
                    6,
                )
                if controller == "adrc"
                else "",
                "attitude_ratio": round(
                    float(np.mean(cfg.adrc_att_omega_o / cfg.adrc_att_omega_c)),
                    6,
                )
                if controller == "adrc"
                else "",
                "max_horizontal_m": horizontal.max(),
                "rmse_m": result["rms_position_error"],
                "peak_tilt_deg": log["tilt_deg"].max(),
                "tilt_rate_rms_deg_s": rms_rate("tilt_deg"),
                "flap_rate_rms_deg_s": rms_rate("flap_deg"),
                "rotor_rate_rms_rad_s2": rms_rate("rotor_speed"),
                "gust_recovery_s": "",
                "flap_sat_pct": 100 * log["flap_saturated"].mean(),
            }
            if wind in ("gust_1cos", "gust_span"):
                # 阵风在 5 s 结束；此后首次持续进入 5 cm 位置误差带的时间。
                t = log["time"]
                outside = (t >= 5) & (np.linalg.norm(error, axis=1) > 0.05)
                if not outside[-1]:
                    row["gust_recovery_s"] = (
                        t[np.where(outside)[0][-1] + 1] - 5 if outside.any() else 0.0
                    )
            if wind == "composite" and controller == "adrc" and not ratio_pos:
                disturbance_plot(log, cfg.mass)
            return row, log["time"], horizontal


def disturbance_plot(log, mass):
    """绘制 NED 加速度扰动 (m/s²) 与机体系力矩扰动 (N m)，质量单位为 kg。"""
    fig, axes = plt.subplots(
        3, 2, figsize=(10, 6.6), sharex=True, constrained_layout=True
    )
    for col, (estimate, total, external, unit) in enumerate(
        [
            ("d_acc_est", "d_acc_true", log["f_wind_ext_i"] / mass, "m/s²"),
            ("d_moment_est", "d_moment_true", log["m_wind_ext_b"], "N m"),
        ]
    ):
        for axis, ax in enumerate(axes[:, col]):
            for series, label, style in [
                (log[total], "Total residual", "-"),
                (external, "External load", "--"),
                (log[estimate], "LESO", ":"),
            ]:
                ax.plot(log["time"], series[:, axis], style, lw=1.3, label=label)
            ax.set_ylabel(f"{'NED'[axis] if col == 0 else 'xyz'[axis]} ({unit})")
            ax.grid(alpha=0.2)
        axes[0, col].legend(fontsize=8)
        axes[2, col].set_xlabel("Time (s)")
    axes[0, 0].set_title("Inertial acceleration disturbance")
    axes[0, 1].set_title("Body disturbance moment")
    fig.savefig(OUTPUT / "composite_disturbance.png", dpi=220)
    plt.close(fig)


def _print_summary(rows):
    for suite in ("comparison", "sweep"):
        print(
            f"\n{suite.upper()}   RMS rates for tilt/flaps (deg/s) and rotors (rad/s^2)"
        )
        print(
            "Trajectory  Wind             Ctrl      PosR  AttR   RMS m  MaxXY m"
            "    Tilt   Sat %  Tilt/s  Flap/s   Rotor/s Recov s"
        )
        for row in rows:
            if row["suite"] != suite:
                continue
            seconds = row["gust_recovery_s"]
            recovery = f"{seconds:.2f}" if seconds != "" else "-"
            print(
                "{trajectory:11} {wind:16} {controller:8} {position_ratio!s:>5} "
                "{attitude_ratio!s:>5} {rmse_m:7.3f} {max_horizontal_m:8.3f} "
                "{peak_tilt_deg:7.1f} {flap_sat_pct:7.2f} {tilt_rate_rms_deg_s:7.1f} "
                "{flap_rate_rms_deg_s:7.1f} {rotor_rate_rms_rad_s2:9.1f} "
                "{recovery:>7}".format(**row, recovery=recovery)
            )


def benchmark(show):
    """运行控制器对比与带宽扫描并输出表格和图像，show 决定是否显示图窗。"""
    OUTPUT.mkdir(parents=True, exist_ok=True)
    cases = [(tr, "none", c, 0, 0) for tr in ("hover", "hover-step")
             for c in ("adrc", "iros2018")]
    cases += [
        ("hover", w, c, 0, 0) for w in COMPARISON_WINDS
        for c in ("adrc", "iros2018", "pid", "indi")
    ]
    cases.append(("hover", "composite_noisy", "indi_est", 0, 0))
    cases += [
        ("hover", "composite", "adrc", p, a)
        for p in POSITION_RATIOS
        for a in ATTITUDE_RATIOS
    ]
    with ProcessPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(run_case, cases))
    rows = [r[0] for r in results]
    with (OUTPUT / "metrics.csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    _print_summary(rows)
    fig, axes = plt.subplots(5, 2, figsize=(10, 13), constrained_layout=True)
    last_row = axes[-1, 0].get_subplotspec().get_gridspec()[-1, :]
    for unused in axes[-1]:
        unused.remove()
    for ax, wind in zip(axes.flat, ("none", *COMPARISON_WINDS)):
        for row, time, error in results:
            if row["wind"] == wind and row["suite"] == "comparison":
                label = row["controller"].upper()
                if wind == "none":
                    label = f"{label} {row['trajectory']}"
                ax.plot(time, error, label=label)
        ax.set(title=wind, xlabel="Time (s)", ylabel="Horizontal error (m)")
        ax.grid(alpha=0.2)
        ax.legend()
    ax = fig.add_subplot(last_row)
    sweep = [row for row in rows if row["suite"] == "sweep"]
    for inner in ATTITUDE_RATIOS:
        subset = [row for row in sweep if row["attitude_ratio"] == inner]
        ax.plot(
            [row["position_ratio"] for row in subset],
            [row["rmse_m"] for row in subset],
            marker="o",
            label=f"Attitude ratio {inner}",
        )
    ax.set(
        title="Observer bandwidth sweep",
        xlabel="Position bandwidth ratio",
        ylabel="Position RMSE (m)",
    )
    ax.grid(alpha=0.2)
    ax.legend()
    fig.savefig(OUTPUT / "tracking.png", dpi=220)
    if show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-show", action="store_true")
    benchmark(not parser.parse_args().no_show)
