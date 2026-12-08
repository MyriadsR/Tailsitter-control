"""在相同复合风场和噪声样本下比较悬停控制配置。"""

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

from environment.hover_plant import default_wind_settings
from main_sim import main

OUTPUT = Path(__file__).resolve().parent / "results" / "HoverWindADRC"
MODERATE = (0.004, 0.025, 0.05, 0.30, 0.005)
VIBRATION = (0.005, 0.03, 0.10, 0.50, 0.010)
# 工况依次指定剩余舵效、电机和舵机时间常数 (s)、位置/速度/陀螺/加速度/姿态噪声。
SCENARIOS = {
    "S1_vib_noise": (0.75, None, None, VIBRATION),
    "S2_flap_loss_40": (0.60, None, None, MODERATE),
    "S3_lag_mismatch": (0.70, 0.06, 0.05, MODERATE),
    "S4_harsh_outdoor": (0.60, 0.06, 0.05, VIBRATION),
}
STYLES = {
    "adrc": ("ADRC", "#0072B2", "-"),
    "iros2018": ("IROS 2018", "#E69F00", "--"),
    "pid": ("PID", "#D55E00", "-."),
    "indi": ("INDI (full sensors)", "#009E73", "-"),
    "indi_est": ("INDI-Est", "#882255", (0, (3, 3))),
}


def stress_settings(scenario):
    """从复合风工况生成 500 Hz 仿真配置，含五类测量噪声和 25 Hz AHRS 截止频率。"""
    cfg = default_wind_settings("composite")
    cfg.control_rate_hz = 500
    (
        cfg.plant_flap_effectiveness_scale,
        cfg.plant_motor_time_constant,
        cfg.plant_servo_time_constant,
        noise,
    ) = SCENARIOS[scenario]
    (
        cfg.sensor_pos_noise_std,
        cfg.sensor_vel_noise_std,
        cfg.sensor_gyro_noise_std,
        cfg.sensor_acc_noise_std,
        cfg.sensor_att_noise_std,
    ) = noise
    cfg.sensor_att_noise_cutoff_hz = 25.0
    return cfg


def rms_rate(samples, dt):
    """对实际采样间隔作差分，再对所有时间及通道求均方根。"""
    if dt.size == 0:
        return np.nan
    values = samples.reshape(len(dt) + 1, -1)
    rate = np.diff(values, axis=0) / dt[:, None]
    return np.sqrt(np.mean(rate**2))


def run_case(case):
    """运行一次固定种子的悬停试验，返回指标和水平误差曲线。"""
    scenario, controller = case
    cfg = stress_settings(scenario)
    cfg.indi_use_actuator_model = controller == "indi_est"
    with TemporaryDirectory() as folder:
        path = Path(folder) / "flight.npz"
        with redirect_stdout(io.StringIO()):
            result = main(
                "hover",
                controller="indi" if controller == "indi_est" else controller,
                wind="composite",
                config=cfg,
                duration=15.0,
                seed=42,
                log_path=path,
                show_plot=False,
            )
        with np.load(path) as log:
            time = log["time"]
            finite = result["finite"] and all(
                np.isfinite(values).all()
                for values in log.values() if values.dtype.kind in "fc"
            )
            dt = np.diff(time)
            error = log["position"] - log["position_ref"]
            horizontal = np.linalg.norm(error[:, :2], axis=1)
            tilt = log["tilt_deg"]
            maximum, peak = horizontal.max(), tilt.max()
            metrics = {
                "rmse_m": result["rms_position_error"],
                "max_horizontal_m": maximum,
                "peak_tilt_deg": peak,
                "tilt_rate_rms_deg_s": rms_rate(tilt, dt),
                "flap_rate_rms_deg_s": rms_rate(log["flap_deg"], dt),
                "rotor_rate_rms_rad_s2": rms_rate(log["rotor_speed"], dt),
                "flap_sat_pct": 100 * log["flap_saturated"].mean(),
            }
    ok = (
        finite and np.isfinite(list(metrics.values())).all()
        and maximum <= 5.0 and peak <= 100.0
    )
    row = {
        "scenario": scenario,
        "controller": controller,
        "status": "ok" if ok else "diverged",
        **metrics,
    }
    return row, time, horizontal


def plot_comparison(results, show):
    """绘制四个工况的水平误差，分别缩放纵轴并标出阵风时段。"""
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4), sharex=True)
    titles = (
        "S1   Vibration noise · 25% flap loss",
        "S2   Moderate noise · 40% flap loss",
        "S3   Loaded actuators · 30% flap loss",
        "S4   Vibration + loaded actuators · 40% flap loss",
    )
    for ax, scenario, title in zip(axes.flat, SCENARIOS, titles):
        ax.axvspan(3, 5, color="0.94", zorder=0)
        for row, time, error in results:
            if row["scenario"] == scenario:
                label, color, style = STYLES[row["controller"]]
                ax.plot(time, error, label=label, color=color,
                        linestyle=style, linewidth=1.6)
        ax.set_title(title, loc="left", fontsize=10, fontweight="bold")
        ax.set_xlim(0, 15)
        top = ax.get_ylim()[1]
        if top > 5:
            ax.set_yscale("symlog", linthresh=1)
            ticks = (0, 0.5, 1, 2, 5, 10, 20, 50, 100)
            ax.set_yticks([tick for tick in ticks if tick <= top])
            ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
        ax.set_ylim(0, top)
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("Horizontal error (m)")
    for ax in axes[-1]:
        ax.set_xlabel("Time (s)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center",
               ncol=5, frameon=False)
    fig.text(
        0.5, 0.02,
        "Shading marks the 3–5 s gust. Panels spanning over 5 m use a "
        "logarithmic scale above 1 m.",
        ha="center", fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.94))
    fig.savefig(OUTPUT / "stress_comparison.png", dpi=240)
    if show:
        plt.show()
    plt.close(fig)


def benchmark(show):
    """运行全部试验，写入 CSV 和图像并打印工程指标。"""
    OUTPUT.mkdir(parents=True, exist_ok=True)
    cases = [(s, c) for s in SCENARIOS for c in STYLES]
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(run_case, cases))
    rows = [row for row, _, _ in results]
    with (OUTPUT / "stress_metrics.csv").open(
        "w", newline="", encoding="utf8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print("RMS rates: tilt and flaps in deg/s, rotors in rad/s^2")
    print("Scenario          Ctrl      Status     RMSE m  MaxXY m  Tilt deg"
          "  Tilt rate  Flap rate  Rotor rate  Flap sat %")
    for row in rows:
        print("{scenario:17} {controller:9} {status:8} {rmse_m:7.3f} "
              "{max_horizontal_m:8.3f} {peak_tilt_deg:9.2f} "
              "{tilt_rate_rms_deg_s:10.2f} {flap_rate_rms_deg_s:10.2f} "
              "{rotor_rate_rms_rad_s2:11.1f} {flap_sat_pct:11.2f}"
              .format(**row))
    plot_comparison(results, show)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-show", action="store_true")
    benchmark(not parser.parse_args().no_show)
