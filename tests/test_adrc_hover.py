"""悬停分配、观测器、风场与整机回归。"""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial.transform import Rotation

from config import TailsitterConfig
from controller.actuator_ctrl import PriorityControlAllocator
from controller.adrc_ctrl import CascadedADRCController
from controller.hover_common import attitude_error
from environment.aerodynamics import Aerodynamics
from environment.hover_plant import WindPlant, default_wind_settings, wind_profile
from environment.wind import (
    CompositeWind,
    ConstantWind,
    DrydenTurbulenceWind,
    OneCosineGustWind,
    SinusoidalWind,
    TimeWindowWind,
)
from main_sim import main


class AllocationTests(unittest.TestCase):
    """验证电机与舵面的分配优先级及约束。"""

    def test_motors_and_realized_moment(self):
        """以独立气动模型校验差动推力和实际力矩。"""
        cfg = TailsitterConfig()
        allocator = PriorityControlAllocator(cfg)
        aero = Aerodynamics(cfg)
        rng = np.random.default_rng(19)
        for _ in range(80):
            target = rng.uniform(-3, 3, 3)
            vel = rng.normal(size=3)
            thrust = rng.uniform(-10, 35)
            motors, flaps, moment, _info = allocator.allocate_controls(
                thrust, target, vel
            )
            actual = cfg.c_T * motors**2
            upper = cfg.c_T * cfg.omega_max**2
            lower = cfg.thrust_min_slip
            self.assertTrue(
                np.all((actual >= lower - 1e-12) & (actual <= upper + 1e-12))
            )
            _, unit, _ = aero.compute_forces_and_moments(
                vel, np.sqrt(1 / cfg.c_T), 0, 0, 0
            )
            diff = np.clip(target[2] / unit[2], lower - upper, upper - lower)
            self.assertAlmostEqual(actual[0] - actual[1], diff)
            self.assertAlmostEqual(
                sum(actual),
                np.clip(thrust, 2 * lower + abs(diff), 2 * upper - abs(diff)),
            )
            np.testing.assert_allclose(
                moment,
                aero.compute_forces_and_moments(vel, *motors, *flaps)[1],
                atol=1e-12,
            )

    def test_pitch_before_roll(self):
        """检查舵面受限时俯仰优先的可行解。"""
        solve = PriorityControlAllocator._pitch_first
        for pitch in ([1, 1], [-2, 0.5], [0, 2], [-1, 0], [0, 0]):
            p = np.array(pitch)
            r = np.array([2.0, -1.0])
            for y in (-4, 0.3, 4):
                for x in (-6, 0, 6):
                    d = solve(r, p, [x, y], 1.0)
                    self.assertLessEqual(max(abs(d)), 1.0)
                    target = np.clip(y, -sum(abs(p)), sum(abs(p)))
                    self.assertAlmostEqual(p @ d, target)
                    # 与线段上独立采样的可行解比较次优先级目标。
                    candidates = []
                    for j in (0, 1):
                        free = np.linspace(-1, 1, 401)
                        if p[j]:
                            fixed = (target - p[1 - j] * free) / p[j]
                            feasible = abs(fixed) <= 1 + 1e-12
                            candidates.extend(
                                abs(
                                    r[j] * fixed[feasible]
                                    + r[1 - j] * free[feasible]
                                    - x
                                )
                            )
                    if candidates:
                        self.assertLessEqual(abs(r @ d - x), min(candidates) + 1e-10)
                    else:
                        self.assertAlmostEqual(r @ d, np.clip(x, -3, 3))


class ObserverAndWindTests(unittest.TestCase):
    """验证观测器方程、风场边界及坐标系。"""

    def test_wind(self):
        """检查余弦阵风时序与随机风场重放。"""
        zero = np.zeros(3)
        gust = OneCosineGustWind([6, 0, 0], 3, 2)
        for t, peak in [(0, 0), (3, 0), (3.5, 3), (4, 6), (5, 0), (6, 0)]:
            np.testing.assert_allclose(gust.update(t, zero), [peak, 0, 0])
        wind = CompositeWind(
            [
                DrydenTurbulenceWind(dt=0.01),
                TimeWindowWind(ConstantWind([0, 2, 0]), 1, 2),
            ]
        )
        path = [wind.update(t, zero) for t in (0, 0.02, 0.1, 1.5)]
        wind.reset()
        np.testing.assert_array_equal(
            path, [wind.update(t, zero) for t in (0, 0.02, 0.1, 1.5)]
        )
        np.testing.assert_allclose(
            SinusoidalWind(zero, [2, 1, 0], 1).update(0.25, zero), [2, 1, 0]
        )

    def test_plant_disturbance_frames(self):
        """验证各坐标系中的侧力与偏置力矩。"""
        cfg = TailsitterConfig()
        settings = default_wind_settings("composite")
        a = cfg.alpha_0
        alpha_to_body = np.array(
            [[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]]
        )
        rot = Rotation.from_euler("y", 90, degrees=True)
        R = rot.as_matrix()
        state = np.r_[
            [0.0, 0.0, -5.0], np.zeros(3), np.roll(rot.as_quat(), 1), [0.1, 0.2, 0.3]
        ]
        motors, flaps = np.array([1300.0, 1400.0]), np.array([-0.2, -0.3])
        wind = np.array([3.0, 4.0, 0.0])
        plant = WindPlant(cfg, settings, ConstantWind(wind), alpha_to_body)
        force, moment, side, extra, log = plant.loads(0.0, state, R, motors, flaps)
        calm = plant.actual.compute_forces_and_moments(np.zeros(3), *motors, *flaps)[0]
        f_w = R @ alpha_to_body @ (force - calm) + side
        np.testing.assert_allclose(side, [0.0, 2.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(f_w, log["f_wind_ext_i"])
        np.testing.assert_allclose(
            extra,
            np.cross(settings.plant_cp_offset_b, R.T @ f_w)
            - settings.plant_ang_damping * state[10:],
        )
        nominal_m = Aerodynamics(cfg).compute_forces_and_moments(
            np.zeros(3), *motors, *flaps
        )[1]
        np.testing.assert_allclose(log["m_wind_ext_b"], moment + extra - nominal_m)
        self.assertEqual(plant.nominal.cfg.c_LT_delta, cfg.c_LT_delta)
        self.assertEqual(plant.actual.cfg.c_LT_delta, 0.75 * cfg.c_LT_delta)

    def test_attitude_and_force_limits(self):
        """校验旋转误差以及垂向力和倾角约束。"""
        ctrl = CascadedADRCController(TailsitterConfig())
        R, _, u = ctrl.force_mapping(np.array([50.0, 0, 20]), 0.4)
        np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-12)
        self.assertAlmostEqual(np.linalg.det(R), 1.0)
        self.assertAlmostEqual(ctrl.cfg.mass * (ctrl.cfg.g - u[2]), ctrl.cfg.f_z_up_min)
        self.assertAlmostEqual(np.rad2deg(np.arccos(-R[2, 0])), ctrl.cfg.tilt_max_deg)
        for axis in np.eye(3):
            e = attitude_error(R @ Rotation.from_rotvec(0.01 * axis).as_matrix(), R)
            np.testing.assert_allclose(e, np.sin(0.01) * axis, atol=1e-12)

    def test_non_diagonal_inertia_and_snapshot(self):
        """验证轴间惯性耦合时扰动导数的乘法次序及快照独立性。"""
        cfg = TailsitterConfig()
        cfg.inertia_matrix = [
            [0.0095, 0.001, 0],
            [0.001, 0.003, 0.0004],
            [0, 0.0004, 0.0115],
        ]
        cfg.adrc_att_omega_o = [16.0, 21.0, 24.0]
        ctrl = CascadedADRCController(cfg)
        zero = np.zeros(3)
        omega = np.array([0.4, -0.6, 0.2])
        dt = 1.0e-7
        ctrl.angular_command(zero, zero, omega, zero, dt)
        expected = ctrl.J @ (ctrl.woa**2 * omega)
        np.testing.assert_allclose(ctrl.rotation[1] / dt, expected, rtol=5.0e-6)
        for value in ctrl.finish_step(zero, {}).values():
            self.assertFalse(np.shares_memory(value, ctrl.rotation))
            self.assertFalse(np.shares_memory(value, ctrl.translation))

    def test_time_window_boundaries(self):
        """检查阵风时间窗的左闭右开边界。"""
        wind = TimeWindowWind(ConstantWind([1, 2, 3]), 1.0, 2.0)
        for t, expected in [
            (0.99, [0] * 3),
            (1.0, [1, 2, 3]),
            (np.nextafter(2.0, 1.0), [1, 2, 3]),
            (2.0, [0] * 3),
        ]:
            np.testing.assert_array_equal(wind.update(t, np.zeros(3)), expected)

    def test_hover_rate_reference(self):
        """改变位置参考时默认角速度仍为零，显式角速度参考可直接传入。"""
        ctrl = CascadedADRCController(TailsitterConfig())
        zero = np.zeros(3)
        args = (zero, zero, [1, 0, 0, 0], zero)
        ctrl.step(*args, zero, zero, zero)
        ref = np.array([0.2, -0.1, 0])
        for requested in (None, ref):
            _, _, log = ctrl.step(*args, np.ones(3), zero, zero, omega_d=requested)
            np.testing.assert_array_equal(
                log["omega_ref"], zero if requested is None else ref
            )

    def test_stationary_observers(self):
        """验证三阶位置观测器与内环在定常输入下的扰动估计平衡点。"""
        cfg = TailsitterConfig()
        cfg.adrc_pos_leso_order = 3
        cfg.adrc_att_omega_o = [22.0, 25.0, 27.0]
        ctrl = CascadedADRCController(cfg)
        zero = np.zeros(3)
        ctrl.reset(zero, zero, zero)
        ctrl.u_act = np.array([1.0, -0.5, 1.5])
        ctrl.m_act = np.array([0.01, -0.02, 0.03])
        for _ in range(800):
            ctrl.position_command(zero, zero, zero, zero, zero, 0.01)
            ctrl.angular_command(zero, zero, zero, zero, 0.01)
        np.testing.assert_allclose(ctrl.translation[:2], 0.0, atol=1e-7)
        np.testing.assert_allclose(ctrl.translation[2], -ctrl.u_act, atol=1e-7)
        np.testing.assert_allclose(ctrl.rotation[1], -ctrl.m_act, atol=1e-7)

    def test_invalid_position_leso_order(self):
        """拒绝不支持的外环观测器阶数。"""
        cfg = TailsitterConfig()
        for order in (1, 2.5, 4):
            with self.subTest(order=order):
                cfg.adrc_pos_leso_order = order
                with self.assertRaisesRegex(ValueError, "adrc_pos_leso_order"):
                    CascadedADRCController(cfg)

    def test_velocity_leso_equilibrium(self):
        """从有偏初值收敛到实测恒速与抵消实际输入的恒定扰动。"""
        cfg = TailsitterConfig()
        self.assertEqual(cfg.adrc_pos_leso_order, 2)
        ctrl = CascadedADRCController(cfg)
        zero = np.zeros(3)
        vel = np.array([0.7, -0.4, 1.1])
        ctrl.u_act = np.array([1.0, -0.5, 1.5])
        dt = 0.01
        for i in range(800):
            pos = i * dt * vel
            ctrl.position_command(pos, vel, pos, vel, zero, dt)
        log = ctrl.finish_step(zero, {})
        np.testing.assert_allclose(log["z_vel"], vel, atol=1e-12, rtol=0)
        np.testing.assert_allclose(
            log["d_acc_est"], -ctrl.u_act, atol=1e-12, rtol=0
        )

    def test_outer_loop_feedback_and_snapshots(self):
        """检查两种外环的位置来源、反馈律与所有诊断快照的独立性。"""
        zero = np.zeros(3)
        pos = np.array([0.4, -0.2, 0.6])
        vel = np.array([-0.3, 0.1, 0.2])
        for order in (2, 3):
            with self.subTest(order=order):
                cfg = TailsitterConfig()
                cfg.adrc_pos_leso_order = order
                ctrl = CascadedADRCController(cfg)
                ctrl.reset(zero, vel, zero, init_d_acc=pos, init_d_m=vel)
                u = ctrl.position_command(pos, vel, vel, zero, pos, 0.002)
                log = ctrl.finish_step(u, {})
                expected_pos = pos if order == 2 else ctrl.translation[0]
                np.testing.assert_array_equal(log["z_pos"], expected_pos)
                if order == 3:
                    self.assertFalse(np.allclose(log["z_pos"], pos))
                expected_u = (
                    ctrl.wc**2 * (vel - expected_pos)
                    - 2 * ctrl.wc * log["z_vel"] + pos - log["d_acc_est"]
                )
                np.testing.assert_allclose(u, expected_u)
                np.testing.assert_array_equal(log["d_moment_est"], vel)
                again = ctrl.finish_step(u, {})
                for key, value in log.items():
                    self.assertFalse(np.shares_memory(value, pos))
                    self.assertFalse(np.shares_memory(value, again[key]))
                    self.assertFalse(np.shares_memory(value, ctrl.translation))
                    self.assertFalse(np.shares_memory(value, ctrl.rotation))

    def test_step_disturbance_tracking(self):
        """对同一恒加速度轨迹比较等带宽观测器的阶跃扰动估计误差。"""
        zero = np.zeros(3)
        disturbance = np.array([1.0, -0.5, 0.75])
        dt = 0.002
        rms_errors = {}
        for order in (2, 3):
            cfg = TailsitterConfig()
            cfg.adrc_pos_leso_order = order
            ctrl = CascadedADRCController(cfg)
            errors = []
            for t in dt * np.arange(500):
                pos = 0.5 * disturbance * t**2
                vel = disturbance * t
                ctrl.position_command(pos, vel, zero, zero, zero, dt)
                log = ctrl.finish_step(zero, {})
                errors.append(log["d_acc_est"] - disturbance)
            rms_errors[order] = np.sqrt(np.mean(np.square(errors), axis=0))
        np.testing.assert_array_less(rms_errors[2], rms_errors[3])


class FlightTests(unittest.TestCase):
    """验证悬停抗扰、传感器噪声与过渡飞行回归。"""

    def test_span_convergence_and_composite_oscillation(self):
        """验证恒风收敛、复合风下的振荡幅值及扰动跟踪误差。"""
        with TemporaryDirectory() as folder:
            path = Path(folder) / "hover.npz"
            for wind in ("const_span", "composite"):
                cfg = default_wind_settings(wind)
                cfg.control_rate_hz = 125
                main(
                    "hover",
                    controller="adrc",
                    wind=wind,
                    config=cfg,
                    show_plot=False,
                    log_path=path,
                )
                with np.load(path) as log:
                    if wind == "const_span":
                        tail = log["time"] >= 12
                        self.assertLess(
                            np.max(
                                abs(log["position"][tail] - log["position_ref"][tail])
                            ),
                            0.001,
                        )
                        self.assertLess(
                            np.max(abs(log["angular_velocity"][tail])), 0.01
                        )
                    else:
                        # 湍流持续激励，检查后半段原振荡频带内的相干幅值。
                        tail = log["time"] >= 8
                        n = np.count_nonzero(tail)
                        freq = np.fft.rfftfreq(n, 1 / cfg.control_rate_hz)
                        band = (freq >= 1.1) & (freq <= 1.9)
                        for key, axes, limit in [
                            ("acceleration", [1], 0.4),
                            ("d_moment_true", [0, 2], 0.008),
                        ]:
                            values = log[key][tail][:, axes]
                            window = np.hanning(n)
                            spectrum = np.fft.rfft(
                                (values - values.mean(axis=0)) * window[:, None], axis=0
                            )
                            self.assertLess(
                                2 * np.max(abs(spectrum[band])) / window.sum(), limit
                            )
                        for est, truth in [
                            ("d_acc_est", "d_acc_true"),
                            ("d_moment_est", "d_moment_true"),
                        ]:
                            relative_error = np.linalg.norm(
                                log[est] - log[truth]
                            ) / np.linalg.norm(log[truth])
                            self.assertLess(relative_error, 0.45)

    def test_composite_ringdown(self):
        """在 8 s 处冻结复合来风，检查持续侧载与气动摄动下的收敛。"""
        wind = wind_profile("composite")
        frozen_velocity = wind.update(8.0, np.zeros(3))
        profile = CompositeWind(
            [
                TimeWindowWind(wind, 0.0, 8.0),
                TimeWindowWind(ConstantWind(frozen_velocity), 8.0),
            ]
        )
        cfg = default_wind_settings("composite")
        cfg.control_rate_hz = 125
        with TemporaryDirectory() as folder:
            path = Path(folder) / "ringdown.npz"
            main(
                "hover",
                controller="adrc",
                wind=profile,
                config=cfg,
                duration=23.0,
                log_path=path,
                show_plot=False,
            )
            with np.load(path) as log:
                tail = log["time"] >= 21.0
                self.assertLess(np.max(abs(log["angular_velocity"][tail])), 0.01)
                error = log["position"][tail] - log["position_ref"][tail]
                self.assertLess(np.max(abs(error)), 0.001)

    def test_noisy_composite_hover(self):
        """验证有传感器噪声和气动摄动时的位置跟踪误差。"""
        cfg = default_wind_settings("composite")
        cfg.sensor_acc_noise_std = 0.15
        cfg.sensor_pos_noise_std = 0.003
        cfg.sensor_vel_noise_std = cfg.sensor_gyro_noise_std = 0.02
        with TemporaryDirectory() as folder:
            for controller in ("indi", "adrc"):
                with self.subTest(controller=controller):
                    result = main(
                        "hover",
                        wind="composite",
                        controller=controller,
                        config=cfg,
                        log_path=Path(folder) / "run.npz",
                        show_plot=False,
                    )
                    self.assertTrue(result["finite"])
                    self.assertLess(result["rms_position_error"], 0.4)
                    if controller == "indi":
                        with np.load(Path(folder) / "run.npz") as log:
                            noise = log["measured_acceleration"] - log["acceleration"]
                            np.testing.assert_allclose(
                                noise.std(axis=0), cfg.sensor_acc_noise_std, rtol=0.06
                            )

    def test_default_indi_transition(self):
        """检查原 INDI 过渡轨迹的 RMS 位置误差。"""
        with TemporaryDirectory() as folder:
            result = main(
                "transition-to-forward",
                show_plot=False,
                log_path=Path(folder) / "log.npz",
            )
        self.assertTrue(result["finite"])
        self.assertAlmostEqual(result["rms_position_error"], 0.151, places=3)

    def test_hover_and_gust_recovery(self):
        """检查静风及阵风结束后的悬停位置和速度。"""
        cfg = TailsitterConfig()
        cfg.control_rate_hz = 125
        with TemporaryDirectory() as folder:
            path = Path(folder) / "flight.npz"
            for controller in ("adrc", "pid", "indi"):
                for wind in ("none", "gust_1cos"):
                    with self.subTest(controller=controller, wind=wind):
                        result = main(
                            "hover",
                            controller=controller,
                            wind=wind,
                            config=cfg,
                            show_plot=False,
                            log_path=path,
                        )
                        self.assertTrue(result["finite"])
                        with np.load(path) as data:
                            error = np.linalg.norm(
                                data["position"] - data["position_ref"], axis=1
                            )
                            self.assertLess(error[-125:].max(), 0.12)
                            self.assertLess(np.linalg.norm(data["velocity"][-1]), 0.1)


if __name__ == "__main__":
    unittest.main()
