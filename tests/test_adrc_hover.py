"""悬停分配、观测器、风场与整机回归。"""

import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial.transform import Rotation

from benchmark_stress_wind import stress_settings
from config import TailsitterConfig
from controller.actuator_ctrl import PriorityControlAllocator
from controller.adrc_ctrl import CascadedADRCController
from controller.att_ctrl import FlatnessAttitudeController
from controller.hover_common import attitude_error
from controller.iros2018_adrc_ctrl import IROS2018ADRCController, R_V_TO_B, fal, wrap_angle
from environment.aerodynamics import Aerodynamics
from environment.hover_plant import (
    WindPlant,
    default_wind_settings,
    hardware_preset_settings,
    resolve_plant_actuator_params,
    resolve_plant_hardware_params,
    resolve_plant_inertia_and_mass,
    wind_profile,
)
from environment.wind import (
    CompositeWind,
    ConstantWind,
    DrydenTurbulenceWind,
    OneCosineGustWind,
    SinusoidalWind,
    TimeWindowWind,
)
from main_sim import _advance_actuators, _hover_trim_flap_deflection, main, zxy_euler_from_quaternion
from utils.filters import SecondOrderButterworthFilter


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


class IROS2018Tests(unittest.TestCase):
    def setUp(self):
        self.cfg = TailsitterConfig()
        self.ctrl = IROS2018ADRCController(self.cfg)
        self.zero = np.zeros(3)
        self.hover = Rotation.from_euler("y", 90, degrees=True)

    def step(self, rotation, ref=None, yaw=0., omega=None):
        return self.ctrl.step(self.zero, self.zero, np.roll(rotation.as_quat(), 1),
                              self.zero if omega is None else omega,
                              self.zero if ref is None else ref, self.zero, self.zero, yaw)

    def test_vertical_frame_and_initialization(self):
        np.testing.assert_allclose(self.hover.as_matrix() @ R_V_TO_B, np.eye(3), atol=1e-14)
        np.testing.assert_array_equal(
            self.ctrl.I_v, np.diag(self.cfg.inertia_matrix)[[2, 1, 0]]
        )
        for angles in ([0, 0, 0], [0.3, 0, 0], [0, -0.4, 0], [0, 0, 2.4], [0.3, -0.4, 2.4]):
            with self.subTest(angles=angles):
                self.ctrl.reset(self.zero, self.zero, self.zero)
                rotation = Rotation.from_euler("xyz", angles) * self.hover
                _, _, diag = self.step(rotation)
                for key in ("euler_v", "eso_z1", "td_y1"):
                    np.testing.assert_allclose(diag[key], angles, atol=1e-14)
                for key in ("eso_z2", "eso_z3", "omega_ref"):
                    np.testing.assert_array_equal(diag[key], self.zero)
                self.assertAlmostEqual(diag["T_d"], self.cfg.mass * self.cfg.g
                                       * np.cos(angles[0]) * np.cos(angles[1]))

    def test_calm_trim_first_command(self):
        cfg, ctrl = self.cfg, self.ctrl
        gravity = np.array([0., 0., cfg.g])
        trim = _hover_trim_flap_deflection(cfg)
        q0, thrust = FlatnessAttitudeController(cfg).compute_desired_attitude_and_thrust(
            -cfg.mass * gravity, self.zero, 2.0 * trim, 0., np.roll(self.hover.as_quat(), 1)
        )
        rotation = Rotation.from_quat(np.roll(q0, -1))
        body_x = rotation.as_matrix()[:, 0]
        d_acc = -(body_x * thrust / cfg.mass + gravity)
        d_m = np.array([0., cfg.c_mu_T * thrust, 0.])
        ctrl.reset(self.zero, self.zero, self.zero, init_d_acc=d_acc, init_d_m=d_m)
        np.testing.assert_allclose(ctrl.weight - cfg.iros2018_ki_vel * ctrl.vel_integral,
                                   -thrust * body_x, atol=1e-12)
        _, flaps, diag = self.step(rotation)
        np.testing.assert_allclose(diag["euler_v_des"], diag["euler_v"], atol=1e-12)
        np.testing.assert_allclose(diag["eso_z2"], self.zero, atol=1e-12)
        np.testing.assert_allclose(ctrl.z3 + ctrl.b_vec * ctrl.u_prev, self.zero, atol=1e-12)
        np.testing.assert_allclose(diag["m_d"], -d_m, atol=1e-12)
        self.assertAlmostEqual(diag["T_d"], thrust)
        np.testing.assert_allclose(flaps, trim, atol=1e-4)

    def test_ned_force_to_attitude(self):
        for ref, yaw in [([0.3, 0, 0], 0.), ([0, 0.3, 0], 0.), ([0.3, -0.2, 0], 1.2),
                         ([100., 100., 100.], -2.)]:
            with self.subTest(ref=ref, yaw=yaw):
                self.ctrl.reset(None, None, None)
                _, _, diag = self.step(self.hover, ref, yaw)
                cfg = self.cfg
                v_des = cfg.iros2018_kp_pos * ref
                integral = np.clip(v_des / cfg.control_rate_hz, -cfg.iros2018_vel_integral_limit,
                                   cfg.iros2018_vel_integral_limit)
                d = [0., 0., cfg.mass * cfg.g] - cfg.iros2018_kp_vel * v_des - cfg.iros2018_ki_vel * integral
                d[2] = max(d[2], cfg.f_z_up_min)
                d[:2] *= min(1., d[2] * np.tan(np.deg2rad(cfg.tilt_max_deg)) / np.linalg.norm(d[:2]))
                np.testing.assert_allclose(-diag["R_d"][:, 0], d / np.linalg.norm(d), atol=1e-14)
                self.assertAlmostEqual(diag["T_d"], d[2])
                roll, pitch, psi = diag["euler_v_des"]
                self.assertEqual(psi, yaw)
                if yaw == 0. and ref[0]:
                    self.assertLess(pitch, 0.)
                if yaw == 0. and ref[1]:
                    self.assertGreater(roll, 0.)

    def test_fal_at_linear_zone_boundary(self):
        eps, alpha = 0.03, 0.55
        e = np.array([0., eps/2, np.nextafter(eps, 0), eps, np.nextafter(eps, 1), 1.2])
        values = fal(e, alpha, eps)
        np.testing.assert_array_equal(fal(-e, alpha, eps), -values)
        np.testing.assert_allclose(values[:2], e[:2] / eps**(1-alpha))
        np.testing.assert_allclose(values[2:5], eps**alpha, rtol=1e-14)
        self.assertAlmostEqual(values[-1], e[-1]**alpha)

    def test_integral_clamp_and_reset(self):
        cfg = self.cfg
        cfg.iros2018_vel_integral_limit = 0.02
        self.step(self.hover, [80., -80., 80.])
        np.testing.assert_allclose(self.ctrl.vel_integral, [0.02, -0.02, 0.02])
        cfg.iros2018_ki_vel[1] = 0.
        moment = np.array([0.1, -0.2, 0.3])
        self.ctrl.reset(self.zero, self.zero, self.zero, [1., 1., -1.], moment)
        self.assertFalse(self.ctrl.initialized)
        np.testing.assert_array_equal(self.ctrl.vel_integral, [-0.02, 0., 0.02])
        np.testing.assert_array_equal(self.ctrl.u_prev, -(R_V_TO_B.T @ moment))
        _, _, diag = self.step(self.hover)
        np.testing.assert_allclose(diag["eso_z3"], self.ctrl.b_vec * (R_V_TO_B.T @ moment))
        self.ctrl.reset(self.zero, self.zero, self.zero)
        np.testing.assert_array_equal(self.ctrl.u_prev, self.zero)
        np.testing.assert_array_equal(self.ctrl.vel_integral, self.zero)
        np.testing.assert_array_equal(self.ctrl.z3, self.zero)
        _, _, diag = self.step(self.hover)
        np.testing.assert_array_equal(diag["eso_z3"], self.zero)

    def test_yaw_branch_crossing(self):
        before, after = np.pi - 0.003, -np.pi + 0.003
        self.step(Rotation.from_euler("z", before) * self.hover, yaw=before)
        _, _, diag = self.step(Rotation.from_euler("z", after) * self.hover, yaw=after)
        self.assertLess(abs(wrap_angle(diag["eso_z1"][2] - after)), 0.01)
        self.assertLess(abs(wrap_angle(diag["td_y1"][2] - after)), 0.01)
        # The same physical observer attitude may be represented one turn away.
        original = deepcopy(self.ctrl)
        self.ctrl.z1[2] -= 2*np.pi
        _, _, shifted = self.step(Rotation.from_euler("z", after) * self.hover, yaw=after)
        self.ctrl = original
        _, _, reference = self.step(Rotation.from_euler("z", after) * self.hover, yaw=after)
        np.testing.assert_allclose(shifted["m_d"], reference["m_d"], atol=1e-12)

    def test_td_step_ramp_and_yaw_wrap(self):
        for dt in (0.002, 0.008):
            self.cfg.control_rate_hz = 1. / dt
            ctrl = self.ctrl
            ctrl.y1 = np.array([0., 0., np.pi - 0.02])
            ctrl.y2 = self.zero.copy()
            goal = np.array([0.4, -0.2, -np.pi + 0.02])
            tau = self.cfg.iros2018_td_n * dt
            self.assertAlmostEqual(tau, self.cfg.iros2018_td_horizon_s)
            steps = int((1. + 24 * tau) / dt)
            for i in range(steps):
                previous = ctrl.y2.copy()
                ctrl.update_td(goal, dt)
                self.assertLessEqual(max(abs(ctrl.y2 - previous)), self.cfg.iros2018_td_um * dt + 1e-12)
                if i == 0:
                    self.assertGreater(ctrl.y2[2], 0)
            np.testing.assert_allclose(ctrl.y1, goal, atol=1e-8)
            # Keep the ramp in Eq. 29's inner branch to check its exact lag.
            slope = np.array([0.08, -0.12, -0.10])
            for i in range(steps):
                command = goal + slope * i * dt
                command[2] = wrap_angle(command[2])
                ctrl.update_td(command, dt)
            np.testing.assert_allclose(ctrl.y2, slope, atol=1e-7)
            np.testing.assert_allclose(wrap_angle(ctrl.y1 - command), (dt - 2*tau) * slope, atol=1e-7)

    def test_eso_convergence_and_euler_stability(self):
        cfg = self.cfg
        # Characteristic polynomial of Eq. 23 inside the fal linear zone.
        coefficients = np.broadcast_arrays(
            np.ones(3), cfg.iros2018_eso_beta1,
            cfg.iros2018_eso_beta2 / cfg.iros2018_eso_eps**(1-cfg.iros2018_eso_alpha1),
            cfg.iros2018_eso_beta3 / cfg.iros2018_eso_eps**(1-cfg.iros2018_eso_alpha2),
        )
        for dt in (0.002, 0.008):
            for axis in range(3):
                poles = np.roots([coef[axis] for coef in coefficients])
                self.assertLessEqual(max(abs(poles)), 55. + 1e-5)
                self.assertLess(max(abs(1 + dt*poles)), 1.)
                ctrl = self.ctrl
                # Eq. 34's nominal double integrator with linear-zone NLSEF.
                inertia = ctrl.I_v[axis]
                feedback_poles = np.roots([
                    1.,
                    cfg.iros2018_nlsef_k2[axis] * cfg.iros2018_nlsef_eps**(cfg.iros2018_nlsef_alpha2-1) / inertia,
                    cfg.iros2018_nlsef_k1[axis] * cfg.iros2018_nlsef_eps**(cfg.iros2018_nlsef_alpha1-1) / inertia,
                ])
                self.assertLess(max(abs(1 + dt * feedback_poles)), 1.)
                ctrl.z1, ctrl.z2, ctrl.z3 = np.zeros((3, 3))
                angle, rate, disturbance = 0.12, -0.15, 0.8
                for t in np.arange(0, 12., dt):
                    torque = np.zeros(3)
                    torque[axis] = ctrl.I_v[axis] * np.sin(t)
                    ctrl.u_prev = torque
                    measured = self.zero.copy()
                    measured[axis] = wrap_angle(angle) if axis == 2 else angle
                    ctrl.update_eso(measured, dt)
                    angle += dt * rate
                    rate += dt * (disturbance + torque[axis] / ctrl.I_v[axis])
                np.testing.assert_allclose([ctrl.z1[axis], ctrl.z2[axis], ctrl.z3[axis]],
                                           [angle, rate, disturbance], atol=1e-4)

    def test_eso_uses_command_history_and_angle_measurement(self):
        omega = np.array([-0.3, 0.2, 0.4])
        _, _, first = self.step(self.hover, omega=omega)
        p, q, r = [0.4, 0.2, 0.3]
        inertia = self.ctrl.I_v
        F0 = -np.cross([p, q, r], inertia * [p, q, r]) / inertia
        dt = 1. / self.cfg.control_rate_hz
        np.testing.assert_allclose(first["eso_z2"], [p, q, r] + dt * F0)
        self.cfg.delta_max = 0.00001
        _, _, second = self.step(self.hover, np.ones(3), omega=omega * 100)
        self.assertTrue(second["alloc_info"]["flap_saturated"])
        self.assertLess(np.linalg.norm(second["m_act"]), np.linalg.norm(second["m_d"]))
        u = R_V_TO_B.T @ second["m_act"]
        np.testing.assert_array_equal(self.ctrl.u_prev, u)
        z2 = second["eso_z2"]
        F0 = -np.cross(z2, inertia * z2) / inertia
        e = second["eso_z1"] - second["euler_v"]
        expected = z2 + dt * (second["eso_z3"] + F0 + u / inertia - self.cfg.iros2018_eso_beta2
                              * fal(e, self.cfg.iros2018_eso_alpha1, self.cfg.iros2018_eso_eps))
        _, _, third = self.step(self.hover, omega=-omega * 100)
        np.testing.assert_allclose(third["eso_z2"], expected)

    def test_linear_mixing_against_plant(self):
        cfg, ctrl = self.cfg, self.ctrl
        aero = Aerodynamics(cfg)
        for thrust in (3., cfg.mass * cfg.g, 10.):
            motors, flaps, _ = ctrl.allocate_controls(thrust, self.zero)
            trim = aero.compute_forces_and_moments(self.zero, *motors, *flaps)[1]
            np.testing.assert_array_equal(flaps, [0, 0])
            for axis, u in enumerate(0.06 * np.eye(3)):
                motors, flaps, info = ctrl.allocate_controls(thrust, u)
                np.testing.assert_allclose(info["T_act"], cfg.c_T * motors**2)
                self.assertAlmostEqual(info["T_d_act"], thrust)
                self.assertFalse(info["flap_saturated"] or info["motor_saturated"])
                moment = aero.compute_forces_and_moments(self.zero, *motors, *flaps)[1]
                # Simplified mixer omits c_DT=0.0264 slipstream axial loss (~2.9% yaw gap).
                realized = R_V_TO_B.T @ (moment - trim)
                np.testing.assert_allclose(realized[axis], u[axis], rtol=0.035)
                self.assertAlmostEqual(info["T_act"][0] - info["T_act"][1], u[0] / cfg.l_Ty)
        motors, flaps, info = ctrl.allocate_controls(0., np.array([100., 100., 0.]))
        np.testing.assert_allclose(motors, [cfg.omega_max, cfg.omega_min])
        np.testing.assert_array_equal(flaps, [-cfg.delta_max, -cfg.delta_max])
        self.assertTrue(info["motor_saturated"] and info["flap_saturated"])


class AttitudeMeasurementTests(unittest.TestCase):
    def test_validation(self):
        for name, invalid in (
            ("sensor_att_noise_std", (-0.01, np.nan, np.inf, -np.inf)),
            ("sensor_att_noise_cutoff_hz", (0, -1, np.nan, np.inf, -np.inf)),
        ):
            for value in invalid:
                with self.subTest(name=name, value=value):
                    cfg = TailsitterConfig()
                    setattr(cfg, name, value)
                    with self.assertRaisesRegex(ValueError, name):
                        main("hover", config=cfg, duration=0.002, show_plot=False)

    def test_zero_std_preserves_all_logs(self):
        cfg = TailsitterConfig()
        self.assertEqual(cfg.sensor_att_noise_std, 0.0)
        self.assertIsNone(cfg.sensor_att_noise_cutoff_hz)
        cfg.sensor_vel_noise_std = 0.02
        cfg.sensor_acc_noise_std = 0.15
        with TemporaryDirectory() as folder:
            path = Path(folder) / "run.npz"
            main("hover", config=cfg, duration=0.04, log_path=path, show_plot=False)
            with np.load(path) as log:
                baseline = dict(log)
            self.assertNotIn("measured_attitude_error", baseline)
            cfg.sensor_att_noise_cutoff_hz = 25.0
            main("hover", config=cfg, duration=0.04, log_path=path, show_plot=False)
            with np.load(path) as log:
                self.assertEqual(set(log), set(baseline))
                for key in baseline:
                    np.testing.assert_array_equal(log[key], baseline[key], err_msg=key)

    def test_noise_statistics_and_independent_streams(self):
        cfg = stress_settings("S1_vib_noise")
        seed = 79
        with TemporaryDirectory() as folder:
            path = Path(folder) / "run.npz"
            for std, cutoff in ((0.0, None), (0.01, None), (0.01, 25.0)):
                with self.subTest(std=std, cutoff=cutoff):
                    cfg.sensor_att_noise_std = std
                    cfg.sensor_att_noise_cutoff_hz = cutoff
                    main("hover", config=cfg, seed=seed, duration=3.0,
                         log_path=path, show_plot=False)
                    with np.load(path) as log:
                        n = len(log["time"])
                        self.assertEqual(n, 1501)
                        # 加速度真值随闭环响应改变，测量的加性噪声逐样本重放。
                        draws = np.random.default_rng(seed).normal(size=(n, 4, 3))
                        expected = log["acceleration"] + cfg.sensor_acc_noise_std * draws[:, 3]
                        np.testing.assert_array_equal(log["measured_acceleration"], expected)
                        if std == 0:
                            continue
                        errors = log["measured_attitude_error"]
                        self.assertEqual(errors.shape, (n, 3))
                        alpha = 0 if cutoff is None else np.exp(-2*np.pi*cutoff / cfg.control_rate_hz)
                        np.testing.assert_allclose(errors.std(axis=0), std, rtol=0.12)
                        for axis in errors.T:
                            self.assertAlmostEqual(np.corrcoef(axis[:-1], axis[1:])[0, 1],
                                                   alpha, delta=0.08)
                        rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
                        np.testing.assert_array_equal(errors[0], std * rng.normal(size=3))

    def test_body_rotation_and_plant_truth_through_early_exit(self):
        cfg = TailsitterConfig()
        cfg.sensor_att_noise_std = 0.01
        state = np.zeros(13)
        state[2] = -10
        state[6:10] = -np.roll(Rotation.from_rotvec([0.4, 0.2, 0.1]).as_quat(), 1)
        invalid = np.full(13, np.nan)
        for cutoff in (None, 25.0):
            cfg.sensor_att_noise_cutoff_hz = cutoff
            with self.subTest(cutoff=cutoff), TemporaryDirectory() as folder, patch(
                "main_sim.rk4_step", side_effect=[state.copy(), invalid.copy()]
            ), patch.object(WindPlant, "loads", autospec=True, side_effect=WindPlant.loads) as loads, patch.object(
                CascadedADRCController, "step", autospec=True, side_effect=CascadedADRCController.step
            ) as control:
                path = Path(folder) / "run.npz"
                result = main("hover", controller="adrc", wind="composite", config=cfg,
                              duration=0.04, log_path=path, show_plot=False)
                self.assertFalse(result["finite"])
                with np.load(path) as log:
                    np.testing.assert_array_equal(log["time"], [0, 1/cfg.control_rate_hz])
                    errors = log["measured_attitude_error"]
                    self.assertEqual(errors.shape, (2, 3))
                    np.testing.assert_array_equal(loads.call_args.args[2], state)
                    for i, (plant_call, ctrl_call) in enumerate(zip(loads.call_args_list, control.call_args_list)):
                        q_true = plant_call.args[2][6:10]
                        true_rot = Rotation.from_quat(np.roll(q_true, -1))
                        np.testing.assert_allclose(plant_call.args[3], true_rot.as_matrix(), atol=1e-14)
                        q_meas = ctrl_call.args[3]
                        measured_rot = Rotation.from_quat(np.roll(q_meas, -1))
                        np.testing.assert_allclose((true_rot.inv() * measured_rot).as_rotvec(),
                                                   errors[i], atol=1e-14)
                        self.assertGreater(np.dot(q_true, q_meas), 0)
                        np.testing.assert_allclose(log["euler_deg"][i], np.rad2deg(zxy_euler_from_quaternion(q_true)))
                        tilt = np.rad2deg(np.arccos(np.clip(-true_rot.as_matrix()[2, 0], -1, 1)))
                        self.assertAlmostEqual(log["tilt_deg"][i], tilt, places=5)

    def test_closed_loop_vibration_hover(self):
        cfg = stress_settings("S1_vib_noise")
        with TemporaryDirectory() as folder:
            path = Path(folder) / "hover.npz"
            for controller in ("adrc", "iros2018", "pid", "indi"):
                with self.subTest(controller=controller):
                    result = main("hover", controller=controller, wind="composite", config=cfg,
                                  duration=5.0, log_path=path, show_plot=False)
                    self.assertTrue(result["finite"])
                    with np.load(path) as log:
                        # 包含完整 3–5 s 阵风，同时检查水平漂移和真实倾角。
                        xy = (log["position"] - log["position_ref"])[:, :2]
                        self.assertLess(np.linalg.norm(xy, axis=1).max(), 0.7)
                        self.assertLess(log["tilt_deg"].max(), 80.0)
                        self.assertEqual(log["time"][-1], 5.0)
                        self.assertEqual(log["measured_attitude_error"].shape, (len(log["time"]), 3))


class FlightTests(unittest.TestCase):
    """验证悬停抗扰、传感器噪声与过渡飞行回归。"""

    def test_iros2018_hover_at_both_sample_rates(self):
        cases = [("hover", wind) for wind in
                 ("none", "const_normal", "const_span", "gust_1cos", "composite")]
        cases.append(("hover-step", "none"))
        with TemporaryDirectory() as folder:
            path = Path(folder) / "flight.npz"
            for rate in (125, 500):
                for trajectory, wind in cases:
                    with self.subTest(rate=rate, trajectory=trajectory, wind=wind):
                        cfg = default_wind_settings(wind)
                        cfg.control_rate_hz = rate
                        result = main(trajectory, controller="iros2018", wind=wind, config=cfg,
                                      show_plot=False, log_path=path)
                        self.assertTrue(result["finite"])
                        with np.load(path) as log:
                            self.assertEqual(log["time"][-1], 15.)
                            for key in ("eso_z1", "eso_z2", "eso_z3", "td_y1", "td_y2"):
                                self.assertTrue(np.isfinite(log[key]).all(), key)
                            error = np.linalg.norm(log["position"] - log["position_ref"], axis=1)
                            if (trajectory, wind) == ("hover", "none"):
                                xy = (log["position"] - log["position_ref"])[:, :2]
                                self.assertLess(np.linalg.norm(xy, axis=1).max(), 0.02)
                                flap_rate = rate * np.diff(log["flap_deg"], axis=0)
                                self.assertLess(np.sqrt(np.mean(flap_rate**2)), 5.)
                            self.assertLess(error.max(), 1.5)
                            self.assertLess(result["rms_position_error"], 0.45)
                            self.assertLess(log["tilt_deg"].max(), 65.)
                            if wind != "composite":
                                self.assertLess(error[-rate:].max(), 0.06)
                                rates = np.linalg.norm(log["angular_velocity"][-rate:], axis=1)
                                self.assertLess(rates.max(), 0.12)
                                flap_rate = rate * np.diff(log["flap_deg"][-rate:], axis=0)
                                self.assertLess(np.sqrt(np.mean(flap_rate**2)), 8.)

    def test_iros2018_cold_start_acquires_pitch_trim(self):
        cfg = default_wind_settings("none")
        reset = IROS2018ADRCController.reset

        def cold_reset(ctrl, pos, vel, omega, **trim):
            reset(ctrl, pos, vel, omega)

        with TemporaryDirectory() as folder, patch.object(IROS2018ADRCController, "reset", cold_reset):
            path = Path(folder) / "cold.npz"
            result = main("hover", controller="iros2018", wind="none", config=cfg,
                          show_plot=False, log_path=path)
            self.assertTrue(result["finite"])
            with np.load(path) as log:
                self.assertEqual(log["time"][-1], 15.)
                settled = log["time"] >= 14.
                pitch_est = log["eso_z3"][:, 1] * cfg.inertia_matrix[1][1]
                self.assertEqual(pitch_est[0], 0.)
                thrust = cfg.c_T * np.sum(log["rotor_speed"][settled]**2, axis=1)
                np.testing.assert_allclose(pitch_est[settled], cfg.c_mu_T * thrust, rtol=0.02)
                np.testing.assert_allclose(
                    np.deg2rad(log["flap_deg"][settled]),
                    _hover_trim_flap_deflection(cfg),
                    atol=0.002,
                )
                error = log["position"][settled] - log["position_ref"][settled]
                self.assertLess(np.linalg.norm(error, axis=1).max(), 0.02)
                self.assertLess(np.linalg.norm(log["angular_velocity"][settled], axis=1).max(), 0.05)

    def test_plant_lag_validation_and_isolation(self):
        """拒绝非正或非有限的时间常数，控制端只接收名义值。"""
        for name in ("plant_motor_time_constant", "plant_servo_time_constant"):
            for value in (0, -0.01, np.nan, np.inf):
                with self.subTest(name=name, value=value):
                    cfg = TailsitterConfig()
                    setattr(cfg, name, value)
                    with self.assertRaisesRegex(ValueError, name):
                        main("hover", config=cfg, duration=0.002, show_plot=False)

        cfg = stress_settings("S3_lag_mismatch")
        with TemporaryDirectory() as folder, patch(
            "main_sim.CascadedADRCController", wraps=CascadedADRCController
        ) as constructor:
            main("hover", controller="adrc", config=cfg, duration=0.002,
                 log_path=Path(folder) / "run.npz", show_plot=False)
        nominal = constructor.call_args.args[0]
        self.assertFalse(hasattr(nominal, "plant_motor_time_constant"))
        self.assertFalse(hasattr(nominal, "plant_servo_time_constant"))
        self.assertEqual(nominal.motor_time_constant, 0.04)
        self.assertEqual(nominal.servo_time_constant, 0.03)

    def test_indi_actuator_filter_inputs(self):
        """检查低通输入来源以及带载时两种反馈产生的闭环差异。"""
        cfg = stress_settings("S3_lag_mismatch")
        positions = []
        with TemporaryDirectory() as folder:
            path = Path(folder) / "run.npz"
            for estimate in (False, True):
                cfg.indi_use_actuator_model = estimate
                filters = {}

                def record_filter(*args, **kwargs):
                    filt = SecondOrderButterworthFilter(*args, **kwargs)
                    if kwargs["channels"] == 2 and kwargs["filter_type"] == "lowpass":
                        initial = kwargs["initial_value"].copy()
                        key = "rotor_speed" if initial[0] > 0 else "flap_deg"
                        filt = Mock(wraps=filt)
                        filters[key] = (initial, filt)
                    return filt

                with patch("main_sim.SecondOrderButterworthFilter", record_filter):
                    result = main("hover", controller="indi", config=cfg,
                                  wind="composite", duration=0.3,
                                  log_path=path, show_plot=False)
                self.assertTrue(result["finite"])
                self.assertEqual(set(filters), {"rotor_speed", "flap_deg"})
                with np.load(path) as log:
                    positions.append(log["position"])
                    for key, (initial, filt) in filters.items():
                        actual = log[key]
                        tau = cfg.motor_time_constant
                        loaded = cfg.plant_motor_time_constant
                        if key == "flap_deg":
                            actual = np.deg2rad(actual)
                            tau = cfg.servo_time_constant
                            loaded = cfg.plant_servo_time_constant
                        samples = np.array([
                            call.args[0] for call in filt.update.call_args_list
                        ])
                        if estimate:
                            # 首步同配平、同指令，两个增量之比仅由时间常数决定。
                            dt = 1 / cfg.control_rate_hz
                            ratio = np.expm1(-dt / tau) / np.expm1(-dt / loaded)
                            expected = initial + ratio * (actual[0] - initial)
                            np.testing.assert_allclose(samples[0], expected)
                            self.assertFalse(np.allclose(samples, actual))
                        else:
                            np.testing.assert_allclose(samples, actual)
        self.assertFalse(np.array_equal(*positions))

    def test_harsh_outdoor_adrc(self):
        """在完整强扰动工况下检查位置误差、倾角与仿真时长。"""
        with TemporaryDirectory() as folder:
            path = Path(folder) / "run.npz"
            result = main(
                "hover", controller="adrc", wind="composite",
                config=stress_settings("S4_harsh_outdoor"), duration=15.0,
                log_path=path, show_plot=False,
            )
            self.assertTrue(result["finite"])
            self.assertLess(result["rms_position_error"], 0.5)
            with np.load(path) as log:
                self.assertLess(log["tilt_deg"].max(), 60.0)
                self.assertEqual(log["time"][-1], 15.0)

    def test_invalid_rk4_state_stops_simulation(self):
        """首步出现非有限状态或越界位置时仍返回一致的日志和失败标志。"""
        with TemporaryDirectory() as folder:
            path = Path(folder) / "run.npz"
            for index, value in ((6, np.nan), (2, 10001.0)):
                state = np.zeros(13)
                state[index] = value
                with self.subTest(index=index), patch(
                    "main_sim.rk4_step", return_value=state
                ) as integrator:
                    result = main("hover", duration=0.02, show_plot=False,
                                  log_path=path)
                    self.assertFalse(result["finite"])
                    integrator.assert_called_once()
                    with np.load(path) as log:
                        np.testing.assert_array_equal(log["time"], [0.0])
                        self.assertEqual(len(log["tilt_deg"]), 1)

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
        self.assertAlmostEqual(result["rms_position_error"], 0.154, places=3)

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


class ModelMismatchTests(unittest.TestCase):
    """验证模型失配参数校验、隔离、回程间隙、传输延迟与 LESO 平衡跟踪。"""

    def test_plant_mismatch_validation_and_stripping(self):
        """非法 plant_* 参数应触发 ValueError，且控制端不保留任何 plant_* 属性。"""
        base = TailsitterConfig()
        a = base.alpha_0
        alpha_to_body = np.array(
            [[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]]
        )
        for attr, bad_values in (
            ("plant_mass_scale", (0.0, -1.0, True, np.nan)),
            ("plant_inertia_scale", ([1.0, 0.0, 1.0], [1.0, 2.0], True, -0.5)),
            (
                "plant_inertia_matrix",
                (
                    np.array([[0.02, 0.001, 0.0], [0.0, 0.01, 0.0], [0.0, 0.0, 0.03]]),
                    np.diag([0.02, -0.01, 0.03]),
                    np.eye(2),
                ),
            ),
        ):
            for val in bad_values:
                cfg = deepcopy(base)
                setattr(cfg, attr, val)
                with self.subTest(attr=attr, val=val):
                    with self.assertRaises(ValueError):
                        resolve_plant_inertia_and_mass(base, cfg)

        for attr, bad_values in (
            ("plant_flap_hysteresis_rad", (-0.01, [0.01, -0.01])),
            ("plant_servo_rate_max", (0.0, -1.0, False, [5.0, 0.0])),
            ("plant_actuator_delay_steps", (-1, 1.5, True)),
            ("plant_flap_bias_rad", ([0.1, 0.2, 0.3], np.nan)),
        ):
            for val in bad_values:
                cfg = deepcopy(base)
                setattr(cfg, attr, val)
                with self.subTest(attr=attr, val=val):
                    with self.assertRaises(ValueError):
                        resolve_plant_actuator_params(base, cfg)

        for attr, bad_values in (
            ("plant_c_T_scale", ([1.0, 0.0], [1.0, 1.0, 1.0], True)),
            ("plant_c_DT", (-0.01, 1.0, np.nan)),
            ("plant_c_LT_scale", (0.0, -0.5)),
            ("plant_c_LV_scale", (0.0, False)),
            ("plant_c_mu_T", (np.inf,)),
        ):
            for val in bad_values:
                cfg = deepcopy(base)
                setattr(cfg, attr, val)
                with self.subTest(attr=attr, val=val):
                    with self.assertRaises(ValueError):
                        WindPlant(base, cfg, wind_profile("none"), alpha_to_body)

        seen_attrs = []
        orig_cls = CascadedADRCController

        def spy_ctrl(cfg):
            seen_attrs.append([k for k in vars(cfg) if k.startswith("plant_")])
            return orig_cls(cfg)

        cfg = TailsitterConfig()
        cfg.control_rate_hz = 125
        cfg.plant_mass_scale = 1.1
        cfg.plant_inertia_scale = [0.9, 1.1, 1.0]
        cfg.plant_c_T_scale = [0.95, 0.92]
        cfg.plant_flap_bias_rad = np.deg2rad([1.0, -1.0])
        cfg.plant_flap_hysteresis_rad = np.deg2rad([0.5, 0.5])
        cfg.plant_actuator_delay_steps = 1
        with TemporaryDirectory() as folder, patch(
            "main_sim.CascadedADRCController", side_effect=spy_ctrl
        ):
            res = main(
                "hover",
                controller="adrc",
                wind="none",
                config=cfg,
                duration=0.05,
                log_path=Path(folder) / "strip.npz",
                show_plot=False,
            )
        self.assertTrue(res["finite"])
        self.assertEqual(seen_attrs, [[]])

    def test_hysteresis_bias_and_asymmetric_thrust_loads(self):
        """验证舵面回程间隙、零位偏置及非对称推力仅作用于 actual 气动载荷。"""
        cfg = TailsitterConfig()
        settings = TailsitterConfig()
        settings.plant_c_T_scale = [0.81, 1.21]
        settings.plant_flap_bias_rad = np.array([0.02, -0.03])
        settings.plant_flap_hysteresis_rad = np.array([0.04, 0.02])
        a = cfg.alpha_0
        alpha_to_body = np.array(
            [[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]]
        )
        rot = Rotation.from_euler("y", 90, degrees=True)
        R = rot.as_matrix()
        state = np.r_[np.zeros(6), np.roll(rot.as_quat(), 1), np.zeros(3)]
        motors = np.array([1200.0, 1100.0])
        plant = WindPlant(cfg, settings, wind_profile("none"), alpha_to_body)
        expected_rotors = motors * np.array([0.9, 1.1])

        sweep = [
            (np.array([0.00, 0.00]), np.array([0.00, 0.00])),
            (np.array([0.05, -0.04]), np.array([0.03, -0.03])),
            (np.array([0.03, -0.025]), np.array([0.03, -0.03])),
            (np.array([0.00, 0.00]), np.array([0.02, -0.01])),
        ]
        for flaps_cmd, expected_hinge in sweep:
            force, moment, _side, extra, diag = plant.loads(
                0.0, state, R, motors, flaps_cmd
            )
            eff_flaps = expected_hinge + settings.plant_flap_bias_rad
            exp_f, exp_m, _ = plant.actual.compute_forces_and_moments(
                np.zeros(3), *expected_rotors, *eff_flaps
            )
            _, nom_m, _ = plant.nominal.compute_forces_and_moments(
                np.zeros(3), *motors, *flaps_cmd
            )
            np.testing.assert_allclose(force, exp_f, atol=1e-12)
            np.testing.assert_allclose(moment, exp_m, atol=1e-12)
            np.testing.assert_allclose(diag["m_wind_ext_b"], exp_m + extra - nom_m, atol=1e-12)

    def test_pure_actuator_delay_isolated_from_indi_estimator(self):
        """纯传输延迟应仅延迟物理被控对象指令，不延迟 INDI 名义执行器估计器。"""
        from trajectory.test import HoverStepTrajectory

        cfg = TailsitterConfig()
        cfg.control_rate_hz = 125
        cfg.indi_use_actuator_model = True
        cfg.plant_actuator_delay_steps = 3
        calls = []

        def spy_advance(rotors, flaps, omega_cmd, delta_cmd, gains, dt, c, servo_rate_max=None):
            calls.append((omega_cmd.copy(), delta_cmd.copy(), servo_rate_max))
            return _advance_actuators(
                rotors, flaps, omega_cmd, delta_cmd, gains, dt, c, servo_rate_max=servo_rate_max
            )

        with TemporaryDirectory() as folder, patch(
            "main_sim._advance_actuators", side_effect=spy_advance
        ), patch(
            "main_sim.HoverStepTrajectory",
            lambda: HoverStepTrajectory(step=(1.0, 0.0, 0.0), step_time=0.016),
        ):
            res = main(
                "hover-step",
                controller="indi",
                wind="none",
                config=cfg,
                duration=0.08,
                log_path=Path(folder) / "delay.npz",
                show_plot=False,
            )
        self.assertTrue(res["finite"])
        # 每步调用两次：先物理被控对象，后 INDI 名义估计器。
        plant_cmds = calls[0::2]
        est_cmds = calls[1::2]
        self.assertGreaterEqual(len(plant_cmds), 8)
        init_omega, init_delta = plant_cmds[0][0], plant_cmds[0][1]
        for k in range(3):
            np.testing.assert_allclose(plant_cmds[k][0], init_omega, atol=1e-12)
            np.testing.assert_allclose(plant_cmds[k][1], init_delta, atol=1e-12)
        for k in range(3, len(plant_cmds)):
            np.testing.assert_allclose(plant_cmds[k][0], est_cmds[k - 3][0], atol=1e-12)
            np.testing.assert_allclose(plant_cmds[k][1], est_cmds[k - 3][1], atol=1e-12)
        # 阶跃发生于 k=2：估计器立即响应新舵偏，物理被控对象延迟 3 步才收到。
        self.assertGreater(np.linalg.norm(est_cmds[2][1] - init_delta), 1e-3)
        np.testing.assert_allclose(plant_cmds[2][1], init_delta, atol=1e-12)
        np.testing.assert_allclose(plant_cmds[4][1], init_delta, atol=1e-12)
        np.testing.assert_allclose(plant_cmds[5][1], est_cmds[2][1], atol=1e-12)

    def test_calm_mismatch_adrc_leso_equilibrium(self):
        """静风复合静态失配下，ADRC LESO 应收敛到含惯量失配的真实总扰动。"""
        cfg = TailsitterConfig()
        cfg.control_rate_hz = 125
        cfg.plant_mass_scale = 1.15
        cfg.plant_inertia_scale = [0.75, 1.30, 0.85]
        cfg.plant_c_T_scale = [0.90, 0.86]
        cfg.plant_c_mu_T = 0.006
        cfg.plant_flap_bias_rad = np.deg2rad([1.2, -1.6])
        with TemporaryDirectory() as folder:
            path = Path(folder) / "calm_mismatch.npz"
            res = main(
                "hover",
                controller="adrc",
                wind="none",
                config=cfg,
                duration=10.0,
                log_path=path,
                show_plot=False,
            )
            self.assertTrue(res["finite"])
            with np.load(path) as log:
                tail = log["time"] >= 9.0
                pos_err = np.linalg.norm(
                    log["position"][tail] - log["position_ref"][tail], axis=1
                )
                d_acc_err = np.linalg.norm(
                    log["d_acc_est"][-1] - log["d_acc_true"][-1]
                )
                d_mom_err = np.linalg.norm(
                    log["d_moment_est"][-1] - log["d_moment_true"][-1]
                )
                self.assertLess(pos_err.max(), 0.002)
                self.assertLess(d_acc_err, 1e-3)
                self.assertLess(d_mom_err, 1e-3)


class HardwareLimitsTests(unittest.TestCase):
    """验证实机硬件约束参数校验、50 Hz 舵机锁存、混合 INDI 及多速率外环分频。"""

    def test_hardware_params_validation_and_preset(self):
        """非法硬件约束与多速率参数应抛 ValueError；预设配置应向控制器剥离 plant_*。"""
        base = TailsitterConfig()
        for attr, bad_values in (
            ("plant_omega_min", (-1.0, False, np.nan)),
            ("plant_omega_max", (0.0, -10.0, True)),
            ("plant_dshot_steps", (1, 0, 2000.5, True)),
            ("plant_servo_pwm_hz", (0.0, -50.0, False)),
            ("plant_motor_delay_s", (-0.001, np.inf)),
            ("plant_erpm_round_robin_channels", (0, -2, 1.5, True)),
            ("plant_erpm_noise_std", (-1.0, np.nan)),
        ):
            for val in bad_values:
                cfg = deepcopy(base)
                setattr(cfg, attr, val)
                with self.subTest(attr=attr, val=val):
                    with self.assertRaises(ValueError):
                        resolve_plant_hardware_params(base, cfg)
        cfg_bad_range = deepcopy(base)
        cfg_bad_range.plant_omega_min = 1200.0
        cfg_bad_range.plant_omega_max = 1200.0
        with self.assertRaises(ValueError):
            resolve_plant_hardware_params(base, cfg_bad_range)

        from controller.hover_common import validate_outer_divider

        for bad_div in (0, -1, 2.5, True):
            cfg = deepcopy(base)
            cfg.outer_loop_divider = bad_div
            with self.assertRaises(ValueError):
                validate_outer_divider(cfg)

        cfg_bad_flag = deepcopy(base)
        cfg_bad_flag.indi_use_flap_model = 1
        with TemporaryDirectory() as folder:
            with self.assertRaises(ValueError):
                main(
                    "hover",
                    controller="indi",
                    config=cfg_bad_flag,
                    duration=0.02,
                    log_path=Path(folder) / "bad.npz",
                    show_plot=False,
                )

        seen_attrs = []
        orig_cls = CascadedADRCController

        def spy_ctrl(cfg):
            seen_attrs.append([k for k in vars(cfg) if k.startswith("plant_")])
            return orig_cls(cfg)

        preset = hardware_preset_settings("composite")
        preset.control_rate_hz = 250.0
        with TemporaryDirectory() as folder, patch(
            "main_sim.CascadedADRCController", side_effect=spy_ctrl
        ):
            res = main(
                "hover",
                controller="adrc",
                wind="composite",
                config=preset,
                duration=0.04,
                log_path=Path(folder) / "preset.npz",
                show_plot=False,
            )
        self.assertTrue(res["finite"])
        self.assertEqual(seen_attrs, [[]])

    def test_servo_50hz_pwm_latch_and_dshot_bounds(self):
        """500 Hz 控制下，50 Hz PWM 舵机指令应在 20 ms 帧内保持锁存，电机不越界。"""
        from trajectory.test import HoverStepTrajectory

        cfg = TailsitterConfig()
        cfg.control_rate_hz = 500.0
        cfg.plant_servo_pwm_hz = 50.0
        cfg.plant_servo_delay_s = 0.0
        cfg.plant_omega_min = 236.0
        cfg.plant_omega_max = 1685.0
        captured_delta_cmds = []

        def spy_advance(
            rotors, flaps, omega_cmd, delta_cmd, gains, dt, c,
            servo_rate_max=None, omega_min=None, omega_max=None,
        ):
            captured_delta_cmds.append(delta_cmd.copy())
            return _advance_actuators(
                rotors, flaps, omega_cmd, delta_cmd, gains, dt, c,
                servo_rate_max=servo_rate_max, omega_min=omega_min, omega_max=omega_max,
            )

        with TemporaryDirectory() as folder, patch(
            "main_sim._advance_actuators", side_effect=spy_advance
        ), patch(
            "main_sim.HoverStepTrajectory",
            lambda: HoverStepTrajectory(step=(1.0, 0.0, 0.0), step_time=0.004),
        ):
            path = Path(folder) / "pwm50.npz"
            res = main(
                "hover-step",
                controller="adrc",
                wind="none",
                config=cfg,
                duration=0.06,
                log_path=path,
                show_plot=False,
            )
            self.assertTrue(res["finite"])
            init_delta = captured_delta_cmds[0]
            # 500 Hz 下 k=0..9 对应 t=0.000..0.018 s（同一 50 Hz 帧），k=10 对应 t=0.020 s 刷新帧。
            for k in range(10):
                np.testing.assert_allclose(captured_delta_cmds[k], init_delta, atol=1e-12)
            self.assertGreater(np.linalg.norm(captured_delta_cmds[10] - init_delta), 1e-3)
            with np.load(path) as log:
                self.assertTrue(np.all(log["rotor_speed"] >= 236.0 - 1e-9))
                self.assertTrue(np.all(log["rotor_speed"] <= 1685.0 + 1e-9))

    def test_indi_hw_flap_model_and_erpm_round_robin(self):
        """无舵机反馈时，INDI 仅用名义舵角模型+轮询 eRPM 应在实机复合风下稳定悬停。"""
        cfg = hardware_preset_settings("composite", voltage_sag=False, erpm_round_robin=4)
        cfg.control_rate_hz = 400.0
        cfg.indi_use_flap_model = True
        cfg.indi_use_actuator_model = False
        with TemporaryDirectory() as folder:
            res = main(
                "hover",
                controller="indi",
                wind="composite",
                config=cfg,
                duration=4.0,
                seed=42,
                log_path=Path(folder) / "indi_hw.npz",
                show_plot=False,
            )
        self.assertTrue(res["finite"])
        self.assertLess(res["rms_position_error"], 0.30)

    def test_outer_loop_divider_multirate_hover(self):
        """250 Hz 内环 / 50 Hz 外环 (divider=5) 多速率悬停抗阵风应稳定收敛。"""
        for ctrl in ("adrc", "iros2018", "pid", "indi"):
            cfg = TailsitterConfig()
            cfg.control_rate_hz = 250.0
            cfg.outer_loop_divider = 5
            with self.subTest(controller=ctrl), TemporaryDirectory() as folder:
                res = main(
                    "hover",
                    controller=ctrl,
                    wind="gust_1cos",
                    config=cfg,
                    duration=8.0,
                    seed=42,
                    log_path=Path(folder) / f"mr_{ctrl}.npz",
                    show_plot=False,
                )
                self.assertTrue(res["finite"])
                self.assertLess(res["rms_position_error"], 0.35)


if __name__ == "__main__":
    unittest.main()
