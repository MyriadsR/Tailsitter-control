"""悬停控制器共用的测量接口、推力约束与 SO(3) 误差。"""

import numpy as np

from controller.actuator_ctrl import PriorityControlAllocator
from environment.dynamics import UAVDynamics


def vector(value, size=3):
    """校验给定长度的有限向量，返回浮点数组。"""
    array = np.asarray(value, dtype=float)
    if array.shape != (size,) or not np.isfinite(array).all():
        raise ValueError(f"需要长度为 {size} 的有限向量")
    return array


def gain(value):
    """将非负标量或三轴增益转换为三维浮点数组。"""
    array = np.asarray(value, dtype=float)
    array = vector(np.full(3, array) if array.ndim == 0 else array)
    if np.any(array < 0):
        raise ValueError("增益须非负")
    return array


def validate_outer_divider(cfg):
    """校验外环位置/速度相对内环控制周期的分频比 (>=1 正整数)。"""
    div = getattr(cfg, "outer_loop_divider", 1)
    if isinstance(div, (bool, np.bool_)) or not isinstance(div, (int, np.integer)):
        raise ValueError("outer_loop_divider 必须为正整数")
    if int(div) < 1:
        raise ValueError("outer_loop_divider 必须为正整数")
    return int(div)


def attitude_error(R, desired):
    """从当前与期望的机体到 NED 旋转矩阵计算三轴姿态误差。"""
    difference = desired.T @ R
    skew = (difference - difference.T) / 2
    return skew[[2, 0, 1], [1, 2, 0]]


class HoverController:
    """共用名义机体参数、NED 推力约束与机体系力矩分配的悬停控制基类。"""

    def __init__(self, config):
        self.cfg = config
        self.model = UAVDynamics(config.mass, config.inertia_matrix, config.g)
        self.J = self.model.J
        self.allocator = PriorityControlAllocator(config)
        self.gravity = np.array([0.0, 0.0, config.g])
        self.thrust_factor = np.cos(config.alpha_0 + config.alpha_T) * (1 - config.c_DT)
        if not (
            self.thrust_factor > 0
            and config.f_z_up_min > 0
            and 0 < config.tilt_max_deg < 90
        ):
            raise ValueError("悬停力约束无效")
        self.outer_divider = validate_outer_divider(config)
        self._reset_outer_hold()

    def _reset_outer_hold(self):
        self._outer_tick = 0
        self._u_hold = None
        self._desired_hold = None
        self._thrust_hold = 0.0
        self._u_lim_hold = None
        self._u_act_accum = np.zeros(3)
        self._u_act_count = 0

    def force_mapping(self, u, psi):
        """将 NED 加速度 (m/s²) 和航向 (rad) 映射为姿态矩阵、推力 (N) 与限幅加速度。"""
        cfg = self.cfg
        force = cfg.mass * (u - self.gravity)
        force[2] = min(force[2], -cfg.f_z_up_min)
        limit = -force[2] * np.tan(np.deg2rad(cfg.tilt_max_deg))
        horizontal = np.linalg.norm(force[:2])
        if horizontal > limit:
            force[:2] *= limit / horizontal
        norm = np.linalg.norm(force)
        nose = force / norm
        wing = np.cross([np.cos(psi), np.sin(psi), 0], nose)
        if np.linalg.norm(wing) < 1e-10:
            wing = np.cross(np.eye(3)[np.argmin(abs(nose))], nose)
        wing /= np.linalg.norm(wing)
        desired = np.column_stack((nose, wing, np.cross(nose, wing)))
        return desired, norm / self.thrust_factor, force / cfg.mass + self.gravity

    def step(
        self,
        pos,
        vel,
        quat,
        omega,
        x_ref,
        v_ref,
        a_ref,
        psi_ref=0.0,
        dt=None,
        omega_d=None,
        omega_dot_d=(0, 0, 0),
    ):
        """用 NED 位置、速度和加速度参考及机体状态计算转速 (rad/s)、舵角 (rad) 和诊断量。

        四元数按 wxyz 排列，航向单位为 rad，dt 单位为秒。
        参考角速度 (rad/s) 与角加速度 (rad/s²) 默认均为零。
        """
        dt = 1 / self.cfg.control_rate_hz if dt is None else dt
        if not np.isfinite([dt, psi_ref]).all() or dt <= 0:
            raise ValueError("无效的步长或航向")
        pos, vel, omega, x_ref, v_ref, a_ref = map(
            vector, (pos, vel, omega, x_ref, v_ref, a_ref)
        )
        quat = vector(quat, 4)
        if np.linalg.norm(quat) < 1e-12:
            raise ValueError("四元数范数为零")
        R = self.model._quat_to_rot_matrix(quat)
        if self.outer_divider == 1:
            is_outer = True
            u = self.position_command(pos, vel, x_ref, v_ref, a_ref, dt)
            desired, thrust, u_limited = self.force_mapping(u, psi_ref)
        else:
            is_outer = (self._outer_tick % self.outer_divider == 0) or (
                self._u_hold is None
            )
            if is_outer:
                dt_outer = dt if self._outer_tick == 0 else self.outer_divider * dt
                if self._u_act_count > 0:
                    self.u_act = self._u_act_accum / self._u_act_count
                    self._u_act_accum = np.zeros(3)
                    self._u_act_count = 0
                u = self.position_command(pos, vel, x_ref, v_ref, a_ref, dt_outer)
                desired, thrust, u_limited = self.force_mapping(u, psi_ref)
                self._u_hold = u
                self._desired_hold = desired
                self._thrust_hold = thrust
                self._u_lim_hold = u_limited
            else:
                u = self._u_hold
                desired = self._desired_hold
                thrust = self._thrust_hold
                u_limited = self._u_lim_hold
        error = attitude_error(R, desired)
        omega_d = np.zeros(3) if omega_d is None else vector(omega_d)
        rate_error = omega - R.T @ desired @ omega_d
        gyro = np.cross(omega, self.J @ omega)
        angular_acc, disturbance = self.angular_command(
            error, rate_error, omega, gyro, dt
        )
        angular_acc += vector(omega_dot_d)
        moment = self.J @ angular_acc + gyro - disturbance
        motors, flaps, self.m_act, info = self.allocator.allocate_controls(
            thrust, moment, R.T @ vel
        )
        info["u_limited"] = u_limited
        info["outer_updated"] = is_outer
        diagnostics = self.finish_step(u, info)
        # 观测器以当前实测姿态投影分配推力，避免把内环跟踪滞后当作外扰。
        self.u_act = (
            self.gravity
            + R[:, 0] * info["T_d_act"] * self.thrust_factor / self.cfg.mass
        )
        if self.outer_divider > 1:
            self._u_act_accum += self.u_act
            self._u_act_count += 1
            self._outer_tick += 1
        diagnostics.update(
            R_d=desired,
            T_d=thrust,
            m_d=moment,
            m_act=self.m_act.copy(),
            u_act=self.u_act.copy(),
            alloc_info=info,
            omega_ref=omega_d.copy(),
            omega_dot_c=angular_acc,
        )
        return motors, flaps, diagnostics
