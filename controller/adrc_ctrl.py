"""串级线性自抗扰悬停控制。扰动力矩的单位为 N m。"""

import numpy as np

from controller.hover_common import HoverController, gain, vector


def rk4(state, rhs, dt):
    """以秒为步长对状态导数函数作四阶龙格库塔积分，返回下一状态。"""
    k1 = rhs(state)
    k2 = rhs(state + 0.5 * dt * k1)
    k3 = rhs(state + 0.5 * dt * k2)
    k4 = rhs(state + dt * k3)
    return state + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


class CascadedADRCController(HoverController):
    """由 NED 平动测量和机体角速度估计加速度与力矩扰动。"""

    def __init__(self, config):
        super().__init__(config)
        self.pos_leso_order = config.adrc_pos_leso_order
        if self.pos_leso_order not in (2, 3):
            raise ValueError("adrc_pos_leso_order 必须为 2 或 3")
        self.wc = gain(config.adrc_pos_omega_c)
        self.wo = gain(config.adrc_pos_omega_o)
        self.wca = gain(config.adrc_att_omega_c)
        self.woa = gain(config.adrc_att_omega_o)
        self.reset(np.zeros(3), np.zeros(3), np.zeros(3))

    def reset(
        self, pos0, vel0, omega0, init_d_acc=(0, 0, 0), init_d_m=(0, 0, 0)
    ):
        """以 NED 初始位置、速度和机体角速度复位，配平扰动单位为 m/s² 和 N m。"""
        self.z_pos = vector(pos0).copy()
        states = (vector(vel0), vector(init_d_acc))
        if self.pos_leso_order == 3:
            states = (self.z_pos, *states)
        self.translation = np.array(states)
        self.rotation = np.array(list(map(vector, (omega0, init_d_m))))
        self.u_act = np.zeros(3)
        self.m_act = np.zeros(3)
        self._reset_outer_hold()

    def _velocity_dynamics(self, state, vel):
        """由速度残差和已分配推力对应的加速度计算二阶观测器导数。"""
        v, d = state
        e = vel - v
        return np.array([self.u_act + d + 2 * self.wo * e, self.wo**2 * e])

    def _position_dynamics(self, state, pos):
        """由位置残差计算三阶位置观测器导数。"""
        x, v, d = state
        e = pos - x
        return np.array(
            [
                v + 3 * self.wo * e,
                d + self.u_act + 3 * self.wo**2 * e,
                self.wo**3 * e,
            ]
        )

    def position_command(self, pos, vel, x_ref, v_ref, a_ref, dt):
        """由 NED 位置、速度和加速度参考计算补偿扰动后的加速度指令 (m/s²)。"""
        if self.pos_leso_order == 2:
            self.translation = rk4(
                self.translation, lambda s: self._velocity_dynamics(s, vel), dt
            )
            self.z_pos = pos.copy()
        else:
            self.translation = rk4(
                self.translation, lambda s: self._position_dynamics(s, pos), dt
            )
            self.z_pos = self.translation[0]
        v, d = self.translation[-2:]
        return (
            self.wc**2 * (x_ref - self.z_pos)
            + 2 * self.wc * (v_ref - v) + a_ref - d
        )

    def angular_command(self, error, rate_error, omega, gyro, dt):
        """由姿态与角速度误差、机体角速度 (rad/s) 及陀螺力矩 (N m) 计算角加速度与补偿力矩。"""

        def dynamics(state):
            rate, disturbance = state
            e = omega - rate
            return np.array(
                [
                    self.model.J_inv @ (self.m_act - gyro + disturbance)
                    + 2 * self.woa * e,
                    self.J @ (self.woa**2 * e),
                ]
            )

        self.rotation = rk4(self.rotation, dynamics, dt)
        return -(self.wca**2) * error - 2 * self.wca * rate_error, self.rotation[1]

    def finish_step(self, u, info):
        """返回 NED 位置、速度、扰动加速度及机体系扰动力矩观测值的独立快照。"""
        v, d = self.translation[-2:]
        return {
            "z_pos": self.z_pos.copy(),
            "z_vel": v.copy(),
            "d_acc_est": d.copy(),
            "d_moment_est": self.rotation[1].copy(),
        }
