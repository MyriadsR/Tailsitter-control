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
    """以 NED 位置与机体角速度更新串级 LESO，补偿加速度和力矩扰动。"""

    def __init__(self, config):
        super().__init__(config)
        self.wc = gain(config.adrc_pos_omega_c)
        self.wo = gain(config.adrc_pos_omega_o)
        self.wca = gain(config.adrc_att_omega_c)
        self.woa = gain(config.adrc_att_omega_o)
        self.reset(np.zeros(3), np.zeros(3), np.zeros(3))

    def reset(self, pos0, vel0, omega0, init_d_acc=(0, 0, 0), init_d_m=(0, 0, 0)):
        """以 NED 初始位置、速度和机体角速度复位，配平扰动单位为 m/s² 和 N m。"""
        self.translation = np.array(list(map(vector, (pos0, vel0, init_d_acc))))
        self.rotation = np.array(list(map(vector, (omega0, init_d_m))))
        self.u_act = np.zeros(3)
        self.m_act = np.zeros(3)

    def position_command(self, pos, vel, x_ref, v_ref, a_ref, dt):
        """根据 NED 位置 (m)、速度 (m/s) 及参考量计算本步加速度指令 (m/s²)，dt 单位为秒。"""

        def dynamics(state):
            x, v, d = state
            e = pos - x
            return np.array(
                [
                    v + 3 * self.wo * e,
                    d + self.u_act + 3 * self.wo**2 * e,
                    self.wo**3 * e,
                ]
            )

        self.translation = rk4(self.translation, dynamics, dt)
        x, v, d = self.translation
        return self.wc**2 * (x_ref - x) + 2 * self.wc * (v_ref - v) + a_ref - d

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
        x, v, d = self.translation
        return {
            "z_pos": x.copy(),
            "z_vel": v.copy(),
            "d_acc_est": d.copy(),
            "d_moment_est": self.rotation[1].copy(),
        }
