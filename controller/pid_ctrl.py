"""与 ADRC 共用执行器、姿态几何和限幅的串级 PID 基线。"""

import numpy as np

from controller.hover_common import HoverController, gain, vector


class CascadedPIDController(HoverController):
    """在 NED 位置环及机体姿态环使用带积分限幅的串级 PID。"""

    def __init__(self, config):
        super().__init__(config)
        self.pos_gains = [
            gain(getattr(config, "pid_pos_" + key)) for key in ("kp", "ki", "kd")
        ]
        self.att_gains = [
            gain(getattr(config, "pid_att_" + key)) for key in ("kp", "ki", "kd")
        ]
        self.reset(np.zeros(3), np.zeros(3), np.zeros(3))

    def reset(self, pos0, vel0, omega0, init_d_acc=(0, 0, 0), init_d_m=(0, 0, 0)):
        """以 NED 初始位置、速度和机体角速度复位，配平扰动单位为 m/s² 和 N m。"""
        for state in (pos0, vel0, omega0):
            vector(state)
        self.pos_integral = np.zeros(3)
        self.att_integral = np.zeros(3)
        # 和 ADRC 使用同一名义配平，积分器初值对应所需的常值补偿。
        ki_pos, ki_att = self.pos_gains[1], self.att_gains[1]
        np.divide(-vector(init_d_acc), ki_pos, where=ki_pos > 0, out=self.pos_integral)
        np.divide(
            self.model.J_inv @ vector(init_d_m),
            ki_att,
            where=ki_att > 0,
            out=self.att_integral,
        )
        pos_limit = self.cfg.pid_pos_integral_limit
        att_limit = self.cfg.pid_att_integral_limit
        self.pos_integral = np.clip(self.pos_integral, -pos_limit, pos_limit)
        self.att_integral = np.clip(self.att_integral, -att_limit, att_limit)
        self._reset_outer_hold()

    def position_command(self, pos, vel, x_ref, v_ref, a_ref, dt):
        """根据 NED 位置 (m)、速度 (m/s) 及参考量计算本步加速度指令 (m/s²)，dt 单位为秒。"""
        kp, ki, kd = self.pos_gains
        limit = self.cfg.pid_pos_integral_limit
        self.next_pos = np.clip(self.pos_integral + (x_ref - pos) * dt, -limit, limit)
        return kp * (x_ref - pos) + ki * self.next_pos + kd * (v_ref - vel) + a_ref

    def angular_command(self, error, rate_error, omega, gyro, dt):
        """由姿态与角速度误差、机体角速度 (rad/s) 及陀螺力矩 (N m) 计算角加速度与补偿力矩。"""
        kp, ki, kd = self.att_gains
        limit = self.cfg.pid_att_integral_limit
        self.next_att = np.clip(self.att_integral + error * dt, -limit, limit)
        return -kp * error - kd * rate_error - ki * self.next_att, np.zeros(3)

    def finish_step(self, u, info):
        """按加速度限幅及执行器饱和状态提交积分，返回诊断字典。"""
        if info.get("outer_updated", True) and np.max(abs(u - info["u_limited"])) < 1e-10:
            self.pos_integral = self.next_pos
        if not (info["motor_saturated"] or info["flap_saturated"]):
            self.att_integral = self.next_att
        return {}
