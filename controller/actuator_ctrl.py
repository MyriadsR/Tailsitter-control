# controller/actuator_ctrl.py
import numpy as np

class ControlAllocator:
    def __init__(self, config):
        """
        初始化控制分配器 (实现公式 37-40)
        """
        self.cfg = config
        self.alpha_tilde = self.cfg.alpha_0 + self.cfg.alpha_T
        
        # 预计算高频调用的三角函数常数
        self.c_a0 = np.cos(self.cfg.alpha_0)
        self.s_a0 = np.sin(self.cfg.alpha_0)
        self.c_at = np.cos(self.alpha_tilde)
        self.s_at = np.sin(self.alpha_tilde)
        self.c_aT = np.cos(self.cfg.alpha_T)
        self.s_aT = np.sin(self.cfg.alpha_T)

    @staticmethod
    def _bounded_flap_allocation(M, b_vec, max_deflection):
        """求解二维有界最小二乘，避免逐元素截断破坏滚转/俯仰折中。"""
        candidates = []

        unconstrained = np.linalg.pinv(M) @ b_vec
        if np.all(np.abs(unconstrained) <= max_deflection):
            candidates.append(unconstrained)

        # 最优解若不在内部，必然位于某条边界；固定一个舵面后解析求另一个。
        for fixed_index in (0, 1):
            free_index = 1 - fixed_index
            free_column = M[:, free_index]
            free_norm_sq = free_column @ free_column
            for fixed_value in (-max_deflection, max_deflection):
                candidate = np.zeros(2)
                candidate[fixed_index] = fixed_value
                residual_target = b_vec - M[:, fixed_index] * fixed_value
                if free_norm_sq > 1e-12:
                    free_value = (free_column @ residual_target) / free_norm_sq
                else:
                    free_value = 0.0
                candidate[free_index] = np.clip(
                    free_value, -max_deflection, max_deflection
                )
                candidates.append(candidate)

        if not candidates:
            return np.zeros(2)
        return min(candidates, key=lambda delta: np.linalg.norm(M @ delta - b_vec))

    def allocate_controls(self, T_c, m_c, v_b):
        """
        根据期望总推力 T_c 和机体力矩 m_c，分配电机转速和舵偏角
        
        :param T_c: INDI/平坦变换算出的期望总推力 (N)
        :param m_c: INDI 算出的期望机体力矩 (N*m) [3,]
        :param v_b: 当前机体坐标系下的速度向量 (m/s) [3,]
        :return: omega_cmd [2,], delta_cmd [2,]
        """
        v_norm = np.linalg.norm(v_b)
        
        # ==========================================
        # 第一步：计算差速推力 \Delta T (Eq 37)
        # ==========================================
        # 提取目标 Z 轴力矩 (偏航力矩)
        m_z = m_c[2]
        
        # 公式 (37) 分母计算 
        term1 = self.c_a0 * self.c_at * (1 - self.cfg.c_DT) - self.s_a0 * self.s_at * (self.cfg.c_LT - 1)
        denom_T = self.cfg.l_Ty * term1 - self.s_aT * (self.cfg.c_mu / self.cfg.c_T)
        
        # 保护除以零
        if abs(denom_T) < 1e-6:
            delta_T = 0.0
        else:
            delta_T = m_z / denom_T
            
        # ==========================================
        # 第二步：计算单电机推力与转速 (Eq 38, Eq 6)
        # ==========================================
        # 在保持总推力的前提下同时约束单电机的上、下限。
        # T1=(T_c+delta_T)/2, T2=(T_c-delta_T)/2，因此差分推力
        # 的可行区间会随总推力收缩。
        thrust_min = self.cfg.c_T * self.cfg.omega_min**2
        thrust_max = self.cfg.c_T * self.cfg.omega_max**2
        diff_frac = float(
            np.clip(getattr(self.cfg, "diff_thrust_max_fraction", 0.75), 0.0, 1.0)
        )
        max_diff = diff_frac * (thrust_max - thrust_min)
        delta_T_pri = np.clip(delta_T, -max_diff, max_diff)
        T_c = np.clip(
            float(T_c),
            2.0 * thrust_min + abs(delta_T_pri),
            2.0 * thrust_max - abs(delta_T_pri),
        )
        delta_lower = max(2.0 * thrust_min - T_c, T_c - 2.0 * thrust_max)
        delta_upper = min(T_c - 2.0 * thrust_min, 2.0 * thrust_max - T_c)
        delta_T = np.clip(delta_T, delta_lower, delta_upper)
        T1 = (T_c + delta_T) / 2.0
        T2 = (T_c - delta_T) / 2.0
        realized_delta_T = T1 - T2
        
        # 反解期望转速 omega_c = sqrt(T / c_T) 
        omega_1_cmd = np.sqrt(T1 / self.cfg.c_T)
        omega_2_cmd = np.sqrt(T2 / self.cfg.c_T)
        
        # ==========================================
        # 第三步：剥离推力力矩，提取期望舵面力矩 m_delta (Eq 39 之前)
        # ==========================================
        # 1. 重新计算电机推力在 机体系(b) 下产生的力矩 m_T
        # （复用 aerodynamics.py 里的逻辑）
        # 注意求旋转矩阵时的角度正负号，因为 alpha_0 是负的！！！！！！！！！！！！！！
        f_Ti_alpha_x = self.c_at * (1 - self.cfg.c_DT)
        f_Ti_alpha_z = self.s_at * (self.cfg.c_LT - 1)
        f_Ti_b_x = self.c_a0 * f_Ti_alpha_x - self.s_a0 * f_Ti_alpha_z
        f_Ti_b_z = self.s_a0 * f_Ti_alpha_x + self.c_a0 * f_Ti_alpha_z
        
        m_T = np.array([
            self.cfg.l_Ty * f_Ti_b_z * (T2 - T1),
            self.cfg.c_mu_T * (T1 + T2),
            self.cfg.l_Ty * f_Ti_b_x * (T1 - T2)
        ])
        
        # 2. 计算电机反扭矩 m_mu
        mu_sum = (self.cfg.c_mu / self.cfg.c_T) * realized_delta_T
        m_mu = np.array([
             self.c_aT * mu_sum,
             0.0,
            -self.s_aT * mu_sum
        ])
        
        # 3. 剥离得到襟翼必须提供的力矩 
        m_delta_c = m_c - m_T - m_mu
        
        # ==========================================
        # 第四步：求解期望襟翼偏角 delta (Eq 39, 40)
        # ==========================================
        # 获得零升力坐标系下的 X 轴速度 v_x^\alpha
        # 注意求旋转矩阵时的角度正负号，因为 alpha_0 是负的
        v_alpha_x = self.c_a0 * v_b[0] + self.s_a0 * v_b[2]
        
        # 计算 \nu_1 和 \nu_2 (Eq 40) 
        nu_1 = -self.cfg.c_LT_delta * self.c_at * T1 - self.cfg.c_LV_delta * v_norm * v_alpha_x
        nu_2 = -self.cfg.c_LT_delta * self.c_at * T2 - self.cfg.c_LV_delta * v_norm * v_alpha_x
        
        # 构造分配矩阵 M (2x2) 
        M = np.array([
            [-self.cfg.l_dy * self.c_a0 * nu_1,  self.cfg.l_dy * self.c_a0 * nu_2],
            [ self.cfg.l_dx * nu_1,              self.cfg.l_dx * nu_2            ]
        ])
        
        # 取出期望舵面力矩的 X (滚转) 和 Y (俯仰) 分量
        b_vec = np.array([m_delta_c[0], m_delta_c[1]])
        
        # 物理舵偏角限幅，并在边界上重新优化剩余自由度。
        max_deflection = self.cfg.delta_max
        delta_cmd = self._bounded_flap_allocation(M, b_vec, max_deflection)
        delta_1_cmd, delta_2_cmd = delta_cmd
        
        return np.array([omega_1_cmd, omega_2_cmd]), np.array([delta_1_cmd, delta_2_cmd])


# class IntegrativeMotorController:
#     def __init__(self, config):
#         """
#         初始化带积分的底层电机转速控制器 (Eq 53)
#         """
#         self.k_I = 0.005 # 积分增益
#         self.integral_error = np.zeros(2)
        
#     def _feedforward_poly(self, omega_cmd):
#         """ 二次多项式映射: 转速 -> 油门占空比 """
#         # 这些系数应根据实际拉力台数据配置
#         A = 1.2e-7
#         B = 1.5e-4
#         C = 0.05
#         return A * omega_cmd**2 + B * omega_cmd + C
        
#     def compute_throttle(self, omega_cmd, omega_meas, dt):
#         """
#         计算发送给电调的最终油门指令 
#         :param omega_cmd: 期望转速 [2,]
#         :param omega_meas: 实际测得转速 [2,]
#         """
#         # 计算误差并累加积分
#         error = omega_cmd - omega_meas
#         self.integral_error += error * dt
        
#         # 积分限幅 (防积分饱和 Anti-windup)
#         self.integral_error = np.clip(self.integral_error, -0.2, 0.2)
        
#         # 前馈 + 积分 (Eq 53) 
#         q_out = self._feedforward_poly(omega_cmd) + self.k_I * self.integral_error
        
#         # 输出限幅 0~1 (0~100% 油门)
#         return np.clip(q_out, 0.0, 1.0)


class PriorityControlAllocator(ControlAllocator):
    """先保差动推力，再在舵面可行域内优先保持俯仰力矩。"""

    @staticmethod
    def _pitch_first(roll, pitch, target, limit):
        matrix = np.array([roll, pitch])
        if abs(np.linalg.det(matrix)) > 1e-14:
            direct = np.linalg.solve(matrix, target)
            if np.max(np.abs(direct)) <= limit:
                return direct
        # 消去俯仰系数较大的变量，另一变量的区间即为可行线段。
        fixed = int(np.argmax(np.abs(pitch)))
        free = 1 - fixed
        if abs(pitch[fixed]) < 1e-12:
            if np.max(np.abs(roll)) < 1e-12:
                return np.zeros(2)
            return PriorityControlAllocator._pitch_first(
                np.zeros(2), roll, [0, target[0]], limit
            )
        capacity = sum(abs(pitch)) * limit
        offset = np.clip(target[1], -capacity, capacity) / pitch[fixed]
        slope = -pitch[free] / pitch[fixed]
        lo, hi = -limit, limit
        if abs(slope) > 1e-12:
            a, b = sorted(((-limit - offset) / slope, (limit - offset) / slope))
            lo, hi = max(lo, a), min(hi, b)
        gain = roll[free] + roll[fixed] * slope
        x = (target[0] - roll[fixed] * offset) / gain if abs(gain) > 1e-12 else 0.0
        delta = np.zeros(2)
        delta[free] = np.clip(x, lo, hi)
        delta[fixed] = offset + slope * delta[free]
        return np.clip(delta, -limit, limit)

    def allocate_controls(self, T_d, m_d, v_b):
        """将推力 (N)、机体系力矩 (N m) 和地速 (m/s) 映射为转速、舵角、名义力矩和分配状态。"""
        cfg = self.cfg
        m_d, v_b = np.asarray(m_d), np.asarray(v_b)
        if (
            m_d.shape != (3,)
            or v_b.shape != (3,)
            or not np.isfinite([*m_d, *v_b, T_d]).all()
        ):
            raise ValueError("分配指令须为有限的推力、三轴力矩与机体速度")
        fx = self.c_a0 * self.c_at * (1 - cfg.c_DT) - self.s_a0 * self.s_at * (
            cfg.c_LT - 1
        )
        fz = self.s_a0 * self.c_at * (1 - cfg.c_DT) + self.c_a0 * self.s_at * (
            cfg.c_LT - 1
        )
        reaction = cfg.c_mu / cfg.c_T
        denom = cfg.l_Ty * fx - self.s_aT * reaction
        lower, upper = cfg.thrust_min_slip, cfg.c_T * cfg.omega_max**2
        if abs(denom) < 1e-12 or not 0 <= lower < upper:
            raise ValueError("差动推力分配不可用")
        diff = np.clip(m_d[2] / denom, lower - upper, upper - lower)
        total = np.clip(T_d, 2 * lower + abs(diff), 2 * upper - abs(diff))
        thrust = (total + np.array([diff, -diff])) / 2
        motor = np.array(
            [
                (self.c_aT * reaction - cfg.l_Ty * fz) * diff,
                cfg.c_mu_T * total,
                denom * diff,
            ]
        )
        target = m_d - motor
        vx = self.c_a0 * v_b[0] + self.s_a0 * v_b[2]
        nu = (
            -cfg.c_LT_delta * self.c_at * thrust
            - cfg.c_LV_delta * max(1e-3, np.linalg.norm(v_b)) * vx
        )
        roll = cfg.l_dy * self.c_a0 * nu * np.array([-1, 1])
        pitch = cfg.l_dx * nu
        delta = self._pitch_first(roll, pitch, target[:2], cfg.delta_max)
        yaw = cfg.l_dy * self.s_a0 * np.diff(nu * delta)[0]
        moment = motor + np.array([roll @ delta, pitch @ delta, yaw])
        info = dict(
            T_act=thrust,
            T_d_act=total,
            m_delta_d=target,
            motor_saturated=bool(
                min(thrust) <= lower + 1e-10 or max(thrust) >= upper - 1e-10
            ),
            flap_saturated=bool(max(abs(delta)) >= cfg.delta_max - 1e-10),
        )
        return np.sqrt(thrust / cfg.c_T), delta, moment, info
