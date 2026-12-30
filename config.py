'''
Author: xzr && zhenrxu@qq.com
Date: 2026-03-20 10:08:24
LastEditors: xzr && zhenrxu@qq.com
LastEditTime: 2026-04-20 20:13:35
FilePath: /Tailsitter_ws/config.py
Description: 无人机配置参数

Copyright (c) 2026 by zhenrxu@qq.com, All Rights Reserved. 
'''
# config.py
import numpy as np

class TailsitterConfig:
    def __init__(self):
        # === 基础物理参数 (2026-12-26 最终辨识与标定参数) ===
        self.mass = 1.257  # 整机飞行质量，含 4S 电池与 7x5E 桨 (kg)
        self.g = 9.81
        self.rho = 1.225  # 参数辨识使用的标准海平面空气密度 (kg/m^3)
        
        # === 几何参数 ===
        self.alpha_0 = np.deg2rad(-2.359394)  # 零升力迎角 (OpenVSP/VSPAERO)
        self.alpha_T = 0.0  # 推力安装角 (CATIA 装配核对)
        
        # 几何臂长 (m)
        self.l_Ty = 0.173    # 单侧电机展向力臂 (346 / 2 mm)
        self.l_dy = 0.2219   # 舵面展向面积加权中心力臂 (elevon_quarter_chord.csv)
        self.l_dx = 0.1262   # 舵面四分之一弦纵向力臂 ((324.1574 - 198.0) mm)
        
        # === 推力与电机参数 ===
        # 由 APC 7x5E 静态拟合折算至 rho = 1.225 kg/m^3 及 slipstream_55mm 辨识
        self.c_T = 4.39713e-6    # T_i = c_T * omega_i^2, N/(rad/s)^2
        self.c_mu = 5.51342e-8   # Q_i = c_mu * omega_i^2, N*m/(rad/s)^2
        self.c_mu_T = -0.000389  # 14 trim 段静态中位推力俯仰力矩系数 (m)

        # === 执行器范围与动态 ===
        self.omega_min = 0.0
        self.omega_max = 1885.0          # APC 7x5E 静态拟合上限 18,000 rpm (rad/s)
        self.motor_time_constant = 0.04  # 2026-12-25 带桨实飞辨识区间 [0.0349, 0.0505] s
        self.delta_max = 0.65            # 实测有效约 ±37 deg (机械间隙校核 ±45 deg)
        self.servo_time_constant = 0.03  # 无载 10.4 / 14.0 ms，仿真取保守值 30 ms (s)
        self.servo_rate_max = 7.21       # 无载最慢右舵上偏 413.15 deg/s (rad/s)

        # === 控制与传感器滤波（论文 Sec. VI.A）===
        # 论文实验在 2000 Hz 下更新控制器。为兼顾仿真速度，当前数值仿真
        # 使用 500 Hz；滤波器仍保持论文的阶数和截止频率，并根据该采样率
        # 重新设计数字系数。
        self.control_rate_hz = 500.0
        self.indi_lpf_cutoff_hz = 11.0
        self.indi_use_actuator_model = False  # 用名义执行器模型代替转速和舵角测量
        self.indi_use_flap_model = False  # 3 线 PWM 舵机无角度反馈时，INDI 仅用名义模型估计舵角、电机仍用 eRPM
        self.outer_loop_divider = 1  # 外环位置/速度相对内环控制周期的分频比 (>=1 正整数)
        self.flap_hpf_cutoff_hz = 1.0
        # 接近满推力时为偏航差动推力保留单电机推力范围的比例上限
        self.diff_thrust_max_fraction = 0.75
        
        # === phi-theory 气动参数 (rho = 1.225 kg/m^3, VSPAERO + slipstream_55mm 辨识) ===
        self.c_LV = 0.418290     # 机翼升力系数 (kg/m)
        self.c_DV = 0.002244     # 机翼阻力系数 (kg/m)
        
        self.c_LT = 1.542421     # 滑流诱导升力系数
        self.c_DT = 0.026378     # 滑流轴向推力损失系数 (等效值，依赖 c_T 标度)
        
        self.c_LV_delta = 0.090582  # 自由来流舵效系数 (kg/(m*rad))
        self.c_LT_delta = 0.345908  # 滑流舵效系数 (1/rad, -55 mm IMU 杆臂补偿)

        # === 外环位置与速度控制器增益 (在机体坐标系下定义) ===
        # 机体 X 轴 (纵向, 推力轴) 的控制通常可以稍微激进一点
        self.kx_x = 4.0   
        self.kv_x = 3.0   
        self.ka_x = 0.0   # 加速度反馈增益 (初始可以设为0，主要靠前馈)

        # 机体 Y 轴 (侧向) 没有任何气动面，响应最弱，全靠滚转带动，增益宜小
        self.kx_y = 2.0   
        self.kv_y = 1.5   
        self.ka_y = 0.0   

        # 机体 Z 轴 (法向) 依赖机翼升力和推力矢量，响应居中
        self.kx_z = 3.0   
        self.kv_z = 2.0   
        self.ka_z = 0.0

        # === 惯性张量 (配套 slipstream_55mm 的 CAD+实机质量分布估计, 单位: kg*m^2) ===
        # FRD 机体系，J_13 = J_31 = -I_xz。
        self.inertia_matrix = [
            [0.02741, 0.0,     0.00025],
            [0.0,     0.01182, 0.0],
            [0.00025, 0.0,     0.03886],
        ]

        # === 内环姿态 PD 控制器增益 (针对 1.257 kg 新机型重整定) ===
        # 滚转轴 (Roll - 靠副翼/差动舵面)
        self.k_xi_roll = 64.0
        self.k_omega_roll = 16.0
        
        # 俯仰轴 (Pitch - 靠升降舵，受空速影响，响应略慢)
        self.k_xi_pitch = 45.0
        self.k_omega_pitch = 13.5
        
        # 偏航轴 (Yaw - 靠差速推力，响应极快)
        self.k_xi_yaw = 54.88
        self.k_omega_yaw = 9.8

        # 悬停分配下限 (N)、倾角 (deg) 与最小向上力 (N)
        self.thrust_min_slip = 0.5
        self.tilt_max_deg = 45.0
        self.f_z_up_min = 1.5
        # 外环默认使用二阶速度观测器，设为 3 可对比三阶位置观测器。
        self.adrc_pos_leso_order = 2
        # NED 三轴带宽 (rad/s)；拉大与内环俯仰/偏航的频带分离比以消除阵风欠阻尼振荡。
        self.adrc_pos_omega_c = np.array([1.85, 2.35, 2.50])
        self.adrc_pos_omega_o = 6 * self.adrc_pos_omega_c
        # 机体系三轴内环带宽 [roll, pitch, yaw] (rad/s)：滚转/俯仰舵面保持低带宽防速率饱和，
        # 悬停侧向对应的机体偏航由双电机差动推力驱动，恢复高带宽以消除展向阵风振荡。
        self.adrc_att_omega_c = np.array([6.0, 6.1, 10.2])
        self.adrc_att_omega_o = 2.55 * self.adrc_att_omega_c
        self.pid_pos_kp = 4.0
        self.pid_pos_kd = 4.0
        self.pid_pos_ki = 1.5
        self.pid_att_kp = 144.0
        self.pid_att_kd = 24.0
        self.pid_att_ki = 120.0
        self.pid_pos_integral_limit = 20.0  # m s
        self.pid_att_integral_limit = 0.5  # rad s

        # IROS 2018 outer loops operate in NED. The velocity PI outputs newtons.
        self.iros2018_kp_pos = np.array([1.9, 2.1, 2.5])
        self.iros2018_kp_vel = self.mass * np.array([3.7, 4.3, 5.0])
        self.iros2018_ki_vel = self.mass * np.array([4.0, 3.5, 4.0])
        self.iros2018_vel_integral_limit = 6.0
        self.iros2018_td_um = 22.0  # rad/s²
        self.iros2018_td_horizon_s = 0.072  # n * dt in Eqs. 28–30

        # Per vertical axis, place two fast angle/rate poles and one slower
        # disturbance pole. Keep fast poles near the nominal servo bandwidth.
        fast = np.array([38., 44., 38.])
        slow = np.array([3.9, 12., 3.9])
        self.iros2018_eso_eps = 0.04
        self.iros2018_eso_alpha1 = 0.97
        self.iros2018_eso_alpha2 = 0.85
        self.iros2018_eso_beta1 = 2 * fast + slow
        self.iros2018_eso_beta2 = (fast**2 + 2 * fast * slow) * (
            self.iros2018_eso_eps**(1 - self.iros2018_eso_alpha1)
        )
        self.iros2018_eso_beta3 = fast**2 * slow * (
            self.iros2018_eso_eps**(1 - self.iros2018_eso_alpha2)
        )

        # Eq. 32 outputs torque. Scale the small-error gains by vertical-frame
        # principal inertias and by the inverse slope of each fal function.
        inertia_v = np.diag(self.inertia_matrix)[[2, 1, 0]]
        self.iros2018_nlsef_eps = 0.2
        self.iros2018_nlsef_alpha1 = 0.85
        self.iros2018_nlsef_alpha2 = 0.97
        self.iros2018_nlsef_k1 = inertia_v * np.array([13.2, 11., 5.5])**2 * (
            self.iros2018_nlsef_eps**(1 - self.iros2018_nlsef_alpha1)
        )
        self.iros2018_nlsef_k2 = inertia_v * np.array([30., 70., 15.]) * (
            self.iros2018_nlsef_eps**(1 - self.iros2018_nlsef_alpha2)
        )

        # 仅供被控对象使用；侧向系数吸收密度与面积 (kg/m)
        self.plant_c_DV = None
        self.plant_c_Y_side = 0.0
        self.plant_cp_offset_b = np.zeros(3)  # m
        self.plant_ang_damping = np.zeros(3)  # N m s/rad
        self.plant_flap_effectiveness_scale = 1.0
        self.plant_motor_time_constant = None  # 带载电机时间常数 (s)
        self.plant_servo_time_constant = None  # 带载舵机时间常数 (s)
        self.plant_mass_scale = 1.0  # 质量倍率（相对名义值）
        self.plant_inertia_scale = 1.0  # 惯量倍率（标量或 3 轴对角缩放因子）
        self.plant_inertia_matrix = None  # 可选 3x3 真实惯量矩阵，覆盖 plant_inertia_scale
        self.plant_c_T_scale = 1.0  # 推力系数倍率（标量或双电机 [left, right]）
        self.plant_c_LT_scale = 1.0  # 滑流升力系数倍率
        self.plant_c_LV_scale = 1.0  # 自由流升力系数倍率
        self.plant_c_DT = None  # 真实滑流阻力系数覆盖
        self.plant_c_mu_T = None  # 真实推力俯仰力矩系数覆盖
        self.plant_flap_bias_rad = np.zeros(2)  # 左右舵零位安装偏置 (rad)
        self.plant_flap_hysteresis_rad = np.zeros(2)  # 左右舵机械回程间隙全宽 (rad)
        self.plant_servo_rate_max = None  # 真实舵机最大角速率覆盖 (rad/s)
        self.plant_actuator_delay_steps = 0  # 执行器纯传输延迟步数 (>=0 整数)
        self.plant_min_physics_rate_hz = None  # 物理积分与硬件时序最小采样率 (Hz)
        self.plant_sync_noise_clock_hz = None  # 跨频率对比时固定物理噪声预采样时钟 (Hz)
        self.plant_omega_min = None  # 实机解锁怠速下限覆盖 (rad/s)
        self.plant_omega_max = None  # 实机带载最大转速覆盖 (rad/s)
        self.plant_dshot_steps = None  # DShot 油门量化级数 (如 2000)
        self.plant_dshot_rate_hz = None  # DShot 帧刷新上限 (Hz)
        self.plant_motor_delay_s = 0.0  # 电调+电机换相纯延迟 (s)
        self.plant_servo_pwm_hz = None  # 舵机 PWM 帧刷新率 (Hz, 如 50.0)
        self.plant_servo_pwm_step_rad = 0.0  # 舵机 PWM 脉宽量化步长 (rad)
        self.plant_servo_delay_s = 0.0  # 舵机 PWM 脉宽传输/解码延迟 (s)
        self.plant_erpm_round_robin_channels = 1  # 双向 DShot eRPM 通道轮询分频数 (>=1 正整数)
        self.plant_erpm_noise_std = 0.0  # 双向 DShot eRPM 测量噪声标准差 (rad/s)
        self.sensor_pos_noise_std = 0.0  # m
        self.sensor_vel_noise_std = 0.0  # m/s
        self.sensor_acc_noise_std = 0.0  # m/s²，NED 系线加速度
        self.sensor_gyro_noise_std = 0.0  # rad/s
        self.sensor_att_noise_std = 0.0  # rad，机体系三轴 AHRS 姿态估计噪声标准差
        self.sensor_att_noise_cutoff_hz = None  # Hz；None 表示白噪声，正数表示一阶低通/OU 相关 AHRS 噪声截止频率

    @property
    def iros2018_td_n(self):
        """TD horizon in samples (36 at 500 Hz, 9 at 125 Hz)."""
        return max(1., self.iros2018_td_horizon_s * self.control_rate_hz)

    @iros2018_td_n.setter
    def iros2018_td_n(self, samples):
        self.iros2018_td_horizon_s = samples / self.control_rate_hz
