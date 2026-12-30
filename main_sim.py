'''
Author: ZR
Description: Tailsitter 飞翼无人机全系统闭环仿真主程序
'''
from copy import deepcopy
from collections import defaultdict, deque
import argparse
from scipy.spatial.transform import Rotation
from controller.adrc_ctrl import CascadedADRCController
from controller.iros2018_adrc_ctrl import IROS2018ADRCController
from controller.pid_ctrl import CascadedPIDController
from environment.hover_plant import (
    WindPlant,
    WIND_NAMES,
    default_wind_settings,
    has_plant_perturbation,
    resolve_plant_actuator_params,
    resolve_plant_hardware_params,
    resolve_plant_inertia_and_mass,
    wind_profile,
)
from controller.hover_common import validate_outer_divider
from trajectory.test import HoverTrajectory, HoverStepTrajectory

import numpy as np
import matplotlib.pyplot as plt

# 导入配置和物理环境
from config import TailsitterConfig
from environment.dynamics import UAVDynamics
from environment.aerodynamics import Aerodynamics

# 导入所有控制模块
from controller.pos_ctrl import PositionController
from controller.INDI_acc_ctrl import INDILinearController
from controller.att_ctrl import FlatnessAttitudeController, PDAttitudeController, INDIAngularController
from controller.actuator_ctrl import ControlAllocator
from trajectory.test import (
    CircularTrajectory,
    CircularTransitionTrajectory,
    DifferentialThrustTurnTrajectory,
    KnifeEdgeTransitionTrajectory,
    LemniscateTrajectory,
    TrajectoryGenerator,
)

# 导入数学工具
from utils.math_help import zxy_euler_to_quaternion
from utils.filters import SecondOrderButterworthFilter


def zxy_euler_from_quaternion(q):
    """工具函数：将四元数转换为 ZXY 欧拉角 [psi, phi, theta]。"""
    qw, qx, qy, qz = q
    # ZXY 提取（对应关系：phi=Roll, theta=Pitch, psi=Yaw）
    sin_phi = np.clip(2.0 * (qw * qx + qy * qz), -1.0, 1.0)
    phi = np.arcsin(sin_phi)
    theta = np.arctan2(2.0 * (qw * qy - qx * qz), 1.0 - 2.0 * (qx**2 + qy**2))
    psi = np.arctan2(2.0 * (qw * qz - qx * qy), 1.0 - 2.0 * (qx**2 + qz**2))
    return np.array([psi, phi, theta])


def rk4_step(dynamics_model, state, f_alpha, f_ext, moments, m_ext, R_b_alpha, dt):
    """自定义 4 阶龙格-库塔步进器，提升仿真速度"""
    def f(s):
        return dynamics_model.compute_state_derivatives(0.0, s, f_alpha, f_ext, moments, m_ext, R_b_alpha)
    
    k1 = f(state)
    k2 = f(state + 0.5 * dt * k1)
    k3 = f(state + 0.5 * dt * k2)
    k4 = f(state + dt * k3)
    
    next_state = state + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
    # 四元数归一化保护
    q = next_state[6:10]
    next_state[6:10] = q / np.linalg.norm(q)
    return next_state


def _actuator_gain(nominal, override, dt, name):
    """根据时间常数 (s) 计算一阶执行器在一个采样周期内的响应系数，支持标量或双通道。"""
    if override is None:
        if isinstance(nominal, (bool, np.bool_)) or not np.isfinite(nominal) or nominal <= 0:
            raise ValueError(f"{name} 必须为有限正数")
        return 1.0 - np.exp(-dt / float(nominal))
    arr = np.asarray(override)
    if arr.dtype == bool:
        raise ValueError(f"{name} 不能为布尔值")
    if arr.ndim == 0:
        tau = float(arr)
        if not np.isfinite(tau) or tau <= 0:
            raise ValueError(f"{name} 必须为有限正数")
        return 1.0 - np.exp(-dt / tau)
    if arr.shape == (2,):
        tau = arr.astype(float)
        if not np.isfinite(tau).all() or np.any(tau <= 0):
            raise ValueError(f"{name} 必须全部为有限正数")
        return 1.0 - np.exp(-dt / tau)
    raise ValueError(f"{name} 必须为标量或长度为 2 的向量")


def _advance_actuators(
    rotors, flaps, omega_cmd, delta_cmd, gains, dt, cfg,
    servo_rate_max=None, omega_min=None, omega_max=None,
):
    """推进两台电机和两片舵面，施加转速、舵速和舵角限制。"""
    motor_gain, servo_gain = gains
    rotors = rotors + motor_gain * (omega_cmd - rotors)
    delta_step = servo_gain * (delta_cmd - flaps)
    rate_limit = cfg.servo_rate_max if servo_rate_max is None else servo_rate_max
    max_step = rate_limit * dt
    flaps = flaps + np.clip(delta_step, -max_step, max_step)
    w_min = cfg.omega_min if omega_min is None else omega_min
    w_max = cfg.omega_max if omega_max is None else omega_max
    return (
        np.clip(rotors, w_min, w_max),
        np.clip(flaps, -cfg.delta_max, cfg.delta_max),
    )


def _hover_trim_flap_deflection(cfg):
    """按静风悬停俯仰力矩平衡计算名义双舵对称配平角 (rad)。"""
    denom = cfg.l_dx * cfg.c_LT_delta * np.cos(cfg.alpha_0 + cfg.alpha_T)
    if abs(denom) <= 1e-12:
        return 0.0
    return float(np.clip(cfg.c_mu_T / denom, -cfg.delta_max, cfg.delta_max))


def main(
    trajectory_name="segments",
    laps=None,
    speed=None,
    lap_time=None,
    log_path="flight_log.npz",
    show_plot=True,
    *, controller="indi", wind="none", config=None, duration=None, seed=42,
):
    print("初始化仿真环境...")
    settings = default_wind_settings(wind) if config is None else config
    cfg = deepcopy(settings)
    # 控制端仅保留名义参数；摄动设定由独立的被控对象持有。
    for key in tuple(vars(cfg)):
        if key.startswith("plant_"):
            delattr(cfg, key)
    if controller not in ("indi", "adrc", "pid", "iros2018"):
        raise ValueError(f"未知控制器 {controller}")
    cascade = {"adrc": CascadedADRCController, "pid": CascadedPIDController,
               "iros2018": IROS2018ADRCController}.get(controller)
    cascade = cascade(cfg) if cascade else None
    rng = np.random.default_rng(seed)
    noise = np.array([
        cfg.sensor_pos_noise_std,
        cfg.sensor_vel_noise_std,
        cfg.sensor_gyro_noise_std,
        cfg.sensor_acc_noise_std,
    ])
    if noise.shape != (4,) or not np.isfinite(noise).all() or np.min(noise) < 0:
        raise ValueError("测量噪声标准差无效")
    att_std = cfg.sensor_att_noise_std
    cutoff = cfg.sensor_att_noise_cutoff_hz
    if not np.isfinite(att_std) or att_std < 0:
        raise ValueError("sensor_att_noise_std 必须为有限非负数")
    if cutoff is not None and (not np.isfinite(cutoff) or cutoff <= 0):
        raise ValueError("sensor_att_noise_cutoff_hz 必须为 None 或有限正数")
    
    # 实例化环境（控制端名义模型与被控对象真实动力学隔离）
    outer_divider = validate_outer_divider(cfg)
    if not isinstance(cfg.indi_use_flap_model, (bool, np.bool_)):
        raise ValueError("indi_use_flap_model 必须为布尔值")
    hw = resolve_plant_hardware_params(cfg, settings)
    plant_mass, plant_inertia = resolve_plant_inertia_and_mass(cfg, settings)
    _, _, plant_servo_rate_max, plant_delay_steps = resolve_plant_actuator_params(cfg, settings)
    nom_J = np.asarray(cfg.inertia_matrix, dtype=float)
    same_inertia = np.array_equal(plant_inertia, nom_J)
    nom_dyn = UAVDynamics(cfg.mass, cfg.inertia_matrix, cfg.g)
    dyn = (
        nom_dyn
        if (plant_mass == cfg.mass and same_inertia)
        else UAVDynamics(plant_mass, plant_inertia, cfg.g)
    )
    aero = Aerodynamics(cfg)
    
    # 实例化控制器
    pos_ctrl = PositionController(cfg)
    indi_lin = INDILinearController(cfg)
    att_flat = FlatnessAttitudeController(cfg)
    att_pd   = PDAttitudeController(cfg)
    indi_ang = INDIAngularController(cfg)
    allocator= ControlAllocator(cfg)
    if trajectory_name in ("hover", "hover-step"):
        trajectory = (HoverTrajectory if trajectory_name == "hover" else HoverStepTrajectory)()
    elif trajectory_name == "lemniscate":
        trajectory = LemniscateTrajectory(
            speed=6.0 if speed is None else speed,
            lap_time=7.0 if lap_time is None else lap_time,
            laps=8 if laps is None else laps,
        )
    elif trajectory_name in {"knife-edge-transition", "circle-knife-edge"}:
        # Sec. VI-C：椭圆跑道一侧 knife edge、另一侧 coordinated。
        # circle-knife-edge 保留为兼容别名，避免旧命令继续误入 Sec. VI-D
        # 的定半径圆；推荐使用语义明确的 knife-edge-transition。
        trajectory = KnifeEdgeTransitionTrajectory(
            speed=6.0 if speed is None else speed,
            lap_time=6.25 if lap_time is None else lap_time,
            laps=8 if laps is None else laps,
        )
    elif trajectory_name in {"circle-coordinated", "circular-knife-edge"}:
        # Sec. VI-D：半径 3.5 m 的定常圆轨迹。
        trajectory = CircularTrajectory(
            mode=(
                "coordinated"
                if trajectory_name == "circle-coordinated"
                else "knife_edge"
            ),
            speed=8.1 if speed is None else speed,
            laps=4 if laps is None else laps,
        )
    elif trajectory_name in {"transition-to-forward", "transition-to-hover"}:
        transition_duration = 3.0
        target_speed = 8.1 if speed is None else speed
        trajectory = CircularTransitionTrajectory(
            transition=(
                "to_forward"
                if trajectory_name == "transition-to-forward"
                else "to_hover"
            ),
            tangential_acceleration=target_speed / transition_duration,
            duration=transition_duration,
        )
    elif trajectory_name == "differential-turn":
        trajectory = DifferentialThrustTurnTrajectory(
            speed=7.0 if speed is None else speed,
        )
    elif trajectory_name == "segments":
        trajectory = TrajectoryGenerator()
    else:
        raise ValueError(f"未知轨迹类型: {trajectory_name}")
    
    # === 仿真参数 ===
    # 论文实机为 2000 Hz；当前仿真使用 config 中的 500 Hz 以缩短运行时间。
    dt = 1.0 / cfg.control_rate_hz
    substeps = (
        1
        if hw["min_physics_rate_hz"] is None
        else max(1, int(np.ceil(hw["min_physics_rate_hz"] / cfg.control_rate_hz)))
    )
    dt_phys = dt / substeps
    use_hw_loop = bool(hw["hw_active"] or substeps > 1)
    t_end = trajectory.total_duration if duration is None else duration
    if not np.isfinite(t_end) or t_end <= 0:
        raise ValueError("仿真时长须为正")
    steps = int(t_end / dt) + 1

    noise_clock_hz = hw["sync_noise_clock_hz"]
    white_noise_grid = None
    att_error_grid = None
    if noise_clock_hz is not None:
        n_grid = int(np.ceil(t_end * noise_clock_hz)) + 5
        if np.any(noise):
            white_noise_grid = rng.normal(size=(n_grid, 4, 3)) * noise[None, :, None]
        if att_std > 0:
            att_rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
            if cutoff is None:
                att_error_grid = att_std * att_rng.normal(size=(n_grid, 3))
            else:
                dt_n = 1.0 / noise_clock_hz
                att_alpha_n = np.exp(-2.0 * np.pi * cutoff * dt_n)
                att_innov_n = att_std * np.sqrt(max(0.0, 1.0 - att_alpha_n**2))
                att_error_grid = np.empty((n_grid, 3), dtype=float)
                att_error_grid[0] = att_std * att_rng.normal(size=3)
                for idx_n in range(1, n_grid):
                    att_error_grid[idx_n] = (
                        att_alpha_n * att_error_grid[idx_n - 1]
                        + att_innov_n * att_rng.normal(size=3)
                    )
    elif att_std > 0:
        att_rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
        if cutoff is not None:
            att_alpha = np.exp(-2.0 * np.pi * cutoff * dt)
            att_innov = att_std * np.sqrt(max(0.0, 1.0 - att_alpha**2))
            att_error = att_std * att_rng.normal(size=3)

    plant_gains = (
        _actuator_gain(cfg.motor_time_constant, settings.plant_motor_time_constant,
                       dt_phys if use_hw_loop else dt, "plant_motor_time_constant"),
        _actuator_gain(cfg.servo_time_constant, settings.plant_servo_time_constant,
                       dt_phys if use_hw_loop else dt, "plant_servo_time_constant"),
    )
    estimate_motors = controller == "indi" and bool(cfg.indi_use_actuator_model)
    estimate_flaps = controller == "indi" and bool(
        cfg.indi_use_actuator_model or cfg.indi_use_flap_model
    )
    if estimate_motors or estimate_flaps:
        nominal_gains = (
            _actuator_gain(cfg.motor_time_constant, None, dt, "motor_time_constant"),
            _actuator_gain(cfg.servo_time_constant, None, dt, "servo_time_constant"),
        )

    # 预计算零升力系与机体系之间的常数旋转矩阵。
    ca0, sa0 = np.cos(cfg.alpha_0), np.sin(cfg.alpha_0)
    R_b_to_alpha = np.array([[ca0, 0, sa0], [0, 1, 0], [-sa0, 0, ca0]])
    R_alpha_to_b = R_b_to_alpha.T
    
    active = (wind != "none") or has_plant_perturbation(settings)
    profile = wind_profile(wind)
    plant = WindPlant(cfg, settings, profile, R_alpha_to_b) if active else None
    extra_log = defaultdict(list)
    noisy = np.any(noise)
    measurement_error = np.zeros((4, 3))
    # === 初始状态 ===
    initial_state_mode = trajectory.initial_state_mode
    initial_flap_deflection = 0.0
    if initial_state_mode == "reference":
        # 论文试验是在已经进入双纽线的定常飞行状态下开始记录，而不是从
        # 地面静止瞬间跳变到 6 m/s。用 t=0 的平坦输出初始化状态和推力，
        # 使闭环误差主要反映跟踪能力而非不连续初值造成的巨大瞬态。
        pos_0, vel_0, acc_0, jerk_0, psi_0, psi_dot_0 = trajectory.sample(0.0)
        q_seed = zxy_euler_to_quaternion(psi_0, 0.0, 0.0)
        f_ref_0 = cfg.mass * (acc_0 - np.array([0.0, 0.0, cfg.g]))
        # 定常圆周飞行中 c_mu_T 需要由同向舵面力矩抵消。
        # 舵面配平又会改变平坦性变换的姿态和总推力，因此在
        # 启动仿真前做少量不动点迭代，避免从零舵偏瞬间跳到配平值。
        initial_flap_deflection = _hover_trim_flap_deflection(cfg)
        q_0 = q_seed
        for _ in range(12):
            q_0, thrust_0, phi_0, theta_bar_0 = (
                att_flat.compute_desired_attitude_and_thrust(
                    f_ref_0,
                    vel_0,
                    2.0 * initial_flap_deflection,
                    psi_0,
                    q_0,
                    return_angles=True,
                )
            )
            R_i_to_b_trim = dyn._quat_to_rot_matrix(q_0).T
            v_b_trim = R_i_to_b_trim @ vel_0
            v_alpha_x_trim = ca0 * v_b_trim[0] + sa0 * v_b_trim[2]
            flap_force_slope = (
                cfg.c_LT_delta * np.cos(cfg.alpha_0 + cfg.alpha_T) * thrust_0
                + 2.0
                * cfg.c_LV_delta
                * np.linalg.norm(vel_0)
                * v_alpha_x_trim
            )
            if abs(flap_force_slope) > 1e-8:
                trim_target = (
                    cfg.c_mu_T * thrust_0 / (cfg.l_dx * flap_force_slope)
                )
                trim_target = np.clip(
                    trim_target, -cfg.delta_max, cfg.delta_max
                )
                initial_flap_deflection = (
                    0.5 * initial_flap_deflection + 0.5 * trim_target
                )

        # 使最终姿态/推力严格对应迭代后的舵面配平值。
        q_0, thrust_0, phi_0, theta_bar_0 = (
            att_flat.compute_desired_attitude_and_thrust(
                f_ref_0,
                vel_0,
                2.0 * initial_flap_deflection,
                psi_0,
                q_0,
                return_angles=True,
            )
        )
        omega_0 = att_flat.compute_feedforward_angular_velocity(
            vel_0,
            acc_0,
            jerk_0,
            psi_0,
            psi_dot_0,
            f_ref_0,
            phi_0,
            theta_bar_0,
            2.0 * initial_flap_deflection,
        )
        initial_rotor_speed = np.sqrt(max(thrust_0, 0.0) / (2.0 * cfg.c_T))
        omega_rotors = np.full(2, initial_rotor_speed)
    elif initial_state_mode == "hover":
        # 加速 transition 的参考在 t=0 存在切向加速度阶跃，但论文试验从
        # 静止悬停进入该轨迹。因此状态按同一位置和 yaw 下的真实悬停初始化。
        pos_0, _, _, _, psi_0, _ = trajectory.sample(0.0)
        vel_0 = np.zeros(3)
        omega_0 = np.zeros(3)
        q_seed = zxy_euler_to_quaternion(psi_0, 0.0, np.pi / 2.0)
        f_hover = -cfg.mass * np.array([0.0, 0.0, cfg.g])
        initial_flap_deflection = _hover_trim_flap_deflection(cfg)
        q_0, thrust_0 = att_flat.compute_desired_attitude_and_thrust(
            f_hover,
            vel_0,
            2.0 * initial_flap_deflection,
            psi_0,
            q_seed,
        )
        initial_rotor_speed = np.sqrt(max(thrust_0, 0.0) / (2.0 * cfg.c_T))
        omega_rotors = np.full(2, initial_rotor_speed)
    elif initial_state_mode == "ground":
        # NED 坐标系下地面起飞，地面高度设为 Z = 0。
        pos_0 = np.array([0.0, 0.0, 0.0])
        vel_0 = np.array([0.0, 0.0, 0.0])

        # Tailsitter 悬停时机头朝上，推力抵消重力，即机体 X 轴指向世界 -Z。
        q_0 = zxy_euler_to_quaternion(0.0, 0.0, np.pi/2)
        omega_0 = np.array([0.0, 0.0, 0.0])
        omega_rotors = np.zeros(2)
    else:
        raise ValueError(f"未知初始状态模式: {initial_state_mode}")
    
    state = np.concatenate([pos_0, vel_0, q_0, omega_0])
    
    # 初始执行器状态
    delta_flaps = np.full(2, initial_flap_deflection)
    if hw["hw_active"] and initial_state_mode != "ground":
        omega_rotors = np.clip(omega_rotors, hw["omega_min"], hw["omega_max"])
    cmd_delay_buffer = (
        deque(
            [(omega_rotors.copy(), delta_flaps.copy())] * plant_delay_steps,
            maxlen=plant_delay_steps,
        )
        if (not use_hw_loop and plant_delay_steps > 0)
        else None
    )
    if use_hw_loop:
        motor_delay_steps = int(round(hw["motor_delay_s"] / dt_phys)) + plant_delay_steps * substeps
        servo_delay_steps = int(round(hw["servo_delay_s"] / dt_phys)) + plant_delay_steps * substeps
        motor_delay_buf = (
            deque([omega_rotors.copy()] * motor_delay_steps, maxlen=motor_delay_steps)
            if motor_delay_steps > 0
            else None
        )
        servo_delay_buf = (
            deque([delta_flaps.copy()] * servo_delay_steps, maxlen=servo_delay_steps)
            if servo_delay_steps > 0
            else None
        )
        dshot_period = 0.0 if hw["dshot_rate_hz"] is None else 1.0 / hw["dshot_rate_hz"]
        pwm_period = 0.0 if hw["servo_pwm_hz"] is None else 1.0 / hw["servo_pwm_hz"]
        next_dshot_time = 0.0
        next_pwm_time = 0.0
        latched_omega_cmd = omega_rotors.copy()
        latched_delta_cmd = delta_flaps.copy()
        erpm_rng = np.random.default_rng(np.random.SeedSequence([seed, 2]))
        erpm_meas = omega_rotors.copy()
        log_phys_flaps = [np.rad2deg(delta_flaps.copy())]
        log_phys_rotors = [omega_rotors.copy()]
    if estimate_motors or estimate_flaps:
        omega_rotors_est = omega_rotors.copy()
        delta_flaps_est = delta_flaps.copy()

    if initial_state_mode != "ground":
        R_i_to_b_0 = nom_dyn._quat_to_rot_matrix(q_0).T
        v_b_0 = R_i_to_b_0 @ vel_0
        f_alpha_lpf, m_lpf, _ = aero.compute_forces_and_moments(
            v_b_0,
            omega_rotors[0],
            omega_rotors[1],
            delta_flaps[0],
            delta_flaps[1],
        )
        state_dot_0 = nom_dyn.compute_state_derivatives(
            0.0,
            state,
            f_alpha_lpf,
            np.zeros(3),
            m_lpf,
            np.zeros(3),
            R_alpha_to_b,
        )
        a_lpf = state_dot_0[3:6].copy()
        a_lpf_tilde = a_lpf.copy()
    else:
        # === INDI 滤波器初始状态 (低通滤波后的历史值) ===
        a_lpf = np.array([0.0, 0.0, cfg.g])
        a_lpf_tilde = np.array([0.0, 0.0, cfg.g])
        f_alpha_lpf = np.zeros(3)
        m_lpf = np.zeros(3)

    # 论文 Sec. VI.A：IMU、电机转速和舵面测量使用完全相同的 15 Hz
    # 二阶 Butterworth 低通，避免 INDI 两侧产生额外相位差。舵面低通结果
    # 随后经过 1 Hz 二阶 Butterworth 高通，得到 Eq. (43) 的瞬态分量。
    acceleration_lpf_filter = SecondOrderButterworthFilter(
        cfg.indi_lpf_cutoff_hz,
        cfg.control_rate_hz,
        channels=3,
        filter_type="lowpass",
        initial_value=a_lpf,
    )
    angular_velocity_lpf_filter = SecondOrderButterworthFilter(
        cfg.indi_lpf_cutoff_hz,
        cfg.control_rate_hz,
        channels=3,
        filter_type="lowpass",
        initial_value=omega_0,
    )
    rotor_lpf_filter = SecondOrderButterworthFilter(
        cfg.indi_lpf_cutoff_hz,
        cfg.control_rate_hz,
        channels=2,
        filter_type="lowpass",
        initial_value=omega_rotors,
    )
    flap_lpf_filter = SecondOrderButterworthFilter(
        cfg.indi_lpf_cutoff_hz,
        cfg.control_rate_hz,
        channels=2,
        filter_type="lowpass",
        initial_value=delta_flaps,
    )
    flap_hpf_filter = SecondOrderButterworthFilter(
        cfg.flap_hpf_cutoff_hz,
        cfg.control_rate_hz,
        channels=2,
        filter_type="highpass",
        initial_value=delta_flaps,
    )

    if cascade:
        cascade.reset(pos_0, vel_0, omega_0)
        if initial_state_mode == "hover" and controller in ("adrc", "pid"):
            # 从名义静风配平推力得到初始加速度偏置，仅用于消除启动瞬态。
            u_trim = dyn._quat_to_rot_matrix(q_0)[:, 0]*thrust_0*cascade.thrust_factor/cfg.mass + cascade.gravity
            cascade.reset(pos_0, vel_0, omega_0, init_d_acc=-u_trim)
            if controller == "adrc":
                cascade.u_act = u_trim
        elif initial_state_mode == "hover" and controller == "iros2018":
            # 与 ADRC/PID 共享同一静风悬停配平点，避免未配平启动跳变混入抗风对比。
            u_trim_iros = (
                dyn._quat_to_rot_matrix(q_0)[:, 0] * thrust_0 / cfg.mass
                + np.array([0.0, 0.0, cfg.g])
            )
            m_trim_iros = np.array([0.0, cfg.c_mu_T * thrust_0, 0.0])
            cascade.reset(pos_0, vel_0, omega_0, init_d_acc=-u_trim_iros, init_d_m=m_trim_iros)
    omega_lpf = omega_0.copy()
    omega_dot_lpf = np.zeros(3)
    omega_rotors_lpf = omega_rotors.copy()
    delta_flaps_lpf = delta_flaps.copy()
    delta_flaps_hpf = np.zeros(2)
    delta_flaps_without_transient = delta_flaps.copy()
    indi_outer_tick = 0
    q_c_hold = None
    T_c_hold = 0.0
    omega_ref_hold = None
    
    # 记录数据用的列表
    log_t, log_pos, log_vel, log_acceleration = [], [], [], []
    log_euler, log_euler_command = [], []
    log_angular_velocity, log_angular_velocity_ref = [], []
    log_angular_acceleration, log_angular_acceleration_lpf = [], []
    log_angular_acceleration_command = []
    log_rotors, log_flaps = [], []
    log_x_ref, log_v_ref, log_a_ref, log_psi_ref = [], [], [], []
    
    print(f"开始仿真运行，轨迹: {trajectory_name}...")
    for step in range(steps):
        t = step * dt
        
        # 1. 解析当前状态
        pos = state[0:3]
        vel = state[3:6]
        q_true = state[6:10].copy()
        omega_curr = state[10:13].copy()
        R_b_to_i = dyn._quat_to_rot_matrix(q_true)
        R_i_to_b = R_b_to_i.T
        
        # 2. 从独立轨迹模块读取位置及其导数、偏航角和偏航角速度参考。
        x_ref, v_ref, a_ref, j_ref, psi_ref, psi_dot_ref = trajectory.sample(t)
        
        if noisy:
            if white_noise_grid is not None:
                n_idx = min(len(white_noise_grid) - 1, int(round(t * noise_clock_hz)))
                measurement_error = white_noise_grid[n_idx]
            else:
                measurement_error = noise[:, None] * rng.normal(size=(4, 3))
            pos, vel, omega_curr = np.array([pos, vel, omega_curr]) + measurement_error[:3]
        if att_std > 0:
            if att_error_grid is not None:
                n_idx = min(len(att_error_grid) - 1, int(round(t * noise_clock_hz)))
                att_error = att_error_grid[n_idx]
            elif cutoff is None:
                att_error = att_std * att_rng.normal(size=3)
            elif step > 0:
                att_error = att_alpha * att_error + att_innov * att_rng.normal(size=3)
            R_b_to_i_meas = R_b_to_i @ Rotation.from_rotvec(att_error).as_matrix()
            R_i_to_b_meas = R_b_to_i_meas.T
            q_meas = np.roll(Rotation.from_matrix(R_b_to_i_meas).as_quat(), 1)
            if np.dot(q_meas, q_true) < 0:
                q_meas = -q_meas
        else:
            q_meas, R_b_to_i_meas, R_i_to_b_meas = q_true, R_b_to_i, R_i_to_b
        v_b = R_i_to_b_meas @ vel
        diag = {}
        if cascade:
            omega_cmd, delta_cmd, diag = cascade.step(pos, vel, q_meas, omega_curr,
                                                       x_ref, v_ref, a_ref, psi_ref, dt)
            q_c = np.roll(Rotation.from_matrix(diag["R_d"]).as_quat(), 1)
            omega_ref = diag["omega_ref"]
            omega_dot_c = diag["omega_dot_c"]
            info = diag["alloc_info"]
        else:
            # 3-4. 外环控制与微分平坦变换（支持 outer_loop_divider 分频）
            if outer_divider == 1 or indi_outer_tick % outer_divider == 0 or q_c_hold is None:
                a_c = pos_ctrl.compute_acceleration_command(x_ref, v_ref, a_ref, pos, vel, a_lpf_tilde, R_b_to_i_meas)
                f_c_i = indi_lin.compute_force_command(a_c, a_lpf_tilde, f_alpha_lpf, R_b_to_i_meas, R_alpha_to_b)
                delta_sum = np.sum(delta_flaps_without_transient)
                q_c, T_c = att_flat.compute_desired_attitude_and_thrust(f_c_i, vel, delta_sum, psi_ref, q_meas)
                f_ref_i = cfg.mass * (a_ref - np.array([0.0, 0.0, cfg.g]))
                _, _, phi_ref, theta_bar_ref = att_flat.compute_desired_attitude_and_thrust(
                    f_ref_i,
                    v_ref,
                    delta_sum,
                    psi_ref,
                    q_meas,
                    return_angles=True,
                )
                omega_ref = att_flat.compute_feedforward_angular_velocity(
                    v_ref, a_ref, j_ref, psi_ref, psi_dot_ref, f_ref_i, phi_ref, theta_bar_ref, delta_sum
                )
                if outer_divider > 1:
                    q_c_hold, T_c_hold, omega_ref_hold = q_c, T_c, omega_ref
            else:
                q_c, T_c, omega_ref = q_c_hold, T_c_hold, omega_ref_hold
            indi_outer_tick += 1

            # 5. 内环控制 (姿态 -> 期望角加速度 -> INDI 期望力矩)
            omega_dot_c = att_pd.compute_angular_acceleration_command(
                q_meas, q_c, omega_lpf, omega_ref
            )
            m_c = indi_ang.compute_moment_command(omega_dot_c, omega_dot_lpf, m_lpf)

            # 6. 控制分配 (推力、力矩 -> 电机转速、舵偏)
            omega_cmd, delta_cmd = allocator.allocate_controls(T_c, m_c, v_b)
            w_min_sat = hw["omega_min"] if hw["hw_active"] else cfg.omega_min
            w_max_sat = hw["omega_max"] if hw["hw_active"] else cfg.omega_max
            info = dict(motor_saturated=bool(np.any((omega_cmd <= w_min_sat+1e-9) |
                                                     (omega_cmd >= w_max_sat-1e-9))),
                        flap_saturated=bool(max(abs(delta_cmd)) >= cfg.delta_max-1e-10))
        true_pos = state[:3].copy()
        true_vel = state[3:6].copy()
        true_omega = state[10:13].copy()
        if not use_hw_loop:
            # 模拟电机和舵机的不同一阶动态。舵面另施加带载角速率
            # 限制，避免单个仿真步内产生不可实现的大幅跳变；若设置纯延迟，仅延迟物理被控对象指令。
            if cmd_delay_buffer is not None:
                plant_omega_cmd, plant_delta_cmd = cmd_delay_buffer[0]
                cmd_delay_buffer.append((omega_cmd.copy(), delta_cmd.copy()))
            else:
                plant_omega_cmd, plant_delta_cmd = omega_cmd, delta_cmd
            omega_rotors, delta_flaps = _advance_actuators(
                omega_rotors, delta_flaps, plant_omega_cmd, plant_delta_cmd,
                plant_gains, dt, cfg, servo_rate_max=plant_servo_rate_max,
            )

            # 7. 物理环境计算真实的受力与力矩
            truth = {}
            if plant:
                f_alpha_real, m_body_real, f_ext, m_ext, truth = plant.loads(
                    t, state, R_b_to_i, omega_rotors, delta_flaps)
            else:
                f_alpha_real, m_body_real, _ = aero.compute_forces_and_moments(
                    R_i_to_b @ state[3:6], *omega_rotors, *delta_flaps)
                f_ext, m_ext = np.zeros(3), np.zeros(3)
            state_dot = dyn.compute_state_derivatives(t, state, f_alpha_real, f_ext, m_body_real, m_ext, R_alpha_to_b)
            state_for_diag = state
            state = rk4_step(dyn, state, f_alpha_real, f_ext, m_body_real, m_ext, R_alpha_to_b, dt)
            state_valid = np.isfinite(state).all() and np.linalg.norm(state[:3]) <= 1e4
            if state[2] > 0.0:
                state[2] = 0.0
                if state[5] > 0.0:
                    state[5] = 0.0
        else:
            if hw["hw_active"] and cascade:
                info = dict(info)
                info["motor_saturated"] = bool(
                    info["motor_saturated"]
                    or np.any(
                        (omega_cmd <= hw["omega_min"] + 1e-9)
                        | (omega_cmd >= hw["omega_max"] - 1e-9)
                    )
                )
            state_valid = True
            truth = {}
            state_dot = None
            state_for_diag = state
            for sub in range(substeps):
                t_sub = t + sub * dt_phys
                if dshot_period <= 0.0 or t_sub + 1e-12 >= next_dshot_time:
                    cmd_m = np.clip(omega_cmd, hw["omega_min"], hw["omega_max"])
                    if hw["dshot_steps"] is not None:
                        step_w = (hw["omega_max"] - hw["omega_min"]) / (hw["dshot_steps"] - 1)
                        cmd_m = hw["omega_min"] + np.round((cmd_m - hw["omega_min"]) / step_w) * step_w
                        cmd_m = np.clip(cmd_m, hw["omega_min"], hw["omega_max"])
                    latched_omega_cmd = cmd_m
                    if dshot_period > 0.0:
                        while next_dshot_time <= t_sub + 1e-12:
                            next_dshot_time += dshot_period
                if pwm_period <= 0.0 or t_sub + 1e-12 >= next_pwm_time:
                    cmd_s = np.clip(delta_cmd, -cfg.delta_max, cfg.delta_max)
                    if hw["servo_pwm_step_rad"] > 0.0:
                        q_s = hw["servo_pwm_step_rad"]
                        cmd_s = np.clip(np.round(cmd_s / q_s) * q_s, -cfg.delta_max, cfg.delta_max)
                    latched_delta_cmd = cmd_s
                    if pwm_period > 0.0:
                        while next_pwm_time <= t_sub + 1e-12:
                            next_pwm_time += pwm_period

                if motor_delay_buf is not None:
                    eff_m_cmd = motor_delay_buf[0]
                    motor_delay_buf.append(latched_omega_cmd.copy())
                else:
                    eff_m_cmd = latched_omega_cmd
                if servo_delay_buf is not None:
                    eff_s_cmd = servo_delay_buf[0]
                    servo_delay_buf.append(latched_delta_cmd.copy())
                else:
                    eff_s_cmd = latched_delta_cmd

                omega_rotors, delta_flaps = _advance_actuators(
                    omega_rotors, delta_flaps, eff_m_cmd, eff_s_cmd,
                    plant_gains, dt_phys, cfg,
                    servo_rate_max=plant_servo_rate_max,
                    omega_min=hw["omega_min"],
                    omega_max=hw["omega_max"],
                )
                log_phys_rotors.append(omega_rotors.copy())
                log_phys_flaps.append(np.rad2deg(delta_flaps.copy()))

                R_sub = dyn._quat_to_rot_matrix(state[6:10])
                if plant:
                    f_alpha_real, m_body_real, f_ext, m_ext, truth_sub = plant.loads(
                        t_sub, state, R_sub, omega_rotors, delta_flaps
                    )
                else:
                    f_alpha_real, m_body_real, _ = aero.compute_forces_and_moments(
                        R_sub.T @ state[3:6], *omega_rotors, *delta_flaps
                    )
                    f_ext, m_ext, truth_sub = np.zeros(3), np.zeros(3), {}
                s_dot_sub = dyn.compute_state_derivatives(
                    t_sub, state, f_alpha_real, f_ext, m_body_real, m_ext, R_alpha_to_b
                )
                if sub == 0:
                    truth = truth_sub
                    state_dot = s_dot_sub
                    state_for_diag = state.copy()
                else:
                    state_dot = s_dot_sub
                state = rk4_step(
                    dyn, state, f_alpha_real, f_ext, m_body_real, m_ext, R_alpha_to_b, dt_phys
                )
                if state[2] > 0.0:
                    state[2] = 0.0
                    if state[5] > 0.0:
                        state[5] = 0.0
                if not np.isfinite(state).all() or np.linalg.norm(state[:3]) > 1e4:
                    state_valid = False
                    break

        if cascade or plant or trajectory_name.startswith("hover"):
            for key in ("wind_i", "f_wind_ext_i", "m_wind_ext_b", "f_ext_i", "m_ext_b"):
                extra_log[key].append(truth.get(key, np.zeros(3)))
            for key in ("flap_saturated", "motor_saturated"):
                extra_log[key].append(info[key])
            extra_log["tilt_deg"].append(np.rad2deg(np.arccos(np.clip(-R_b_to_i[2,0], -1, 1))))
            if controller == "iros2018":
                for key in ("euler_v", "euler_v_des", "td_y1", "td_y2", "eso_z1", "eso_z2", "eso_z3"):
                    extra_log[key].append(diag[key])
            if controller == "adrc":
                for key in ("d_acc_est", "d_moment_est"):
                    extra_log[key].append(diag[key])
                extra_log["d_acc_true"].append(state_dot[3:6]-diag["u_act"])
                if same_inertia:
                    d_moment_true = m_body_real + m_ext - diag["m_act"]
                else:
                    omega_b = state_for_diag[10:13]
                    d_moment_true = (
                        nom_J @ state_dot[10:13]
                        + np.cross(omega_b, nom_J @ omega_b)
                        - diag["m_act"]
                    )
                extra_log["d_moment_true"].append(d_moment_true)

        a_real_i = state_dot[3:6]
        # (b) IMU 角速度使用同一个主低通。论文中的角加速度反馈由低通
        #     角速度数值微分获得，而不是直接低通理想角加速度。
        omega_lpf_previous = omega_lpf.copy()
        omega_lpf = angular_velocity_lpf_filter.update(omega_curr)
        omega_dot_lpf = (omega_lpf - omega_lpf_previous) / dt

        if not cascade:
            measured_acc = a_real_i + measurement_error[3]
            if noisy:
                extra_log["measured_acceleration"].append(measured_acc)
        if not cascade and state_valid:
            # 9. 更新 INDI 传感器滤波状态（论文 Sec. IV、VI.A）
            # (a) 世界系实际加速度 (= v_dot, 已含重力, 对应论文 a_lpf)。
            a_lpf = acceleration_lpf_filter.update(measured_acc)

            # (c) 对执行器测量施加与 IMU 完全相同的主低通，匹配相位延迟。
            if estimate_motors or estimate_flaps:
                omega_rotors_est, delta_flaps_est = _advance_actuators(
                    omega_rotors_est, delta_flaps_est, omega_cmd, delta_cmd,
                    nominal_gains, dt, cfg,
                )
            if use_hw_loop and not estimate_motors:
                rr = hw["erpm_round_robin_channels"]
                phases = (0, 2) if rr >= 4 else (0, 1 % rr)
                for ch, phase in enumerate(phases):
                    if step % rr == phase:
                        val = omega_rotors[ch]
                        if hw["erpm_noise_std"] > 0.0:
                            val += erpm_rng.normal(0.0, hw["erpm_noise_std"])
                        erpm_meas[ch] = np.clip(val, hw["omega_min"], hw["omega_max"])
                rotor_sample = erpm_meas
            else:
                rotor_sample = omega_rotors_est if estimate_motors else omega_rotors
            omega_rotors_lpf = rotor_lpf_filter.update(rotor_sample)
            delta_flaps_lpf = flap_lpf_filter.update(
                delta_flaps_est if estimate_flaps else delta_flaps
            )

            # 论文 Eq. (43)：主低通后的舵面偏角再经过 1 Hz 二阶高通，得到
            # 瞬态分量；不含瞬态的舵面量用于 Eq. (46) 和平坦性变换。
            delta_flaps_hpf = flap_hpf_filter.update(delta_flaps_lpf)
            delta_flaps_without_transient = delta_flaps_lpf - delta_flaps_hpf

            # Eq. (46) 的 f_lpf 必须使用“不含瞬态”的舵面分量；角加速度 INDI
            # 则使用普通低通舵面分量。二者均由滤波后的执行器测量重新计算，
            # 而不是直接低通仿真环境给出的真实合力/力矩。
            f_alpha_lpf, _, _ = aero.compute_forces_and_moments(
                v_b,
                omega_rotors_lpf[0],
                omega_rotors_lpf[1],
                delta_flaps_without_transient[0],
                delta_flaps_without_transient[1],
            )
            _, m_lpf, _ = aero.compute_forces_and_moments(
                v_b,
                omega_rotors_lpf[0],
                omega_rotors_lpf[1],
                delta_flaps_lpf[0],
                delta_flaps_lpf[1],
            )
            _, _, f_delta_hpf = aero.compute_forces_and_moments(
                v_b,
                omega_rotors_lpf[0],
                omega_rotors_lpf[1],
                delta_flaps_hpf[0],
                delta_flaps_hpf[1],
            )

            # (d) 瞬态襟翼加速度修正 (论文 Eq. 43):
            #     a_tilde_lpf = a_lpf - m^-1 * R_alpha^i * f_delta_hpf^alpha
            R_alpha_to_i = R_b_to_i_meas @ R_alpha_to_b
            a_lpf_tilde = a_lpf - (1.0 / cfg.mass) * (R_alpha_to_i @ f_delta_hpf)

        # 记录日志
        log_t.append(t)
        if att_std > 0:
            extra_log["measured_attitude_error"].append(att_error.copy())
        log_pos.append(true_pos)
        log_vel.append(true_vel)
        log_x_ref.append(x_ref)
        log_v_ref.append(v_ref)
        log_a_ref.append(a_ref)
        log_psi_ref.append(psi_ref)
        log_acceleration.append(a_real_i.copy())
        log_euler.append(np.rad2deg(zxy_euler_from_quaternion(q_true)))
        log_euler_command.append(np.rad2deg(zxy_euler_from_quaternion(q_c)))
        log_angular_velocity.append(true_omega)
        log_angular_velocity_ref.append(omega_ref.copy())
        log_angular_acceleration.append(state_dot[10:13].copy())
        log_angular_acceleration_lpf.append(omega_dot_lpf.copy())
        log_angular_acceleration_command.append(omega_dot_c.copy())
        log_rotors.append(omega_rotors.copy())
        log_flaps.append(np.rad2deg(delta_flaps))
        if not state_valid:
            print(f"积分发散，仿真在 {t + dt:.3f} s 停止。")
            break

    print("仿真结束，正在绘图...")
    
    # === 绘图 ===
    log_t = np.array(log_t)
    log_pos = np.array(log_pos)
    log_vel = np.array(log_vel)
    log_x_ref = np.array(log_x_ref)
    log_v_ref = np.array(log_v_ref)
    log_a_ref = np.array(log_a_ref)
    log_psi_ref = np.array(log_psi_ref)
    log_acceleration = np.array(log_acceleration)
    log_euler = np.array(log_euler)
    log_euler_command = np.array(log_euler_command)
    log_angular_velocity = np.array(log_angular_velocity)
    log_angular_velocity_ref = np.array(log_angular_velocity_ref)
    log_angular_acceleration = np.array(log_angular_acceleration)
    log_angular_acceleration_lpf = np.array(log_angular_acceleration_lpf)
    log_angular_acceleration_command = np.array(log_angular_acceleration_command)
    log_rotors = np.array(log_rotors)
    log_flaps = np.array(log_flaps)

    # 保存独立动画程序所需的时序日志。欧拉角顺序固定为 [psi, phi, theta]，
    # 单位为度；位置采用仿真使用的世界 NED 坐标系。
    np.savez_compressed(
        log_path,
        **extra_log,
        time=log_t,
        position=log_pos,
        velocity=log_vel,
        acceleration=log_acceleration,
        position_ref=log_x_ref,
        velocity_ref=log_v_ref,
        acceleration_ref=log_a_ref,
        psi_ref=log_psi_ref,
        euler_deg=log_euler,
        euler_command_deg=log_euler_command,
        angular_velocity=log_angular_velocity,
        angular_velocity_ref=log_angular_velocity_ref,
        angular_acceleration=log_angular_acceleration,
        angular_acceleration_lpf=log_angular_acceleration_lpf,
        angular_acceleration_command=log_angular_acceleration_command,
        rotor_speed=log_rotors,
        flap_deg=log_flaps,
        coordinate_frame=np.array("NED"),
        euler_sequence=np.array("ZXY"),
    )
    print(f"仿真日志已保存到 {log_path}")

    # 位置跟踪误差统计 (RMS / 最大)
    pos_err_norm = np.linalg.norm(log_x_ref - log_pos, axis=1)
    print(f"位置跟踪误差:  RMS = {np.sqrt(np.mean(pos_err_norm**2)):.3f} m,  最大 = {pos_err_norm.max():.3f} m")

    speed_actual = np.linalg.norm(log_vel, axis=1)
    speed_reference = np.linalg.norm(log_v_ref, axis=1)
    yaw_actual = np.deg2rad(log_euler[:, 0])
    yaw_error = (yaw_actual - log_psi_ref + np.pi) % (2.0 * np.pi) - np.pi
    differential_thrust = cfg.c_T * (
        log_rotors[:, 0] ** 2 - log_rotors[:, 1] ** 2
    )
    reference_specific_force = np.linalg.norm(
        log_a_ref - np.array([0.0, 0.0, cfg.g]), axis=1
    ) / cfg.g
    
    plt.figure(figsize=(12, 10))
    
    plt.subplot(3, 1, 1)
    plt.plot(log_t, log_pos[:, 0], label='X (Forward)')
    plt.plot(log_t, log_pos[:, 1], label='Y (Right)')
    plt.plot(log_t, log_pos[:, 2], label='Z (Down)')
    plt.axhline(-10, color='r', linestyle='--', alpha=0.5, label='Hover Alt (-10m)')
    plt.ylabel('Position (m)')
    plt.legend()
    plt.grid()
    plt.title(f'Tailsitter Simulation: {trajectory_name}')
    
    plt.subplot(3, 1, 2)
    plt.plot(log_t, log_euler[:, 0], label='Yaw (deg)')
    plt.plot(log_t, log_euler[:, 1], label='Roll (deg)')
    plt.plot(log_t, log_euler[:, 2], label='Pitch (deg)')
    plt.ylabel('Euler Angles (deg)')
    plt.legend()
    plt.grid()
    
    plt.subplot(3, 1, 3)
    plt.plot(log_t, log_rotors[:, 0], label='Rotor 1 (rad/s)')
    plt.plot(log_t, log_rotors[:, 1], label='Rotor 2 (rad/s)')
    plt.plot(log_t, log_flaps[:, 0]*10, label='Flap 1 (deg x10)')
    plt.plot(log_t, log_flaps[:, 1]*10, label='Flap 2 (deg x10)')
    plt.ylabel('Actuator Commands')
    plt.xlabel('Time (s)')
    plt.legend()
    plt.grid()
    
    plt.tight_layout()
    if show_plot:
        plt.show()
    else:
        plt.close()

    if use_hw_loop and len(log_phys_flaps) > 1:
        phys_f = np.asarray(log_phys_flaps)
        phys_r = np.asarray(log_phys_rotors)
        phys_flap_rate_rms = float(np.sqrt(np.mean((np.diff(phys_f, axis=0) / dt_phys) ** 2)))
        phys_rotor_rate_rms = float(np.sqrt(np.mean((np.diff(phys_r, axis=0) / dt_phys) ** 2)))
    elif len(log_flaps) > 1:
        phys_flap_rate_rms = float(np.sqrt(np.mean((np.diff(log_flaps, axis=0) / dt) ** 2)))
        phys_rotor_rate_rms = float(np.sqrt(np.mean((np.diff(log_rotors, axis=0) / dt) ** 2)))
    else:
        phys_flap_rate_rms = 0.0
        phys_rotor_rate_rms = 0.0

    return {
        "trajectory": trajectory_name,
        "rms_position_error": float(np.sqrt(np.mean(pos_err_norm**2))),
        "max_position_error": float(pos_err_norm.max()),
        "rms_yaw_error_deg": float(
            np.rad2deg(np.sqrt(np.mean(yaw_error**2)))
        ),
        "min_actual_speed": float(speed_actual.min()),
        "max_actual_speed": float(speed_actual.max()),
        "min_reference_speed": float(speed_reference.min()),
        "max_reference_speed": float(speed_reference.max()),
        "max_reference_specific_force_g": float(reference_specific_force.max()),
        "max_rotor_speed": float(np.max(log_rotors)),
        "max_abs_flap_deg": float(np.max(np.abs(log_flaps))),
        "max_abs_differential_thrust": float(
            np.max(np.abs(differential_thrust))
        ),
        "phys_flap_rate_rms_deg_s": phys_flap_rate_rms,
        "phys_rotor_rate_rms_rad_s2": phys_rotor_rate_rms,
        "finite": bool(
            state_valid
            and np.all(np.isfinite(log_pos))
            and np.all(np.isfinite(log_euler))
        ),
        "duration": float(t_end if state_valid else log_t[-1]),
    }

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tailsitter 全系统闭环仿真")
    parser.add_argument(
        "--trajectory",
        choices=(
            "hover", "hover-step",
            "segments",
            "lemniscate",
            "knife-edge-transition",
            "circle-coordinated",
            "circle-knife-edge",
            "circular-knife-edge",
            "transition-to-forward",
            "transition-to-hover",
            "differential-turn",
        ),
        default="segments",
        help="选择分段轨迹或论文中的试验轨迹",
    )
    parser.add_argument("--laps", type=int, help="闭合轨迹圈数；省略时使用论文默认值")
    parser.add_argument(
        "--speed", type=float, help="覆盖所选轨迹的默认参考速度 (m/s)"
    )
    parser.add_argument(
        "--lap-time", type=float, help="覆盖双纽线或椭圆跑道的单圈时间 (s)"
    )
    parser.add_argument("--log", default="flight_log.npz", help="NPZ 日志输出路径")
    parser.add_argument("--no-show", action="store_true", help="仿真后不打开绘图窗口")
    parser.add_argument("--controller", choices=("indi", "adrc", "pid", "iros2018"), default="indi")
    parser.add_argument("--wind", choices=WIND_NAMES, default="none")
    parser.add_argument("--indi-actuator-model", action="store_true",
                        help="使用名义执行器模型估计 INDI 转速和舵角")
    args = parser.parse_args()
    settings = default_wind_settings(args.wind)
    settings.indi_use_actuator_model = args.indi_actuator_model
    main(
        args.trajectory,
        args.laps,
        args.speed,
        args.lap_time,
        args.log,
        not args.no_show,
        controller=args.controller, wind=args.wind, config=settings,
    )
