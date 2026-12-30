"""被控对象的相对来流、气动摄动与载荷诊断。"""

from copy import deepcopy

import numpy as np

from environment.aerodynamics import Aerodynamics
from environment.wind import (
    CompositeWind,
    ConstantWind,
    DrydenTurbulenceWind,
    NoWind,
    OneCosineGustWind,
)

WIND_NAMES = ("none", "const_normal", "const_span", "gust_1cos", "dryden", "composite")


def default_wind_settings(name):
    """CLI 与对照实验共用工况；显式 config 可以覆盖所有摄动。"""
    from config import TailsitterConfig

    cfg = TailsitterConfig()
    if name in ("const_span", "composite"):
        cfg.plant_c_Y_side = 0.10
    if name == "composite":
        cfg.plant_flap_effectiveness_scale = 0.75
        cfg.plant_cp_offset_b = np.array([0.035, 0.01, 0.0])
        cfg.plant_ang_damping = np.full(3, 0.002)
    return cfg


def wind_profile(name, turbulence_dt=0.008):
    """基准风场在独立的 125 Hz 时钟上生成，以便更换控制采样率时重放。"""
    if callable(getattr(name, "update", None)):
        if hasattr(name, "reset"):
            name.reset()
        return name
    if name == "none":
        return NoWind()
    if name == "const_normal":
        # 45 度倾角约束下保留静态配平余量。
        return ConstantWind([3.5, 0, 0])
    if name == "const_span":
        return ConstantWind([0, 5, 0])
    if name == "gust_1cos":
        return OneCosineGustWind([5, 0, 0], 3, 2)
    if name == "dryden":
        return DrydenTurbulenceWind(dt=turbulence_dt)
    if name == "composite":
        return CompositeWind(
            [
                DrydenTurbulenceWind(mean_speed=2.3, dt=turbulence_dt),
                OneCosineGustWind([2, 2, 0], 3, 2),
            ]
        )
    raise ValueError(f"未知风场 {name}")


def _scalar(value, name, *, positive=False, nonnegative=False):
    """校验有限标量浮点参数（拒绝布尔值）。"""
    if isinstance(value, (bool, np.bool_)) or np.ndim(value) != 0:
        raise ValueError(f"{name} 必须为有限标量")
    val = float(value)
    if not np.isfinite(val):
        raise ValueError(f"{name} 必须为有限标量")
    if positive and val <= 0.0:
        raise ValueError(f"{name} 必须为正数")
    if nonnegative and val < 0.0:
        raise ValueError(f"{name} 必须为非负数")
    return val


def _pair(value, name, *, positive=False, nonnegative=False):
    """校验标量或长度为 2 的有限浮点参数（拒绝布尔值）。"""
    arr = np.asarray(value)
    if arr.dtype == bool:
        raise ValueError(f"{name} 不能为布尔值")
    if arr.ndim == 0:
        pair = np.full(2, float(arr), dtype=float)
    elif arr.shape == (2,):
        pair = arr.astype(float)
    else:
        raise ValueError(f"{name} 必须为标量或长度为 2 的向量")
    if not np.isfinite(pair).all():
        raise ValueError(f"{name} 必须为有限值")
    if positive and np.any(pair <= 0.0):
        raise ValueError(f"{name} 必须全部为正数")
    if nonnegative and np.any(pair < 0.0):
        raise ValueError(f"{name} 必须全部为非负数")
    return pair


def resolve_plant_inertia_and_mass(nominal, settings):
    """解析被控对象真实质量与 3x3 惯量矩阵，保持对称正定性。"""
    mass_scale = _scalar(settings.plant_mass_scale, "plant_mass_scale", positive=True)
    mass = float(nominal.mass) * mass_scale
    nom_J = np.asarray(nominal.inertia_matrix, dtype=float)
    if settings.plant_inertia_matrix is not None:
        raw = np.asarray(settings.plant_inertia_matrix)
        if raw.dtype == bool or raw.shape != (3, 3):
            raise ValueError("plant_inertia_matrix 必须为 3x3 数值矩阵")
        J = raw.astype(float)
        if not np.isfinite(J).all():
            raise ValueError("plant_inertia_matrix 必须全部为有限值")
        if not np.allclose(J, J.T, rtol=1e-9, atol=1e-12):
            raise ValueError("plant_inertia_matrix 必须对称")
        if np.any(np.linalg.eigvalsh(0.5 * (J + J.T)) <= 0.0):
            raise ValueError("plant_inertia_matrix 必须正定")
        J = J.copy()
    else:
        raw = np.asarray(settings.plant_inertia_scale)
        if raw.dtype == bool:
            raise ValueError("plant_inertia_scale 不能为布尔值")
        if raw.ndim == 0:
            sv = np.full(3, float(raw), dtype=float)
        elif raw.shape == (3,):
            sv = raw.astype(float)
        else:
            raise ValueError("plant_inertia_scale 必须为标量或长度为 3 的向量")
        if not np.isfinite(sv).all() or np.any(sv <= 0.0):
            raise ValueError("plant_inertia_scale 必须为有限正数")
        d = np.sqrt(sv)
        J = (d[:, None] * nom_J) * d[None, :]
    return mass, J


def resolve_plant_actuator_params(nominal, settings):
    """解析舵面零位偏置、机械回程间隙、真实舵速上限和纯传输延迟步数。"""
    bias = _pair(settings.plant_flap_bias_rad, "plant_flap_bias_rad")
    hyst = _pair(
        settings.plant_flap_hysteresis_rad,
        "plant_flap_hysteresis_rad",
        nonnegative=True,
    )
    if settings.plant_servo_rate_max is None:
        rate_max = _scalar(nominal.servo_rate_max, "servo_rate_max", positive=True)
    else:
        raw_rate = np.asarray(settings.plant_servo_rate_max)
        if raw_rate.ndim == 0:
            rate_max = _scalar(
                settings.plant_servo_rate_max, "plant_servo_rate_max", positive=True
            )
        else:
            rate_max = _pair(
                settings.plant_servo_rate_max, "plant_servo_rate_max", positive=True
            )
    steps = settings.plant_actuator_delay_steps
    if isinstance(steps, (bool, np.bool_)) or not isinstance(steps, (int, np.integer)):
        raise ValueError("plant_actuator_delay_steps 必须为非负整数")
    if steps < 0:
        raise ValueError("plant_actuator_delay_steps 必须为非负整数")
    return bias, hyst, rate_max, int(steps)


def resolve_plant_hardware_params(nominal, settings):
    """解析电调/电机/舵机硬件约束参数并返回校验后的字典及 hw_active 标记。"""
    def _opt_pos(val, name):
        return None if val is None else _scalar(val, name, positive=True)

    def _int_ge(val, name, minimum):
        if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
            raise ValueError(f"{name} 必须为不小于 {minimum} 的整数")
        if int(val) < minimum:
            raise ValueError(f"{name} 必须为不小于 {minimum} 的整数")
        return int(val)

    min_physics_rate_hz = _opt_pos(
        settings.plant_min_physics_rate_hz, "plant_min_physics_rate_hz"
    )
    sync_noise_clock_hz = _opt_pos(
        settings.plant_sync_noise_clock_hz, "plant_sync_noise_clock_hz"
    )
    omega_min = (
        _scalar(nominal.omega_min, "omega_min", nonnegative=True)
        if settings.plant_omega_min is None
        else _scalar(settings.plant_omega_min, "plant_omega_min", nonnegative=True)
    )
    omega_max = (
        _scalar(nominal.omega_max, "omega_max", positive=True)
        if settings.plant_omega_max is None
        else _scalar(settings.plant_omega_max, "plant_omega_max", positive=True)
    )
    if omega_max <= omega_min:
        raise ValueError("plant_omega_max 必须大于 plant_omega_min")
    dshot_steps = (
        None
        if settings.plant_dshot_steps is None
        else _int_ge(settings.plant_dshot_steps, "plant_dshot_steps", 2)
    )
    dshot_rate_hz = _opt_pos(settings.plant_dshot_rate_hz, "plant_dshot_rate_hz")
    motor_delay_s = _scalar(
        settings.plant_motor_delay_s, "plant_motor_delay_s", nonnegative=True
    )
    servo_pwm_hz = _opt_pos(settings.plant_servo_pwm_hz, "plant_servo_pwm_hz")
    servo_pwm_step_rad = _scalar(
        settings.plant_servo_pwm_step_rad,
        "plant_servo_pwm_step_rad",
        nonnegative=True,
    )
    servo_delay_s = _scalar(
        settings.plant_servo_delay_s, "plant_servo_delay_s", nonnegative=True
    )
    erpm_rr = _int_ge(
        settings.plant_erpm_round_robin_channels,
        "plant_erpm_round_robin_channels",
        1,
    )
    erpm_noise_std = _scalar(
        settings.plant_erpm_noise_std, "plant_erpm_noise_std", nonnegative=True
    )
    hw_active = bool(
        min_physics_rate_hz is not None
        or sync_noise_clock_hz is not None
        or settings.plant_omega_min is not None
        or settings.plant_omega_max is not None
        or dshot_steps is not None
        or dshot_rate_hz is not None
        or motor_delay_s > 0.0
        or servo_pwm_hz is not None
        or servo_pwm_step_rad > 0.0
        or servo_delay_s > 0.0
        or erpm_rr > 1
        or erpm_noise_std > 0.0
    )
    return {
        "min_physics_rate_hz": min_physics_rate_hz,
        "sync_noise_clock_hz": sync_noise_clock_hz,
        "omega_min": omega_min,
        "omega_max": omega_max,
        "dshot_steps": dshot_steps,
        "dshot_rate_hz": dshot_rate_hz,
        "motor_delay_s": motor_delay_s,
        "servo_pwm_hz": servo_pwm_hz,
        "servo_pwm_step_rad": servo_pwm_step_rad,
        "servo_delay_s": servo_delay_s,
        "erpm_round_robin_channels": erpm_rr,
        "erpm_noise_std": erpm_noise_std,
        "hw_active": hw_active,
    }


def hardware_preset_settings(wind="composite", *, voltage_sag=False, erpm_round_robin=4):
    """返回微空 55A AM32 + 双向 DShot300 + F60PRO V KV1750 + 50 Hz 舵机的实机约束配置。"""
    cfg = default_wind_settings(wind)
    cfg.plant_min_physics_rate_hz = 1000.0
    cfg.plant_sync_noise_clock_hz = 2000.0
    cfg.plant_omega_min = 236.0
    cfg.plant_omega_max = 1685.0 if voltage_sag else 1747.0
    cfg.plant_dshot_steps = 2000
    cfg.plant_dshot_rate_hz = 4000.0
    cfg.plant_motor_delay_s = 0.0045
    cfg.plant_motor_time_constant = (
        np.array([0.046, 0.050]) if voltage_sag else np.array([0.0385, 0.0430])
    )
    cfg.plant_servo_pwm_hz = 50.0
    cfg.plant_servo_pwm_step_rad = float(np.deg2rad(0.089))
    cfg.plant_servo_delay_s = 0.0015
    cfg.plant_servo_time_constant = np.array([0.022, 0.028])
    cfg.plant_servo_rate_max = np.array([np.deg2rad(526.0), np.deg2rad(413.15)])
    cfg.plant_flap_hysteresis_rad = np.deg2rad([0.82, 1.98])
    cfg.plant_flap_bias_rad = np.deg2rad([0.4, -0.5])
    cfg.plant_erpm_round_robin_channels = int(erpm_round_robin)
    cfg.plant_erpm_noise_std = 9.4
    return cfg


def has_plant_perturbation(settings):
    """判断配置中是否启用了气动或执行器静/动态建模摄动。"""
    return bool(
        settings.plant_c_DV is not None
        or settings.plant_c_Y_side
        or np.any(settings.plant_cp_offset_b)
        or np.any(settings.plant_ang_damping)
        or settings.plant_flap_effectiveness_scale != 1.0
        or np.any(np.asarray(settings.plant_c_T_scale, dtype=float) != 1.0)
        or settings.plant_c_LT_scale != 1.0
        or settings.plant_c_LV_scale != 1.0
        or settings.plant_c_DT is not None
        or settings.plant_c_mu_T is not None
        or np.any(settings.plant_flap_bias_rad)
        or np.any(settings.plant_flap_hysteresis_rad)
    )


class WindPlant:
    """根据 NED 相对来流、名义参数与指定摄动计算被控对象的载荷。"""

    def __init__(self, nominal, settings, profile, alpha_to_body):
        cfg = deepcopy(nominal)
        if settings.plant_c_DV is not None:
            cfg.c_DV = _scalar(settings.plant_c_DV, "plant_c_DV", nonnegative=True)
        if settings.plant_c_DT is not None:
            c_dt = _scalar(settings.plant_c_DT, "plant_c_DT", nonnegative=True)
            if c_dt >= 1.0:
                raise ValueError("plant_c_DT 必须满足 0 <= c_DT < 1")
            cfg.c_DT = c_dt
        if settings.plant_c_mu_T is not None:
            cfg.c_mu_T = _scalar(settings.plant_c_mu_T, "plant_c_mu_T")
        scale = _scalar(
            settings.plant_flap_effectiveness_scale,
            "plant_flap_effectiveness_scale",
            nonnegative=True,
        )
        c_lt_scale = _scalar(
            settings.plant_c_LT_scale, "plant_c_LT_scale", positive=True
        )
        c_lv_scale = _scalar(
            settings.plant_c_LV_scale, "plant_c_LV_scale", positive=True
        )
        c_t_scale = _pair(settings.plant_c_T_scale, "plant_c_T_scale", positive=True)
        self.rotor_scale = np.sqrt(c_t_scale)
        self.flap_bias = _pair(settings.plant_flap_bias_rad, "plant_flap_bias_rad")
        self.flap_hysteresis = _pair(
            settings.plant_flap_hysteresis_rad,
            "plant_flap_hysteresis_rad",
            nonnegative=True,
        )
        self._hinge_flaps = None
        cfg.c_LT *= c_lt_scale
        cfg.c_LV *= c_lv_scale
        cfg.c_LT_delta *= scale
        cfg.c_LV_delta *= scale
        self.actual = Aerodynamics(cfg)
        self.nominal = Aerodynamics(nominal)
        self.profile = profile
        self.rotation = alpha_to_body
        self.side = settings.plant_c_Y_side
        self.offset = np.asarray(settings.plant_cp_offset_b, dtype=float)
        self.damping = np.asarray(settings.plant_ang_damping, dtype=float)
        if (
            self.offset.shape != (3,)
            or self.damping.shape != (3,)
            or not np.isfinite(
                [*self.offset, *self.damping, scale, self.side, cfg.c_DV]
            ).all()
            or min(scale, self.side, cfg.c_DV, *self.damping) < 0
        ):
            raise ValueError("无效的气动摄动参数")

    def loads(self, t, state, R, rotors, flaps):
        """用时间 (s)、飞行状态、机体到 NED 姿态、转速 (rad/s) 及舵角 (rad) 计算载荷。

        返回零升力系气动力 (N)、机体系力矩 (N m)、NED 附加力、机体系附加力矩和诊断量。"""
        wind = self.profile.update(t, state[:3])
        ground = R.T @ state[3:6]
        air = R.T @ (state[3:6] - wind)
        flaps_in = np.asarray(flaps, dtype=float)
        if np.any(self.flap_hysteresis > 0.0):
            if self._hinge_flaps is None:
                self._hinge_flaps = flaps_in.copy()
            half = 0.5 * self.flap_hysteresis
            self._hinge_flaps = np.clip(
                self._hinge_flaps, flaps_in - half, flaps_in + half
            )
            hinge_flaps = self._hinge_flaps
        else:
            hinge_flaps = flaps_in
        actual_flaps = hinge_flaps + self.flap_bias
        actual_rotors = np.asarray(rotors, dtype=float) * self.rotor_scale
        force, moment, _ = self.actual.compute_forces_and_moments(
            air, *actual_rotors, *actual_flaps
        )
        calm, _, _ = self.actual.compute_forces_and_moments(
            ground, *actual_rotors, *actual_flaps
        )
        _, nominal_m, _ = self.nominal.compute_forces_and_moments(
            ground, *rotors, *flaps
        )
        side = np.array([0.0, -self.side * np.linalg.norm(air) * air[1], 0.0])
        side_calm = -self.side * np.linalg.norm(ground) * ground[1]
        wind_force = self.rotation @ (force - calm) + side
        wind_force[1] -= side_calm
        extra_m = np.cross(self.offset, wind_force) - self.damping * state[10:13]
        diag = {
            "f_ext_i": R @ side,
            "m_ext_b": extra_m,
            "wind_i": wind,
            "f_wind_ext_i": R @ wind_force,
            "m_wind_ext_b": moment + extra_m - nominal_m,
        }
        return force, moment, R @ side, extra_m, diag
