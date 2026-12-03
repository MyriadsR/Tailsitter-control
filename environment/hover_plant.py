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


class WindPlant:
    """根据 NED 相对来流、名义参数与指定摄动计算被控对象的载荷。"""

    def __init__(self, nominal, settings, profile, alpha_to_body):
        cfg = deepcopy(nominal)
        if settings.plant_c_DV is not None:
            cfg.c_DV = settings.plant_c_DV
        scale = settings.plant_flap_effectiveness_scale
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
        force, moment, _ = self.actual.compute_forces_and_moments(air, *rotors, *flaps)
        calm, _, _ = self.actual.compute_forces_and_moments(ground, *rotors, *flaps)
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
