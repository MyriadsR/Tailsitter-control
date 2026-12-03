"""近地面风场，时间单位 s，输出为 NED 风速 (m/s)。"""

import numpy as np


def _vector(value, scalar=False):
    v = np.asarray(value, dtype=float)
    if scalar and v.ndim == 0:
        v = np.full(3, v)
    if v.shape != (3,) or not np.isfinite(v).all():
        raise ValueError("风场参数须为有限三维向量")
    return v.copy()


def _sample(t, position):
    _vector(position)
    if not np.isfinite(t):
        raise ValueError("采样时间须为有限值")


class NoWind:
    """在任意 NED 位置提供零风速。"""

    def update(self, t, position):
        """在时间 t (s)、NED 位置 (m) 采样，返回三轴 NED 风速 (m/s)。"""
        _sample(t, position)
        return np.zeros(3)

    def reset(self):
        """复位无状态风场，供统一的风场重放接口调用。"""


class ConstantWind(NoWind):
    """在 NED 系提供给定的恒定三维风速 (m/s)。"""

    def __init__(self, wind_velocity):
        self.velocity = _vector(wind_velocity)

    def update(self, t, position):
        """在时间 t (s)、NED 位置 (m) 采样，返回三轴 NED 风速 (m/s)。"""
        _sample(t, position)
        return self.velocity.copy()


class OneCosineGustWind(NoWind):
    """从指定时间起施加单个余弦阵风，幅值为 NED 风速 (m/s)，时间单位为秒。"""

    def __init__(self, amplitude, start_time, duration):
        self.amplitude = _vector(amplitude)
        self.start = float(start_time)
        self.duration = float(duration)
        if not np.isfinite([start_time, duration]).all() or duration <= 0:
            raise ValueError("阵风持续时间必须为正")

    def update(self, t, position):
        """在时间 t (s)、NED 位置 (m) 采样，返回三轴 NED 风速 (m/s)。"""
        _sample(t, position)
        fraction = (t - self.start) / self.duration
        if 0 < fraction < 1:
            return self.amplitude * (0.5 - 0.5 * np.cos(2 * np.pi * fraction))
        return np.zeros(3)


class SinusoidalWind(NoWind):
    """生成逐轴正弦风，均值与幅值单位为 m/s，频率为 Hz，相位为 rad。"""

    def __init__(self, mean_velocity, amplitude, frequency_hz, phase=0):
        self.mean = _vector(mean_velocity)
        self.amplitude = _vector(amplitude)
        self.frequency = _vector(frequency_hz, True)
        self.phase = _vector(phase, True)

    def update(self, t, position):
        """在时间 t (s)、NED 位置 (m) 采样，返回三轴 NED 风速 (m/s)。"""
        _sample(t, position)
        return self.mean + self.amplitude * np.sin(
            2 * np.pi * self.frequency * t + self.phase
        )


class DrydenTurbulenceWind:
    """定高冻结湍流，以平均平流速度将空间尺度映射至时间尺度。

    纵向为一阶谱；横、垂向的无量纲传函为 (1+sqrt(3)s)/(1+s)^2。
    通过稳态协方差计算精确离散过程噪声，重复查询同一采样点不推进。
    """

    def __init__(
        self,
        mean_speed=3.0,
        sigma_u=0.8,
        sigma_v=0.8,
        sigma_w=0.45,
        L_u=38.0,
        L_v=38.0,
        L_w=10.0,
        dt=0.002,
        seed=42,
        mean_direction_deg=0.0,
    ):
        self.mean = float(mean_speed)
        self.sigma = _vector([sigma_u, sigma_v, sigma_w])
        lengths = _vector([L_u, L_v, L_w])
        if (
            not np.isfinite([mean_speed, dt, mean_direction_deg]).all()
            or min(mean_speed, dt, *lengths) <= 0
            or min(self.sigma) < 0
        ):
            raise ValueError("无效的 Dryden 参数")
        self.dt, self.seed = dt, seed
        angle = np.deg2rad(mean_direction_deg)
        c, s = np.cos(angle), np.sin(angle)
        self.rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        # 五维状态依次为纵向一阶状态、横向和垂向串联的两个一阶状态。
        self.transition = np.diag(np.exp(-mean_speed * dt / lengths[[0, 1, 1, 2, 2]]))
        covariance = np.eye(5)
        for i, length in zip((1, 3), lengths[1:]):
            self.transition[i + 1, i] = self.transition[i, i] * mean_speed * dt / length
            covariance[i : i + 2, i : i + 2] = [[0.5, 0.25], [0.25, 0.25]]
        self.stationary = np.linalg.cholesky(covariance)
        noise = covariance - self.transition @ covariance @ self.transition.T
        eig, basis = np.linalg.eigh(noise)
        self.innovation = basis * np.sqrt(np.maximum(eig, 0))
        self.reset()

    def reset(self):
        """按初始随机种子重置湍流状态与采样时钟。"""
        self.rng = np.random.default_rng(self.seed)
        self.state = self.stationary @ self.rng.standard_normal(5)
        self.tick = 0

    def update(self, t, position):
        """在时间 t (s)、NED 位置 (m) 采样，返回三轴 NED 风速 (m/s)。"""
        _sample(t, position)
        tick = int(np.floor(t / self.dt + 1e-9))
        if tick < self.tick:
            raise ValueError("时间倒退，须先 reset")
        for _ in range(tick - self.tick):
            self.state = (
                self.transition @ self.state
                + self.innovation @ self.rng.standard_normal(5)
            )
        self.tick = tick
        u, v, v2, w, w2 = self.state
        k = np.sqrt(3)
        velocity = self.sigma * [u, k * v + (1 - k) * v2, k * w + (1 - k) * w2]
        velocity[0] += self.mean
        return self.rotation @ velocity


class TimeWindowWind(NoWind):
    """仅在半开时间区间 [start_time, end_time) 内启用指定风场，时间单位为秒。"""

    def __init__(self, wind_profile, start_time=0.0, end_time=np.inf):
        self.profile, self.start, self.end = wind_profile, start_time, end_time
        if not np.isfinite(start_time) or not end_time >= start_time:
            raise ValueError("无效的时间窗口")

    def update(self, t, position):
        """在时间 t (s)、NED 位置 (m) 采样，返回三轴 NED 风速 (m/s)。"""
        _sample(t, position)
        if self.start <= t < self.end:
            return self.profile.update(t, position)
        return np.zeros(3)

    def reset(self):
        """将窗口内风场复位至初始状态。"""
        if hasattr(self.profile, "reset"):
            self.profile.reset()


class CompositeWind(NoWind):
    """逐项叠加多个风场在同一时空采样点处的 NED 风速。"""

    def __init__(self, profiles):
        self.profiles = tuple(profiles)

    def update(self, t, position):
        """在时间 t (s)、NED 位置 (m) 采样，返回三轴 NED 风速 (m/s)。"""
        _sample(t, position)
        return sum((_vector(p.update(t, position)) for p in self.profiles), np.zeros(3))

    def reset(self):
        """复位各子风场以重放相同风速序列。"""
        for profile in self.profiles:
            if hasattr(profile, "reset"):
                profile.reset()
