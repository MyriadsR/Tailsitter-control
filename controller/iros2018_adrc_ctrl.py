"""Yang et al. (IROS 2018), hover P/PI and three Euler-angle NLADRC channels."""

import numpy as np
from scipy.spatial.transform import Rotation

from controller.hover_common import validate_outer_divider, vector


# Columns are the paper's belly, right wing and tail axes in simulator body axes.
R_V_TO_B = np.array([[0., 0., -1.], [0., 1., 0.], [1., 0., 0.]])


def euler_angles(R_v):
    """Roll, pitch and yaw of the vertical frame relative to NED (Eq. 10)."""
    return np.array([np.arctan2(R_v[2, 1], R_v[2, 2]),
                     np.arcsin(np.clip(-R_v[2, 0], -1., 1.)),
                     np.arctan2(R_v[1, 0], R_v[0, 0])])


def fal(e, alpha, eps):
    """Continuous piecewise power law (Eq. 22)."""
    e = np.asarray(e)
    return e * np.maximum(np.abs(e), eps) ** (alpha - 1.)


def wrap_angle(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def angle_error(a, b):
    error = a - b
    error[2] = wrap_angle(error[2])
    return error


class IROS2018ADRCController:
    """NED position/velocity loops with attitude feedback in the vertical frame."""

    def __init__(self, config):
        self.cfg = config
        J_b = np.asarray(config.inertia_matrix)
        self.J_inv = np.linalg.inv(J_b)
        self.I_v = np.diag(R_V_TO_B.T @ J_b @ R_V_TO_B)
        self.b_vec = 1. / self.I_v
        ix, iy, iz = self.I_v
        self.coupling = np.array([iy - iz, iz - ix, ix - iy]) * self.b_vec
        self.weight = np.array([0., 0., config.mass * config.g])
        self.max_slope = np.tan(np.deg2rad(config.tilt_max_deg))
        self.outer_divider = validate_outer_divider(config)
        self.reset(None, None, None)

    def reset(self, pos0, vel0, omega0, init_d_acc=(0, 0, 0), init_d_m=(0, 0, 0)):
        """Seed the velocity PI and ESO from NED acceleration (m/s²) and body moment (N m)."""
        ki_vel = np.asarray(self.cfg.iros2018_ki_vel, dtype=float)
        limit = self.cfg.iros2018_vel_integral_limit
        self.vel_integral = np.zeros(3)
        np.divide(-self.cfg.mass * vector(init_d_acc), ki_vel,
                  where=ki_vel > 0, out=self.vel_integral)
        self.vel_integral = np.clip(self.vel_integral, -limit, limit)
        d_m_v = R_V_TO_B.T @ vector(init_d_m)
        self._init_z3 = self.b_vec * d_m_v
        self.z3 = self._init_z3.copy()
        self.u_prev = -d_m_v
        self.initialized = False
        self._outer_tick = 0
        self._desired_hold = None
        self._thrust_hold = 0.0

    def position_command(self, pos, vel, x_ref, psi_ref, R_v, dt):
        """Velocity PI outputs force in N. Project onto the current tail axis."""
        cfg = self.cfg
        e_v = cfg.iros2018_kp_pos * (x_ref - pos) - vel
        limit = cfg.iros2018_vel_integral_limit
        self.vel_integral = np.clip(self.vel_integral + dt * e_v, -limit, limit)
        force = cfg.iros2018_kp_vel * e_v + cfg.iros2018_ki_vel * self.vel_integral
        d = self.weight - force
        d[2] = max(d[2], cfg.f_z_up_min)
        horizontal = np.linalg.norm(d[:2])
        max_horizontal = d[2] * self.max_slope
        if horizontal > max_horizontal:
            d[:2] *= max_horizontal / horizontal

        x, y, z = d / np.linalg.norm(d)
        c, s = np.cos(psi_ref), np.sin(psi_ref)
        pitch = np.arctan2(c * x + s * y, z)
        roll = np.arcsin(np.clip(s * x - c * y, -1., 1.))
        return np.array([roll, pitch, psi_ref]), max(float(d @ R_v[:, 2]), 0.)

    def update_eso(self, angles, dt):
        """Eq. 25 uses the previous commanded torque and pre-update estimated rates."""
        cfg = self.cfg
        p, q, r = self.z2
        F0 = self.coupling * np.array([q * r, p * r, p * q])
        e = angle_error(self.z1, angles)
        self.z1 = self.z1 + dt * (self.z2 - cfg.iros2018_eso_beta1 * e)
        self.z2 = self.z2 + dt * (
            self.z3 + self.b_vec * self.u_prev + F0 - cfg.iros2018_eso_beta2
            * fal(e, cfg.iros2018_eso_alpha1, cfg.iros2018_eso_eps)
        )
        self.z3 = self.z3 - dt * cfg.iros2018_eso_beta3 * fal(
            e, cfg.iros2018_eso_alpha2, cfg.iros2018_eso_eps
        )
        return F0

    def update_td(self, desired, dt):
        """Track the command with the bounded acceleration of Eqs. 28–30."""
        cfg = self.cfg
        tau = cfg.iros2018_td_n * dt
        um = cfg.iros2018_td_um
        eta = tau * um
        lam = angle_error(self.y1, desired) + tau * self.y2
        g = self.y2 + np.where(
            abs(lam) >= eta * tau,
            np.sign(lam) * (um / 2) * (np.sqrt(8 * abs(lam) / um + tau**2) - tau),
            lam / tau,
        )
        u_td = -um * np.clip(g / eta, -1., 1.)
        self.y1 = self.y1 + dt * self.y2
        self.y1[2] = wrap_angle(self.y1[2])
        self.y2 = self.y2 + dt * u_td

    def allocate_controls(self, thrust, u):
        """Eqs. 35–37 with symmetric hover slipstream derivatives."""
        cfg = self.cfg
        lift = 0.5 * max(thrust, 1.) * cfg.c_LT_delta * np.cos(cfg.alpha_0 + cfg.alpha_T)
        flap_sum = u[1] / (-cfg.l_dx * lift)
        flap_diff = u[2] / (cfg.l_dy * np.cos(cfg.alpha_0) * lift)
        flaps = 0.5 * np.array([flap_sum - flap_diff, flap_sum + flap_diff])
        flaps = np.clip(flaps, -cfg.delta_max, cfg.delta_max)
        differential = u[0] / cfg.l_Ty
        lower = cfg.c_T * cfg.omega_min**2
        upper = cfg.c_T * cfg.omega_max**2
        rotor_thrust = np.clip(
            0.5 * np.array([thrust + differential, thrust - differential]), lower, upper
        )
        lift_act = (
            0.5
            * max(float(rotor_thrust.sum()), 1.0)
            * cfg.c_LT_delta
            * np.cos(cfg.alpha_0 + cfg.alpha_T)
        )
        u_act = np.array([
            (rotor_thrust[0] - rotor_thrust[1]) * cfg.l_Ty,
            -cfg.l_dx * lift_act * (flaps[0] + flaps[1]),
            cfg.l_dy * np.cos(cfg.alpha_0) * lift_act * (flaps[1] - flaps[0]),
        ])
        info = dict(
            T_act=rotor_thrust,
            T_d_act=rotor_thrust.sum(),
            u_act=u_act,
            motor_saturated=bool(np.any((rotor_thrust <= lower) | (rotor_thrust >= upper))),
            flap_saturated=bool(np.any(abs(flaps) >= cfg.delta_max)),
        )
        return np.sqrt(rotor_thrust / cfg.c_T), flaps, info

    def step(self, pos, vel, quat, omega, x_ref, v_ref, a_ref, psi_ref=0., dt=None,
             omega_d=None, omega_dot_d=(0, 0, 0)):
        """Accept simulator wxyz quaternions and the Eq. 12 position reference."""
        cfg = self.cfg
        dt = 1. / cfg.control_rate_hz if dt is None else dt
        if not np.isfinite([dt, psi_ref]).all() or dt <= 0:
            raise ValueError("Expected a positive time step and finite heading")
        R_b = Rotation.from_quat(np.roll(vector(quat, 4), -1)).as_matrix()
        R_v = R_b @ R_V_TO_B
        angles = euler_angles(R_v)
        if not self.initialized:
            self.z1, self.y1 = angles.copy(), angles.copy()
            self.z2 = R_V_TO_B.T @ vector(omega)
            self.z3 = self._init_z3.copy()
            self.y2 = np.zeros(3)
            self.initialized = True

        if self.outer_divider == 1:
            desired, thrust = self.position_command(
                vector(pos), vector(vel), vector(x_ref), psi_ref, R_v, dt
            )
        else:
            if self._outer_tick % self.outer_divider == 0 or self._desired_hold is None:
                dt_outer = dt if self._outer_tick == 0 else self.outer_divider * dt
                desired, thrust = self.position_command(
                    vector(pos), vector(vel), vector(x_ref), psi_ref, R_v, dt_outer
                )
                self._desired_hold = desired
                self._thrust_hold = thrust
            else:
                desired, thrust = self._desired_hold, self._thrust_hold
            self._outer_tick += 1
        F0 = self.update_eso(angles, dt)
        self.update_td(desired, dt)
        feedback = (
            cfg.iros2018_nlsef_k1 * fal(angle_error(self.y1, self.z1),
                                        cfg.iros2018_nlsef_alpha1, cfg.iros2018_nlsef_eps)
            + cfg.iros2018_nlsef_k2 * fal(self.y2 - self.z2,
                                          cfg.iros2018_nlsef_alpha2, cfg.iros2018_nlsef_eps)
        )
        u = feedback - (self.z3 + F0) / self.b_vec
        motors, flaps, info = self.allocate_controls(thrust, u)
        u_act = info["u_act"]
        self.u_prev = u_act.copy()
        moment = R_V_TO_B @ u
        moment_act = R_V_TO_B @ u_act
        R_d = Rotation.from_euler("xyz", desired).as_matrix() @ R_V_TO_B.T
        # Feed back realized saturated mixer torque to the ESO (anti-windup).
        # Realized aerodynamic loads are still computed independently by the plant.
        return motors, flaps, dict(
            R_d=R_d, T_d=thrust, omega_ref=np.zeros(3), omega_dot_c=self.J_inv @ moment,
            m_d=moment, m_act=moment_act, alloc_info=info, euler_v=angles,
            euler_v_des=desired, td_y1=self.y1.copy(), td_y2=self.y2.copy(),
            eso_z1=self.z1.copy(), eso_z2=self.z2.copy(), eso_z3=self.z3.copy(),
        )
