"""Cascaded position and attitude controller (PLAN.md Step 1.3).

Three stages, outer to inner, all run every 10 ms control step. The controller
knows only the nominal parameters in configs/quad.toml; gains are in
configs/control.toml [pid]. Batched: x is (B, 18), u is (B, 4).

(1) Position loop. With e_p = p_ref - p and e_v = v_ref - v:
        a_des = a_ref + kp e_p + kd e_v + ki integral(e_p dt)
    a_ref is feed-forward: a circle needs a centripetal acceleration all the time,
    and without a_ref the loop would only push once an error had built up.
    The integral is capped at i_max per axis.

(2) Thrust vector. The simulator's eq. (2) is m dv/dt = F r_z - R D R^T v - m g e3,
    where r_z is the body z axis. To get a_des the rotors must supply
        f = m (a_des + g e3) + R D R^T v        (the last term cancels drag)
    The rotors push only along r_z, so the collective thrust is the part of f
    along the current body z axis, F = f . r_z, and the body z axis we want is
    z_d = f / |f|.

(3) Desired attitude, yaw held at 0. With x_c = (1, 0, 0):
        y_d = (z_d x x_c) / |z_d x x_c|,   x_d = y_d x z_d,   R_d = [x_d  y_d  z_d]

(4) Attitude loop: a PD law on rotation matrices (Lee, Leok and McClamroch, 2010).
        e_R = 1/2 vee(R_d^T R - R^T R_d)
    e_R is the small rotation, in body axes, that takes R_d to R (for small angles,
    the roll, pitch and yaw errors). vee is the inverse of hat: vee([w]x) = w.
        tau = J (-k_att e_R - k_rate w) + w x (J w)
    The simulator's eq. (4) is J dw/dt = tau - w x (J w), so the last term cancels
    the gyroscopic term. Each body axis then behaves as a damped spring:
    dw/dt = -k_att e_R - k_rate w. The desired body rate is taken as zero. There is
    no rate feed-forward: simpler, at the cost of a little lag on the circle.

(5) Motor mixing. The X layout in the sim/quad.py docstring gives
        F     = T0 + T1 + T2 + T3
        tau_x = a (-T0 - T1 + T2 + T3)
        tau_y = a (-T0 + T1 + T2 - T3)
        tau_z = kappa (T0 - T1 + T2 - T3),       a = arm_length / sqrt(2)
    The four rows are orthogonal. So the inverse is the transpose, each row scaled by
    1/4, 1/(4a), 1/(4a) and 1/(4 kappa):
        T0 = F/4 - tau_x/(4a) - tau_y/(4a) + tau_z/(4 kappa)
        T1 = F/4 - tau_x/(4a) + tau_y/(4a) - tau_z/(4 kappa)
        T2 = F/4 + tau_x/(4a) + tau_y/(4a) + tau_z/(4 kappa)
        T3 = F/4 + tau_x/(4a) - tau_y/(4a) - tau_z/(4 kappa)
    The commands are then clamped to [0, max_thrust].
"""
import torch

from sim import quad


CONTROL_DT = quad.DT * quad.SUBSTEPS   # 10 ms


def mix(F, tau, p):
    """Motor thrusts (B, 4) giving collective thrust F (B,) and body torque tau (B, 3). Not clamped."""
    f = F / 4
    x = tau[:, 0] / (4 * p.arm_length / 2 ** 0.5)
    y = tau[:, 1] / (4 * p.arm_length / 2 ** 0.5)
    z = tau[:, 2] / (4 * p.torque_coeff)
    return torch.stack([f - x - y + z, f - x + y - z, f + x + y + z, f + x - y - z], 1)


def vee(M):
    """Inverse of quad.hat: the vector w (B, 3) with [w]x = M, read from the skew part of M."""
    return torch.stack([M[:, 2, 1], M[:, 0, 2], M[:, 1, 0]], -1)


class PID:
    def __init__(self, batch, cfg, dtype=torch.float64, device="cpu"):
        g = cfg["pid"]
        self.p = quad.load_params(batch, dtype=dtype, device=device)   # nominal, never the plant's
        self.kp, self.kd, self.ki, self.i_max = g["kp"], g["kd"], g["ki"], g["i_max"]
        self.k_att = torch.tensor(g["k_att"], dtype=dtype, device=device)
        self.k_rate = torch.tensor(g["k_rate"], dtype=dtype, device=device)
        self.integral = torch.zeros(batch, 3, dtype=dtype, device=device)
        self.e3 = torch.tensor([0.0, 0.0, 1.0], dtype=dtype, device=device)
        self.x_c = torch.tensor([1.0, 0.0, 0.0], dtype=dtype, device=device).expand(batch, 3)

    def __call__(self, x, t, ref):
        """Motor thrusts (B, 4) for state x (B, 18) at time t (s). ref(t_tensor) gives p, v, a of shape (B, T, 3)."""
        p = self.p
        x = x.to(self.e3)
        p_ref, v_ref, a_ref = (r[:, 0].to(x) for r in ref(torch.tensor([t], dtype=torch.float64)))
        v, w, R = x[:, 3:6], x[:, 15:18], quad.rotation(x)
        # (1) position loop
        e_p = p_ref - x[:, 0:3]
        self.integral = (self.integral + e_p * CONTROL_DT).clamp(-self.i_max, self.i_max)
        a_des = a_ref + self.kp * e_p + self.kd * (v_ref - v) + self.ki * self.integral
        # (2) thrust vector f = m (a_des + g e3) + R D R^T v, collective F = f . r_z
        drag = torch.einsum("bij,bj->bi", R, p.drag * torch.einsum("bji,bj->bi", R, v))
        f = (p.mass + p.payload)[:, None] * (a_des + quad.G * self.e3) + drag
        F = (f * x[:, 12:15]).sum(1)
        # (3) desired attitude, yaw 0
        z_d = f / f.norm(dim=1, keepdim=True)
        y_d = torch.linalg.cross(z_d, self.x_c)
        y_d = y_d / y_d.norm(dim=1, keepdim=True)
        R_d = torch.stack([torch.linalg.cross(y_d, z_d), y_d, z_d], -1)   # columns x_d, y_d, z_d
        # (4) attitude loop
        e_R = 0.5 * vee(R_d.transpose(1, 2) @ R - R.transpose(1, 2) @ R_d)
        tau = p.inertia * (-self.k_att * e_R - self.k_rate * w) + torch.linalg.cross(w, p.inertia * w)
        # (5) motor mixing, then the motors' limits
        return torch.minimum(mix(F, tau, p).clamp(min=0), p.max_thrust[:, None])
