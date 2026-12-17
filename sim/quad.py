"""Batched rigid-body quadrotor (PLAN.md Step 1.2).

One call advances B flights at once. Every argument is a torch tensor with a
leading batch dimension B, and every constant follows the input's dtype and device.

Frames (the same as SkyJEPA, notes/target.md rows "State: ...")
  Inertial frame: z up, gravity (0, 0, -G).
  Body frame: x forward, y left, z up. Rotor thrust points along body +z.
  R maps body to inertial: a vector b in body axes is R b in inertial axes.
  Column j of R is body axis j written in inertial coordinates.

State x, shape (B, 18), in the order of SkyJEPA eq. (2):
  x[:, 0:3]    p   position, inertial frame, m
  x[:, 3:6]    v   velocity, inertial frame, m/s
  x[:, 6:15]   R   stored COLUMN BY COLUMN (column-major):
                   x[:, 6:9] = r_x (body x axis), x[:, 9:12] = r_y, x[:, 12:15] = r_z
  x[:, 15:18]  w   body rates, body frame, rad/s

Action u, shape (B, 4): the thrust commanded from each motor, in newtons.

Motor layout: X, numbered and spun as in Flightmare (quadrotor_dynamics.cpp),
the simulator SkyJEPA cites. Each rotor sits at distance l (arm_length) from
the centre of mass, at 45 degrees to the body axes, so a = l / sqrt(2).
  motor  position (x, y)       spin, seen from above   yaw torque on the body
  0      ( a, -a) front-right  clockwise               +kappa T0
  1      (-a, -a) rear-right   counter-clockwise       -kappa T1
  2      (-a,  a) rear-left    clockwise               +kappa T2
  3      ( a,  a) front-left   counter-clockwise       -kappa T3
A spinning rotor feels an air drag torque against its spin. The motor that keeps
it spinning pushes back on the body the other way. So a clockwise rotor twists
the body counter-clockwise (+z), with a torque kappa times its thrust.

Equations (all in deriv())
  (0) Thrust that motor i actually makes:   T_i = k_T * e_i * clamp(u_i, 0, T_max)
      The command is first clamped: a rotor cannot pull downward, and it cannot
      push harder than T_max (max_thrust, per motor).
      k_T is the thrust coefficient (thrust_coeff, 1 = exactly as commanded).
      e_i is the motor efficiency switch (1 = healthy, 0.7 = 30% thrust loss).
      Because the clamp comes first, a motor at 70% efficiency tops out at 70%
      of T_max.
  (1) Position:      dp/dt = v
  (2) Velocity:      m dv/dt = R (0, 0, sum_i T_i) - R D R^T v + f_wind - m (0, 0, G)
      m = mass + payload, with the payload a point mass at the centre of mass.
      The rotors push along body z, and R turns that push into inertial axes.
      Drag: R^T v is the velocity in body axes. Each body axis has its own
      linear drag coefficient, D = diag(drag). R turns the drag force back into
      inertial axes. f_wind is a constant force in the inertial frame (switch).
  (3) Attitude:      dR/dt = R [w]x
      [w]x is the skew matrix with [w]x b = w x b. Body axis j turns with
      velocity R (w x e_j), because w is measured in the body frame.
  (4) Body rates (Euler's rigid-body equation):  J dw/dt = tau - w x (J w)
      J = diag(inertia). A symmetric quadrotor has no products of inertia.
      tau = sum_i r_i x (0, 0, T_i) + (0, 0, kappa * sum_i s_i T_i), which gives
        tau_x = a (-T0 - T1 + T2 + T3)     the left rotors lift the left side
        tau_y = a (-T0 + T1 + T2 - T3)     the rear rotors pitch the nose down
        tau_z = kappa (T0 - T1 + T2 - T3)  the clockwise rotors yaw the body left
      w x (J w) is the gyroscopic term. It does no work, but it moves angular
      momentum between the body axes.

Time stepping
  rk4():  one classical fourth-order Runge-Kutta step of DT = 2 ms (500 Hz)
          on all 18 numbers, with u held fixed.
  step(): one 10 ms control step (100 Hz). The action is held for SUBSTEPS = 5
          RK4 steps (zero-order hold). Each RK4 step is followed by the projection below.

Keeping R a rotation
  RK4 treats the nine entries of R as plain numbers, so R slowly stops being
  orthonormal. For a pure spin by theta = |w| DT per step, the squared length
  of each column off the spin axis shrinks by theta^6 / 72 per step, and
  rounding adds more. After every RK4 step, step()
  applies one Bjorck (Newton-Schulz) step toward the nearest rotation matrix:
      R <- R (3 I - R^T R) / 2.
  If R^T R = I + E, the new R has R^T R = I - (3/4) E^2 + O(E^3). The error is
  squared at every step, so it stays at rounding level.
  Why this method:
  - It keeps the plain RK4 that the plan asks for.
  - It costs two batched 3x3 matrix products. An SVD is slow for many small
    matrices on a GPU.
  - It treats the three columns alike. Gram-Schmidt favours the first.
  - It is smooth, so gradients pass through it. torch.autograd.gradcheck on
    step() passes.
  An exponential-map update, R <- R exp([w]x DT), keeps R exact but does not fit
  inside a standard RK4 step.

Parameters (Params): per flight, one row each, read from configs/quad.toml by
load_params(). Switches, all off in the config: wind force, payload, motor
efficiency (thrust loss), sensor noise and sensor dropout. Noise and dropout
act only in observe(), which returns a new tensor. The true state is never changed.

Not modelled, because Step 1.2 does not list them:
  - motor time constant;
  - ground contact;
  - rotor gyroscopic effects;
  - rotational drag;
  - payload inertia.
"""
import dataclasses
import pathlib
import tomllib

import torch

G = 9.81          # m/s^2, standard gravity rounded (own choice)
DT = 0.002        # s, RK4 step (500 Hz)
SUBSTEPS = 5      # RK4 steps per control step: 5 x 2 ms = 10 ms (100 Hz)
CONFIG = pathlib.Path(__file__).resolve().parent.parent / "configs" / "quad.toml"


@dataclasses.dataclass
class Params:
    """Per-flight parameters. Each field has leading dimension B. Units are in configs/quad.toml."""
    mass: torch.Tensor              # (B,)   kg
    arm_length: torch.Tensor        # (B,)   m
    inertia: torch.Tensor           # (B, 3) kg m^2, diagonal of J
    thrust_coeff: torch.Tensor      # (B,)   thrust made per thrust commanded
    max_thrust: torch.Tensor        # (B,)   N, commands are clamped to [0, max_thrust]
    torque_coeff: torch.Tensor      # (B,)   m, yaw torque per newton of thrust (kappa)
    drag: torch.Tensor              # (B, 3) N s/m, linear drag along body axes
    wind_force: torch.Tensor        # (B, 3) N, inertial frame
    payload: torch.Tensor           # (B,)   kg
    motor_efficiency: torch.Tensor  # (B, 4) share of thrust each motor keeps
    noise_std: torch.Tensor         # (B, 4) position m, velocity m/s, attitude rad, rate rad/s
    dropout_prob: torch.Tensor      # (B,)   chance per call that the observation is stale


def load_params(batch, path=CONFIG, dtype=torch.float32, device="cpu"):
    """Read the config and give every one of `batch` flights its own copy."""
    with open(path, "rb") as fh:
        cfg = tomllib.load(fh)
    def per_flight(value):
        t = torch.tensor(value, dtype=dtype, device=device)
        return t.expand(batch, *t.shape).clone()  # one editable row per flight

    values = {**cfg["vehicle"], **cfg["switches"]}
    return Params(**{name: per_flight(v) for name, v in values.items()})


def hat(w):
    """Skew matrix [w]x, shape (B, 3, 3), such that [w]x b = w x b."""
    x, y, z = w.unbind(-1)
    o = torch.zeros_like(x)
    return torch.stack([o, -z, y, z, o, -x, -y, x, o], -1).reshape(*w.shape[:-1], 3, 3)


def matmul3(A, B):
    """A @ B for batches of 3x3 matrices (or 3x3 times 3x1), as multiply-and-sum.
    With torch's @ these tiny batched products took 95% of GPU time in step() at
    B = 100,000: 295 ms per step, against 25 ms with this."""
    return (A[..., :, :, None] * B[..., None, :, :]).sum(-2)


def rotation(x):
    """R (B, 3, 3) from the state. The state holds R column by column, so the
    nine numbers reshaped row-wise give R transposed."""
    return x[:, 6:15].reshape(-1, 3, 3).transpose(1, 2)


def with_rotation(x, R):
    """x with its R block replaced, stored column by column."""
    return torch.cat([x[:, :6], R.transpose(1, 2).reshape(-1, 9), x[:, 15:]], 1)


def deriv(x, u, p):
    """dx/dt for states x (B, 18) and motor thrust commands u (B, 4): equations (0) to (4)."""
    v, r_z, w, R = x[:, 3:6], x[:, 12:15], x[:, 15:18], rotation(x)
    # (0) thrust each motor actually makes
    u = torch.minimum(u.clamp(min=0), p.max_thrust[:, None])
    T = p.thrust_coeff[:, None] * p.motor_efficiency * u
    T0, T1, T2, T3 = T.unbind(1)
    # (2) m dv/dt = R (0, 0, sum T) - R D R^T v + f_wind - m g e3, where R (0, 0, sum T) = (sum T) r_z
    v_body = matmul3(R.transpose(1, 2), v[..., None])[..., 0]
    drag = matmul3(R, (p.drag * v_body)[..., None])[..., 0]
    dv = (T.sum(1, keepdim=True) * r_z - drag + p.wind_force) / (p.mass + p.payload)[:, None]
    dv[:, 2] -= G
    # (3) dR/dt = R [w]x
    dR = matmul3(R, hat(w))
    # (4) J dw/dt = tau - w x (J w)
    a = p.arm_length / 2 ** 0.5
    tau = torch.stack([a * (-T0 - T1 + T2 + T3),
                       a * (-T0 + T1 + T2 - T3),
                       p.torque_coeff * (T0 - T1 + T2 - T3)], 1)
    dw = (tau - torch.linalg.cross(w, p.inertia * w)) / p.inertia
    # (1) dp/dt = v. The R block is stored column by column, as in the state.
    return torch.cat([v, dv, dR.transpose(1, 2).reshape(-1, 9), dw], 1)


def rk4(x, u, p, dt=DT):
    """One classical RK4 step of length dt with u held fixed. Does not re-orthonormalise R."""
    k1 = deriv(x, u, p)
    k2 = deriv(x + dt / 2 * k1, u, p)
    k3 = deriv(x + dt / 2 * k2, u, p)
    k4 = deriv(x + dt * k3, u, p)
    return x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def orthonormalise(x):
    """One Bjorck step R <- R (3 I - R^T R) / 2 toward the nearest rotation (module docstring)."""
    R = rotation(x)
    return with_rotation(x, 1.5 * R - 0.5 * matmul3(R, matmul3(R.transpose(1, 2), R)))


def step(x, u, p):
    """One 100 Hz control step: SUBSTEPS x (RK4 step, then re-orthonormalise R)."""
    for _ in range(SUBSTEPS):
        x = orthonormalise(rk4(x, u, p))
    return x


def observe(x, p, prev=None, generator=None):
    """What the sensors report about the true state x. Returns a new tensor; x is not changed.

    Noise (noise_std per flight): Gaussian noise added to position, velocity and
    body rate. The attitude is turned by a small random rotation in the body
    frame, R_obs = R exp([n]x) with n ~ N(0, std^2 I), so R_obs is still a rotation.
    Dropout (dropout_prob per flight): with that probability the whole
    observation is `prev`, the previous observation unchanged (a stale sensor).
    With prev=None (the first step), nothing drops. Pass a seeded
    torch.Generator on x's device for repeatable runs.
    """
    B = x.shape[0]
    std = p.noise_std
    n = torch.randn(B, 12, generator=generator, dtype=x.dtype, device=x.device)
    R = rotation(x) @ torch.linalg.matrix_exp(hat(std[:, 2:3] * n[:, 6:9]))
    y = torch.cat([x[:, 0:3] + std[:, 0:1] * n[:, 0:3],
                   x[:, 3:6] + std[:, 1:2] * n[:, 3:6],
                   x[:, 6:15],
                   x[:, 15:18] + std[:, 3:4] * n[:, 9:12]], 1)
    y = with_rotation(y, R)
    if prev is not None:
        stale = torch.rand(B, generator=generator, dtype=x.dtype, device=x.device) < p.dropout_prob
        y = torch.where(stale[:, None], prev, y)
    return y


if __name__ == "__main__":
    # Speed evidence for PLAN.md Step 1.2, not a test: median wall time of one
    # 100 Hz control step (5 RK4 substeps, each followed by the projection).
    # Run from the repo root: .venv/Scripts/python.exe -m sim.quad
    import time

    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    print(f"torch {torch.__version__}, CPU threads {torch.get_num_threads()}"
          + (f", GPU {torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else ""))
    print("| device | dtype | B | ms per control step | simulated flight-seconds per second |")
    print("| --- | --- | --- | --- | --- |")
    for device in devices:
        sync = torch.cuda.synchronize if device == "cuda" else (lambda: None)
        for dtype in (torch.float32, torch.float64):
            for B in (1, 1_000, 10_000):
                p = load_params(B, dtype=dtype, device=device)
                x = torch.zeros(B, 18, dtype=dtype, device=device)
                x[:, [6, 10, 14]] = 1.0  # R = I
                u = ((p.mass + p.payload) * G / 4)[:, None].repeat(1, 4)
                times = []
                with torch.inference_mode():
                    for i in range(120):  # the first 20 are warm-up
                        sync()
                        t0 = time.perf_counter()
                        x = step(x, u, p)
                        sync()
                        if i >= 20:
                            times.append(time.perf_counter() - t0)
                ms = sorted(times)[len(times) // 2] * 1e3
                print(f"| {device} | {str(dtype)[6:]} | {B:,} | {ms:.2f} | {B * DT * SUBSTEPS / (ms / 1e3):,.0f} |")
