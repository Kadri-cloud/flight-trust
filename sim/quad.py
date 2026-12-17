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

Equations, in the order deriv() computes them
  (0) Thrust that motor i actually makes:   T_i = k_T * e_i * u_i
      k_T is the thrust coefficient (thrust_coeff, 1 = exactly as commanded).
      e_i is the motor efficiency switch (1 = healthy, 0.7 = 30% thrust loss).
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
  orthonormal. For a pure spin by theta = |w| DT per step, R shrinks by
  theta^6 / 72 per step, and rounding adds more. After every RK4 step, step()
  applies one Bjorck (Newton-Schulz) step toward the nearest rotation matrix:
      R <- R (3 I - R^T R) / 2.
  If R^T R = I + E, the new R has R^T R = I - (3/4) E^2 + O(E^3). The error is
  squared at every step, so it stays at rounding level.
  Why this method:
  - It keeps the plain RK4 that the plan asks for.
  - It costs two batched 3x3 matrix products. An SVD is slow for many small
    matrices on a GPU.
  - It treats the three columns alike. Gram-Schmidt favours the first.
  - It is smooth, so gradients pass through it.
  An exponential-map update, R <- R exp([w]x DT), keeps R exact but does not fit
  inside a standard RK4 step.

Parameters (Params): per flight, one row each, read from configs/quad.toml by
load_params(). Switches, all off in the config: wind force, payload, motor
efficiency (thrust loss), sensor noise and sensor dropout. Noise and dropout
act only in observe(), which returns a new tensor. The true state is never changed.

Not modelled, because Step 1.2 does not list them:
  - motor time constant;
  - thrust limits (any u is applied, even a negative one);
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
    torque_coeff: torch.Tensor      # (B,)   m, yaw torque per newton of thrust (kappa)
    drag: torch.Tensor              # (B, 3) N s/m, linear drag along body axes
    wind_force: torch.Tensor        # (B, 3) N, inertial frame
    payload: torch.Tensor           # (B,)   kg
    motor_efficiency: torch.Tensor  # (B, 4) share of thrust each motor keeps
    noise_std: torch.Tensor         # (B, 4) position m, velocity m/s, attitude rad, rate rad/s
    dropout_prob: torch.Tensor      # (B,)   chance per call that the observation is stale


def load_params(batch, path=CONFIG, dtype=torch.float32, device="cpu"):
    """Read the config and give every one of `batch` flights its own copy."""
    raise NotImplementedError


def deriv(x, u, p):
    """dx/dt for states x (B, 18) and motor thrust commands u (B, 4): equations (0) to (4)."""
    raise NotImplementedError


def rk4(x, u, p, dt=DT):
    """One classical RK4 step of length dt with u held fixed. Does not re-orthonormalise R."""
    raise NotImplementedError


def step(x, u, p):
    """One 100 Hz control step: SUBSTEPS x (RK4 step, then re-orthonormalise R)."""
    raise NotImplementedError


def observe(x, p, prev=None, generator=None):
    """What the sensors report about the true state x. Returns a new tensor; x is not changed."""
    raise NotImplementedError
