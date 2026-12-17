"""Training data for models U and P (PLAN.md Step 1.4).

The cascaded PID of Step 1.3 flies N flights of 10 s at once, each tracking its own
random smooth path, with a small smooth random push added to its motor commands.
Settings: configs/data.toml. Run from the repo root:  python -m sim.data

Pilot. control.pid.PID, which knows only the NOMINAL parameters. The plant has each
flight's randomised ones. Its integral term absorbs the steady part of the mismatch
(up to its cap, ki * i_max = 4.8 m/s^2). MPPI is not used: 512 rollouts per flight per
decision for 5,000 flights is too slow, and the data only needs a pilot that stays near
its path.

Equations
(1) Seeds. Flight i of a dataset with seed S draws ALL its randomness up front, on the
    CPU, from torch.Generator(seed_i), seed_i = 1_000_000 S + i. So one flight can be
    regenerated from its stored seed alone, and the flight loop holds no random draws.

(2) Parameters. For theta in (mass, Jxx, Jyy, Jzz, thrust_coeff), each drawn on its own:
        theta = theta_nominal * (1 + s (2 U - 1)),   U ~ U(0, 1),  s = spread = 0.3
    so theta is uniform on [0.7, 1.3] x nominal. All other parameters stay nominal.

(3) Reference path. Per axis d, with K = `sines` sinusoids:
        p_d(t) = c_d + sum_k A_dk sin(w_dk t + phi_dk)
        v_d(t) =       sum_k A_dk w_dk cos(w_dk t + phi_dk)
        a_d(t) =     - sum_k A_dk w_dk^2 sin(w_dk t + phi_dk)
    v and a are the exact derivatives of p, so the PID gets a consistent feed-forward.
    Raw draws: A ~ U(0, 1) m (times z_scale on z), period 2 pi / w ~ U(period),
    phi ~ U(0, 2 pi), centre c = centre + U(-1, 1) * centre_spread.
    Scaling all A of a flight by a factor scales its v and a by the same factor. So with
        V = max_t |v_raw(t)|,  A_peak = max_t |a_raw(t)|  (norms over the flight's 100 Hz grid)
        factor = min(v* / V, max_acc / A_peak),   v* ~ U(0, max_speed)
    the peak speed is exactly v* unless that would exceed max_acc, in which case the
    peak acceleration is exactly max_acc. Some flights are near hover (small v*).

(4) Push. Per motor, a first-order low-pass of white noise (a discrete Ornstein-Uhlenbeck
    process), started in its stationary state:
        n_0 = sigma xi_0,   n_{k+1} = alpha n_k + sigma sqrt(1 - alpha^2) xi_{k+1},
        alpha = exp(-dt / tau),  xi ~ N(0, 1)
    Every n_k has standard deviation sigma; neighbours a time lag L apart have
    correlation exp(-L / tau). The command sent to the plant, and stored, is
        u_k = clamp(u_PID(x_k, t_k) + n_k, 0, max_thrust)
    The simulator would clamp anyway; clamping here makes the stored action the one
    the motors were actually commanded. thrust_coeff then scales it inside the plant.

(5) Flight. x_0 = (p_ref(0), v_ref(0), R = I, w = 0), then x_{k+1} = sim.quad.step(x_k, u_k, theta)
    for k = 0 .. 999. Stored: 1001 true states, 1000 actions (u_k takes x_k to x_{k+1}).

(6) Bad flight: any non-finite number, or max_k |p_k - p_ref(t_k)| > 5 m, or the body
    more than 90 deg from upright at any step, i.e. the body z axis points down:
    R_33 = (r_z)_z = x[14] < 0.

(7) Split by flight: pi = randperm(N, split_seed); train = pi[:0.8 N], val = the next
    0.1 N, test = the rest. Any subset of whole flights (Step 1.7) is a prefix of train.
"""
import pathlib
import tomllib

import torch

from sim import quad

CONFIG = pathlib.Path(__file__).resolve().parent.parent / "configs" / "data.toml"
PARAM_NAMES = ("mass", "Jxx", "Jyy", "Jzz", "thrust_coeff")
CONTROL_DT = quad.DT * quad.SUBSTEPS   # 10 ms


def load_config(path=CONFIG):
    with open(path, "rb") as fh:
        return tomllib.load(fh)


def flight_seeds(n, seed):
    """Equation (1): seed_i = 1_000_000 seed + i, shape (n,), int64."""
    raise NotImplementedError


def reference(path, t):
    """Equation (3): p, v, a of every flight's path at times t (T,): each (B, T, 3)."""
    raise NotImplementedError


def draw(seeds, cfg, steps):
    """Equations (2) to (4): every random number of every flight, drawn on the CPU."""
    raise NotImplementedError


def generate(cfg, n_flights=None, seed=None, seconds=None, device="cpu", dtype=torch.float64):
    """Fly the flights (equation 5). Returns float32 states (N, T+1, 18), actions (N, T, 4),
    p_ref (N, T+1, 3), params (N, 5) in PARAM_NAMES order, int64 seeds (N,), and path."""
    raise NotImplementedError


def bad_flights(states, p_ref):
    """Equation (6): bool (N,), True where a flight diverged."""
    raise NotImplementedError


def split(n, seed, fractions=(0.8, 0.1, 0.1)):
    """Equation (7): index tensors train, val, test over n flights."""
    raise NotImplementedError
