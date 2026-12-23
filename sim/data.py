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
    CPU, from torch.Generator(seed_i), seed_i = 1_000_000 S + i. So a flight's random draws
    depend only on its seed, not on N or on the other flights, and the flight loop holds no
    random draws. (Tested: the same seed gives the same data on one device. Not tested: that
    one flight's states are bit-identical when flown in a batch of a different size.)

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
import math
import pathlib
import time
import tomllib

import torch

from control import pid, track
from sim import quad

CONFIG = pathlib.Path(__file__).resolve().parent.parent / "configs" / "data.toml"
PARAM_NAMES = ("mass", "Jxx", "Jyy", "Jzz", "thrust_coeff")
CONTROL_DT = quad.DT * quad.SUBSTEPS   # 10 ms
F64 = torch.float64


def load_config(path=CONFIG):
    with open(path, "rb") as fh:
        return tomllib.load(fh)


def flight_seeds(n, seed):
    """Equation (1): seed_i = 1_000_000 seed + i, shape (n,), int64."""
    return 1_000_000 * seed + torch.arange(n, dtype=torch.int64)


def reference(path, t):
    """Equation (3): p, v, a of every flight's path at times t (T,): each (B, T, 3)."""
    A, w = path["amp"][:, None], path["omega"][:, None]                          # (B, 1, 3, K)
    angle = w * t.to(A)[None, :, None, None] + path["phase"][:, None]           # (B, T, 3, K)
    s, c = torch.sin(angle), torch.cos(angle)
    return path["centre"][:, None] + (A * s).sum(-1), (A * w * c).sum(-1), -(A * w**2 * s).sum(-1)


def draw(seeds, cfg, steps):
    """Equations (2) to (4): every random number of every flight, drawn on the CPU in float64.
    Returns params (N, 5), path (dict of tensors) and push (N, steps, 4)."""
    spread, c, push = cfg["randomise"]["spread"], cfg["path"], cfg["push"]
    K, (lo, hi) = c["sines"], c["period"]
    raw = {k: [] for k in ("factor", "amp", "period", "phase", "centre", "speed", "xi")}
    for s in seeds.tolist():                       # one generator per flight, equation (1)
        g = torch.Generator().manual_seed(s)
        U = lambda *shape: torch.rand(*shape, generator=g, dtype=F64)
        raw["factor"].append(1 + spread * (2 * U(5) - 1))
        raw["amp"].append(U(3, K))
        raw["period"].append(lo + (hi - lo) * U(3, K))
        raw["phase"].append(2 * math.pi * U(3, K))
        raw["centre"].append(2 * U(3) - 1)
        raw["speed"].append(c["max_speed"] * U(1))
        raw["xi"].append(torch.randn(steps, 4, generator=g, dtype=F64))
    raw = {k: torch.stack(v) for k, v in raw.items()}

    # (2) parameters
    nom = quad.load_params(1, dtype=F64)
    params = torch.cat([nom.mass, nom.inertia[0], nom.thrust_coeff]) * raw["factor"]
    # (3) path, then one scale factor per flight for its peak speed and acceleration
    raw["amp"][:, 2] *= c["z_scale"]
    path = {"amp": raw["amp"], "omega": 2 * math.pi / raw["period"], "phase": raw["phase"],
            "centre": torch.tensor(c["centre"], dtype=F64) + raw["centre"] * torch.tensor(c["centre_spread"], dtype=F64)}
    _, v, a = reference(path, torch.arange(steps + 1, dtype=F64) * CONTROL_DT)
    scale = torch.minimum(raw["speed"][:, 0] / v.norm(dim=-1).amax(1), c["max_acc"] / a.norm(dim=-1).amax(1))
    path["amp"] = path["amp"] * scale[:, None, None]
    # (4) push: discrete Ornstein-Uhlenbeck, stationary from the start
    alpha, sigma = math.exp(-CONTROL_DT / push["tau"]), push["std"]
    n = sigma * raw["xi"].clone()
    for k in range(1, steps):
        n[:, k] = alpha * n[:, k - 1] + sigma * math.sqrt(1 - alpha**2) * raw["xi"][:, k]
    return params, path, n


def generate(cfg, n_flights=None, seed=None, seconds=None, device="cpu", dtype=F64, step=quad.step, control=None):
    """Fly the flights (equation 5) with the plant `step` and the PID gains `control` (default: configs/control.toml). Returns float32 states (N, T+1, 18), actions (N, T, 4),
    p_ref (N, T+1, 3), params (N, 5) in PARAM_NAMES order, int64 seeds (N,), and path
    (float64 coefficients for reference())."""
    d = cfg["data"]
    n = n_flights or d["flights"]
    steps = round((seconds or d["seconds"]) / CONTROL_DT)
    seeds = flight_seeds(n, d["seed"] if seed is None else seed)
    params, path_cpu, push = draw(seeds, cfg, steps)

    to = {"dtype": dtype, "device": device}
    plant = quad.load_params(n, **to)
    theta = params.to(**to)
    plant.mass, plant.inertia, plant.thrust_coeff = theta[:, 0], theta[:, 1:4], theta[:, 4]
    path = {k: v.to(**to) for k, v in path_cpu.items()}
    push = push.to(**to)
    ref = lambda t: reference(path, t)
    pilot = pid.PID(n, control or track.load_config(), **to)        # nominal parameters only

    p_ref, v_ref, _ = ref(torch.arange(steps + 1, dtype=F64) * CONTROL_DT)
    x = torch.zeros(n, 18, **to)
    x[:, 0:3], x[:, 3:6] = p_ref[:, 0], v_ref[:, 0]      # on the path, at its speed, level, not spinning
    x[:, [6, 10, 14]] = 1.0
    states = torch.empty(n, steps + 1, 18, device=device)   # float32
    actions = torch.empty(n, steps, 4, device=device)
    states[:, 0] = x
    with torch.no_grad():
        for k in range(steps):
            u = torch.minimum((pilot(x, k * CONTROL_DT, ref) + push[:, k]).clamp(min=0), plant.max_thrust[:, None])
            x = step(x, u, plant)
            actions[:, k], states[:, k + 1] = u, x
    return {"states": states.cpu(), "actions": actions.cpu(), "p_ref": p_ref.float().cpu(),
            "params": params.float(), "seeds": seeds, "path": path_cpu}


def bad_flights(states, p_ref):
    """Equation (6): bool (N,), True where a flight diverged."""
    nonfinite = ~torch.isfinite(states).flatten(1).all(1)
    far = (states[..., 0:3] - p_ref).norm(dim=-1).amax(1) > 5.0
    flipped = (states[..., 14] < 0).any(1)
    return nonfinite | far | flipped


def split(n, seed, fractions=(0.8, 0.1, 0.1)):
    """Equation (7): index tensors train, val, test over n flights."""
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    a = round(fractions[0] * n)
    b = a + round(fractions[1] * n)
    return {"train": perm[:a], "val": perm[a:b], "test": perm[b:]}


if __name__ == "__main__":
    # make data: fly, drop bad flights (if any), split, save. Then sim/data_report.py prints the ranges.
    cfg = load_config()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.perf_counter()
    out = generate(cfg, device=device)
    seconds = time.perf_counter() - t0
    n = len(out["seeds"])
    bad = bad_flights(out["states"], out["p_ref"])
    print(f"flew {n} flights of {cfg['data']['seconds']:g} s on {device} in {seconds:.1f} s; bad flights: {int(bad.sum())}")
    if bad.any():
        print("dropped seeds:", out["seeds"][bad].tolist())
        keep = ~bad
        out = {k: ({kk: vv[keep] for kk, vv in v.items()} if k == "path" else v[keep]) for k, v in out.items()}
    out["split"] = split(len(out["seeds"]), cfg["data"]["split_seed"])
    out["param_names"], out["config"] = PARAM_NAMES, cfg
    path = pathlib.Path(cfg["data"]["out"])
    path.parent.mkdir(exist_ok=True)
    torch.save(out, path)
    print(f"wrote {path}: {path.stat().st_size / 2**20:.0f} MiB")
