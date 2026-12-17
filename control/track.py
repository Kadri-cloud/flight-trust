"""Test paths, the closed-loop flight and the RMS error (PLAN.md Step 1.3).

Paths (sizes and speeds in configs/control.toml; h = height, th = 2 pi t / T, w = 2 pi / T):
  hover    p = (0, 0, h)                          v = 0                          a = 0
  circle   p = (r cos th, r sin th, h)            v = r w (-sin th, cos th, 0)   a = -r w^2 (cos th, sin th, 0)
  figure8  p = (A sin th, (A / 2) sin 2 th, h)    v = A w (cos th, cos 2 th, 0)  a = -A w^2 (sin th, 2 sin 2 th, 0)
v and a are the exact time derivatives of p, so the controllers get a consistent
feed-forward. Yaw is 0 on every path.

fly(): each flight starts at rest and level, start_drop below p_ref(0), then the
controller is called once per 10 ms control step, and sim.quad.step() advances the
nominal plant (float64, CPU). The controller sees the true state, with no sensor
switches on, and runs on its own device and dtype.

Error: e_k = || p_k - p_ref(t_k) ||_2, against the reference at the same time.
  rms         = sqrt(mean of e_k^2 over t_k >= settle)   (the Done-when number)
  rms_from_0  = sqrt(mean of e_k^2 over all t_k)          (reported beside it)
"""
import math
import pathlib
import tomllib

import torch

from sim import quad

CONFIG = pathlib.Path(__file__).resolve().parent.parent / "configs" / "control.toml"
PATHS = ("hover", "circle", "figure8")
CONTROL_DT = quad.DT * quad.SUBSTEPS   # 10 ms


def load_config(path=CONFIG):
    with open(path, "rb") as fh:
        return tomllib.load(fh)


def reference(name, t, cfg):
    """p, v, a of one path at times t (any shape): each of shape (*t.shape, 3)."""
    o, h = torch.zeros_like(t), cfg["flight"]["height"]
    if name == "hover":
        return torch.stack([o, o, o + h], -1), torch.stack([o, o, o], -1), torch.stack([o, o, o], -1)
    if name == "circle":
        r, w = cfg["circle"]["radius"], 2 * math.pi / cfg["circle"]["period"]
        c, s = torch.cos(w * t), torch.sin(w * t)
        return (torch.stack([r * c, r * s, o + h], -1),
                torch.stack([-r * w * s, r * w * c, o], -1),
                torch.stack([-r * w**2 * c, -r * w**2 * s, o], -1))
    if name == "figure8":
        A, w = cfg["figure8"]["half_width"], 2 * math.pi / cfg["figure8"]["period"]
        th = w * t
        return (torch.stack([A * torch.sin(th), A / 2 * torch.sin(2 * th), o + h], -1),
                torch.stack([A * w * torch.cos(th), A * w * torch.cos(2 * th), o], -1),
                torch.stack([-A * w**2 * torch.sin(th), -2 * A * w**2 * torch.sin(2 * th), o], -1))
    raise ValueError(f"unknown path {name!r}")


def references(names, t, cfg):
    """One path per flight: p, v, a each of shape (len(names), *t.shape, 3)."""
    per_path = [reference(n, t, cfg) for n in names]
    return tuple(torch.stack(parts) for parts in zip(*per_path))


def fly(controller, names, cfg, plant=None):
    """Fly one flight per path name. Returns t (N+1,), p and p_ref (B, N+1, 3), rms and rms_from_0 (B,)."""
    B, f = len(names), cfg["flight"]
    plant = plant or quad.load_params(B, dtype=torch.float64)
    ref = lambda t: references(names, t, cfg)
    n = round(f["seconds"] / CONTROL_DT)
    t = torch.arange(n + 1, dtype=torch.float64) * CONTROL_DT
    p_ref = ref(t)[0]

    x = torch.zeros(B, 18, dtype=torch.float64)
    x[:, [6, 10, 14]] = 1.0                       # level, facing +x, at rest
    x[:, 0:3] = p_ref[:, 0]
    x[:, 2] -= f["start_drop"]
    p = [x[:, :3]]
    with torch.no_grad():
        for k in range(n):
            u = controller(x, k * CONTROL_DT, ref).to(x)
            x = quad.step(x, u, plant)
            p.append(x[:, :3])
    p = torch.stack(p, 1)

    e2 = (p - p_ref).pow(2).sum(-1)               # e_k^2, (B, N+1)
    k0 = round(f["settle"] / CONTROL_DT)
    return {"t": t, "p": p, "p_ref": p_ref,
            "rms": e2[:, k0:].mean(1).sqrt(), "rms_from_0": e2.mean(1).sqrt()}
