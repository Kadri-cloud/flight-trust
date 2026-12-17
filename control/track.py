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
    raise NotImplementedError


def references(names, t, cfg):
    """One path per flight: p, v, a each of shape (len(names), *t.shape, 3)."""
    raise NotImplementedError


def fly(controller, names, cfg, plant=None):
    """Fly one flight per path name. Returns t (N+1,), p and p_ref (B, N+1, 3), rms and rms_from_0 (B,)."""
    raise NotImplementedError
