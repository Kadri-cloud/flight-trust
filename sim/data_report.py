"""Print the Step 1.4 data ranges and draw figs/step14_flights.png (PLAN.md Step 1.4 Done-when).

Run from the repo root after python -m sim.data:  python -m sim.data_report   (make data runs both)
Reads data/flights.pt. Prints, per split, the min, mean and max of every state component,
action and parameter, then the realised path and flight ranges. Plots three random test flights.
"""
import math
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from sim import data, quad

STATE_NAMES = ("px", "py", "pz", "vx", "vy", "vz",
               "R11", "R21", "R31", "R12", "R22", "R32", "R13", "R23", "R33",   # stored column by column
               "wx", "wy", "wz")
SLOTS = ("#257de0", "#f47230", "#00b894", "#f2a600")   # categorical slots 1-4 (dataviz default palette)
REF = "#8a8a8a"

cfg = data.load_config()
d = torch.load(cfg["data"]["out"])
S, U, P, p_ref = d["states"], d["actions"], d["params"], d["p_ref"]
splits = d["split"]

# ---- the Done-when print: min, mean and max of everything, per split
names = STATE_NAMES + tuple(f"u{i} (N)" for i in range(4)) + d["param_names"]
cols = {k: [*S[i].flatten(0, 1).T, *U[i].flatten(0, 1).T, *P[i].T] for k, i in splits.items()}   # one row per name
print("flights per split: " + ", ".join(f"{k} {len(i)}" for k, i in splits.items())
      + f"; {S.shape[1]} states and {U.shape[1]} actions per flight, float32")
print("| quantity | " + " | ".join(f"{k} min | {k} mean | {k} max" for k in splits) + " |")
print("| --- |" + " --- |" * (3 * len(splits)))
for j, name in enumerate(names):
    cells = [f"{f(cols[k][j].double()):.4g}" for k in splits for f in (torch.min, torch.mean, torch.max)]
    print(f"| {name} | " + " | ".join(cells) + " |")

# ---- realised ranges of the paths and of the flights (all flights)
t = torch.arange(S.shape[1], dtype=torch.float64) * data.CONTROL_DT
_, v_ref, a_ref = data.reference(d["path"], t)
peak_v, peak_a = v_ref.norm(dim=-1).amax(1), a_ref.norm(dim=-1).amax(1)
ref_tilt = torch.rad2deg(torch.atan2(a_ref[..., :2].norm(dim=-1), quad.G + a_ref[..., 2])).amax(1)
tilt = torch.rad2deg(torch.acos(S[..., 14].double().clamp(-1, 1)))
err = (S[..., :3] - p_ref).norm(dim=-1)
k1 = round(1.0 / data.CONTROL_DT)
rms = err[:, k1:].pow(2).mean(1).sqrt()
nom = quad.load_params(1)
ratio = P / torch.cat([nom.mass, nom.inertia[0], nom.thrust_coeff])
rho = ratio[:, 4] / ratio[:, 0]                      # thrust_coeff / mass, relative to nominal
q = lambda x: f"min {x.min():.3g}, median {x.median():.3g}, max {x.max():.3g}"
print(f"\npath peak speed (m/s): {q(peak_v)}; peak acceleration (m/s^2): {q(peak_a)}; tilt the path asks for (deg): {q(ref_tilt)}")
print(f"flown tilt (deg), max per flight: {q(tilt.amax(1))}; after the first 1 s: {q(tilt[:, k1:].amax(1))}")
print(f"position error (cm), RMS from 1 s per flight: {q(rms * 100)}; max anywhere {err.max() * 100:.1f} cm")
w = rms.argmax()
print(f"worst flight (seed {int(d['seeds'][w])}): thrust_coeff/mass = {rho[w]:.2f} x nominal "
      f"(all flights {rho.min():.2f} to {rho.max():.2f}); its mean z error from 1 s {(S[w, k1:, 2] - p_ref[w, k1:, 2]).mean() * 100:.1f} cm")
print(f"bad flights in the stored data: {int(data.bad_flights(S, p_ref).sum())}; push on each motor: std {cfg['push']['std']} N, tau {cfg['push']['tau']} s")

# ---- figure: three random test flights
pick = splits["test"][torch.randperm(len(splits["test"]), generator=torch.Generator().manual_seed(0))[:3]]
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c2c2c2",
                     "axes.grid": True, "grid.color": "#e7e7e7", "grid.linewidth": 0.8, "font.size": 9})
fig, axes = plt.subplots(4, 3, figsize=(14, 13), constrained_layout=True,
                         gridspec_kw={"height_ratios": [1.5, 1, 1, 1]})
for col, i in enumerate(pick.tolist()):
    s, u, r = S[i], U[i], p_ref[i]
    ax = axes[0, col]
    ax.plot(r[:, 0], r[:, 1], color=REF, lw=2, ls="--", label="reference")
    ax.plot(s[:, 0], s[:, 1], color=SLOTS[0], lw=1.5, label="flown")
    ax.plot(r[0, 0], r[0, 1], "o", color=REF, ms=8, label="start")
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    f = ", ".join(f"{n} x{ratio[i, j]:.2f}" for j, n in enumerate(d["param_names"]))
    ax.set_title(f"test flight, seed {int(d['seeds'][i])}: top view\n{f}\n"
                 f"peak speed {peak_v[i]:.2f} m/s, RMS error from 1 s {rms[i] * 100:.1f} cm", fontsize=9)
    ax.legend(loc="best", fontsize=8, frameon=False)

    ax = axes[1, col]
    for j, n in enumerate("xyz"):
        ax.plot(t, r[:, j], color=REF, lw=1.2, ls="--")
        ax.plot(t, s[:, j], color=SLOTS[j], lw=1.5, label=n)
    ax.set_ylabel("position (m)"); ax.set_title("position (solid) and reference (dashed grey)", fontsize=9)
    ax.legend(loc="best", fontsize=8, frameon=False, ncol=3)

    ax = axes[2, col]
    for j, n in enumerate(("roll rate wx", "pitch rate wy", "yaw rate wz")):
        ax.plot(t, s[:, 15 + j], color=SLOTS[j], lw=1.2, label=n)
    ax.set_ylabel("body rate (rad/s)")
    ax.set_title(f"body rates; peak tilt {tilt[i].max():.1f} deg", fontsize=9)
    ax.legend(loc="best", fontsize=8, frameon=False, ncol=3)

    ax = axes[3, col]
    for j in range(4):
        ax.plot(t[:-1], u[:, j], color=SLOTS[j], lw=1.0, ls="-." if j == 3 else "-", label=f"motor {j}")
    ax.axhline(float(nom.max_thrust), color=REF, lw=0.8, ls=":")
    ax.set_ylim(0, None)
    ax.set_xlabel("time (s)"); ax.set_ylabel("command after clamp (N)")
    ax.set_title(f"motor commands (cap {float(nom.max_thrust):g} N dotted)", fontsize=9)
    ax.legend(loc="best", fontsize=8, frameon=False, ncol=4)
fig.suptitle(f"Step 1.4: three random test flights of {len(S)} (PID pilot, nominal gains; plant randomised; "
             f"push std {cfg['push']['std']} N per motor)", fontsize=12)
out = pathlib.Path("figs/step14_flights.png")
out.parent.mkdir(exist_ok=True)
fig.savefig(out, dpi=120)
print(f"wrote {out}")
