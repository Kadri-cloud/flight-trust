"""Fly both controllers on the three paths, print the RMS table, draw figs/step13_tracking.png.

Run from the repo root:  make track   (or .venv/Scripts/python.exe -m control.plot_tracking)
Same fly() and RMS as the Done-when test (tests/test_control.py).
"""
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from control import mppi, pid, track

cfg = track.load_config()
B = len(track.PATHS)
device = "cuda" if torch.cuda.is_available() else "cpu"
runs = {"PID": track.fly(pid.PID(B, cfg), track.PATHS, cfg),
        "MPPI": track.fly(mppi.MPPI(B, cfg, device=device), track.PATHS, cfg)}
COLORS = {"PID": "#257de0", "MPPI": "#f47230"}   # categorical slots 1 and 2
REF = "#8a8a8a"

f = cfg["flight"]
t_fine = torch.linspace(0, f["seconds"], 120_001, dtype=torch.float64)
peak = {n: track.reference(n, t_fine, cfg)[1].norm(dim=-1).max().item() for n in track.PATHS}
print(f"RMS position error, t = {f['settle']:g} to {f['seconds']:g} s (Done-when < 0.1 m); from t = 0 in brackets")
print("| path | peak speed (m/s) | PID RMS (m) | MPPI RMS (m) |")
print("| --- | --- | --- | --- |")
for i, n in enumerate(track.PATHS):
    cells = [f"{runs[c]['rms'][i]:.4f} ({runs[c]['rms_from_0'][i]:.3f})" for c in runs]
    print(f"| {n} | {peak[n]:.2f} | {cells[0]} | {cells[1]} |")

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c2c2c2",
                     "axes.grid": True, "grid.color": "#e7e7e7", "grid.linewidth": 0.8, "font.size": 9})
fig = plt.figure(figsize=(12, 9), constrained_layout=True)
gs = fig.add_gridspec(2, 6, height_ratios=[1.6, 1])
k0 = round(f["settle"] / track.CONTROL_DT)
for col, n in enumerate(["circle", "figure8"]):
    i = track.PATHS.index(n)
    ax = fig.add_subplot(gs[0, 3 * col:3 * col + 3])
    ref = runs["PID"]["p_ref"][i]
    ax.plot(ref[:, 0], ref[:, 1], color=REF, lw=2, ls="--", label="reference")
    for c, r in runs.items():
        ax.plot(r["p"][i, :, 0], r["p"][i, :, 1], color=COLORS[c], lw=1.5, label=f"{c}  ({r['rms'][i] * 100:.1f} cm)")
    ax.plot(*ref[0, :2].tolist(), "o", color=REF, ms=8, label="start (0.5 m below, at rest)")
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    ax.set_title(f"{n}, top view, peak {peak[n]:.2f} m/s\nRMS error from {f['settle']:g} s: "
                 + ", ".join(f"{c} {r['rms'][i] * 100:.1f} cm" for c, r in runs.items()))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=8, frameon=False)
for col, n in enumerate(track.PATHS):
    i = track.PATHS.index(n)
    ax = fig.add_subplot(gs[1, 2 * col:2 * col + 2])
    for c, r in runs.items():
        ax.plot(r["t"], (r["p"][i] - r["p_ref"][i]).norm(dim=-1) * 100, color=COLORS[c], lw=1.5, label=c)
    ax.axvspan(0, f["settle"], color="#f0f0f0", lw=0)
    ax.text(f["settle"] / 2, 0.97, "not scored", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8, color="#6b6b6b")
    ax.axhline(10, color="#6b6b6b", lw=0.8, ls=":")
    ax.set_yscale("log"); ax.set_ylim(0.1, 100)
    ax.set_xlabel("time (s)"); ax.set_ylabel("position error (cm)")
    ax.set_title(f"{n}: error against time (10 cm line)")
    if col == 0:
        ax.legend(loc="upper right", fontsize=8, frameon=False)
fig.suptitle("Step 1.3: cascaded PID and MPPI on the nominal simulator", fontsize=12)
out = pathlib.Path("figs/step13_tracking.png")
out.parent.mkdir(exist_ok=True)
fig.savefig(out, dpi=130)
print(f"wrote {out}")
