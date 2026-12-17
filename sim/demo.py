"""Watch the simulator: four drones, each given one fixed set of motor commands, no pilot.

Run from the repo root:  make demo   (or .venv/Scripts/python.exe -m sim.demo)
Writes figs/sim_demo.gif. All four flights run as one batch of the simulator.
"""
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from matplotlib.animation import FuncAnimation, PillowWriter

from sim.quad import G, load_params, rotation, step

SECONDS, FPS = 2.0, 25
TITLES = ["Hover: each motor = 1/4 of weight",
          "Front-right motor loses 30%",
          "Rear motors 5% stronger",
          "Clockwise motors stronger, others weaker"]

p = load_params(4, dtype=torch.float64)
hover = (p.mass * G / 4)[:, None].repeat(1, 4)
u = hover.clone()
p.motor_efficiency[1, 0] = 0.7                       # motor 0 = front-right
u[2, [1, 2]] *= 1.05                                 # motors 1, 2 = rear
u[3] *= torch.tensor([1.2, 0.8, 1.2, 0.8], dtype=torch.float64)  # same total thrust, net yaw torque

x = torch.zeros(4, 18, dtype=torch.float64)
x[:, [6, 10, 14]] = 1.0                              # level, facing +x
frames = [x]
for _ in range(int(SECONDS * 100)):
    x = step(x, u, p)
    frames.append(x)
frames = frames[:: 100 // FPS]                       # 100 Hz -> 25 fps

ARM = 3 * p.arm_length[0].item() / 2 ** 0.5          # drawn 3x real size so it is visible
rotors = torch.tensor([[ARM, -ARM, 0], [-ARM, -ARM, 0], [-ARM, ARM, 0], [ARM, ARM, 0]], dtype=torch.float64)
nose = torch.tensor([1.6 * ARM, 0, 0], dtype=torch.float64)
path = torch.stack([f[:, :3] for f in frames])       # (T, 4, 3)

fig = plt.figure(figsize=(10, 8))
axes = [fig.add_subplot(2, 2, i + 1, projection="3d") for i in range(4)]
for i, ax in enumerate(axes):
    lo, hi = path[:, i].min(0).values, path[:, i].max(0).values
    mid, half = (lo + hi) / 2, max((hi - lo).max().item() / 2, 0.6) + 2 * ARM
    for set_lim, c in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), mid.tolist()):
        set_lim(c - half, c + half)
    ax.set_title(TITLES[i], fontsize=10)
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_zlabel("height (m)")
fig.suptitle("flight-trust simulator, open loop (drone drawn 3x size)", fontsize=12)
artists = []


def draw(k):
    for a in artists:
        a.remove()
    artists.clear()
    x = frames[k]
    R = rotation(x)
    for i, ax in enumerate(axes):
        pos = x[i, :3]
        r = (R[i] @ rotors.T).T + pos
        n = R[i] @ nose + pos
        artists.extend(ax.plot(*zip(r[0].tolist(), r[2].tolist()), color="0.3", lw=2))
        artists.extend(ax.plot(*zip(r[1].tolist(), r[3].tolist()), color="0.3", lw=2))
        artists.extend(ax.plot(*zip(pos.tolist(), n.tolist()), color="tab:red", lw=2))
        colors = ["tab:orange" if (i == 1 and m == 0) else "tab:blue" for m in range(4)]
        artists.append(ax.scatter(*r.T.tolist(), c=colors, s=30))
        artists.extend(ax.plot(*path[: k + 1, i].T.tolist(), color="tab:green", lw=1))
        artists.append(ax.text2D(0.02, 0.92, f"t = {k / FPS:.2f} s", transform=ax.transAxes, fontsize=9))
    return artists


out = pathlib.Path("figs/sim_demo.gif")
out.parent.mkdir(exist_ok=True)
FuncAnimation(fig, draw, frames=len(frames)).save(out, writer=PillowWriter(fps=FPS))
print(f"wrote {out}: {len(frames)} frames, {SECONDS} s of flight")
for i, t in enumerate(TITLES):
    d = (path[-1, i] - path[0, i]).tolist()
    print(f"  {t:42s} moved ({d[0]:+.2f}, {d[1]:+.2f}, {d[2]:+.2f}) m")
