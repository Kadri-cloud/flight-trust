"""Figures for the learned models (PLAN.md Steps 1.5 and 1.6), drawn from saved runs.

    python -m models.figs step15      (or step16)

step15 needs runs/U_n4000_s0_u12000 and runs/U_n4000_s0_u3000 (make train: model U, seed 0,
the long and the short budget of configs/train.toml) and draws:
  figs/step15_training_curve.png  loss against updates, and the validation errors at 0.5 s;
  figs/step15_rollout.png         free 2 s rollouts against the truth.
It then prints the plateau check of configs/train.toml [pass].
step16 needs runs/U_n4000_s0_u3000, runs/P_n4000_s0_u3000 and the 2 s check
runs/P_n4000_s0_u300_h200 (make train) and draws the same two figures for U and P at the
short budget, with a fourth panel for the 2 s check run, and the nominal equations alone
(no learning; P's integrator, residual 0) in the rollouts.
Rule for the rollout figure, fixed before looking: the first two validation flights,
history 2.91 .. 3.00 s, rollout 3.01 .. 5.00 s (200 steps), actions from the data.
It also prints errors at 0.5, 1 and 2 s on all 500 validation flights from the same start,
and writes them per step to figs/step15_rollout.csv. Non-finite rollouts are counted, not
averaged. |R^T R - I| (Frobenius) shows how far U's nine R numbers drift from a rotation;
the angle metric projects R onto a rotation first (models/nets.py equation 5).
"""
import csv
import math
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from models import nets, train
from sim import quad
from sim.data import load_config as data_config

FIGS, RUNS = pathlib.Path("figs"), pathlib.Path("runs")
CFG = train.load_config()
T0, STEPS, DT = 300, 200, 0.01      # rollout starts after the state at 3.00 s; 2 s; 100 Hz
MARKS = (50, 100, 200)              # 0.5, 1 and 2 s


def read_curve(path):
    with open(path) as fh:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(fh)]


COLOURS = ("C0", "C3", "C2", "C1")


def training_curve(runs, out, check=None):
    fig, ax = plt.subplots(1, 4 if check else 3, figsize=(20 if check else 15, 4.5))
    if check:                       # the 2 s check run: 200-step training rollouts
        c = read_curve(check / "curve.csv")
        _, info = nets.load(check / "model.pt")
        up = [r["updates"] for r in c]
        ax[3].plot(up, [r["train_loss"] for r in c], "--", color="C3", lw=1, label="train (mean since last check)")
        ax[3].plot(up, [r["val_loss"] for r in c], "o-", color="C3", label="validation (200-step windows)")
        last = c[-1]
        ax[3].set(yscale="log", xlabel=f"updates (batch {info['batch']})", ylabel="loss (eq. 4, sum over 200 steps)",
                  title=f"P, 2 s check: {info['horizon']}-step training rollouts")
        ax[3].plot([], [], " ", label=f"all losses finite: {all(math.isfinite(r['val_loss']) and math.isfinite(r['train_loss']) for r in c)}; "
                   f"at 2 s: {100 * last['val_pos_m']:.1f} cm, {last['val_angle_deg']:.2f} deg")
        ax[3].legend(fontsize=7)
    for (name, run), colour in zip(runs.items(), COLOURS):
        c = read_curve(run / "curve.csv")
        _, info = nets.load(run / "model.pt")
        up = [r["updates"] for r in c]
        ax[0].plot(up, [r["train_loss"] for r in c], "--", color=colour, lw=1, label=f"{name}: train (mean since last check)")
        ax[0].plot(up, [r["val_loss"] for r in c], "-", color=colour, label=f"{name}: validation")
        ax[1].plot(up, [100 * r["val_pos_m"] for r in c], color=colour, label=name)
        ax[2].plot(up, [r["val_angle_deg"] for r in c], color=colour, label=name)
        for a in ax[:3]:
            a.axvline(info["best_update"], color=colour, ls=":", lw=1)
            a.axvspan((1 - CFG["pass"]["final_share"]) * info["budget"], info["budget"], color=colour, alpha=0.06)
        verdict = "pass" if info["passed"] else "FAIL"
        ax[0].plot([], [], ":", color=colour, label=f"{name}: kept update {info['best_update']}; "
                   f"final-fifth gain {info['final_fifth_gain']:.2%} ({verdict})")
    ax[0].set(yscale="log", xlabel="updates (batch 1024; shaded: final fifth of the budget)",
              ylabel="loss (eq. 4, sum over 50 steps)", title="Rollout loss, cosine learning rate")
    ax[1].set(xlabel="updates", ylabel="cm", title="Validation position error at 0.5 s (mean)")
    ax[2].set(xlabel="updates", ylabel="deg", title="Validation rotation error at 0.5 s (mean)")
    ax[0].legend(fontsize=7)
    for a in ax[1:3]:
        a.set_ylim(bottom=0)
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    print(f"wrote {out}")


class Nominal:
    """The nominal equations alone, no learning: P's integrator with residual 0 (models/nets.py equation 6)."""

    def __init__(self, device, history):
        self.p, self.history = quad.load_params(1, device=device), history

    def step(self, xs, us):
        return nets.physics_step(xs[:, -1], us[:, -1], self.p, substeps=CFG["model"]["substeps"])


@torch.no_grad()
def rollouts(runs, out, device, nominal=False):
    d = torch.load(data_config()["data"]["out"], weights_only=False)
    val = d["split"]["val"]
    models = {name: nets.load(run / "model.pt", device)[0].eval() for name, run in runs.items()}
    if nominal:
        models["nominal"] = Nominal(device, next(iter(models.values())).history)
    H = next(iter(models.values())).history
    S = d["states"][val, T0 - H + 1:T0 + STEPS + 1].to(device)        # history + 200 true states
    A = d["actions"][val, T0 - H + 1:T0 + STEPS].to(device)
    truth = S[:, H:].cpu()
    t = DT * torch.arange(1, STEPS + 1)
    err, rows = {}, {"t_s": t.tolist()}
    for name, m in models.items():
        pred = nets.rollout(m, S, A, STEPS).cpu()
        pos = (pred[..., :3] - truth[..., :3]).norm(dim=-1)
        ang = torch.rad2deg(nets.rotation_angle(nets.rotations(truth), nets.rotations(pred)))
        R = nets.rotations(pred).double()
        drift = (R.transpose(-1, -2) @ R - torch.eye(3, dtype=torch.float64)).flatten(-2).norm(dim=-1)
        err[name] = pred, ang
        rows[f"{name}_pos_m_mean"] = pos.nanmean(0).tolist()
        rows[f"{name}_angle_deg_mean"] = ang.nanmean(0).tolist()
        print(f"\nModel {name}, {len(val)} validation flights, rollout from t = 3 s:")
        print("| horizon | position error m: mean / median | rotation error deg: mean / median | non-finite | mean |R^T R - I| |")
        print("| --- | --- | --- | --- | --- |")
        for k in MARKS:
            p, a, r = pos[:, k - 1], ang[:, k - 1], drift[:, k - 1]
            ok = torch.isfinite(p) & torch.isfinite(a)
            print(f"| {k * DT:.1f} s | {p[ok].mean():.4f} / {p[ok].median():.4f} | {a[ok].mean():.3f} / {a[ok].median():.3f} "
                  f"| {int((~ok).sum())} | {r[ok].mean():.2e} |")
    with open(out.with_suffix(".csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(rows)
        w.writerows(zip(*rows.values()))

    fig, ax = plt.subplots(2, 4, figsize=(16, 6.5), sharex=True)
    labels = ("x", "y", "z")
    for row, f in enumerate((0, 1)):
        for j in range(3):
            ax[row, j].plot(t, truth[f, :, j], "k-", lw=2, label="truth")
        for (name, (pred, ang)), colour in zip(err.items(), COLOURS):
            for j in range(3):
                ax[row, j].plot(t, pred[f, :, j], "--", color=colour, label=f"model {name}")
            ax[row, 3].plot(t, ang[f], color=colour, label=f"model {name}")
        for j in range(3):
            ax[row, j].set(ylabel=f"p{labels[j]} (m)", title=f"validation flight {int(val[f])}: p{labels[j]}")
        ax[row, 3].set(ylabel="deg", title=f"flight {int(val[f])}: rotation angle error")
        for a in ax[row]:
            for k in (50, 200):
                a.axvline(k * DT, color="grey", ls=":", lw=1)
    for a in ax[1]:
        a.set_xlabel("time since the last true state (s); dotted: 0.5 s and 2 s")
    ax[0, 0].legend(fontsize=8)
    ax[0, 3].legend(fontsize=8)
    fig.suptitle("Free rollout from t = 3 s: 10 true states of history, then the model's own predictions; actions from the data")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    print(f"wrote {out} and {out.with_suffix('.csv')}")


def plateau_check(long_run, short_run):
    """configs/train.toml [pass] plateau_tolerance: the short run's validation errors at 0.5 s
    against the long run's, at their kept checkpoints."""
    a, b = nets.load(long_run / "model.pt")[1], nets.load(short_run / "model.pt")[1]
    tol = CFG["pass"]["plateau_tolerance"]
    print("\nPlateau check (validation, 0.5 s, kept checkpoints):")
    ok = True
    for key, unit, scale in (("val_pos_m", "cm", 100), ("val_angle_deg", "deg", 1)):
        rel = b[key] / a[key] - 1
        ok &= abs(rel) <= tol
        print(f"  {key}: long {scale * a[key]:.3f} {unit}, short {scale * b[key]:.3f} {unit}, short/long - 1 = {rel:+.1%}")
    print(f"  within {tol:.0%}: {'yes, the short budget is the Step 1.7 budget' if ok else 'NO'}")


if __name__ == "__main__":
    which = sys.argv[1]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    FIGS.mkdir(exist_ok=True)
    b, c = CFG["budget"], CFG["check_2s"]
    runs = {"step15": {f"U {b['long']}": RUNS / f"U_n4000_s0_u{b['long']}",
                       f"U {b['short']}": RUNS / f"U_n4000_s0_u{b['short']}"},
            "step16": {f"U {b['short']}": RUNS / f"U_n4000_s0_u{b['short']}",
                       f"P {b['short']}": RUNS / f"P_n4000_s0_u{b['short']}"}}[which]
    check = RUNS / f"P_n4000_s0_u{c['updates']}_h{c['horizon']}" if which == "step16" else None
    training_curve(runs, FIGS / f"{which}_training_curve.png", check)
    rollouts(runs, FIGS / f"{which}_rollout.png", device, nominal=which == "step16")
    if which == "step15":
        plateau_check(*runs.values())
