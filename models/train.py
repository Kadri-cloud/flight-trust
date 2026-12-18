"""One training script for the learned models (PLAN.md Steps 1.5 to 1.7).

    python -m models.train --model U --seed 0 --flights 4000 --budget short

Settings: configs/train.toml. Data: data/flights.pt (make data).
Writes runs/<model>_n<flights>_s<seed>_u<updates>/: model.pt (the checkpoint with the lowest
validation loss, loadable with models.nets.load) and curve.csv (one row per validation check).
A run whose model.pt is marked finished is skipped, so a sweep can be restarted after an
interruption. Delete the run's folder to train it again.

(1) Data. The run uses the first n flights of the shuffled train list, and fits the
    normaliser on them only (models/nets.py equation 1). Validation uses all 500
    validation flights; test flights are never read here.
(2) Windows. Each update draws `batch` windows: a flight uniformly from the run's n
    flights, a start s uniformly from 0 .. 1001 - (history + horizon), then states
    s .. s + 59 and actions s .. s + 58. The sampler is seeded by --seed, and so is the
    model's initialisation.
(3) Update. Loss = nets.rollout_loss (equation 4: a 50-step rollout on the model's own
    predictions, error summed over the rollout). Adam, gradient norm clipped. Every run has
    a fixed budget of N updates (configs/train.toml [budget]). The same recipe and budget
    serve U and P at every data size, so a gap between them is not a gap in training time.
    The learning rate of update k = 0 .. N-1 follows a cosine, from lr down to lr_final:
        lr_k = lr_final + (lr - lr_final) (1 + cos(pi k / (N - 1))) / 2
    It starts at lr (cos 0 = 1), is halfway at k = (N - 1) / 2, and ends at lr_final (cos pi = -1).
(4) Validation every `eval_every` updates: the same loss on fixed validation windows (drawn
    once with a constant seed, independent of --seed). The curve row also logs the mean
    position error (m) and rotation angle error (deg) at the last rollout step. The
    checkpoint with the lowest validation loss is kept. The run stops early only when a
    loss is not finite (it diverged).
(5) Pass rule for "validation error stops falling" (PLAN.md Step 1.5), configs/train.toml [pass]:
        b0 = the best validation loss among the checks at or before (1 - final_share) N updates
        b1 = the best validation loss of the whole run
        gain = (b0 - b1) / b0,   pass if gain < min_rel_improvement
    A run with any non-finite loss does not pass.
"""
import csv
import math
import pathlib
import time
import tomllib

import torch

from models import nets
from sim.data import load_config as data_config

CONFIG = pathlib.Path(__file__).resolve().parent.parent / "configs" / "train.toml"


def load_config(path=CONFIG):
    with open(path, "rb") as fh:
        return tomllib.load(fh)


def normaliser_for(data, n):
    """Equation (1) of nets on the first n train flights of data (data/flights.pt's dict)."""
    return nets.fit_normaliser(data["states"], data["actions"], data["split"]["train"][:n])


def lr_at(k, n, lr0, lr1):
    """(3): learning rate of update k = 0 .. n-1, cosine from lr0 to lr1."""
    raise NotImplementedError


def pass_rule(updates, val_losses, n, final_share, min_rel):
    """(5) on the checks so far (updates done at each check, and its validation loss).
    Returns (passed, gain); gain is NaN if any loss is not finite."""
    raise NotImplementedError


def finished(out):
    """True when the run folder `out` holds a model.pt marked finished."""
    raise NotImplementedError


def windows(states, actions, flights, starts, length):
    """(2): states[f, s .. s + length - 1] (B, length, 18) and actions[f, s .. s + length - 2] (B, length - 1, 4)."""
    idx = starts[:, None] + torch.arange(length, device=starts.device)
    return states[flights[:, None], idx], actions[flights[:, None], idx[:, :-1]]


@torch.no_grad()
def evaluate(model, S, A, chunk=500):
    """Validation loss on fixed windows, and the mean position error (m) and angle error (deg)
    at the last rollout step. Non-finite rollouts make the means non-finite (the run diverged)."""
    loss, pos, ang = 0.0, 0.0, 0.0
    for i in range(0, len(S), chunk):
        s, a = S[i:i + chunk], A[i:i + chunk]
        l, pred = nets.rollout_loss(model, s, a)
        w = len(s) / len(S)
        loss += l.item() * w
        pos += (pred[:, -1, :3] - s[:, -1, :3]).norm(dim=-1).mean().item() * w
        ang += nets.rotation_angle(nets.rotations(s[:, -1]).cpu(), nets.rotations(pred[:, -1]).cpu()).mean().item() * w
    return loss, pos, math.degrees(ang)


def run(kind, seed, n_flights, cfg=None, device=None):
    cfg = cfg or load_config()
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    m, t, st = cfg["model"], cfg["train"], cfg["stop"]
    out = pathlib.Path("runs") / f"{kind}_n{n_flights}_s{seed}"
    out.mkdir(parents=True, exist_ok=True)

    data = torch.load(data_config()["data"]["out"], weights_only=False)
    norm = normaliser_for(data, n_flights)
    L = m["history"] + t["horizon"]
    T = data["states"].shape[1]
    train_ids, val_ids = data["split"]["train"][:n_flights], data["split"]["val"]
    S_tr, A_tr = data["states"][train_ids].to(device), data["actions"][train_ids].to(device)
    g = torch.Generator().manual_seed(cfg["val"]["seed"])      # fixed validation windows
    vf = torch.arange(len(val_ids)).repeat_interleave(cfg["val"]["windows_per_flight"])
    vs = torch.randint(0, T - L + 1, (len(vf),), generator=g)
    S_va, A_va = (z.to(device) for z in windows(data["states"][val_ids], data["actions"][val_ids], vf, vs, L))
    del data

    torch.manual_seed(seed)
    model = nets.MODELS[kind](norm, m["hidden"], m["history"]).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=t["lr"])
    gen = torch.Generator(device).manual_seed(seed)
    info = {"model": kind, "seed": seed, "flights": n_flights, "params": n_params, "device": device}
    print(f"{kind}: {n_params:,} parameters, {n_flights} train flights, seed {seed}, {device}")

    fields = ["epoch", "updates", "wall_s", "train_loss", "val_loss", "val_pos_m", "val_angle_deg", "improved"]
    vals, best_state, t0 = [], None, time.perf_counter()
    with open(out / "curve.csv", "w", newline="") as fh:
        log = csv.DictWriter(fh, fields)
        log.writeheader()
        for epoch in range(1, st["max_epochs"] + 1):
            model.train()
            total = torch.zeros((), device=device)
            for _ in range(t["updates_per_epoch"]):
                f = torch.randint(0, n_flights, (t["batch"],), generator=gen, device=device)
                s = torch.randint(0, T - L + 1, (t["batch"],), generator=gen, device=device)
                loss, _ = nets.rollout_loss(model, *windows(S_tr, A_tr, f, s, L))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
                opt.step()
                total += loss.detach()
            model.eval()
            val, pos, ang = evaluate(model, S_va, A_va)
            vals.append(val)
            best, reason = stop_check(vals, st["patience"], st["min_rel_improvement"], st["max_epochs"])
            improved = best == len(vals) - 1 and reason != "diverged"
            wall = time.perf_counter() - t0
            row = dict(epoch=epoch, updates=epoch * t["updates_per_epoch"], wall_s=round(wall, 1),
                       train_loss=(total / t["updates_per_epoch"]).item(), val_loss=val,
                       val_pos_m=pos, val_angle_deg=ang, improved=int(improved))
            log.writerow(row)
            fh.flush()
            print(f"epoch {epoch:3d}  train {row['train_loss']:.4g}  val {val:.4g}  "
                  f"at {t['horizon']} steps: {pos:.4f} m, {ang:.3f} deg  {'*' if improved else ' '}  {wall:.0f} s")
            if improved:
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
                info.update(best_epoch=epoch, val_loss=val, val_pos_m=pos, val_angle_deg=ang)
                nets.save(model, out / "model.pt", info)
            if reason:
                break
    wall = time.perf_counter() - t0
    info.update(stop=reason, epochs=epoch, wall_s=round(wall, 1),
                updates_per_s=round(epoch * t["updates_per_epoch"] / wall, 2))
    if best_state is not None:
        model.load_state_dict(best_state)
        nets.save(model, out / "model.pt", info)
    print(f"stopped: {reason} after {epoch} epochs ({wall / 60:.1f} min, {info['updates_per_s']} updates/s); "
          f"kept epoch {info.get('best_epoch')}; wrote {out}")
    return info


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", choices=sorted(nets.MODELS), required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--flights", type=int, default=4000)
    a = ap.parse_args()
    run(a.model, a.seed, a.flights)
