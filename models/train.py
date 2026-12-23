"""One training script for the learned models (PLAN.md Steps 1.5 to 1.7).

    python -m models.train --model U --seed 0 --flights 4000 --budget short

Settings: configs/train.toml. Data: data/flights.pt (make data).
Writes runs/<model>_n<flights>_s<seed>_u<updates>/: model.pt (the checkpoint with the lowest
validation loss, loadable with models.nets.load) and curve.csv (one row per validation check).
A run whose model.pt is marked finished is skipped, so a sweep can be restarted after an
interruption. A run that diverged is skipped too, but it says so and never counts as a result
(models/pred.py does not evaluate it). A run cut off part-way continues from its last resume.pt
(6). Delete the run's folder to train it again.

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
(6) Resume. Every `checkpoint_every` updates (at a validation check), resume.pt holds:
    - the model and the Adam state;
    - the number of updates done, which also fixes the learning rate (3);
    - the window sampler's generator state (the only random draws during training);
    - the curve rows so far, the best weights and info, and the wall time.
    A restarted run with the same recipe continues from it. It ends with the same curve and
    weights as a run never cut (on the same device type), and its info lists `resumed_from`.
    Another recipe is refused, as for a finished run. The file is written to a temporary name
    and then renamed, so a cut during the save cannot spoil it. It is deleted when the run finishes.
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


def normaliser_for(data, n, substeps=1):
    """Equations (1) and (1b) of nets on the first n train flights of data (data/flights.pt's dict)."""
    return nets.fit_normaliser(data["states"], data["actions"], data["split"]["train"][:n], substeps)


def lr_at(k, n, lr0, lr1):
    """(3): learning rate of update k = 0 .. n-1, cosine from lr0 to lr1."""
    return lr1 + 0.5 * (lr0 - lr1) * (1 + math.cos(math.pi * k / (n - 1)))


def pass_rule(updates, val_losses, n, final_share, min_rel):
    """(5) on the checks so far (updates done at each check, and its validation loss).
    Returns (passed, gain); gain is NaN if any loss is not finite."""
    if not all(math.isfinite(v) for v in val_losses):
        return False, math.nan
    cut = round((1 - final_share) * n)
    b0 = min(v for u, v in zip(updates, val_losses) if u <= cut)
    gain = (b0 - min(val_losses)) / b0
    return gain < min_rel, gain


def recipe_for(kind, n_flights, seed, updates, t, m):
    """Everything that makes a run what it is; stored with the run and compared before reuse."""
    return {"kind": kind, "flights": n_flights, "seed": seed, "budget": updates, "batch": t["batch"],
            "horizon": t["horizon"], "lr": t["lr"], "lr_final": t["lr_final"], "grad_clip": t["grad_clip"],
            "eval_every": t["eval_every"], "hidden": m["hidden"], "history": m["history"],
            "substeps": m["substeps"] if kind == "P" else None,
            **({"carry": True} if m.get("carry") else {})}      # absent for older runs, so their recipes still match


def finished(out, recipe=None):
    """True when the run folder `out` holds a model.pt marked finished. With a recipe, a finished
    run stored with another recipe (or none) raises instead of being reused or overwritten."""
    path = pathlib.Path(out) / "model.pt"
    if not path.exists():
        return False
    info = nets.load(path)[1]
    if not info.get("finished", False):
        return False
    if recipe is not None:
        check_recipe(out, "a finished run", info.get("recipe"), recipe)
    return True


def check_recipe(out, what, stored, recipe):
    if stored != recipe:
        raise RuntimeError(f"{out} holds {what} with another recipe:\n  stored {stored}\n"
                           f"  asked  {recipe}\nDelete or move that folder to train this run.")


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


def settings(cfg, budget):
    """(updates N, train settings t) for a budget: a key of [budget], or a section such as
    [check_2s] whose `updates` is N and whose other keys replace [train]'s."""
    if budget in cfg["budget"]:
        return cfg["budget"][budget], cfg["train"]
    over = dict(cfg[budget])
    return over.pop("updates"), {**cfg["train"], **over}


def run_dir(kind, seed, n_flights, budget, cfg, root="runs"):
    N, t = settings(cfg, budget)
    tag = "" if t["horizon"] == cfg["train"]["horizon"] else f"_h{t['horizon']}"
    return pathlib.Path(root) / f"{kind}_n{n_flights}_s{seed}_u{N}{tag}"


def run(kind, seed, n_flights, budget="short", cfg=None, device=None, root="runs"):
    cfg = cfg or load_config()
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    m, ps = cfg["model"], cfg["pass"]
    N, t = settings(cfg, budget)
    out = run_dir(kind, seed, n_flights, budget, cfg, root)
    recipe = recipe_for(kind, n_flights, seed, N, t, m)
    if finished(out, recipe):
        info = nets.load(out / "model.pt")[1]
        print(f"skip {out}: already finished with the same recipe" if info.get("stop") != "diverged" else
              f"skip {out}: this run diverged at update {info['updates_done']}. Delete that folder to train it again.")
        return info
    out.mkdir(parents=True, exist_ok=True)

    data = torch.load(data_config()["data"]["out"], weights_only=False)
    norm = normaliser_for(data, n_flights, m["substeps"])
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
    extra = {**({"substeps": m["substeps"]} if kind == "P" else {}), **({"carry": True} if m.get("carry") else {})}
    model = nets.MODELS[kind](norm, m["hidden"], m["history"], **extra).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=t["lr"])
    gen = torch.Generator(device).manual_seed(seed)
    info = {"model": kind, "seed": seed, "flights": n_flights, "parameters": n_params, "device": device,
            "budget": N, "batch": t["batch"], "horizon": t["horizon"], **extra, "recipe": recipe}
    print(f"{kind}: {n_params:,} parameters, {n_flights} train flights, seed {seed}, {N} updates, "
          f"{t['horizon']}-step rollouts, batch {t['batch']}, {device}")

    fields = ["updates", "wall_s", "lr", "train_loss", "val_loss", "val_pos_m", "val_angle_deg", "best"]
    start, rows, best_state, wall0, reason = 0, [], None, 0.0, "budget"
    resume = out / "resume.pt"
    if resume.exists():                       # (6)
        state = torch.load(resume, map_location="cpu", weights_only=True)
        check_recipe(out, "a part-run (resume.pt)", state["info"].get("recipe"), recipe)
        if state["info"]["device"] != device:
            raise RuntimeError(f"{resume} was made on {state['info']['device']}; resume it there, not on {device}.")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        gen.set_state(state["gen"])
        start, rows, best_state, info, wall0 = (state[key] for key in ("updates", "rows", "best_state", "info", "wall_s"))
        info["resumed_from"] = info.get("resumed_from", []) + [start]
        print(f"resuming from update {start} ({resume})")
    ups, vals = [r["updates"] for r in rows], [r["val_loss"] for r in rows]
    t0, total = time.perf_counter() - wall0, torch.zeros((), device=device)
    with open(out / "curve.csv", "w", newline="") as fh:
        log = csv.DictWriter(fh, fields)
        log.writeheader()
        log.writerows(rows)
        model.train()
        for k in range(start, N):
            lr = lr_at(k, N, t["lr"], t["lr_final"])
            for group in opt.param_groups:
                group["lr"] = lr
            f = torch.randint(0, n_flights, (t["batch"],), generator=gen, device=device)
            s = torch.randint(0, T - L + 1, (t["batch"],), generator=gen, device=device)
            loss, _ = nets.rollout_loss(model, *windows(S_tr, A_tr, f, s, L))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
            opt.step()
            total += loss.detach()
            done = k + 1
            if done % t["eval_every"] and done < N:
                continue
            train_loss = (total / (done - (ups[-1] if ups else 0))).item()
            total.zero_()
            model.eval()
            val, pos, ang = evaluate(model, S_va, A_va)
            model.train()
            best = math.isfinite(val) and (best_state is None or val < info["val_loss"])
            ups.append(done)
            vals.append(val)
            wall = time.perf_counter() - t0
            rows.append(dict(updates=done, wall_s=round(wall, 1), lr=lr, train_loss=train_loss, val_loss=val,
                             val_pos_m=pos, val_angle_deg=ang, best=int(best)))
            log.writerow(rows[-1])
            fh.flush()
            print(f"update {done:6d}  lr {lr:.2e}  train {train_loss:.4g}  val {val:.4g}  "
                  f"at {t['horizon']} steps: {pos:.4f} m, {ang:.3f} deg  {'*' if best else ' '}  {wall:.0f} s")
            if best:
                best_state = {key: v.clone() for key, v in model.state_dict().items()}
                info.update(best_update=done, val_loss=val, val_pos_m=pos, val_angle_deg=ang)
                nets.save(model, out / "model.pt", info)
            if not (math.isfinite(train_loss) and math.isfinite(val)):
                reason = "diverged"
                break
            if done % t["checkpoint_every"] == 0 and done < N:      # (6)
                torch.save({"updates": done, "model": model.state_dict(), "opt": opt.state_dict(),
                            "gen": gen.get_state(), "rows": rows, "best_state": best_state, "info": info,
                            "wall_s": wall}, out / "resume.tmp")
                (out / "resume.tmp").replace(resume)
    wall = time.perf_counter() - t0
    passed, gain = pass_rule(ups, vals, N, ps["final_share"], ps["min_rel_improvement"])
    info.update(finished=True, stop=reason, updates_done=ups[-1], wall_s=round(wall, 1),
                updates_per_s=round(ups[-1] / wall, 2), passed=passed and reason == "budget", final_fifth_gain=gain)
    if best_state is not None:
        model.load_state_dict(best_state)
    nets.save(model, out / "model.pt", info)
    resume.unlink(missing_ok=True)
    print(f"stop: {reason} after {ups[-1]} updates ({wall / 60:.1f} min, {info['updates_per_s']} updates/s); "
          f"kept update {info.get('best_update')}; final-fifth gain {gain:.2%}: "
          f"{'PASS' if info['passed'] else 'FAIL'}; wrote {out}")
    return info


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", choices=sorted(nets.MODELS), required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--flights", type=int, default=4000)
    ap.add_argument("--budget", choices=sorted(load_config()["budget"]) + ["check_2s"], default="short")
    a = ap.parse_args()
    run(a.model, a.seed, a.flights, a.budget)
