"""The prediction test (PLAN.md Step 1.7): U, P and the nominal equations, open loop.

    python -m models.pred sweep [--smoke] [--split val|test] [--worker i/N]   train and evaluate every run
    python -m models.pred figs  [--smoke] [--split val|test]   table and figures from saved results

Settings: configs/train.toml [sweep] (and [smoke]). The real sweep's budget is an OPEN CHOICE left
to the user, and the test flights stay locked ([sweep] use_test_flights) until the user approves.
Smoke mode trains [smoke]-budget runs in runs_smoke/ on 2 data sizes x 2 seeds, evaluates them on
the validation flights, and labels its figures SMOKE.

sweep: for kind in (U, P), n in [sweep] flights, seed in 0 .. seeds-1, train.run(kind, seed, n,
budget) (a finished run with the same recipe is skipped), then evaluate it, and the nominal
equations once, on the chosen split. Writes <root>/eval_<split>/<run>.csv and nominal.csv.
A run that diverged is not evaluated, so figs lists it as missing.
With --worker i/N, N processes or pods share the run list (share: every N-th run from the i-th) and
each trains and evaluates only its own share; worker 0 also evaluates the nominal equations.

figs: reads only those CSVs, says which runs it needs and which are missing, and writes
figs/step17[_smoke]_table.md, figs/step17[_smoke]_error_vs_horizon.png and
figs/step17[_smoke]_data_efficiency.png.

(1) Evaluation windows. For every flight of the split and every start time s in starts_s,
    with k = s / 10 ms: the true states x_(k-9) .. x_k as history, the stored actions
    u_(k-9) .. u_(k+199), and the true x_(k+1) .. x_(k+200) to compare with. Then a free
    rollout of 200 steps (2 s): nets.rollout, the model's own predictions fed back.
(2) Errors per window and step j: position |p_hat_j - p_j| (m) and the rotation angle of
    R_j^T R_hat_j (deg, nets equation 5; R_hat projected for the metric only).
(3) Per run and step: the mean over the windows whose two errors are both finite, and the
    number of windows that are not. A blown-up rollout is counted, never averaged in.
(4) Over seeds: mean and sample standard deviation (n - 1) of the per-run means. The nominal
    equations have no seed: one value, spread 0.
"""
import argparse
import csv
import math
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from models import nets, train
from sim.data import load_config as data_config

FIGS = pathlib.Path("figs")


def sweep_runs(cfg, smoke=False):
    """[(kind, flights, seed)] of the real sweep, or of the smoke run."""
    s = cfg["sweep"]
    flights, seeds = (s["smoke_flights"], s["smoke_seeds"]) if smoke else (s["flights"], s["seeds"])
    return [(kind, n, seed) for kind in s["kinds"] for n in flights for seed in range(seeds)]


def share(runs, worker):
    """Worker "i/N"'s share of the run list: every N-th run from the i-th. N workers (processes or pods)
    cover the list once, with no overlap, and each gets a like mix of U and P."""
    try:
        i, n = map(int, worker.split("/"))
    except ValueError:
        i, n = -1, 0
    if not 0 <= i < n:
        raise SystemExit(f"--worker {worker!r}: give i/N with 0 <= i < N, e.g. 0/2 and 1/2")
    return runs[i::n]


def check_split(split, cfg):
    if split == "test" and not cfg["sweep"]["use_test_flights"]:
        raise SystemExit("The test flights are locked: set [sweep] use_test_flights = true in "
                         "configs/train.toml once the user has approved the real sweep.")


def split_flights(data, split, cfg):
    """(states, actions) of the split's flights. The test split is locked unless [sweep] use_test_flights."""
    check_split(split, cfg)
    ids = data["split"][split]
    return data["states"][ids], data["actions"][ids]


def eval_windows(states, actions, starts_s, history, steps):
    """(1): windows (W, history + steps, 18) and actions (W, history + steps - 1, 4), flight by flight."""
    k = torch.tensor([round(s / nets.DT) for s in starts_s])
    flights = torch.arange(len(states)).repeat_interleave(len(k))
    return train.windows(states, actions, flights, k.repeat(len(states)) - history + 1, history + steps)


@torch.no_grad()
def rollout_errors(model, S, A, steps, device, chunk=1000):
    """(2): position (m) and rotation (deg) errors (W, steps) of free rollouts, on the CPU."""
    H, pos, ang = model.history, [], []
    for i in range(0, len(S), chunk):
        s, a = S[i:i + chunk].to(device), A[i:i + chunk].to(device)
        p, truth = nets.rollout(model, s, a, steps).cpu(), s[:, H:].cpu()
        pos.append((p[..., :3] - truth[..., :3]).norm(dim=-1))
        ang.append(torch.rad2deg(nets.rotation_angle(nets.rotations(truth), nets.rotations(p))))
    return torch.cat(pos), torch.cat(ang)


def summarise(pos, ang):
    """(3): per-step means over finite windows, and the count of non-finite windows."""
    ok = torch.isfinite(pos) & torch.isfinite(ang)
    n = ok.sum(0)
    return {"pos_m": torch.where(ok, pos, 0).sum(0) / n, "angle_deg": torch.where(ok, ang, 0).sum(0) / n,
            "nonfinite": (~ok).sum(0)}


def mean_std(values):
    """(4): mean and sample standard deviation; spread 0 for a single value."""
    n = len(values)
    mean = sum(values) / n
    return mean, (math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1)) if n > 1 else 0.0)


def setup(smoke, cfg):
    root = pathlib.Path("runs_smoke" if smoke else "runs")
    return root, ("smoke" if smoke else cfg["sweep"]["budget"])


def eval_names(cfg, smoke):
    """{run name: (kind, flights, seed)} for every evaluation file the figures need, nominal included."""
    root, budget = setup(smoke, cfg)
    names = {train.run_dir(k, seed, n, budget, cfg, root).name: (k, n, seed) for k, n, seed in sweep_runs(cfg, smoke)}
    return {**names, "nominal": ("nominal", 0, 0)}


def preflight(cfg, smoke=False, root=None):
    """Before any training: every finished run folder the sweep would reuse must hold the same recipe,
    so a changed batch or budget stops the sweep at once, not hours in (train.finished raises)."""
    root = root or setup(smoke, cfg)[0]
    budget = setup(smoke, cfg)[1]
    N, t = train.settings(cfg, budget)
    for kind, n, seed in sweep_runs(cfg, smoke):
        train.finished(train.run_dir(kind, seed, n, budget, cfg, root), train.recipe_for(kind, n, seed, N, t, cfg["model"]))


def sweep(smoke, split, cfg, device, worker="0/1"):
    check_split(split, cfg)                        # before any training
    preflight(cfg, smoke)
    root, budget = setup(smoke, cfg)
    s, m = cfg["sweep"], cfg["model"]
    mine = share(sweep_runs(cfg, smoke), worker)
    for kind, n, seed in mine:
        train.run(kind, seed, n, budget, cfg, device, root)
    data = torch.load(data_config()["data"]["out"], weights_only=False)
    S, A = eval_windows(*split_flights(data, split, cfg), s["starts_s"], m["history"], s["horizon_steps"])
    del data
    out = root / f"eval_{split}"
    out.mkdir(parents=True, exist_ok=True)
    t = nets.DT * torch.arange(1, s["horizon_steps"] + 1)
    names = [train.run_dir(k, seed, n, budget, cfg, root).name for k, n, seed in mine]
    for name in names + (["nominal"] if worker.startswith("0/") else []):      # the nominal once, by worker 0
        if name == "nominal":
            model = nets.Nominal(m["history"], m["substeps"], device)
        else:
            model, info = nets.load(root / name / "model.pt", device)
            if info.get("stop") == "diverged":
                (out / f"{name}.csv").unlink(missing_ok=True)      # figs must not find an older evaluation
                print(f"{name}: diverged at update {info['updates_done']}, not evaluated")
                continue
            model.eval()
        r = summarise(*rollout_errors(model, S, A, s["horizon_steps"], device))
        with open(out / f"{name}.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["step", "t_s", "pos_m", "angle_deg", "nonfinite", "windows"])
            for j in range(s["horizon_steps"]):
                w.writerow([j + 1, round(t[j].item(), 3), r["pos_m"][j].item(), r["angle_deg"][j].item(),
                            int(r["nonfinite"][j]), len(S)])
        print(f"{name}: at 0.5 / 1 / 2 s: " + ", ".join(
            f"{r['pos_m'][k - 1]:.3f} m {r['angle_deg'][k - 1]:.2f} deg" for k in s["marks_steps"])
            + f"; non-finite at 2 s: {int(r['nonfinite'][-1])} of {len(S)}")


def read_eval(path):
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    return {key: [float(r[key]) for r in rows] for key in ("t_s", "pos_m", "angle_deg", "nonfinite")}


def figs(smoke, split, cfg):
    s = cfg["sweep"]
    root, budget = setup(smoke, cfg)
    folder = root / f"eval_{split}"
    names = eval_names(cfg, smoke)
    print(f"fig-pred needs {len(names)} evaluation files in {folder}/: nominal.csv and, for kind in "
          f"{s['kinds']}, flights in {sorted({n for k, n, _ in names.values() if k != 'nominal'})}, "
          f"seeds 0 .. {max(seed for *_, seed in names.values())}: <kind>_n<flights>_s<seed>_u<updates>.csv "
          f"(budget {budget!r}).")
    missing = [n for n in names if not (folder / f"{n}.csv").exists()]
    if missing:
        sys.exit(f"missing {len(missing)}: {', '.join(missing)}. Run: python -m models.pred sweep"
                 + (" --smoke" if smoke else "") + f" --split {split}")
    res = {n: read_eval(folder / f"{n}.csv") for n in names}
    tag = "_smoke" if smoke else ""
    label = (f"SMOKE: {budget} budget, {split} flights; plumbing check, not results" if smoke
             else f"{split} flights, {budget} budget")
    flights = sorted({n for k, n, _ in names.values() if k != "nominal"})
    full = max(flights)
    groups = {(k, n): [res[name] for name, (k2, n2, _) in names.items() if (k2, n2) == (k, n)]
              for k in s["kinds"] for n in flights}
    groups[("nominal", 0)] = [res["nominal"]]
    marks = s["marks_steps"]

    def at(kind, n, key, step):
        return mean_std([r[key][step - 1] for r in groups[(kind, n)]])

    # Table: the full data, mean +- std over seeds
    lines = [f"Open-loop error, mean ± std over seeds ({label}; {full} training flights; "
             f"{s['seeds'] if not smoke else s['smoke_seeds']} seeds; nominal = no learning).", "",
             "| model | " + " | ".join(f"position at {k / 100:g} s (m)" for k in marks) + " | "
             + " | ".join(f"rotation at {k / 100:g} s (deg)" for k in marks) + " | non-finite at 2 s |",
             "| --- |" + " --- |" * (2 * len(marks) + 1)]
    for kind, n in [(k, full) for k in s["kinds"]] + [("nominal", 0)]:
        pos = [at(kind, n, "pos_m", k) for k in marks]
        rot = [at(kind, n, "angle_deg", k) for k in marks]
        nf = sum(int(r["nonfinite"][-1]) for r in groups[(kind, n)])
        lines.append(f"| {kind} | " + " | ".join(f"{a:.3f} ± {b:.3f}" for a, b in pos) + " | "
                     + " | ".join(f"{a:.2f} ± {b:.2f}" for a, b in rot) + f" | {nf} |")
    table = FIGS / f"step17{tag}_table.md"
    table.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"wrote {table}")

    colours = {"U": "C0", "P": "C3", "nominal": "C2"}
    # Figure 1: error against horizon, full data
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for kind, n in [(k, full) for k in s["kinds"]] + [("nominal", 0)]:
        t = groups[(kind, n)][0]["t_s"]
        for a, key, scale in ((ax[0], "pos_m", 1), (ax[1], "angle_deg", 1)):
            vals = torch.tensor([r[key] for r in groups[(kind, n)]]) * scale
            mu = vals.mean(0)
            a.plot(t, mu, color=colours[kind], label=kind + ("" if kind == "nominal" else f" ({len(vals)} seeds)"))
            if len(vals) > 1:
                sd = vals.std(0)
                a.fill_between(t, mu - sd, mu + sd, color=colours[kind], alpha=0.2)
    ax[0].set(xlabel="horizon (s)", ylabel="m", title="Position error (mean over windows; band: ± std over seeds)")
    ax[1].set(xlabel="horizon (s)", ylabel="deg", title="Rotation error")
    for a in ax:
        a.set_yscale("log")
        a.legend(fontsize=8)
        for k in marks:
            a.axvline(k / 100, color="grey", ls=":", lw=1)
    fig.suptitle(f"Step 1.7 error against horizon, {full} training flights. {label}")
    fig.tight_layout()
    fig.savefig(FIGS / f"step17{tag}_error_vs_horizon.png", dpi=130)

    # Figure 2: data efficiency, at 0.5 s and 2 s
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    for row, step in enumerate((marks[0], marks[-1])):
        for col, (key, scale, unit) in enumerate((("pos_m", 1, "m"), ("angle_deg", 1, "deg"))):
            a = ax[row, col]
            for kind in s["kinds"]:
                ms = [at(kind, n, key, step) for n in flights]
                a.errorbar(flights, [scale * m for m, _ in ms], yerr=[scale * sd for _, sd in ms], color=colours[kind],
                           marker="o", capsize=3, label=f"{kind} (mean ± std over seeds)")
            nm, _ = at("nominal", 0, key, step)
            a.axhline(scale * nm, color=colours["nominal"], ls="--", label="nominal (no learning)")
            a.set(xscale="log", xlabel="training flights", ylabel=unit,
                  title=f"{'Position' if key == 'pos_m' else 'Rotation'} error at {step / 100:g} s")
            a.legend(fontsize=8)
    fig.suptitle(f"Step 1.7 data efficiency. {label}")
    fig.tight_layout()
    fig.savefig(FIGS / f"step17{tag}_data_efficiency.png", dpi=130)
    print(f"wrote {FIGS / f'step17{tag}_error_vs_horizon.png'} and {FIGS / f'step17{tag}_data_efficiency.png'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=["sweep", "figs"])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--split", choices=["val", "test"], help="default: test, or val with --smoke")
    ap.add_argument("--worker", default="0/1", help="sweep only: i/N trains and evaluates this worker's share")
    a = ap.parse_args()
    split = a.split or ("val" if a.smoke else "test")
    cfg = train.load_config()
    FIGS.mkdir(exist_ok=True)
    if a.what == "sweep":
        sweep(a.smoke, split, cfg, "cuda" if torch.cuda.is_available() else "cpu", a.worker)
    else:
        figs(a.smoke, split, cfg)
