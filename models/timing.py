"""Timing check for a rented GPU pod (docs/runpod.md), about 15 to 25 minutes, validation flights only.

    python -m models.timing [--u-updates 600] [--p-updates 400] [--procs 1 2 4] [--eval-every 200]

Measures training speed with the real recipe (configs/train.toml [train], 4,000 flights) in four
phases, one after another: model U in 1 process, then model P in 1, 2 and 4 processes at once on
the same GPU (seeds 0 .. k-1). Each process is a plain train.run, as a sweep worker
(models.pred sweep --worker i/N) would run it. Prints, and writes to runs_timing/<time>/timing.md:
the CPU model, vCPUs, GPU; per process its updates/s and peak GPU memory; per phase the total.

updates/s = (last check's updates - first check's) / (wall time between them): start-up, data
loading and warm-up before the first check (update eval_every) are left out; the validation
checks after it are counted, as in a real run.
"""
import argparse
import csv
import datetime
import os
import pathlib
import platform
import subprocess
import sys

import torch

from models import train

FLIGHTS = 4000


def rate(rows):
    """Updates per second between the first and the last check of a curve.csv."""
    a, b = rows[0], rows[-1]
    return (int(b["updates"]) - int(a["updates"])) / (float(b["wall_s"]) - float(a["wall_s"]))


def phases(u_updates, p_updates, procs=(1, 2, 4)):
    """[(kind, processes at once, updates per process)]."""
    return [("U", 1, u_updates)] + [("P", k, p_updates) for k in procs]


def machine():
    cpu = platform.processor()
    try:
        cpu = next(line.split(":", 1)[1].strip() for line in open("/proc/cpuinfo") if line.startswith("model name"))
    except OSError:
        pass
    vcpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    quota = "none found"
    try:                                           # cgroup v2: "max 100000" or "<quota> <period>"
        q, period = open("/sys/fs/cgroup/cpu.max").read().split()
        quota = "no limit" if q == "max" else f"{int(q) / int(period):g} CPUs"
    except (OSError, ValueError):
        pass
    gpu = (f"{torch.cuda.get_device_name(0)}, {torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GB"
           if torch.cuda.is_available() else "none")
    return [f"CPU: {cpu}", f"vCPUs this process may use: {vcpus} (os.cpu_count {os.cpu_count()}; cgroup quota {quota})",
            f"GPU: {gpu}", f"Python {platform.python_version()}, torch {torch.__version__}, CUDA {torch.version.cuda}, torch CPU threads {torch.get_num_threads()}"]


def one(kind, seed, updates, eval_every, root):
    """One training process: train.run with `updates` updates, then its peak GPU memory to peak_gb.txt."""
    cfg = train.load_config()
    cfg["timing"] = {"updates": updates, "eval_every": eval_every}
    train.run(kind, seed, FLIGHTS, "timing", cfg, "cuda", root)
    out = train.run_dir(kind, seed, FLIGHTS, "timing", cfg, root)
    (out / "peak_gb.txt").write_text(f"{torch.cuda.max_memory_reserved() / 2**30:.2f}\n")


def main(u_updates, p_updates, p_procs, eval_every):
    cfg = train.load_config()
    top = pathlib.Path("runs_timing") / datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    lines = machine() + [f"batch {cfg['train']['batch']}, {FLIGHTS} train flights, validation check every "
                         f"{eval_every} updates; updates/s from the first check to the last", "",
                         "| phase | process | updates/s | peak GPU memory (GB, torch reserved) |", "| --- | --- | --- | --- |"]
    print("\n".join(lines), flush=True)
    for kind, procs, updates in phases(u_updates, p_updates, p_procs):
        root = top / f"{kind}{procs}"
        root.mkdir(parents=True)
        logs = [open(root / f"{kind}_s{seed}.log", "w") for seed in range(procs)]
        jobs = [subprocess.Popen([sys.executable, "-m", "models.timing", "--one", kind, str(seed), str(updates),
                                  str(eval_every), str(root)], stdout=log, stderr=subprocess.STDOUT)
                for seed, log in enumerate(logs)]
        codes = [job.wait() for job in jobs]
        for log in logs:
            log.close()
        rates = []
        for seed, code in enumerate(codes):
            out = train.run_dir(kind, seed, FLIGHTS, "timing", {**cfg, "timing": {"updates": updates}}, root)
            if code != 0:
                lines.append(f"| {kind} x{procs} | seed {seed} | FAILED, see {root / f'{kind}_s{seed}.log'} | |")
            else:
                rates.append(rate(list(csv.DictReader(open(out / "curve.csv")))))
                lines.append(f"| {kind} x{procs} | seed {seed} | {rates[-1]:.2f} | {(out / 'peak_gb.txt').read_text().strip()} |")
            print(lines[-1], flush=True)
        if procs > 1 and rates:
            lines.append(f"| {kind} x{procs} | total | {sum(rates):.2f} | |")
            print(lines[-1], flush=True)
    (top / "timing.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {top / 'timing.md'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--u-updates", type=int, default=600)
    ap.add_argument("--p-updates", type=int, default=400)
    ap.add_argument("--procs", type=int, nargs="+", default=[1, 2, 4], help="P processes at once, phase by phase")
    ap.add_argument("--eval-every", type=int, default=train.load_config()["train"]["eval_every"],
                    help="updates between checks; keep the default except for a quick plumbing try")
    ap.add_argument("--one", nargs=5, metavar=("KIND", "SEED", "UPDATES", "EVAL_EVERY", "ROOT"), help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.one:
        kind, seed, updates, eval_every, root = a.one
        one(kind, int(seed), int(updates), int(eval_every), pathlib.Path(root))
    else:
        main(a.u_updates, a.p_updates, a.procs, a.eval_every)
