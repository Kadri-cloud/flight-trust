"""The prediction test (PLAN.md Step 1.7): U, P and the nominal equations, open loop.

    python -m models.pred sweep [--smoke] [--split val|test]   train and evaluate every run
    python -m models.pred figs  [--smoke] [--split val|test]   table and figures from saved results

Settings: configs/train.toml [sweep] (and [smoke]). The real sweep's budget is an OPEN CHOICE left
to the user, and the test flights stay locked ([sweep] use_test_flights) until the user approves.
Smoke mode trains [smoke]-budget runs in runs_smoke/ on 2 data sizes x 2 seeds, evaluates them on
the validation flights, and labels its figures SMOKE.

sweep: for kind in (U, P), n in [sweep] flights, seed in 0 .. seeds-1, train.run(kind, seed, n,
budget) (a finished run with the same recipe is skipped), then evaluate it, and the nominal
equations once, on the chosen split. Writes <root>/eval_<split>/<run>.csv and nominal.csv.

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
import torch

from models import nets, train


def sweep_runs(cfg, smoke=False):
    """[(kind, flights, seed)] of the real sweep, or of the smoke run."""
    raise NotImplementedError


def split_flights(data, split, cfg):
    """(states, actions) of the split's flights. The test split is locked unless [sweep] use_test_flights."""
    raise NotImplementedError


def eval_windows(states, actions, starts_s, history, steps):
    """(1): windows (W, history + steps, 18) and actions (W, history + steps - 1, 4), flight by flight."""
    raise NotImplementedError


def summarise(pos, ang):
    """(3): per-step means over finite windows, and the count of non-finite windows."""
    raise NotImplementedError


def mean_std(values):
    """(4): mean and sample standard deviation; spread 0 for a single value."""
    raise NotImplementedError
