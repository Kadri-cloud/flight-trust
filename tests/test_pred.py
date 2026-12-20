"""Tests for models/pred.py (PLAN.md Step 1.7), written before it.

Done-when (PLAN.md): `make fig-pred` produces the table and both figures. The real sweep and the
test flights wait for the user's approval; these tests check the plumbing on tiny fake data.
"""
import math

import pytest
import torch

from models import pred, train

CFG = train.load_config()


def test_sweep_runs_cover_kind_by_flights_by_seed():
    s = CFG["sweep"]
    runs = pred.sweep_runs(CFG)
    assert len(runs) == len(s["kinds"]) * len(s["flights"]) * s["seeds"]
    assert len(set(runs)) == len(runs)
    assert {k for k, _, _ in runs} == {"U", "P"} and {n for _, n, _ in runs} == set(s["flights"])
    assert {seed for _, _, seed in runs} == set(range(s["seeds"]))
    smoke = pred.sweep_runs(CFG, smoke=True)
    assert len(smoke) == 2 * len(s["smoke_flights"]) * s["smoke_seeds"]


def test_eval_windows_start_at_the_stated_times():
    n, T, H, steps = 3, 1001, 10, 200
    states = torch.zeros(n, T, 18)
    states[..., 0] = torch.arange(n)[:, None] * 10000 + torch.arange(T)        # flight * 10000 + step index
    actions = torch.zeros(n, T - 1, 4)
    actions[..., 0] = torch.arange(n)[:, None] * 10000 + torch.arange(T - 1)
    S, A = pred.eval_windows(states, actions, [1.0, 7.0], H, steps)
    assert S.shape == (n * 2, H + steps, 18) and A.shape == (n * 2, H + steps - 1, 4)
    assert S[:, H - 1, 0].tolist() == [100, 700, 10100, 10700, 20100, 20700]  # the last true state is at the start time
    assert S[:, H, 0].tolist() == [101, 701, 10101, 10701, 20101, 20701]      # the first predicted state follows it
    assert A[:, H - 1, 0].tolist() == [100, 700, 10100, 10700, 20100, 20700]  # u_k takes x_k to x_(k+1)
    assert S[:, -1, 0].tolist() == [300, 900, 10300, 10900, 20300, 20900]     # 200 steps = 2 s later


def test_summary_keeps_non_finite_windows_out_of_the_means():
    pos = torch.tensor([[1.0, 2.0], [3.0, float("nan")], [5.0, 6.0]])
    ang = torch.tensor([[10.0, 20.0], [30.0, 40.0], [50.0, float("inf")]])
    s = pred.summarise(pos, ang)
    assert s["pos_m"].tolist() == [3.0, 2.0]          # step 2: only window 0 is finite in both
    assert s["angle_deg"].tolist() == [30.0, 20.0]
    assert s["nonfinite"].tolist() == [0, 2]


def test_seed_spread_is_the_sample_std():
    mean, std = pred.mean_std([1.0, 3.0])
    assert mean == 2.0 and math.isclose(std, math.sqrt(2))
    assert pred.mean_std([4.0]) == (4.0, 0.0)          # one value (the nominal equations): no spread


def test_test_flights_stay_locked_until_approved():
    data = {"states": torch.arange(10.0)[:, None, None].expand(10, 5, 18), "actions": torch.zeros(10, 4, 4),
            "split": {"train": torch.arange(6), "val": torch.tensor([6, 7]), "test": torch.tensor([8, 9])}}
    S, _ = pred.split_flights(data, "val", CFG)
    assert S[:, 0, 0].tolist() == [6.0, 7.0]
    locked = {**CFG, "sweep": {**CFG["sweep"], "use_test_flights": False}}
    with pytest.raises(SystemExit, match="locked"):
        pred.split_flights(data, "test", locked)


def test_preflight_refuses_a_mismatched_finished_run_before_any_training(tmp_path):
    from models import nets
    cfg = {**CFG, "sweep": {**CFG["sweep"], "smoke_flights": [100], "smoke_seeds": 1}}
    root = tmp_path / "runs_smoke"
    out = train.run_dir("U", 0, 100, "smoke", cfg, root)
    out.mkdir(parents=True)
    N, t = train.settings(cfg, "smoke")
    stale = {**train.recipe_for("U", 100, 0, N, t, cfg["model"]), "batch": 4096}      # trained with another batch
    norm = {k: torch.zeros(18 if k[0] in "xd" else 4) for k in nets.NORM_KEYS}
    nets.save(nets.ModelU(norm, 8, 10), out / "model.pt", info={"finished": True, "recipe": stale})
    with pytest.raises(RuntimeError, match="another recipe"):
        pred.preflight(cfg, smoke=True, root=root)


@pytest.mark.parametrize("smoke", [False, True])
def test_worker_shares_cover_every_run_exactly_once(smoke):
    runs = pred.sweep_runs(CFG, smoke)
    for n in range(1, len(runs) + 2):                     # more workers than runs leaves some idle
        shares = [pred.share(runs, f"{i}/{n}") for i in range(n)]
        assert sorted(r for s in shares for r in s) == sorted(runs)
    for bad in ("2/2", "-1/2", "0/0", "1", "a/b"):
        with pytest.raises(SystemExit, match="worker"):
            pred.share(runs, bad)
