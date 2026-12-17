"""Tests for sim/data.py (PLAN.md Step 1.4), written before the generator.

Done-when (PLAN.md): a script prints the data ranges, and three random flights look
right when plotted. That is checked by `make data` and figs/step14_flights.png. These
tests check the data's contract on a tiny dataset: 20 flights of 2 s, on the CPU.
Determinism is claimed per device only.
"""
import math

import torch

import pytest
from sim import data, quad

CFG = data.load_config()
N, SECONDS = 20, 2.0
STEPS = round(SECONDS / data.CONTROL_DT)


@pytest.fixture(scope="module")
def flights():
    return data.generate(CFG, n_flights=N, seed=7, seconds=SECONDS)


def test_shapes_and_dtypes(flights):
    d = flights
    assert d["states"].shape == (N, STEPS + 1, 18) and d["states"].dtype == torch.float32
    assert d["actions"].shape == (N, STEPS, 4) and d["actions"].dtype == torch.float32
    assert d["p_ref"].shape == (N, STEPS + 1, 3) and d["p_ref"].dtype == torch.float32
    assert d["params"].shape == (N, len(data.PARAM_NAMES)) and d["params"].dtype == torch.float32
    assert d["seeds"].shape == (N,) and d["seeds"].dtype == torch.int64
    assert d["seeds"].unique().numel() == N
    assert torch.isfinite(d["states"]).all() and torch.isfinite(d["actions"]).all()


def test_randomised_parameters_stay_within_30_percent(flights):
    nom = quad.load_params(1)
    nominal = torch.cat([nom.mass, nom.inertia[0], nom.thrust_coeff])    # PARAM_NAMES order
    ratio = flights["params"] / nominal
    assert (ratio >= 0.7 - 1e-6).all() and (ratio <= 1.3 + 1e-6).all()  # float32 tolerance
    assert (ratio.std(0) > 0.05).all()          # each one really varies from flight to flight


def test_same_seed_gives_the_same_data(flights):
    again = data.generate(CFG, n_flights=N, seed=7, seconds=SECONDS)
    other = data.generate(CFG, n_flights=N, seed=8, seconds=SECONDS)
    for key in ("states", "actions", "p_ref", "params", "seeds"):
        assert torch.equal(flights[key], again[key]), key
    assert not torch.equal(flights["states"], other["states"])
    assert not torch.equal(flights["params"], other["params"])


def test_no_flight_appears_in_two_splits():
    n = 5000
    s = data.split(n, seed=0)
    assert [len(s[k]) for k in ("train", "val", "test")] == [4000, 500, 500]
    joined = torch.cat([s["train"], s["val"], s["test"]])
    assert joined.unique().numel() == n and joined.min() == 0 and joined.max() == n - 1
    assert torch.equal(s["test"], data.split(n, seed=0)["test"])        # fixed seed, same split


def test_stored_actions_and_params_replay_the_stored_states(flights):
    """The stored action is the command the motors got (after the clamp), and the stored
    parameters are the plant's. So one simulator step from a stored state, with them,
    gives the next stored state to float32 rounding. Catches an off-by-one between
    states and actions, a pre-clamp action, or mislabelled parameter columns."""
    d = flights
    p = quad.load_params(N, dtype=torch.float64)
    params = d["params"].double()
    p.mass, p.inertia, p.thrust_coeff = params[:, 0], params[:, 1:4], params[:, 4]
    u = d["actions"]
    assert (u >= 0).all() and (u <= p.max_thrust[0]).all()
    for k in (0, 1, STEPS // 2, STEPS - 1):
        x_next = quad.step(d["states"][:, k].double(), u[:, k].double(), p)
        assert torch.allclose(x_next, d["states"][:, k + 1].double(), atol=1e-5), k


def test_reference_paths_are_smooth_and_respect_the_caps(flights):
    t = torch.arange(STEPS + 1, dtype=torch.float64) * data.CONTROL_DT
    p, v, a = data.reference(flights["path"], t)
    assert torch.allclose(p.float(), flights["p_ref"])
    h = 1e-5                                    # v and a are the derivatives of p
    p_plus, v_plus, _ = data.reference(flights["path"], t + h)
    p_minus, v_minus, _ = data.reference(flights["path"], t - h)
    assert torch.allclose((p_plus - p_minus) / (2 * h), v, atol=1e-6)
    assert torch.allclose((v_plus - v_minus) / (2 * h), a, atol=1e-6)
    c = CFG["path"]
    assert v.norm(dim=-1).max() <= c["max_speed"] * (1 + 1e-9)
    assert a.norm(dim=-1).max() <= c["max_acc"] * (1 + 1e-9)
    tilt = torch.atan2(a[..., :2].norm(dim=-1), quad.G + a[..., 2])   # tilt the path asks for
    assert tilt.max() < math.radians(30)


def test_bad_flight_detector():
    x = torch.zeros(4, 5, 18)
    x[:, :, [6, 10, 14]] = 1.0                  # level, at the reference
    p_ref = torch.zeros(4, 5, 3)
    x[1, 3, 0] = 5.1                            # 5.1 m from its reference
    x[2, 2, 4] = float("nan")
    x[3, 4, [10, 14]] = -1.0                    # upside down: R = diag(1, -1, -1)
    assert data.bad_flights(x, p_ref).tolist() == [False, True, True, True]
