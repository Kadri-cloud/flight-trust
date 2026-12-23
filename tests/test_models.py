"""Tests for models/nets.py and models/train.py (PLAN.md Steps 1.5 and 1.6), written before the models.

Done-when (PLAN.md): validation error stops falling and the training curve is saved.
That is checked by `make train` with the pass rule in configs/train.toml [pass]
(runs/U_n4000_s0_u*/curve.csv, figs/step15_training_curve.png).
These tests check the pieces on tiny random data, on the CPU.
"""
import math
import pathlib

import pytest
import torch

from models import nets, train
from sim import quad

CFG = train.load_config()
H = CFG["model"]["history"]
K = CFG["train"]["horizon"]


def fake_data(n=6, T=80, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, T + 1, 18, generator=g), 6 * torch.rand(n, T, 4, generator=g)


def model_u(seed=0):
    states, actions = fake_data()
    torch.manual_seed(seed)
    return nets.ModelU(nets.fit_normaliser(states, actions, torch.arange(4)), CFG["model"]["hidden"], H)


def window(B=2, seed=1):
    """B windows of history + horizon true states and the actions between them."""
    states, actions = fake_data(n=B, T=H + K - 1, seed=seed)
    return states, actions


def test_model_u_has_fewer_than_50k_parameters():
    n = sum(p.numel() for p in model_u().parameters())
    assert n == 36_306 and n < 50_000       # the count in nets.py equation (2)


def test_shapes():
    m = model_u()
    B = 3
    assert m.step(torch.randn(B, H, 18), torch.rand(B, H, 4)).shape == (B, 18)
    states, actions = window(B)
    assert nets.rollout(m, states, actions, K).shape == (B, K, 18)
    loss, pred = nets.rollout_loss(m, states, actions)
    assert loss.shape == () and pred.shape == (B, K, 18)
    assert nets.rotation_angle(torch.eye(3).expand(B, K, 3, 3), nets.rotations(pred)).shape == (B, K)


def test_normaliser_uses_only_the_first_n_train_flights():
    states, actions = fake_data(n=10)
    order = torch.tensor([7, 2, 5, 0, 9, 1, 3, 8])        # the shuffled train list
    split = {"train": order, "val": torch.tensor([4]), "test": torch.tensor([6])}
    used = order[:4]
    poisoned_s, poisoned_a = states.clone(), actions.clone()
    others = torch.tensor([i for i in range(10) if i not in used.tolist()])
    poisoned_s[others], poisoned_a[others] = float("nan"), 1e6
    norm = train.normaliser_for({"states": poisoned_s, "actions": poisoned_a, "split": split}, 4)
    S, A = states[used], actions[used]
    for key, ref in [("x", S), ("u", A), ("dx", S[:, 1:] - S[:, :-1])]:
        ref = ref.flatten(0, 1)
        assert torch.allclose(norm[key + "_mean"], ref.mean(0), atol=1e-6), key
        assert torch.allclose(norm[key + "_std"], ref.std(0)), key
    clean = nets.fit_normaliser(states, actions, used)      # P's residual scale (1b) too
    for key in nets.RES_KEYS:
        assert norm[key].shape == (6,) and torch.isfinite(norm[key]).all(), key
        assert torch.equal(norm[key], clean[key]), key


def test_rollout_never_reads_true_states_after_the_history():
    m = model_u()
    states, actions = window()
    with torch.no_grad():
        loss, pred = nets.rollout_loss(m, states, actions)
        future = states.clone()
        future[:, H:] += 1.0                               # change every true state after x_t
        loss2, pred2 = nets.rollout_loss(m, future, actions)
        assert torch.equal(pred, pred2)                    # the rollout did not see them
        assert loss2 != loss                               # the loss did
        last = states.clone()
        last[:, H - 1] += 1.0                              # x_t itself is read
        assert not torch.allclose(nets.rollout(m, last, actions, K)[:, 0], pred[:, 0])


def test_action_u_j_first_changes_state_j_plus_1():
    m = model_u()
    states, actions = window()
    j = 20                    # pred[:, k] is x_(H + k), and u_j takes x_j to x_(j+1)
    with torch.no_grad():
        pred = nets.rollout(m, states, actions, K)
        pushed = actions.clone()
        pushed[:, j] += 1.0
        pred2 = nets.rollout(m, states, pushed, K)
    first = j + 1 - H
    assert torch.equal(pred2[:, :first], pred[:, :first])
    assert not torch.allclose(pred2[:, first], pred[:, first])


def rot(axis, angle):
    """Rodrigues: rotation by angle (rad) about axis, float64."""
    a = torch.tensor(axis, dtype=torch.float64)
    a = a / a.norm()
    S = torch.tensor([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]], dtype=torch.float64)
    return torch.eye(3, dtype=torch.float64) + math.sin(angle) * S + (1 - math.cos(angle)) * S @ S


def test_rotation_angle_on_known_rotations():
    I = torch.eye(3, dtype=torch.float64)
    cases = [(I, I, 0.0),
             (I, rot([0, 0, 1], math.pi / 2), math.pi / 2),
             (rot([1, 0, 0], 0.4), rot([1, 0, 0], 0.4) @ rot([0, 1, 0], 0.3), 0.3),   # error in the body frame
             (rot([1, 1, 0], 1.0), rot([1, 1, 0], -0.5), 1.5),
             (I, rot([1, 2, 3], math.pi), math.pi)]
    got = nets.rotation_angle(torch.stack([c[0] for c in cases]), torch.stack([c[1] for c in cases]))
    assert got.dtype == torch.float64
    assert torch.allclose(got, torch.tensor([c[2] for c in cases], dtype=torch.float64), atol=1e-7)


def test_rotation_angle_keeps_tiny_float32_angles_accurate():
    R = rot([0.3, -1.0, 0.5], 1e-3).float()
    angle = nets.rotation_angle(torch.eye(3)[None], R[None]).item()
    assert abs(angle - 1e-3) < 1e-6                    # acos alone is about 6e-5 off here


def test_non_rotation_is_projected_for_the_metric_only():
    R = rot([1, 2, 3], 0.7)
    assert nets.rotation_angle(R[None], 1.3 * R[None]).item() < 1e-9
    assert abs(nets.rotation_angle(torch.eye(3, dtype=torch.float64)[None], 1.3 * R[None]).item() - 0.7) < 1e-9
    flipped = R @ torch.diag(torch.tensor([1.0, 1.0, -1.0], dtype=torch.float64))   # det -1: not a rotation
    assert math.isfinite(nets.rotation_angle(R[None], flipped[None]).item())
    diverged = torch.full((3, 3), float("nan"), dtype=torch.float64)     # a blown-up rollout
    assert nets.rotation_angle(torch.stack([R, R]), torch.stack([R, diverged])).isnan().tolist() == [False, True]


def test_rotations_reads_the_state_layout():
    x = torch.randn(2, 5, 18)
    assert torch.equal(nets.rotations(x)[1, 3], quad.rotation(x[1, 3][None])[0])


def test_checkpoint_round_trip(tmp_path):
    m = model_u()
    nets.save(m, tmp_path / "m.pt", info={"seed": 0})
    m2, info = nets.load(tmp_path / "m.pt")
    xs, us = torch.randn(2, H, 18), torch.rand(2, H, 4)
    assert info == {"seed": 0}
    assert torch.equal(m.step(xs, us), m2.step(xs, us))


def test_cosine_learning_rate():
    n, lr0, lr1 = 101, 1e-3, 1e-5
    assert math.isclose(train.lr_at(0, n, lr0, lr1), lr0)
    assert math.isclose(train.lr_at(50, n, lr0, lr1), (lr0 + lr1) / 2)
    assert math.isclose(train.lr_at(n - 1, n, lr0, lr1), lr1)          # the last update uses lr_final
    lrs = [train.lr_at(k, n, lr0, lr1) for k in range(n)]
    assert all(a > b for a, b in zip(lrs, lrs[1:]))


def test_pass_rule_compares_the_final_fifth_with_the_best_before_it():
    updates = [200, 400, 600, 800, 1000]                  # the final fifth of 1000 updates starts after 800
    rule = dict(n=1000, final_share=0.2, min_rel=0.01)
    passed, gain = train.pass_rule(updates, [5.0, 4.0, 3.0, 2.99, 2.98], **rule)
    assert passed and math.isclose(gain, (2.99 - 2.98) / 2.99)
    passed, gain = train.pass_rule(updates, [5.0, 4.0, 3.0, 2.99, 2.9], **rule)
    assert not passed and math.isclose(gain, (2.99 - 2.9) / 2.99)
    assert train.pass_rule(updates, [5.0, 4.0, 3.0, 2.0, 2.5], **rule) == (True, 0.0)   # best before the final fifth
    passed, gain = train.pass_rule(updates, [5.0, 4.0, float("nan"), 2.99, 2.98], **rule)
    assert not passed and math.isnan(gain)                # a non-finite loss never passes


def test_finished_runs_are_skipped(tmp_path):
    assert not train.finished(tmp_path / "never_run")
    nets.save(model_u(), tmp_path / "model.pt", info={"best_update": 200})    # a run cut off part-way
    assert not train.finished(tmp_path)
    nets.save(model_u(), tmp_path / "model.pt", info={"best_update": 200, "finished": True})
    assert train.finished(tmp_path)


# ---- Step 1.6: model P (nominal physics + learned residual accelerations) ----

def hand_norm():
    """A plain normaliser for P tests: unit scales, hover thrust as the action mean, residual scale 1."""
    full = lambda n, v: torch.full((n,), float(v))
    return {"x_mean": full(18, 0), "x_std": full(18, 1), "u_mean": full(4, 3.2), "u_std": full(4, 1),
            "dx_mean": full(18, 0), "dx_std": full(18, 1), "res_mean": full(6, 0), "res_std": full(6, 1)}


def model_p(seed=0, substeps=1):
    torch.manual_seed(seed)
    return nets.ModelP(hand_norm(), CFG["model"]["hidden"], H, substeps)


def set_residual(m, r):
    """Make P's residual the constant r (6,): head weights 0, bias r (res_mean 0, res_std 1)."""
    with torch.no_grad():
        m.head.weight.zero_()
        m.head.bias.copy_(torch.tensor(r, dtype=torch.float32))


def flying_window(B=3, K=K, seed=0):
    """B windows: H equal past states (moving, tilted, turning), then K placeholder states; thrust near hover."""
    g = torch.Generator().manual_seed(seed)
    x = torch.zeros(B, 18)
    x[:, 0:3] = torch.randn(B, 3, generator=g)
    x[:, 3:6] = 0.5 * torch.randn(B, 3, generator=g)
    x[:, 15:18] = 0.5 * torch.randn(B, 3, generator=g)
    x = quad.with_rotation(x, torch.linalg.matrix_exp(quad.hat(0.3 * torch.randn(B, 3, generator=g))))
    states = x[:, None].repeat(1, H + K, 1)
    actions = 3.2 + 0.3 * torch.randn(B, H + K - 1, 4, generator=g)
    return states, actions


def test_model_p_is_about_the_size_of_u():
    n = sum(p.numel() for p in model_p().parameters())
    assert n == 35_142 and n < 50_000            # the count in nets.py equation (6)


def test_p_with_zero_residual_is_the_nominal_rk4_step():
    states, actions = flying_window()
    xs, us = states[:, :H], actions[:, :H]
    p = quad.load_params(len(xs))                # the nominal configs/quad.toml
    m = model_p()
    set_residual(m, [0.0] * 6)
    with torch.no_grad():
        assert torch.allclose(m.step(xs, us), quad.orthonormalise(quad.rk4(xs[:, -1], us[:, -1], p, 0.01)), atol=1e-6)
        m5 = model_p(substeps=5)
        set_residual(m5, [0.0] * 6)
        assert torch.allclose(m5.step(xs, us), quad.step(xs[:, -1], us[:, -1], p), atol=1e-6)


def test_residual_adds_accelerations_to_v_and_w():
    states, actions = flying_window()
    xs, us = states[:, :H], actions[:, :H]
    m0, m = model_p(), model_p()
    set_residual(m0, [0.0] * 6)
    set_residual(m, [1.0, 0.0, 0.0, 0.0, 0.0, 2.0])      # a_r = 1 m/s^2 along inertial x, alpha_r = 2 rad/s^2 about body z
    with torch.no_grad():
        d = m.step(xs, us) - m0.step(xs, us)
    dt = 0.01
    assert torch.allclose(d[:, 3:6], torch.tensor([dt, 0, 0]).expand(3, 3), atol=3e-5)      # dv = a_r dt (drag couples 1e-5)
    assert torch.allclose(d[:, 0:3], torch.tensor([dt**2 / 2, 0, 0]).expand(3, 3), atol=1e-6)
    assert torch.allclose(d[:, 15:18], torch.tensor([0, 0, 2 * dt]).expand(3, 3), atol=3e-4)  # dw = alpha_r dt (gyroscopic coupling)


def test_p_keeps_r_orthonormal_over_200_steps():
    m = model_p()
    with torch.no_grad():
        m.head.bias[3:] = torch.tensor([10.0, -8.0, 12.0])    # spin up to about 35 rad/s by 2 s
    states, actions = flying_window(K=200)
    I = torch.eye(3)
    orth = lambda x: (nets.rotations(x).transpose(-1, -2) @ nets.rotations(x) - I).abs().amax().item()
    with torch.no_grad():
        pred = nets.rollout(m, states, actions, 200)
        assert torch.isfinite(pred).all()
        assert orth(pred) < 1e-5
        drifted = states.clone()
        drifted[:, H - 1, 6:15] *= 1.001                      # x_t's R off a rotation by about 2e-3
        assert orth(drifted[:, H - 1]) > 1e-3
        assert orth(nets.rollout(m, drifted, actions, 2)[:, 1]) < 1e-5


def test_p_checkpoint_round_trip(tmp_path):
    m = model_p(substeps=5)
    nets.save(m, tmp_path / "p.pt", info={"seed": 1})
    m2, info = nets.load(tmp_path / "p.pt")
    states, actions = flying_window()
    assert m2.kind == "P" and m2.substeps == 5 and info == {"seed": 1}
    with torch.no_grad():
        assert torch.equal(m.step(states[:, :H], actions[:, :H]), m2.step(states[:, :H], actions[:, :H]))


def test_models_never_read_the_true_flight_parameters():
    """PLAN.md rule for Step 1.6: models/ uses only the nominal configs/quad.toml, never the
    per-flight mass, inertia and thrust_coeff stored in data/flights.pt (keys params, param_names)."""
    for path in pathlib.Path(nets.__file__).parent.glob("*.py"):
        text = path.read_text()
        assert '"params"' not in text and "'params'" not in text and "param_names" not in text, path.name


# ---- Step 1.7: a finished run is reused only with the same recipe ----

def test_run_recipe_holds_what_makes_a_run():
    recipe = train.recipe_for("P", 300, 2, 3000, CFG["train"], CFG["model"])
    assert {"kind", "flights", "seed", "budget", "batch", "horizon", "lr", "lr_final", "substeps"} <= set(recipe)
    assert recipe["kind"] == "P" and recipe["flights"] == 300 and recipe["seed"] == 2 and recipe["budget"] == 3000
    assert train.recipe_for("U", 300, 2, 3000, CFG["train"], CFG["model"])["substeps"] is None   # U has no integrator


def test_finished_run_with_another_recipe_is_refused(tmp_path):
    recipe = train.recipe_for("P", 4000, 0, 3000, CFG["train"], CFG["model"])
    nets.save(model_u(), tmp_path / "model.pt", info={"finished": True, "recipe": recipe})
    assert train.finished(tmp_path, recipe)
    with pytest.raises(RuntimeError, match="another recipe"):
        train.finished(tmp_path, {**recipe, "batch": 2048})
    nets.save(model_u(), tmp_path / "model.pt", info={"finished": True})      # saved before recipes were stored
    with pytest.raises(RuntimeError, match="another recipe"):
        train.finished(tmp_path, recipe)


# ---- Step 1.7: a run cut off part-way resumes from its last resume.pt ----

class Cut(Exception):
    """Stands in for a crash, a closed laptop or a Colab timeout."""


@pytest.fixture
def fake_flights(tmp_path, monkeypatch):
    """train.run reads this small random file instead of data/flights.pt."""
    states, actions = fake_data(n=6, T=80)
    path = tmp_path / "flights.pt"
    torch.save({"states": states, "actions": actions,
                "split": {"train": torch.arange(4), "val": torch.tensor([4, 5]), "test": torch.tensor([5])}}, path)
    monkeypatch.setattr(train, "data_config", lambda: {"data": {"out": path}})


def tiny_run(root, cut_at=None, batch=8):
    """U for 8 updates on the CPU: a check every 2 updates, a resume.pt every 4. cut_at: stop at that update."""
    cfg = {**CFG, "tiny": {"updates": 8, "batch": batch, "eval_every": 2, "horizon": 3, "checkpoint_every": 4}}
    if cut_at is None:
        return train.run("U", 0, 4, "tiny", cfg, "cpu", root)
    real = train.lr_at

    def lr_at(k, *rest):          # called once per update, before it
        if k == cut_at:
            raise Cut
        return real(k, *rest)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(train, "lr_at", lr_at)
        with pytest.raises(Cut):
            train.run("U", 0, 4, "tiny", cfg, "cpu", root)


def curve(root):
    """curve.csv of the one run under root, without the wall clock."""
    rows = (next(root.iterdir()) / "curve.csv").read_text().splitlines()
    return [",".join(c for i, c in enumerate(r.split(",")) if i != 1) for r in rows]


def test_a_run_cut_off_and_resumed_ends_as_if_never_cut(tmp_path, fake_flights):
    tiny_run(tmp_path / "whole")
    tiny_run(tmp_path / "cut", cut_at=6)                 # updates 5 and 6 are lost; resume.pt holds update 4
    out = next((tmp_path / "cut").iterdir())
    assert (out / "resume.pt").exists() and not train.finished(out)
    info = tiny_run(tmp_path / "cut")
    assert info["resumed_from"] == [4]
    assert curve(tmp_path / "cut") == curve(tmp_path / "whole")     # same losses at every check, 6 and 8 included
    a, b = (nets.load(next((tmp_path / r).iterdir()) / "model.pt")[0].state_dict() for r in ("whole", "cut"))
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert not (out / "resume.pt").exists() and train.finished(out)


def test_a_cut_off_run_resumes_only_with_the_same_recipe(tmp_path, fake_flights):
    tiny_run(tmp_path, cut_at=6)
    with pytest.raises(RuntimeError, match="another recipe"):
        tiny_run(tmp_path, batch=16)                    # same folder, another batch


# ---- Step 1.7: a run that diverged is never taken for a result ----

@pytest.fixture
def one_diverging_run(tmp_path, monkeypatch, fake_flights):
    """A smoke sweep of one U run whose learning rate turns NaN after its first validation check."""
    from models import pred
    monkeypatch.setattr(pred, "data_config", train.data_config)
    monkeypatch.chdir(tmp_path)
    real = train.lr_at
    monkeypatch.setattr(train, "lr_at", lambda k, *rest: math.nan if k == 2 else real(k, *rest))
    sweep = {**CFG["sweep"], "kinds": ["U"], "smoke_flights": [4], "smoke_seeds": 1, "starts_s": [0.2], "horizon_steps": 5, "marks_steps": [1, 3, 5]}
    cfg = {**CFG, "sweep": sweep, "smoke": {"updates": 8, "batch": 8, "eval_every": 2, "horizon": 3}}
    return cfg, train.run_dir("U", 0, 4, "smoke", cfg, "runs_smoke"), lambda: pred.sweep(True, "val", cfg, "cpu")


def test_a_diverged_run_is_kept_out_of_the_results(one_diverging_run, capsys):
    _, out, sweep = one_diverging_run
    old = out.parent / "eval_val" / f"{out.name}.csv"
    old.parent.mkdir(parents=True)
    old.write_text("left over from an earlier evaluation")
    sweep()
    info = nets.load(out / "model.pt")[1]
    assert info["stop"] == "diverged" and info["best_update"] == 2           # a checkpoint from before the divergence exists
    assert not old.exists() and (old.parent / "nominal.csv").exists()        # so fig-pred lists this run as missing
    assert "diverged" in capsys.readouterr().out.splitlines()[-2]


def test_a_diverged_run_says_so_when_it_is_skipped(one_diverging_run, capsys):
    _, _, sweep = one_diverging_run
    sweep()
    capsys.readouterr()
    sweep()
    skipped = [line for line in capsys.readouterr().out.splitlines() if line.startswith("skip")]
    assert len(skipped) == 1 and "diverged" in skipped[0] and "elete" in skipped[0]


# ---- carried GRU state, models/nets.py equation (3b) ----

@pytest.mark.parametrize("kind", ["U", "P"])
def test_carried_state_reads_the_whole_growing_history(kind, tmp_path):
    g = torch.Generator().manual_seed(3)
    S, A = 0.02 * torch.randn(5, 20, 18, generator=g), 3 + torch.rand(5, 19, 4, generator=g)
    S[..., [6, 10, 14]] += 1                                     # close to level, so P's physics stays sane
    norm = nets.fit_normaliser(S, A, torch.arange(5))
    model = nets.MODELS[kind](norm, 16, 12, carry=True).eval()
    nets.save(model, tmp_path / "m.pt")
    model = nets.load(tmp_path / "m.pt")[0].eval()              # carry survives a checkpoint
    got, xs = nets.rollout(model, S, A, 6), S[:, :12]
    for k in range(6):                                           # the slow way: re-read everything so far
        x = model.predict(xs[:, -1], A[:, 11 + k], nets.encode(model, xs, A[:, :12 + k]))
        torch.testing.assert_close(got[:, k], x, atol=1e-4, rtol=1e-4)
        xs = torch.cat([xs, x[:, None]], 1)


def test_recipe_names_a_carried_state_only_when_used():
    args = ("P", 4000, 0, 3000, CFG["train"])
    assert "carry" not in train.recipe_for(*args, CFG["model"])
    assert train.recipe_for(*args, {**CFG["model"], "carry": True})["carry"] is True
