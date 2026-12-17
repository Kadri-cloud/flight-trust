"""Tests for models/nets.py and models/train.py (PLAN.md Step 1.5), written before the model.

Done-when (PLAN.md): validation error stops falling and the training curve is saved.
That is checked by `make train` (runs/U_n4000_s0/curve.csv, figs/step15_training_curve.png).
These tests check the pieces on tiny random data, on the CPU.
"""
import math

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


def test_stopping_rule():
    rule = dict(patience=5, min_rel=0.01, max_epochs=60)
    slow = [1.0, 0.95, 0.949, 0.948, 0.947, 0.946]         # no step below 0.99 * 0.95 after epoch 1
    assert train.stop_check(slow, **rule) == (1, None)
    assert train.stop_check(slow + [0.945], **rule) == (1, "patience")
    creep = [1.0, 0.995, 0.989, 0.985]                     # 1.1% below the best over two epochs counts
    assert train.stop_check(creep, **rule) == (2, None)
    assert train.stop_check([1.0, 0.5, float("nan")], **rule) == (1, "diverged")
    assert train.stop_check([0.9 ** i for i in range(60)], **rule) == (59, "max_epochs")
