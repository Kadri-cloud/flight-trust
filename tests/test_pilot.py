"""models/pilot.py: the rivals must be strong, or a win against them means nothing."""
import torch

from models import pilot
from sim import quad

F64 = torch.float64


def fly(z, tau, n):
    """n steps of a tumbling-free flight with log scales z and motor delay tau (None = instant)."""
    B = len(z)
    p, g = pilot.params_of(z), torch.Generator().manual_seed(0)
    x = torch.zeros(B, 18, dtype=F64)
    x[:, [6, 10, 14]], x[:, 3:6] = 1.0, torch.randn(B, 3, generator=g, dtype=F64)
    U = 3.2 + 0.6 * torch.randn(B, n, 4, generator=g, dtype=F64)
    T, out = U[:, 0], [x]
    for k in range(n):
        x, T = (quad.step(x, U[:, k], p), T) if tau is None else pilot.lag_step(x, T, U[:, k], p, tau)
        out.append(x)
    return torch.stack(out, 1), U


def error(family, X, U, back):
    f = pilot.Fit(family, "cpu")
    z = f.solve(X[:, :back], U[:, :back - 1])
    return (f.fly(X[:, 0], U, z)[:, -1, :3] - X[:, -1, :3]).norm(dim=1).max().item()


def scales(B):
    return 0.25 * (2 * torch.rand(B, 5, generator=torch.Generator().manual_seed(1), dtype=F64) - 1)


def test_the_rigid_fit_is_near_perfect_on_the_old_kind_of_flight():
    X, U = fly(scales(4), None, 60)
    assert error("rigid", X, U, 30) < 5e-3


def test_only_the_told_fit_copes_with_slow_motors():
    X, U = fly(scales(4), torch.full((4, 1), 0.05, dtype=F64), 60)
    told, rigid = error("told", X, U, 30), error("rigid", X, U, 30)
    assert told < 0.02 and rigid > 3 * told


def test_instant_motors_are_the_limit_of_a_short_delay():
    X, U = fly(scales(3), None, 20)
    Y, _ = fly(scales(3), torch.full((3, 1), 1e-5, dtype=F64), 20)
    torch.testing.assert_close(X, Y, atol=1e-9, rtol=0)
