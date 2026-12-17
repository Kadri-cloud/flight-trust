"""Tests for control/ (PLAN.md Step 1.3), written before the controllers.

Done-when (PLAN.md): both controllers track hover, a circle and a figure-of-eight
with a root-mean-square position error under 0.1 m in nominal conditions.

How the error is measured. This was fixed here before either controller had flown.
- Paths and flight settings: configs/control.toml. Every flight lasts 12 s at the
  100 Hz control rate. It starts at rest and level, 0.5 m below its path's start point.
- Plant: sim.quad with the nominal configs/quad.toml, float64, every switch off.
- Error at control step k: e_k = || p_k - p_ref(t_k) ||_2. This is the 3-D distance
  to where the reference is at that same time. It is not the distance to the nearest
  point of the path, which would hide lag.
- RMS = sqrt( (1/N) sum_k e_k^2 ) over the steps with t_k from 2 s to 12 s, so
  N = 1001 samples over 10 s. That is two circle laps or one figure-of-eight.
- The first 2 s hold the start-up transient from the offset and the rest start.
  fly() also returns the RMS from t = 0. It is reported, not checked.
"""
import math

import pytest
import torch

from control import mppi, pid, track
from sim import quad

F64 = torch.float64
CFG = track.load_config()
MPPI_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@pytest.mark.parametrize("name", track.PATHS)
def test_reference_velocity_and_acceleration_are_derivatives_of_position(name):
    t = torch.linspace(0, 12, 2401, dtype=F64)
    h = 1e-5
    p, v, a = track.reference(name, t, CFG)
    p_plus, v_plus, _ = track.reference(name, t + h, CFG)
    p_minus, v_minus, _ = track.reference(name, t - h, CFG)
    assert p.shape == v.shape == a.shape == (2401, 3)
    assert torch.allclose((p_plus - p_minus) / (2 * h), v, atol=1e-6)
    assert torch.allclose((v_plus - v_minus) / (2 * h), a, atol=1e-6)
    assert torch.allclose(p[:, 2], torch.full_like(t, CFG["flight"]["height"]))


def test_peak_speeds_are_as_documented_in_the_config():
    t = torch.linspace(0, 12, 120_001, dtype=F64)
    peak = {name: track.reference(name, t, CFG)[1].norm(dim=-1).max().item() for name in track.PATHS}
    c, f = CFG["circle"], CFG["figure8"]
    assert peak["hover"] == 0
    assert peak["circle"] == pytest.approx(2 * math.pi * c["radius"] / c["period"], rel=1e-6)
    assert peak["figure8"] == pytest.approx(math.sqrt(2) * f["half_width"] * 2 * math.pi / f["period"], rel=1e-6)
    assert 1.0 <= peak["figure8"] <= peak["circle"] <= 2.0


def test_mixer_round_trip_through_the_simulator():
    """mix() turns (collective thrust F, body torque tau) into four motor thrusts.
    Feeding those to sim.quad.deriv, at rest and level, must give back the same
    F and tau. This checks the mixer signs against the simulator's own equations."""
    B = 64
    g = torch.Generator().manual_seed(0)
    p = quad.load_params(B, dtype=F64)
    F = 12.0 + 4.0 * torch.rand(B, generator=g, dtype=F64)               # N, near the 12.75 N hover
    tau = 0.05 * (2 * torch.rand(B, 3, generator=g, dtype=F64) - 1)      # N m, small: no motor clamps
    u = pid.mix(F, tau, p)
    assert u.shape == (B, 4) and (u > 0).all() and (u < p.max_thrust[:, None]).all()
    x = torch.zeros(B, 18, dtype=F64)
    x[:, [6, 10, 14]] = 1.0
    dx = quad.deriv(x, u, p)
    assert torch.allclose(p.mass * (dx[:, 5] + quad.G), F)
    assert torch.allclose(dx[:, 3:5], torch.zeros(B, 2, dtype=F64))
    assert torch.allclose(p.inertia * dx[:, 15:18], tau)


def test_mppi_model_is_the_simulator_with_one_coarse_rk4_step():
    """MPPI's model is sim.quad.rk4 with dt = 50 ms, then the R projection: the same
    equations, but one RK4 step where the plant takes 5 control steps of 5 RK4 steps
    of 2 ms. From a tilted, spinning, moving state, the gap after 50 ms is small.
    Measured with this seed: p 8.7e-6 m, v 1.5e-4 m/s, R 2.1e-5, w 4.7e-7 rad/s.
    The body rate changes by up to 4 rad/s in this step. The tolerances below have
    about 10x margin. (A first single bound of 1e-4 on all 18 numbers, guessed before
    measuring, failed on v.)"""
    B = 8
    g = torch.Generator().manual_seed(1)
    p = quad.load_params(B, dtype=F64)
    x = torch.zeros(B, 18, dtype=F64)
    x[:, 3:6] = 2 * torch.rand(B, 3, generator=g, dtype=F64) - 1                    # up to 1 m/s
    axis_angle = 0.6 * (2 * torch.rand(B, 3, generator=g, dtype=F64) - 1)           # tilt up to ~0.6 rad
    x = quad.with_rotation(x, torch.linalg.matrix_exp(quad.hat(axis_angle)))
    x[:, 15:18] = 3 * (2 * torch.rand(B, 3, generator=g, dtype=F64) - 1)            # up to 3 rad/s
    u = 1.0 + 8.0 * torch.rand(B, 4, generator=g, dtype=F64)
    model = mppi.physics_model(p, dt=0.05)
    fine = x
    for _ in range(5):
        fine = quad.step(fine, u, p)
    gap = (model(x, u) - fine).abs()
    assert gap[:, 0:3].max() < 1e-4      # m
    assert gap[:, 3:6].max() < 1e-3      # m/s
    assert gap[:, 6:15].max() < 1e-4     # entries of R
    assert gap[:, 15:18].max() < 1e-5    # rad/s


def test_mppi_actions_stay_inside_the_thrust_limits():
    """Far below and beside its reference, the best plan wants more than full thrust
    on some motors and less than zero on others. Samples are clamped to
    [0, max_thrust], so the weighted average is inside too."""
    ctrl = mppi.MPPI(2, CFG, device=MPPI_DEVICE)
    x = torch.zeros(2, 18, dtype=F64)
    x[:, [6, 10, 14]] = 1.0
    x[0, 0:3] = torch.tensor([3.0, 0.0, -5.0])
    x[1, 15:18] = torch.tensor([8.0, -8.0, 0.0])                                   # tumbling fast
    ref = lambda t: track.references(["hover", "hover"], t, CFG)
    for k in range(10):
        u = ctrl(x, 0.01 * k, ref).cpu()
        assert u.shape == (2, 4)
        assert (u >= 0).all() and (u <= quad.load_params(1).max_thrust).all()


@pytest.fixture(scope="module")
def flights():
    """Fly all three paths as one batch, once per controller."""
    B = len(track.PATHS)
    return {"pid": track.fly(pid.PID(B, CFG), track.PATHS, CFG),
            "mppi": track.fly(mppi.MPPI(B, CFG, device=MPPI_DEVICE), track.PATHS, CFG)}


@pytest.mark.parametrize("controller", ["pid", "mppi"])
@pytest.mark.parametrize("name", track.PATHS)
def test_done_when_rms_position_error_under_10_cm(flights, controller, name):
    result = flights[controller]
    i = track.PATHS.index(name)
    assert result["p"].shape == result["p_ref"].shape == (3, 1201, 3)
    assert result["rms"][i] < 0.1, f"{controller} {name}: RMS {result['rms'][i]:.4f} m"
