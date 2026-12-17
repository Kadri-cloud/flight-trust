"""Tests for sim/quad.py (PLAN.md Step 1.2), written before the simulator.

The four PLAN.md checks are marked "Done-when". The other tests pin down the
conventions that Steps 1.3 to 1.6 rely on: frames, the layout of R inside the
state, the motor layout, the switches and batching.

Conventions under test (the sim/quad.py docstring gives them too):
- Inertial frame z up, gravity (0, 0, -9.81) m/s^2. Body frame x forward,
  y left, z up, with rotor thrust along body +z. R maps body to inertial.
- State x = [p, v, r_x, r_y, r_z, w]. R is stored column by column, and w is
  in the body frame.
- X layout, with a = arm_length / sqrt(2):
    motor 0 front-right ( a, -a), spins clockwise         -> yaw torque +kappa*T0
    motor 1 rear-right  (-a, -a), spins counter-clockwise -> yaw torque -kappa*T1
    motor 2 rear-left   (-a,  a), spins clockwise         -> yaw torque +kappa*T2
    motor 3 front-left  ( a,  a), spins counter-clockwise -> yaw torque -kappa*T3
Tests where precision matters run in float64.
"""
import dataclasses
import math

import pytest
import torch

from sim import quad

G = 9.81  # m/s^2, written out here so that a wrong constant in the simulator shows up
F64 = torch.float64


# ---------------------------------------------------------------- helpers

def Rx(a):
    c, s = math.cos(a), math.sin(a)
    return torch.tensor([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=F64)


def Ry(a):
    c, s = math.cos(a), math.sin(a)
    return torch.tensor([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=F64)


def Rz(a):
    c, s = math.cos(a), math.sin(a)
    return torch.tensor([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=F64)


def state(p=(0, 0, 0), v=(0, 0, 0), R=None, w=(0, 0, 0)):
    """One flight's state, shape (1, 18), built from the documented layout."""
    R = torch.eye(3, dtype=F64) if R is None else R
    t = lambda a: torch.tensor(a, dtype=F64)  # noqa: E731
    return torch.cat([t(p), t(v), R[:, 0], R[:, 1], R[:, 2], t(w)])[None]


def rotation(x):
    """R of every flight, read with the documented layout (columns in order)."""
    return torch.stack([x[:, 6:9], x[:, 9:12], x[:, 12:15]], dim=2)


def params(B, dtype=F64, **values):
    """Config values for B flights, with some fields overridden, for all flights or per flight."""
    p = quad.load_params(B, dtype=dtype)
    for name, value in values.items():
        getattr(p, name)[:] = torch.as_tensor(value, dtype=dtype)
    return p


def one_flight(p, i):
    """The parameters of flight i alone, as a batch of one."""
    return dataclasses.replace(p, **{f.name: getattr(p, f.name)[i:i + 1] for f in dataclasses.fields(p)})


def hover_thrust(p):
    """A quarter of the weight, (mass + payload) g / 4, on each motor."""
    return ((p.mass + p.payload) * G / 4)[:, None].repeat(1, 4)


def energy(x, p):
    """(1/2) m |v|^2 + m g z + (1/2) w^T J w, with J diagonal."""
    m = p.mass + p.payload
    v, z, w = x[:, 3:6], x[:, 2], x[:, 15:18]
    return 0.5 * m * (v * v).sum(1) + m * G * z + 0.5 * (p.inertia * w * w).sum(1)


@pytest.fixture(scope="module")
def tumbling():
    """Two bodies tumbling freely for 20 s: motors off, zero drag, no wind.

    Flight 0 spins mostly about its intermediate axis (J_yy). That spin is
    unstable, so the body flips over again and again (the Dzhanibekov effect).
    Flight 1 tumbles about a general axis. Rates stay near 10 rad/s.
    Returns the parameters and the states at every control step (2,001 of them),
    shared by the energy and angular-momentum tests.
    """
    p = params(2, mass=[1.3, 0.8], drag=0.0,
               inertia=[[0.010, 0.014, 0.022], [0.020, 0.012, 0.030]])
    xs = [torch.cat([state(v=(2, -1, 3), w=(0.1, 10, 0.1)),
                     state(p=(5, 5, 50), v=(0, 0, -4), R=Rx(1.0) @ Ry(0.3), w=(6, 3, -7))])]
    u = torch.zeros(2, 4, dtype=F64)
    for _ in range(2000):
        xs.append(quad.step(xs[-1], u, p))
    return p, xs


# ---------------------------------------------------------------- Done-when checks

def test_hover_at_thrust_equal_to_weight():
    """Done-when: hover at thrust equal to weight.

    Each motor gives a quarter of the weight, (mass + payload) g / 4. The forces
    then cancel, and the torques cancel by the symmetry of the X layout, so no
    state entry may change during 10 s (1,000 control steps).
    Batched: four flights at once with different mass, inertia, arm length,
    torque coefficient, yaw angle and position. Flight 3 also carries a 0.4 kg
    payload, and its hover thrust includes it.
    Tolerance 1e-9 on every state entry. Rounding leaves a residual acceleration
    near 1e-15 m/s^2 (m g / 4 * 4 / m is not exactly g), which moves the vehicle
    about 1e-13 m in 10 s. A 0.01% error in thrust or gravity would move it 5 cm.
    """
    p = params(4, mass=[1.3, 0.9, 1.69, 1.3], arm_length=[0.17, 0.12, 0.22, 0.17],
               torque_coeff=[0.016, 0.01, 0.02, 0.016], payload=[0, 0, 0, 0.4],
               inertia=[[0.014, 0.014, 0.022], [0.009, 0.011, 0.017],
                        [0.020, 0.020, 0.030], [0.014, 0.014, 0.022]])
    x0 = torch.cat([state(), state(p=(1, 2, 3), R=Rz(math.pi / 2)),
                    state(p=(-5, 0, 10), R=Rz(0.5)), state(R=Rz(-2.1))])
    u = hover_thrust(p)
    x = x0
    for _ in range(1000):
        x = quad.step(x, u, p)
    assert (x - x0).abs().max().item() < 1e-9


def test_free_fall_matches_half_g_t_squared():
    """Done-when: free fall matching g t^2 / 2.

    Motors off and zero drag leave gravity as the only force, so
    p(t) = p0 + v0 t - (0, 0, g t^2 / 2) and v(t) = v0 - (0, 0, g t), whatever the
    mass, attitude or spin. Checked at every control step for 2 s.
    Three flights at once with different masses. Two start tilted, spinning and
    moving sideways, so gravity applied in body axes, thrust or drag leaking in,
    or mixed-up flights would all show.
    Tolerance 1e-9 (m and m/s). RK4 is exact for a constant acceleration: the
    solution is a polynomial of degree 2, and RK4 is exact up to degree 4. So
    only float64 rounding remains, about 1e-13 after 2 s. Using g = 9.8 instead of
    9.81 would miss by 2 cm.
    """
    p = params(3, mass=[1.3, 0.5, 2.0], drag=0.0)
    x0 = torch.cat([state(p=(0, 0, 10)),
                    state(p=(1, -2, 0), v=(3, 0, 1), R=Rx(0.7) @ Rz(2.0), w=(4, -2, 6)),
                    state(v=(-1, 2, 0), R=Ry(-1.2), w=(0, 9, 0))])
    u = torch.zeros(3, 4, dtype=F64)
    x = x0
    for k in range(1, 201):
        x = quad.step(x, u, p)
        t = 0.01 * k
        fall = torch.tensor([0, 0, G * t], dtype=F64)
        assert (x[:, 3:6] - (x0[:, 3:6] - fall)).abs().max().item() < 1e-9
        assert (x[:, 0:3] - (x0[:, 0:3] + x0[:, 3:6] * t - fall * t / 2)).abs().max().item() < 1e-9


def test_energy_bounded_with_zero_drag(tumbling):
    """Done-when: bounded energy with zero drag.

    With motors off, zero drag and no wind, the true dynamics conserve the total
    energy (1/2) m |v|^2 + m g z + (1/2) w^T J w exactly. Gravity is the only force
    and it is conservative, and the gyroscopic term w x Jw does no work. Over 20 s
    of free tumbling (2,000 control steps, 10,000 RK4 steps), the energy error must
    stay small at every step: no growth (instability), no decay (numerical damping).
    The error is measured against the starting rotational energy, which is the
    smaller part, so the large translational terms cannot hide a rotational error.
    Tolerance 1e-6, fixed before running. RK4 damps an oscillation of angular
    frequency W by a fraction (W dt)^6 / 72 of its energy per step. The body rates
    here oscillate at a frequency of order |w| = 10 rad/s, so W dt is about 0.02,
    giving about 9e-13 per step and 9e-9 over 10,000 steps (measured: 5.7e-9).
    1e-6 leaves about 100 times margin for the nonlinear terms. It is still far
    below what a second-order method gives (about (W dt)^4 / 4 per step, so 4e-4
    here), and an RK2 integrator does fail this test.
    The R projection touches only R, not v, z or w, so this test does not depend on it.
    """
    p, xs = tumbling
    E0 = energy(xs[0], p)
    scale = 0.5 * (p.inertia * xs[0][:, 15:18] ** 2).sum(1)
    worst = max(((energy(x, p) - E0).abs() / scale).max().item() for x in xs)
    assert worst < 1e-6, worst


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_rotation_stays_orthonormal(dtype):
    """Done-when: a rotation matrix that stays orthonormal.

    Three flights tumble at 10 to 20 rad/s under uneven motor thrusts that change
    every control step, for 10 s (1,000 control steps). After every step, the
    largest entry of R^T R - I and the distance of det R from +1 must stay below tol.
    THIS PASSES ONLY BECAUSE step() RE-ORTHONORMALISES R after every RK4 substep.
    Plain RK4 shrinks R a little at every step (next test), and rounding adds to
    that. The same runs without the projection reach about 3e-7 in float64 and
    5e-6 in float32, both above these tolerances.
    Tolerance: 10 machine epsilons, which is 2.2e-15 in float64 and 1.2e-6 in
    float32. The projection squares the error away at every substep, so only the
    rounding of the last few products is left, a few epsilons.
    """
    tol = 10 * torch.finfo(dtype).eps
    p = params(3, dtype=dtype)
    x = torch.cat([state(w=(15, -10, 8)),
                   state(R=Rx(0.4) @ Ry(-1.0), w=(-3, 12, 5)),
                   state(R=Rz(2.5) @ Rx(-0.8), w=(0, 0, 20))]).to(dtype)
    gen = torch.Generator().manual_seed(0)
    eye = torch.eye(3, dtype=dtype)
    for _ in range(1000):
        u = hover_thrust(p) + 2 * torch.rand(3, 4, generator=gen, dtype=dtype) - 1
        x = quad.step(x, u, p)
        R = rotation(x)
        assert (R.transpose(1, 2) @ R - eye).abs().max().item() < tol
        assert (torch.linalg.det(R) - 1).abs().max().item() < tol


# ---------------------------------------------------------------- integrator and conventions

def test_rk4_without_projection_drifts_exactly_as_rk4_predicts():
    """Shows why step() needs its projection, and that rk4() really is fourth order.

    Spin about body z at w = 20 rad/s with motors off. That is a principal axis, so
    w stays exactly constant. Over one step RK4 multiplies the columns r_x and r_y
    by the degree-4 Taylor polynomial of a rotation by theta = w dt. Their squared
    length therefore changes by the factor
    rho = (1 - th^2/2 + th^4/24)^2 + (th - th^3/6)^2 = 1 - th^6/72 + th^8/576 per step.
    r_z lies on the spin axis and keeps length 1.
    After 5,000 raw rk4() steps (10 s, theta = 0.04), |r_x|^2 must equal rho^5000,
    which is about 1 - 2.8e-7, to 0.1% of the shrinkage. A second-order method would
    grow (rho = 1 + th^4/4), and Euler's method grows faster still.
    """
    p = params(1, drag=0.0)
    x = state(w=(0, 0, 20))
    u = torch.zeros(1, 4, dtype=F64)
    for _ in range(5000):
        x = quad.rk4(x, u, p)
    th = 20 * 0.002
    d = th ** 6 / 72 - th ** 8 / 576
    shrink = -math.expm1(5000 * math.log1p(-d))  # 1 - (1 - d)^5000, without cancellation
    for col in (slice(6, 9), slice(9, 12)):
        measured = 1 - (x[0, col] ** 2).sum().item()
        assert abs(measured - shrink) < 1e-3 * shrink, (measured, shrink)
    assert abs((x[0, 12:15] ** 2).sum().item() - 1) < 1e-13


def test_state_layout_and_frames():
    """R is stored column by column and maps body to inertial; w is a body rate;
    drag acts along body axes.

    The identity attitude cannot tell these choices apart, so this test uses tilted
    and yawed attitudes with answers worked out by hand.
    (a) Pitch +30 deg about y: body z tips toward inertial +x. Hover thrust on the
        1.3 kg body then gives a = g (sin 30, 0, cos 30) - (0, 0, g)
        = (4.905, 0, -1.314321...). Reading R row by row would give -4.905 along x.
    (b) Yaw +90 deg (body x points along inertial +y) and roll at w = (1, 0, 0) in
        the body frame. The body turns about inertial +y, so body z tips toward
        inertial +x: dr_z/dt = (1, 0, 0) and dr_x/dt = 0. Taking w as an inertial
        rate would give dr_z/dt = (0, -1, 0).
    (c) Same yaw, motors off, moving at 1 m/s along inertial +x, which is sideways
        (body -y), with drag D = (0.1, 0.5, 0.3). The body-y coefficient 0.5 must act:
        a = (-0.5 / 1.3, 0, -g). Drag applied along inertial axes would use 0.1.
    """
    p = params(1, mass=1.3)
    d = quad.deriv(state(R=Ry(math.radians(30))), hover_thrust(p), p)
    want = torch.tensor([G * 0.5, 0, G * math.cos(math.radians(30)) - G], dtype=F64)
    assert torch.allclose(d[0, 3:6], want, rtol=0, atol=1e-12)

    d = quad.deriv(state(R=Rz(math.pi / 2), w=(1, 0, 0)), torch.zeros(1, 4, dtype=F64), p)
    assert torch.allclose(d[0, 12:15], torch.tensor([1.0, 0, 0], dtype=F64), rtol=0, atol=1e-12)
    assert torch.allclose(d[0, 6:9], torch.zeros(3, dtype=F64), rtol=0, atol=1e-12)

    p = params(1, mass=1.3, drag=[0.1, 0.5, 0.3])
    d = quad.deriv(state(v=(1, 0, 0), R=Rz(math.pi / 2)), torch.zeros(1, 4, dtype=F64), p)
    assert torch.allclose(d[0, 3:6], torch.tensor([-0.5 / 1.3, 0, -G], dtype=F64), rtol=0, atol=1e-12)


def test_motor_thrusts_give_the_documented_torques():
    """Thrust-to-torque map (the mixer) for the X layout in the module docstring.

    The expected angular acceleration is computed here from first principles. A
    rotor at position r_i pushing up with T_i gives torque r_i x (0, 0, T_i). It
    adds a yaw torque +kappa*T_i (clockwise rotors 0, 2) or -kappa*T_i
    (counter-clockwise rotors 1, 3). At w = 0, J dw/dt = tau. The vertical
    acceleration is sum(T)/m - g at level attitude. Checked for random thrusts on
    four flights with different arm, kappa and inertia.
    Then the three sign rules that Step 1.3's controller relies on:
    more thrust on the left motors (2, 3) rolls the left side up (+w_x);
    more on the rear motors (1, 2) pitches the nose down (+w_y);
    more on the clockwise motors (0, 2) yaws the body left, which is
    counter-clockwise seen from above (+w_z).
    """
    p = params(4, mass=1.3, arm_length=[0.17, 0.10, 0.25, 0.20], torque_coeff=[0.016, 0.03, 0.01, 0.02],
               inertia=[[0.014, 0.014, 0.022], [0.009, 0.011, 0.017],
                        [0.020, 0.025, 0.030], [0.012, 0.010, 0.020]])
    u = 6 * torch.rand(4, 4, generator=torch.Generator().manual_seed(1), dtype=F64)
    d = quad.deriv(state().repeat(4, 1), u, p)
    for i in range(4):
        a, kappa = p.arm_length[i].item() / math.sqrt(2), p.torque_coeff[i].item()
        rotors = [(a, -a, 0.0), (-a, -a, 0.0), (-a, a, 0.0), (a, a, 0.0)]
        spin = [1, -1, 1, -1]
        tau = torch.zeros(3, dtype=F64)
        for j in range(4):
            tau += torch.linalg.cross(torch.tensor(rotors[j], dtype=F64),
                                      torch.tensor([0.0, 0.0, u[i, j].item()], dtype=F64))
            tau[2] += spin[j] * kappa * u[i, j]
        assert torch.allclose(d[i, 15:18], tau / p.inertia[i], rtol=1e-12, atol=1e-12)
        acc = torch.tensor([0, 0, u[i].sum().item() / 1.3 - G], dtype=F64)
        assert torch.allclose(d[i, 3:6], acc, rtol=0, atol=1e-12)

    p = params(1)
    for delta, axis in [((-1, -1, 1, 1), 0), ((-1, 1, 1, -1), 1), ((1, -1, 1, -1), 2)]:
        u = hover_thrust(p) + 0.1 * torch.tensor([delta], dtype=F64)
        wdot = quad.deriv(state(), u, p)[0, 15:18]
        assert wdot[axis] > 0.1
        assert all(abs(wdot[k].item()) < 1e-12 for k in range(3) if k != axis)


@pytest.mark.parametrize("B", [3, 4])
def test_batch_matches_flights_flown_one_at_a_time(B):
    """B > 1 with different parameters per flight. One call for B flights gives the
    same result as flying each flight alone (B = 1).

    B = 3 and B = 4 are the sizes at which a per-flight (B,) tensor could
    broadcast silently against a 3-vector or the 4 motors, instead of raising an
    error. Every parameter and switch differs between flights, and each flight
    gets 50 control steps of uneven thrust from a tilted, spinning start.
    Tolerance 1e-10: both runs do the same arithmetic, so only rounding can differ.
    """
    gen = torch.Generator().manual_seed(B)
    r = lambda *shape: torch.rand(*shape, generator=gen, dtype=F64)  # noqa: E731
    p = params(B, mass=1.3 * (0.7 + 0.6 * r(B)), inertia=0.014 * (0.7 + 0.6 * r(B, 3)),
               arm_length=0.17 * (0.7 + 0.6 * r(B)), thrust_coeff=0.7 + 0.6 * r(B),
               torque_coeff=0.016 * (0.7 + 0.6 * r(B)), drag=0.5 * r(B, 3),
               wind_force=2 * r(B, 3) - 1, payload=0.4 * r(B), motor_efficiency=0.6 + 0.4 * r(B, 4))
    x0 = torch.cat([state(p=tuple(r(3).tolist()), v=tuple(r(3).tolist()),
                          R=Rx(3 * r(1).item()) @ Ry(3 * r(1).item()) @ Rz(3 * r(1).item()),
                          w=tuple((10 * r(3) - 5).tolist())) for _ in range(B)])
    us = [hover_thrust(p) + 2 * r(B, 4) - 1 for _ in range(50)]
    x = x0
    for u in us:
        x = quad.step(x, u, p)
    for i in range(B):
        xi, pi = x0[i:i + 1], one_flight(p, i)
        for u in us:
            xi = quad.step(xi, u[i:i + 1], pi)
        assert (xi[0] - x[i]).abs().max().item() < 1e-10


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
def test_cuda_float32_matches_cpu_float64():
    """The simulator runs on the GPU in float32 and agrees with the CPU float64 run.

    This catches any constant that does not follow the input's device and dtype.
    One second of tumbling flight under uneven thrust, compared to 1e-3. Float32
    rounding (about 1e-7 relative) over 500 substeps stays well inside that.
    """
    gen = torch.Generator().manual_seed(7)
    p64 = params(2)
    x64 = torch.cat([state(w=(5, -3, 2)), state(R=Rx(0.5), v=(1, 0, 0), w=(0, 8, -4))])
    us = [hover_thrust(p64) + 2 * torch.rand(2, 4, generator=gen, dtype=F64) - 1 for _ in range(100)]
    p32 = quad.load_params(2, dtype=torch.float32, device="cuda")
    x32 = x64.to("cuda", torch.float32)
    for u in us:
        x64 = quad.step(x64, u, p64)
        x32 = quad.step(x32, u.to("cuda", torch.float32), p32)
    assert x32.device.type == "cuda" and x32.dtype == torch.float32
    assert (x32.cpu().double() - x64).abs().max().item() < 1e-3


# ---------------------------------------------------------------- energy and momentum checks beyond Done-when

def test_angular_momentum_constant_in_inertial_frame(tumbling):
    """With no torque, the angular momentum seen from the inertial frame, R J w, is constant.

    Energy cannot see two possible sign errors. The gyroscopic term w x Jw does no
    work whatever its sign, and energy does not involve R at all. This test sees
    both, and also whether w is used as a body rate (dR/dt = R [w]x) or an
    inertial one. Same tumbling flights and tolerance as the energy test,
    relative to |R J w| at the start. This test uses R, so it relies on the
    projection keeping R a rotation.
    """
    p, xs = tumbling
    momentum = lambda x: (rotation(x) @ (p.inertia * x[:, 15:18])[..., None])[..., 0]  # noqa: E731
    L0 = momentum(xs[0])
    worst = max(((momentum(x) - L0).norm(dim=1) / L0.norm(dim=1)).max().item() for x in xs)
    assert worst < 1e-6, worst


def test_drag_only_takes_energy_out():
    """Drag must remove energy, never add it. Its power is -(R^T v)^T D (R^T v) <= 0.

    A sign error in the drag term would make the energy grow. Motors off, drag on
    (the config value for flight 0, a different value per axis for flight 1), both
    tumbling and thrown sideways. Energy must fall at every control step for 2 s.
    Each step removes at least about 1e-3 J, far above RK4 and rounding error, so no
    tolerance is needed.
    """
    p = params(2, drag=[[0.3, 0.3, 0.3], [0.1, 0.5, 0.2]])
    x = torch.cat([state(v=(3, -2, 5), w=(2, 5, -1)),
                   state(v=(-4, 1, 2), R=Rx(0.6) @ Rz(1.0), w=(-6, 1, 3))])
    u = torch.zeros(2, 4, dtype=F64)
    E = energy(x, p)
    for _ in range(200):
        x = quad.step(x, u, p)
        E_next = energy(x, p)
        assert (E_next < E).all()
        E = E_next


# ---------------------------------------------------------------- switches

def test_switches_are_off_by_default():
    """With the config as shipped, every switch is off.

    Hover thrust computed from the body mass alone gives zero acceleration, so
    there is no payload, wind or motor loss. The observation equals the true state
    exactly (no noise), even when a previous observation is offered (no dropout).
    """
    p = quad.load_params(3, dtype=F64)
    x = torch.cat([state(), state(p=(1, 2, 3), R=Rz(1.0)), state(R=Rz(-2.0))])
    u = (p.mass * G / 4)[:, None].repeat(1, 4)
    d = quad.deriv(x, u, p)
    assert d[:, 3:6].abs().max().item() < 1e-12
    assert d[:, 15:18].abs().max().item() < 1e-12
    y = torch.cat([state(p=(1, 2, 3), v=(1, 0, 0), R=Rx(0.3), w=(1, 2, 3))] * 3)
    assert torch.equal(quad.observe(y, p, prev=y + 1), y)


def test_payload_adds_mass_but_not_thrust():
    """A payload adds to the mass the rotors must carry.

    Thrust is sized for the 1.3 kg body alone, with 0.3 kg of payload on board:
    a_z = g (1.3 / 1.6 - 1) = -1.839375 m/s^2. The torques stay zero.
    """
    p = params(1, mass=1.3, payload=0.3)
    d = quad.deriv(state(), torch.full((1, 4), 1.3 * G / 4, dtype=F64), p)
    assert torch.allclose(d[0, 3:6], torch.tensor([0, 0, -1.839375], dtype=F64), rtol=0, atol=1e-12)
    assert d[0, 15:18].abs().max().item() < 1e-12


def test_wind_force_pushes_the_body():
    """A constant wind force F in the inertial frame adds F / m to the acceleration.

    F = (0.65, -1.3, 0) N on the 1.3 kg body at hover gives a = (0.5, -1.0, 0) m/s^2.
    """
    p = params(1, mass=1.3, wind_force=[0.65, -1.3, 0.0])
    d = quad.deriv(state(R=Rz(0.7)), hover_thrust(p), p)
    assert torch.allclose(d[0, 3:6], torch.tensor([0.5, -1.0, 0], dtype=F64), rtol=0, atol=1e-12)


def test_thrust_loss_in_one_motor():
    """Motor 0 (front-right) keeps 70% of its thrust; all four are commanded hover thrust.

    Hand-derived with w = 1.3 g. The total thrust is 3.7 w / 4, so
    a_z = g (3.7 / 4 - 1) = -0.73575 m/s^2. Motor 0 is short by d = 0.3 w / 4. With
    a = 0.17 / sqrt(2), the torques are tau_x = +a d (the right side drops),
    tau_y = +a d (the nose drops) and tau_z = -kappa d (the lost clockwise rotor
    no longer twists the body left).
    """
    p = params(1, mass=1.3, arm_length=0.17, torque_coeff=0.016, inertia=[0.014, 0.015, 0.022],
               motor_efficiency=[0.7, 1.0, 1.0, 1.0])
    d = quad.deriv(state(), hover_thrust(p), p)
    a, short = 0.17 / math.sqrt(2), 0.3 * 1.3 * G / 4
    wdot = torch.tensor([a * short / 0.014, a * short / 0.015, -0.016 * short / 0.022], dtype=F64)
    assert torch.allclose(d[0, 3:6], torch.tensor([0, 0, -0.73575], dtype=F64), rtol=0, atol=1e-12)
    assert torch.allclose(d[0, 15:18], wdot, rtol=1e-12, atol=1e-12)


def test_thrust_coeff_scales_every_rotor():
    """thrust_coeff = 1.2 means every rotor makes 20% more thrust than commanded.

    At the hover command, a_z = 0.2 g = 1.962 m/s^2, and the torques still cancel.
    """
    p = params(1, thrust_coeff=1.2)
    d = quad.deriv(state(), hover_thrust(p), p)
    assert torch.allclose(d[0, 3:6], torch.tensor([0, 0, 1.962], dtype=F64), rtol=0, atol=1e-12)
    assert d[0, 15:18].abs().max().item() < 1e-12


def test_motor_commands_are_clamped_to_zero_and_max_thrust():
    """Each command is clamped to [0, max_thrust] before the thrust coefficient and
    the motor efficiency act: T_i = k_T e_i clamp(u_i, 0, max_thrust).

    Level 1.3 kg body, cap 12.75 N.
    (a) 20 N on every motor gives the cap, 4 x 12.75 = 51 N: a_z = 51 / 1.3 - g.
    (b) A negative command gives no thrust: (-5, h, h, h) acts exactly like (0, h, h, h).
    (c) A motor at 70% efficiency tops out at 70% of the cap. With 20 N on every
        motor and motor 0 at 0.7: T = (8.925, 12.75, 12.75, 12.75), total 47.175 N.
        Motor 0 is 3.825 N short, so tau_x = +a 3.825 and tau_z = -kappa 3.825.
        Clamping after the efficiency would give 12.75 N on every motor instead.
    """
    p = params(1, mass=1.3, max_thrust=12.75)
    d = quad.deriv(state(), torch.full((1, 4), 20.0, dtype=F64), p)
    assert torch.allclose(d[0, 3:6], torch.tensor([0, 0, 51 / 1.3 - G], dtype=F64), rtol=0, atol=1e-12)

    h = 1.3 * G / 4
    neg = quad.deriv(state(w=(1, 2, 3)), torch.tensor([[-5.0, h, h, h]], dtype=F64), p)
    zero = quad.deriv(state(w=(1, 2, 3)), torch.tensor([[0.0, h, h, h]], dtype=F64), p)
    assert torch.equal(neg, zero)

    p = params(1, mass=1.3, max_thrust=12.75, arm_length=0.17, torque_coeff=0.016,
               inertia=[0.014, 0.015, 0.022], motor_efficiency=[0.7, 1.0, 1.0, 1.0])
    d = quad.deriv(state(), torch.full((1, 4), 20.0, dtype=F64), p)
    a = 0.17 / math.sqrt(2)
    wdot = torch.tensor([a * 3.825 / 0.014, a * 3.825 / 0.015, -0.016 * 3.825 / 0.022], dtype=F64)
    assert torch.allclose(d[0, 3:6], torch.tensor([0, 0, 47.175 / 1.3 - G], dtype=F64), rtol=0, atol=1e-12)
    assert torch.allclose(d[0, 15:18], wdot, rtol=1e-12, atol=1e-12)


def test_thrust_cap_is_per_flight():
    """Three flights in one batch with caps 12.75, 8 and 5 N, all commanded 10 N per motor.

    Thrust per motor is min(10, cap): 10, 8 and 5 N, so
    a_z = (40, 32, 20) / 1.3 - g.
    """
    p = params(3, mass=1.3, max_thrust=[12.75, 8.0, 5.0])
    d = quad.deriv(state().repeat(3, 1), torch.full((3, 4), 10.0, dtype=F64), p)
    want = torch.tensor([[0, 0, 40 / 1.3 - G], [0, 0, 32 / 1.3 - G], [0, 0, 20 / 1.3 - G]], dtype=F64)
    assert torch.allclose(d[:, 3:6], want, rtol=0, atol=1e-12)


def test_sensor_noise_changes_only_the_observation():
    """Noise goes on a copy, and the true state is untouched.

    Position, velocity and body rate get Gaussian noise with the set standard
    deviations. The attitude is turned by a small random rotation, so the
    observed R is still a rotation. 20,000 flights with
    noise_std = (0.1 m, 0.2 m/s, 0.05 rad, 0.3 rad/s): the root-mean-square errors
    must be within 2% (their standard error is 0.3%). The mean squared rotation
    angle must be within 3% of 3 * 0.05^2 (standard error 0.6%). The same seed gives
    the same noise.
    """
    B = 20000
    p = params(B, noise_std=[0.1, 0.2, 0.05, 0.3])
    x = state(p=(1, 2, 3), v=(0, 1, 0), R=Rx(0.4) @ Rz(1.0), w=(1, -1, 2)).repeat(B, 1)
    x_before = x.clone()
    y = quad.observe(x, p, generator=torch.Generator().manual_seed(0))
    assert torch.equal(x, x_before)
    rms = lambda e: e.pow(2).mean().sqrt().item()  # noqa: E731
    assert abs(rms(y[:, 0:3] - x[:, 0:3]) / 0.1 - 1) < 0.02
    assert abs(rms(y[:, 3:6] - x[:, 3:6]) / 0.2 - 1) < 0.02
    assert abs(rms(y[:, 15:18] - x[:, 15:18]) / 0.3 - 1) < 0.02
    Ro = rotation(y)
    assert (Ro.transpose(1, 2) @ Ro - torch.eye(3, dtype=F64)).abs().max().item() < 1e-12
    M = rotation(x).transpose(1, 2) @ Ro
    angle = torch.acos(((M.diagonal(dim1=1, dim2=2).sum(1) - 1) / 2).clamp(-1, 1))
    assert abs(angle.pow(2).mean().item() / (3 * 0.05 ** 2) - 1) < 0.03
    assert torch.equal(y, quad.observe(x, p, generator=torch.Generator().manual_seed(0)))


def test_sensor_dropout_repeats_the_previous_observation():
    """With dropout, each flight's observation is, with probability dropout_prob,
    the previous observation unchanged (a stale sensor). Otherwise it is a fresh one.

    Probability 0 never drops, and probability 1 always does. At 0.3 over about
    20,000 flights, the stale fraction is within 0.02 of 0.3 (6 standard errors).
    With no previous observation (the first step), nothing drops. The true state
    is never touched.
    """
    B = 20000
    prob = torch.full((B,), 0.3, dtype=F64)
    prob[0], prob[1] = 0.0, 1.0
    p = params(B, dropout_prob=prob)
    x = state(p=(1, 2, 3), w=(0, 1, 0)).repeat(B, 1)
    prev = x + 0.5
    x_before = x.clone()
    y = quad.observe(x, p, prev=prev, generator=torch.Generator().manual_seed(0))
    stale, fresh = (y == prev).all(1), (y == x).all(1)
    assert (stale ^ fresh).all()
    assert fresh[0] and stale[1]
    assert abs(stale[2:].double().mean().item() - 0.3) < 0.02
    assert torch.equal(x, x_before)
    assert torch.equal(quad.observe(x, p), x)
