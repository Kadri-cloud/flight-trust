"""Pilot: do learned models still help when the flights are less ideal? (GitHub issue 1.)

    python -m models.pilot data              fly data/flights_pilot.pt
    python -m models.pilot fits [--quick]    score the parameter fits (no training)
    python -m models.pilot train U|P [--seed S] [--carry H]   train one model, 4,000 flights, into runs_pilot/
    python -m models.pilot score             all rows in one table

Why. In data/flights.pt only mass, three inertias and the thrust coefficient vary, and the states are
exact. A fit of those five numbers to the 0.1 s history then predicts almost perfectly, so U and P
cannot show that learning is needed. This pilot changes the flights, not the models.

DESIGN, fixed on 23 December 2026 before any pilot result:
  Same drones, paths, pushes and split as data/flights.pt (the same seeds), plus
  (1) motor delay: each motor's thrust follows its command as dT/dt = (u - T) / tau, with one tau per
      flight, uniform in [0.01, 0.1] s. That is SkyJEPA's range (notes/target.md, Table I). U, P and the
      "not told" fits get no hint of it.
  (2) sensor noise on every stored state (sim.quad.observe): 2 mm, 0.02 m/s, 0.2 deg, 0.02 rad/s.
      Our own choice, about motion-capture quality. The autopilot flies on the true state.
  Autopilot: gentler PID gains (GAINS), since the Step 1.3 gains crash with slow motors.
  Models: train.run unchanged (48,000 updates, 10-step history), trained and validated on noisy states.
  Scoring: the validation flights and windows of models/pred.py; the history is noisy, and the error is
  taken against the TRUE state. The test flights stay sealed.

RIVALS: maximum a posteriori fits that know the simulator's equations, the noise sizes and the spread of
the parameters. Each fits the start state and its parameters to the whole history (Gauss-Newton), so it
also smooths the noise. Look-back 0.1 s (what U and P read) and 1 s.
  rigid        mass, Jxx, Jyy, Jzz, thrust coefficient                              (not told)
  rigid+push   the same, plus a constant extra acceleration and spin acceleration   (not told)
  told         rigid, plus the motor delay and the motors' starting thrust: the right equations. With
               0.1 s of history no model reading the same data can be expected to beat this one by much.

PASS MARK, on mean position error at 0.5 s AND at 1 s, for the better of U and P:
  clear win   at least 20% below the best "not told" fit at BOTH look-backs
  partial     at least 20% below the best "not told" fit at 0.1 s only
  loss        anything else
GATE before training: if `told` at 0.1 s is not at least 20% below the best "not told" fit at 0.1 s, a
win is out of reach, and nothing is trained.

ADDENDUM, 23 December 2026, after an internal review and before any run it describes. What was known by
then: the gate (passed), and model U's (seed 0) validation numbers during training, up to about 80% of its
updates; no model had been scored against the fits. Nothing above changes, and "BOTH look-backs" there
means 0.1 s and 1 s.
  (a) Repeats: seeds 1 and 2 of the design above, to show the spread. The pass mark still reads seed 0.
  (b) Longer look-back: models that read 0.5 s (--carry 50) or 1 s (--carry 100) of history once and then
      carry the GRU state (models/nets.py equation 3b). Same size, budget and flights.
      Their own mark, on the mean over the seeds run, for the better of U and P at that look-back:
        win    at least 20% below the best "not told" fit at ANY look-back up to 1 s, at 0.5 s AND 1 s
        loss   anything else
      Seeds 0 and 1 of each. Carrying the state is also a new mechanism, so --carry 10 (P, seed 0) runs as a
      control: the same 0.1 s of history as the design above, carried instead of re-read.
      Drop rule, read once at 3,000 updates: if the control's validation loss is more than 10% above that of
      the re-reading P with the same seed, or a carried model's 2 s rollouts are not finite, the carried runs stop.
  (c) `told` is a rival, not only a ceiling: it is the ordinary physics fit plus one motor-delay number,
      and such fits are published. It is always shown beside the models. A model that beats the "not told"
      fits but not `told` shows that learning can stand in for a missing equation, not that it beats physics.
  (d) The fits use 20 iterations: with 1 s of history `told` had not converged in 8. The others barely move.
"""
import argparse
import copy
import math
import pathlib

import torch

from control import track
from models import nets, pred, train
from sim import data as flights
from sim import quad

OUT, ROOT = pathlib.Path("data/flights_pilot.pt"), "runs_pilot"
TAU, NOISE = (0.01, 0.1), (0.002, 0.02, math.radians(0.2), 0.02)
GAINS = {"kp": 9.4, "kd": 5.3, "ki": 4.0, "k_att": [100.0, 100.0, 16.0], "k_rate": [18.0, 18.0, 8.0]}
LONG = 100                                   # 1 s look-back, in steps
SD = {"rigid": 0.3 / 3 ** 0.5, "tau": 0.6, "thrust": 0.7, "acc": 1.0, "spin": 5.0}   # prior widths
F64 = torch.float64


def lag_step(x, T, u, p, tau, res=None):
    """One 10 ms control step with motor delay. T (B, 4) is the thrust the motors carry; returns (x, T)."""
    a = 1 - torch.exp(-quad.DT / tau)
    for _ in range(quad.SUBSTEPS):
        T = T + a * (u - T)
        x = quad.orthonormalise(quad.rk4(x, T, p))
    return x, T


def make_data(n_flights=None, device="cuda"):
    cfg, control = flights.load_config(), copy.deepcopy(track.load_config())
    control["pid"].update(GAINS)
    n = n_flights or cfg["data"]["flights"]
    tau = TAU[0] + (TAU[1] - TAU[0]) * torch.rand(n, 1, generator=torch.Generator().manual_seed(77), dtype=F64)
    carry = {"T": None, "tau": tau.to(device)}

    def step(x, u, p):
        x, carry["T"] = lag_step(x, u if carry["T"] is None else carry["T"], u, p, carry["tau"])
        return x

    out = flights.generate(cfg, n_flights=n, device=device, step=step, control=control)
    bad = flights.bad_flights(out["states"], out["p_ref"])
    out["true_states"] = out["states"]
    S = out["states"].to(device, F64).reshape(-1, 18)
    g, noisy = torch.Generator(device).manual_seed(78), []
    for part in S.split(500_000):
        p = quad.load_params(1, dtype=F64, device=device)
        p.noise_std = torch.tensor([NOISE], dtype=F64, device=device).expand(len(part), 4)
        noisy.append(quad.observe(part, p, generator=g).float().cpu())
    out["states"] = torch.cat(noisy).reshape(out["true_states"].shape)
    out.update(tau=tau[:, 0].float(), split=flights.split(n, cfg["data"]["split_seed"]), config=cfg)
    return out, bad


def params_of(z):
    p = quad.load_params(len(z), dtype=z.dtype, device=z.device)
    e = z[:, :5].exp()
    p.mass, p.inertia, p.thrust_coeff = p.mass * e[:, :1].squeeze(1), p.inertia * e[:, 1:4], p.thrust_coeff * e[:, 4]
    return p


def turn(R, a):
    return R @ torch.linalg.matrix_exp(quad.hat(a))


class Fit:
    """One fit family. Unknowns: start state offset (12), then 5 log scales, then the family's extras."""
    EXTRA = {"rigid": [], "rigid+push": [SD["acc"]] * 3 + [SD["spin"]] * 3, "told": [SD["tau"]] + [SD["thrust"]] * 4}

    def __init__(self, family, device):
        self.family = family
        self.sd = torch.tensor([1e3] * 12 + [SD["rigid"]] * 5 + self.EXTRA[family], dtype=F64, device=device)

    def start(self, x0, z):
        R = turn(quad.rotation(x0), z[:, 6:9])
        return quad.with_rotation(torch.cat([x0[:, :6] + z[:, :6], x0[:, 6:15], x0[:, 15:] + z[:, 9:12]], 1), R)

    def fly(self, x0, U, z):
        """States after each action of U (B, n, 4), from the fitted start: (B, n + 1, 18), and the motor state."""
        p, x = params_of(z[:, 12:17]), self.start(x0, z)
        out, T, extra = [x], None, z[:, 17:]
        if self.family == "told":
            tau, T = (0.055 * extra[:, :1].exp()).clamp(0.004, 0.2), U[:, 0] + extra[:, 1:]
        for k in range(U.shape[1]):
            if self.family == "told":
                x, T = lag_step(x, T, U[:, k], p, tau)
            elif self.family == "rigid":
                x = nets.physics_step(x, U[:, k], p)
            else:
                x = nets.physics_step(x, U[:, k], p, extra)
            out.append(x)
        return torch.stack(out, 1)

    def residual(self, X, U, z):
        Y = self.fly(X[:, 0], U, z)
        E = quad.rotation(Y.reshape(-1, 18)).transpose(1, 2) @ quad.rotation(X.reshape(-1, 18))
        att = 0.5 * torch.stack([E[:, 2, 1] - E[:, 1, 2], E[:, 0, 2] - E[:, 2, 0], E[:, 1, 0] - E[:, 0, 1]], 1)
        d = X - Y
        r = torch.cat([d[..., :3] / NOISE[0], d[..., 3:6] / NOISE[1], att.reshape(*X.shape[:2], 3) / NOISE[2], d[..., 15:] / NOISE[3]], -1)
        return torch.cat([r.flatten(1), z / self.sd], 1)

    def solve(self, X, U, iters=20):
        """Levenberg-Marquardt per window, with a forward-difference Jacobian."""
        B, D = len(X), len(self.sd)
        z, lam = torch.zeros(B, D, dtype=F64, device=X.device), torch.full((B, 1), 1e-3, dtype=F64, device=X.device)
        h = torch.tensor([1e-6] * 12 + [1e-5] * (D - 12), dtype=F64, device=X.device)
        r = self.residual(X, U, z)
        for _ in range(iters):
            zz = (z[:, None] + torch.diag(h)[None]).reshape(-1, D)
            J = self.residual(X.repeat_interleave(D, 0), U.repeat_interleave(D, 0), zz).reshape(B, D, -1)
            J = (J - r[:, None]) / h[None, :, None]
            H, g = J @ J.transpose(1, 2), (J @ r[..., None])[..., 0]
            step = torch.linalg.solve(H + torch.diag_embed(lam * H.diagonal(dim1=1, dim2=2)), g)
            new = z - step
            rn = self.residual(X, U, new)
            ok = (rn.square().sum(1) < r.square().sum(1))[:, None]           # False for a non-finite try
            z, r, lam = torch.where(ok, new, z), torch.where(ok, rn, r), torch.where(ok, lam * 0.2, lam * 10)
        return z


def windows(quick=False, device="cuda"):
    """Validation windows with 1 s of history: noisy states, true states, actions."""
    cfg = train.load_config()
    d, s = torch.load(OUT, weights_only=False), cfg["sweep"]
    pick = lambda key: pred.split_flights({**d, "states": d[key]}, "val", cfg)
    (noisy, A), (true, _) = pick("states"), pick("true_states")
    cut = lambda S: pred.eval_windows(S, A, s["starts_s"], LONG, s["horizon_steps"])
    (N, U), (X, _) = cut(noisy), cut(true)
    k = 8 if quick else 1
    return N[::k].to(device), X[::k].to(device), U[::k].to(device), s["marks_steps"]


def report(name, pred_pos, X, marks):
    e = 100 * (pred_pos.double() - X[:, LONG:, :3].double()).norm(dim=-1)
    row = [e[:, k - 1].mean().item() for k in marks]
    print(f"| {name} | " + " | ".join(f"{v:.2f}" for v in row) + " |", flush=True)
    return row


def score_fits(quick=False, chunk=125):
    N, X, U, marks = windows(quick)
    print(f"{len(N)} validation windows; mean position error (cm)\n| method | 0.5 s | 1 s | 2 s |\n| --- | --- | --- | --- |")
    rows = {"nominal": report("nominal physics", nets.rollout(nets.Nominal(10, 5, "cuda"), N[:, LONG - 10:].float(), U[:, LONG - 10:], U.shape[1] - LONG + 1)[..., :3], X, marks)}
    for back in (10, 50, LONG):
        for family in Fit.EXTRA:
            f, out = Fit(family, "cuda"), []
            for i in range(0, len(N), chunk):
                n, u = N[i:i + chunk, LONG - back:LONG].double(), U[i:i + chunk, LONG - back:].double()
                out.append(f.fly(n[:, 0], u, f.solve(n, u[:, :back - 1]))[:, back:, :3])
            rows[family, back] = report(f"{family}, {back / 100:g} s look-back", torch.cat(out), X, marks)
    return rows


def root(carry):
    """The published design trains into runs_pilot/; the longer look-backs into their own folders."""
    return f"{ROOT}/carry{carry}" if carry else ROOT


def score_models():
    N, X, U, marks = windows()
    for carry in (0, 10, 50, 100):
        for kind in ("U", "P"):
            rows = []
            for seed in range(3):
                path = train.run_dir(kind, seed, 4000, "xlong", train.load_config(), root(carry)) / "model.pt"
                if not path.exists():
                    continue
                model, info = nets.load(path, "cuda")
                H = model.history
                with torch.no_grad():
                    Y = torch.cat([nets.rollout(model.eval(), a, b, U.shape[1] - LONG + 1)[..., :3] for a, b in
                                   zip(N[:, LONG - H:].float().split(500), U[:, LONG - H:].float().split(500))])
                state = "" if info.get("stop") == "budget" else f" ({info.get('stop', 'still training')})"
                rows.append(report(f"model {kind}, {H / 100:g} s look-back{' (carried)' if carry else ''}, seed {seed}{state}", Y, X, marks))
            if len(rows) > 1:
                print(f"| model {kind}, {(carry or 10) / 100:g} s look-back, mean of {len(rows)} | "
                      + " | ".join(f"{sum(c) / len(rows):.2f}" for c in zip(*rows)) + " |", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=["data", "fits", "train", "score"])
    ap.add_argument("kind", nargs="?", choices=["U", "P"])
    ap.add_argument("--quick", action="store_true", help="fits: every 8th window")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--carry", type=int, default=0, metavar="H", help="train: read H steps once, then carry the GRU state")
    a = ap.parse_args()
    if a.what == "data":
        if OUT.exists():
            raise SystemExit(f"{OUT} exists; delete it to fly again")
        out, bad = make_data()
        print(f"{len(bad)} flights, bad: {int(bad.sum())}")
        if bad.any():
            raise SystemExit("bad flights would break the shared split; nothing written")
        torch.save(out, OUT)
    elif a.what == "train":
        train.data_config = lambda: {"data": {"out": str(OUT)}}      # train.run reads the pilot flights
        cfg = train.load_config()
        if a.carry:
            cfg["model"] |= {"history": a.carry, "carry": True}
        train.run(a.kind, a.seed, 4000, "xlong", cfg, root=root(a.carry))
    else:
        with torch.no_grad():
            score_fits(a.quick)
        if a.what == "score":
            score_models()
