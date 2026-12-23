"""Learned dynamics models (PLAN.md Steps 1.5 and 1.6) and the pieces they share.

Time step. One model step is one 10 ms control step of data/flights.pt (100 Hz). So the
10-step history is 0.1 s, the 50-step training rollout is 0.5 s, and Step 1.7's 2 s is
200 steps. SkyJEPA steps at 20 Hz: its 10-step history is 0.5 s and it trains on 20-step
(1 s) unrolls (notes/target.md, item 5). The plan's step counts are kept, so our history
covers 5 times less time.

State x (18) and action u (4) are as in sim/quad.py: p, v, R stored column by column, w;
the four motor thrusts in N (after the clamp).

(1) Normaliser. For each of three feature sets, a mean mu and a standard deviation sigma per
    feature, over every time step of the training flights the run uses (the first n of the
    shuffled train list), and of no other flight:
        state x (18), action u (4), one-step change dx_t = x_(t+1) - x_t (18).
    z_hat = (z - mu) / sigma. sigma is floored at 1e-6 so a constant feature cannot divide by 0.
    The normaliser is stored in the model as buffers, so it is saved with every checkpoint.

(2) Model U, one step. It reads the last H = 10 states and actions, i = t-9 .. t:
        s_i = [ (x_i - mu_x) / sigma_x ,  (u_i - mu_u) / sigma_u ]        (22 numbers)
    A one-layer GRU of width h runs over s_(t-9) .. s_t from a zero hidden state:
        r_i = sigmoid(W_r s_i + U_r g_(i-1) + b_r)                 reset gate
        z_i = sigmoid(W_z s_i + U_z g_(i-1) + b_z)                 update gate
        n_i = tanh(W_n s_i + b_n + r_i * (U_n g_(i-1) + b_n'))     candidate
        g_i = (1 - z_i) * n_i + z_i * g_(i-1)
    A linear head maps the last hidden state to the normalised change, which is then
    un-normalised and added to the current state:
        dx_hat = mu_dx + sigma_dx * (W_o g_t + b_o),     x_hat_(t+1) = x_t + dx_hat
    Parameters: GRU 3 h (22 + h + 2), head 18 h + 18. With h = 96: 34,560 + 1,746 = 36,306.
    No physics and no projection of R: U predicts the nine numbers of R freely.

(3) Rollout (open loop). The window W_0 holds the true x_(t-9) .. x_t. For k = 1 .. K:
        x_hat_(t+k) = f(W_(k-1), u_(t+k-10) .. u_(t+k-1))
        W_k = W_(k-1) without its oldest state, with x_hat_(t+k) appended.
    The actions come from the data; the states after x_t are the model's own predictions.
    No true state after x_t is ever read. So u_j first changes x_hat_(j+1).

(3b) Carried state (models built with carry=True; an option added on 23 December 2026). The GRU reads the
    H true states and actions once, then takes one step per prediction, on its own newest prediction and
    the next action. The history grows instead of sliding, so nothing measured is forgotten, and a
    long H costs one longer read rather than H GRU steps per prediction. Same parameters as (2) and (6).

(4) Training loss, for a window of true states x_(t-9) .. x_(t+K) (K = 50):
        L = sum_(k=1..K) (1/18) sum_d ((x_hat_(t+k),d - x_(t+k),d) / sigma_x,d)^2
    averaged over the windows of a batch. sigma_x is the train state std of (1), so the
    18 numbers count in units of their own spread in the data.

(5) Rotation error, as an angle. Q = R_true^T R_pred is the rotation that takes the true
    attitude to the predicted one, and its angle theta is the error:
        cos(theta) = (trace Q - 1) / 2
        sin(theta) = |q| / 2,   q = (Q_32 - Q_23, Q_13 - Q_31, Q_21 - Q_12)
        theta = atan2(sin, cos), in [0, pi], computed in float64.
    Why the sine line: for a rotation by theta about a unit axis a (Rodrigues),
    Q - Q^T = 2 sin(theta) [a]x, and q is the vector of that skew matrix, 2 sin(theta) a. atan2 is used rather than acos((trace Q - 1) / 2) alone because acos loses
    precision near 0: in float32 a 1e-3 rad error comes out about 6% wrong.
    Metric only: model U's 9 numbers need not form a rotation, so R_pred is first replaced by
    the nearest rotation (the polar factor): R_pred = U S V^T -> U diag(1, 1, det(U V^T)) V^T.
    U itself is never projected. (Model P projects R inside its own step, equation 6.)

(6) Model P, one step (PLAN.md Step 1.6). The rigid-body equations of sim/quad.py, with the
    NOMINAL parameters of configs/quad.toml (sim.quad.load_params), do most of the work. P never
    sees the per-flight parameters stored in data/flights.pt. A network adds only what the
    nominal equations miss, as two accelerations:
        r = mu_r + sigma_r * (W_o g_t + b_o) = (a_r, alpha_r)            (6 numbers)
    a_r (m/s^2, inertial frame) is added to dv/dt and alpha_r (rad/s^2, body frame) to dw/dt:
        f(x) = quad.deriv(x, u_t, nominal) + (0, a_r, 0, alpha_r)
    g_t is the same GRU over the same normalised 10-step history as U (equation 2), so P reads
    exactly what U reads. u_t and r are held over the 10 ms step. The step integrates f with
    `substeps` classical RK4 steps of h = 10 ms / substeps, each followed by sim.quad's
    projection of R (one Bjorck step, R <- R (3 I - R^T R) / 2):
        k1 = f(x), k2 = f(x + h/2 k1), k3 = f(x + h/2 k2), k4 = f(x + h k3)
        x <- orthonormalise(x + h/6 (k1 + 2 k2 + 2 k3 + k4))
    With r = 0 and substeps = 1 this is exactly quad.orthonormalise(quad.rk4(x, u, nominal, 0.01)),
    the model MPPI uses, at a 10 ms step. With substeps = 5 it is exactly quad.step, the
    simulator's own 5 x 2 ms. configs/train.toml [model] sets substeps (and says why).
    Parameters: GRU 3 h (22 + h + 2) + head 6 h + 6. With h = 96: 34,560 + 582 = 35,142.

(1b) Residual scale, for P's head: the one-step miss of the nominal equations on the same
    training flights, as an acceleration. For every 10th step t of each flight,
        e_t = (x_(t+1) - nominal_step(x_t, u_t)) / 0.01 s,   r_t = (e_t[3:6], e_t[15:18])
    and mu_r, sigma_r are the mean and std of r_t per number. So the head's output counts in
    units of the typical miss. Every 10th step keeps the cost down (400,000 steps for 4,000 flights).
"""
import dataclasses

import torch
from torch import nn

from sim import quad


NORM_KEYS = ("x_mean", "x_std", "u_mean", "u_std", "dx_mean", "dx_std")
RES_KEYS = ("res_mean", "res_std")
DT = quad.DT * quad.SUBSTEPS      # 10 ms, one model step


def physics_step(x, u, p, res=None, substeps=1):
    """Equation (6): the state after one 10 ms step of quad.deriv with parameters p, plus the
    residual accelerations res (B, 6) if given, in `substeps` RK4 steps each followed by the R projection."""
    if res is None:
        f = lambda x: quad.deriv(x, u, p)
    else:
        z = res.new_zeros(len(res), 3)
        extra = torch.cat([z, res[:, :3], res.new_zeros(len(res), 9), res[:, 3:]], 1)   # into dv/dt and dw/dt
        f = lambda x: quad.deriv(x, u, p) + extra
    h = DT / substeps
    for _ in range(substeps):
        k1 = f(x)
        k2 = f(x + h / 2 * k1)
        k3 = f(x + h / 2 * k2)
        k4 = f(x + h * k3)
        x = quad.orthonormalise(x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4))
    return x


def fit_normaliser(states, actions, flights, substeps=1):
    """Equations (1) and (1b) over the given flights only. Returns a dict of tensors
    x_mean, x_std (18), u_mean, u_std (4), dx_mean, dx_std (18), res_mean, res_std (6)."""
    S, A = states[flights], actions[flights]
    norm = {}
    for key, z in (("x", S), ("u", A), ("dx", S[:, 1:] - S[:, :-1])):
        z = z.flatten(0, 1).double()          # float64 sums over millions of steps
        norm[key + "_mean"] = z.mean(0).float()
        norm[key + "_std"] = z.std(0).clamp(min=1e-6).float()
    t = torch.arange(0, S.shape[1] - 1, 10)   # (1b) every 10th step
    x, u, x1 = (z.flatten(0, 1).double() for z in (S[:, t], A[:, t], S[:, t + 1]))
    e = (x1 - physics_step(x, u, quad.load_params(1, dtype=torch.float64), substeps=substeps)) / DT
    r = torch.cat([e[:, 3:6], e[:, 15:18]], 1)
    norm["res_mean"], norm["res_std"] = r.mean(0).float(), r.std(0).clamp(min=1e-6).float()
    return norm


def inputs(model, xs, us):
    """The GRU's normalised inputs (B, n, 22)."""
    return torch.cat([(xs - model.x_mean) / model.x_std, (us - model.u_mean) / model.u_std], -1)


def encode(model, xs, us):
    """Equation (2)'s GRU over the normalised history: the last hidden state g_t (B, hidden)."""
    return model.gru(inputs(model, xs, us))[0][:, -1]


class ModelU(nn.Module):
    """Equation (2). norm is fit_normaliser()'s dict; hidden is the GRU width. carry: equation (3b)."""

    kind = "U"

    def __init__(self, norm, hidden, history=10, carry=False):
        super().__init__()
        self.hidden, self.history, self.carry = hidden, history, carry
        self.extra = {"carry": True} if carry else {}
        for key in NORM_KEYS:
            self.register_buffer(key, norm[key].detach().clone().float())
        self.gru = nn.GRU(18 + 4, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 18)

    def step(self, xs, us):
        """xs (B, history, 18) and us (B, history, 4), oldest first -> x_next (B, 18)."""
        return self.predict(xs[:, -1], us[:, -1], encode(self, xs, us))

    def predict(self, x, u, g):
        """x_next from the newest state, the newest action and the GRU state g (B, hidden)."""
        return x + self.dx_mean + self.dx_std * self.head(g)


class ModelP(nn.Module):
    """Equation (6). Same inputs and GRU as ModelU; a 6-number head for the residual accelerations."""

    kind = "P"

    def __init__(self, norm, hidden, history=10, substeps=1, carry=False):
        super().__init__()
        self.hidden, self.history, self.substeps, self.carry = hidden, history, substeps, carry
        self.extra = {"substeps": substeps, **({"carry": True} if carry else {})}
        for key in NORM_KEYS + RES_KEYS:
            self.register_buffer(key, norm[key].detach().clone().float())
        nominal = quad.load_params(1)            # configs/quad.toml, kept with the checkpoint
        self.fields = [f.name for f in dataclasses.fields(quad.Params)]
        for name in self.fields:
            self.register_buffer("nominal_" + name, getattr(nominal, name))
        self.gru = nn.GRU(18 + 4, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 6)

    def step(self, xs, us):
        """xs (B, history, 18) and us (B, history, 4), oldest first -> x_next (B, 18)."""
        return self.predict(xs[:, -1], us[:, -1], encode(self, xs, us))

    def predict(self, x, u, g):
        """x_next from the newest state, the newest action and the GRU state g (B, hidden)."""
        r = self.res_mean + self.res_std * self.head(g)
        p = quad.Params(**{name: getattr(self, "nominal_" + name) for name in self.fields})
        return physics_step(x, u, p, r, self.substeps)


class Nominal:
    """The nominal equations alone, no learning: equation (6) with r = 0, the baseline of Step 1.7."""

    kind = "nominal"

    def __init__(self, history=10, substeps=1, device="cpu"):
        self.history, self.substeps, self.p = history, substeps, quad.load_params(1, device=device)

    def step(self, xs, us):
        return physics_step(xs[:, -1], us[:, -1], self.p, substeps=self.substeps)

    def eval(self):
        return self


MODELS = {"U": ModelU, "P": ModelP}


def rollout(model, states, actions, steps):
    """Equation (3). Reads only states[:, :history] (B, >= history, 18) and actions (B, >= history - 1 + steps, 4).
    Returns the predicted states (B, steps, 18): x_hat_(t+1) .. x_hat_(t+steps)."""
    H = model.history
    if getattr(model, "carry", False):          # (3b)
        x, z, h, preds = states[:, H - 1], inputs(model, states[:, :H], actions[:, :H]), None, []
        for k in range(steps):
            out, h = model.gru(z, h)
            x = model.predict(x, actions[:, H - 1 + k], out[:, -1])
            preds.append(x)
            z = inputs(model, x[:, None], actions[:, H + k:H + k + 1]) if k + 1 < steps else None
        return torch.stack(preds, 1)
    xs, preds = states[:, :H], []
    for k in range(steps):
        x = model.step(xs, actions[:, k:k + H])     # u_(t+k-9) .. u_(t+k)
        preds.append(x)
        xs = torch.cat([xs[:, 1:], x[:, None]], 1)  # drop the oldest state, append the prediction
    return torch.stack(preds, 1)


def rollout_loss(model, states, actions):
    """Equation (4) for windows states (B, history + K, 18), actions (B, history + K - 1, 4).
    Returns (loss, predictions (B, K, 18)). This is what training and validation call."""
    H = model.history
    pred = rollout(model, states, actions, states.shape[1] - H)
    err = (pred - states[:, H:]) / model.x_std
    return err.pow(2).mean(-1).sum(-1).mean(), pred


def rotation_angle(R_true, R_pred):
    """Equation (5): angle in rad (float64) between rotations (..., 3, 3). R_pred is projected for the metric only.
    A non-finite R_pred (a blown-up rollout) gives NaN, so callers can count those apart."""
    R_true, R_pred = R_true.double(), R_pred.double()
    bad = ~torch.isfinite(R_pred).all(-1).all(-1)
    R_pred = torch.where(bad[..., None, None], torch.eye(3, dtype=R_pred.dtype, device=R_pred.device), R_pred)
    U, _, Vh = torch.linalg.svd(R_pred)
    d = torch.linalg.det(U @ Vh)                     # -1 when the nearest orthogonal matrix is a reflection
    R_pred = (U * torch.stack([torch.ones_like(d), torch.ones_like(d), d], -1)[..., None, :]) @ Vh
    Q = R_true.transpose(-1, -2) @ R_pred
    q = torch.stack([Q[..., 2, 1] - Q[..., 1, 2], Q[..., 0, 2] - Q[..., 2, 0], Q[..., 1, 0] - Q[..., 0, 1]], -1)
    angle = torch.atan2(q.norm(dim=-1) / 2, (Q.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2)
    return angle.masked_fill(bad, float("nan"))


def rotations(x):
    """R (..., 3, 3) from states (..., 18), via sim.quad.rotation."""
    return quad.rotation(x.reshape(-1, 18)).reshape(*x.shape[:-1], 3, 3)


def save(model, path, info=None):
    """Checkpoint: kind, constructor settings, state dict (with the normaliser) and info."""
    torch.save({"kind": model.kind, "hidden": model.hidden, "history": model.history,
                "extra": getattr(model, "extra", {}), "state_dict": model.state_dict(), "info": info or {}}, path)


def load(path, device="cpu"):
    """Rebuild the model a checkpoint holds. Returns (model, info)."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    sd = ckpt["state_dict"]
    norm = {k: sd[k] for k in NORM_KEYS + RES_KEYS if k in sd}
    model = MODELS[ckpt["kind"]](norm, ckpt["hidden"], ckpt["history"], **ckpt.get("extra", {}))
    model.load_state_dict(sd)
    return model.to(device), ckpt["info"]
