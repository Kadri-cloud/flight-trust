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
    The model itself is never projected.
"""
import torch
from torch import nn

from sim import quad


NORM_KEYS = ("x_mean", "x_std", "u_mean", "u_std", "dx_mean", "dx_std")


def fit_normaliser(states, actions, flights):
    """Equation (1) over the given flights only. Returns a dict of tensors
    x_mean, x_std (18), u_mean, u_std (4), dx_mean, dx_std (18)."""
    S, A = states[flights], actions[flights]
    norm = {}
    for key, z in (("x", S), ("u", A), ("dx", S[:, 1:] - S[:, :-1])):
        z = z.flatten(0, 1).double()          # float64 sums over millions of steps
        norm[key + "_mean"] = z.mean(0).float()
        norm[key + "_std"] = z.std(0).clamp(min=1e-6).float()
    return norm


class ModelU(nn.Module):
    """Equation (2). norm is fit_normaliser()'s dict; hidden is the GRU width."""

    kind = "U"

    def __init__(self, norm, hidden, history=10):
        super().__init__()
        self.hidden, self.history = hidden, history
        for key in NORM_KEYS:
            self.register_buffer(key, norm[key].detach().clone().float())
        self.gru = nn.GRU(18 + 4, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 18)

    def step(self, xs, us):
        """xs (B, history, 18) and us (B, history, 4), oldest first -> x_next (B, 18)."""
        s = torch.cat([(xs - self.x_mean) / self.x_std, (us - self.u_mean) / self.u_std], -1)
        g = self.gru(s)[0][:, -1]
        return xs[:, -1] + self.dx_mean + self.dx_std * self.head(g)


MODELS = {"U": ModelU}


def rollout(model, states, actions, steps):
    """Equation (3). Reads only states[:, :history] (B, >= history, 18) and actions (B, >= history - 1 + steps, 4).
    Returns the predicted states (B, steps, 18): x_hat_(t+1) .. x_hat_(t+steps)."""
    H = model.history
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
                "state_dict": model.state_dict(), "info": info or {}}, path)


def load(path, device="cpu"):
    """Rebuild the model a checkpoint holds. Returns (model, info)."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    sd = ckpt["state_dict"]
    model = MODELS[ckpt["kind"]]({k: sd[k] for k in NORM_KEYS}, ckpt["hidden"], ckpt["history"])
    model.load_state_dict(sd)
    return model.to(device), ckpt["info"]
