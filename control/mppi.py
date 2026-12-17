"""Model predictive path integral control, MPPI (PLAN.md Step 1.3).

Settings in configs/control.toml [mppi]. Batched: x is (B, 18), u is (B, 4), and the
B x K rollouts run as one batch of the model.

Model. physics_model(p, dt) gives x_next = orthonormalise(rk4(x, u, p, dt)), with the
nominal Params of configs/quad.toml. These are sim/quad.py's own functions, so the
equations are exactly the simulator's. The time step is NOT the plant's: the model
takes one RK4 step of dt = 50 ms, where the plant takes 25 RK4 steps of 2 ms in
those 50 ms. Any callable f(x, u) -> x_next can be passed instead (Step 1.8 passes
learned models).

Timing. A decision is made every decide_every = 5 control steps (every 50 ms, 20 Hz).
Its first action is held for those 50 ms, so the model step matches the hold exactly.

One decision, for each flight:
(1) Sample K action sequences around the current plan U (H steps x 4 motor thrusts):
        V_k = clamp(U + mixer(eps_k), 0, max_thrust),   eps_k ~ N(0, diag(noise^2)) per step
    eps is drawn on (collective thrust, roll, pitch and yaw torque) and turned into
    motor thrusts by the PID's mixer, pid.mix. That mapping is linear. Noise drawn
    independently per motor would mostly shake the attitude.
(2) Roll every V_k out through the model from the current state x:
        x_(j+1) = f(x_j, V_k,j),   j = 0 .. H-1
(3) Cost of each rollout, summed over its H steps, against the reference at t + (j+1) dt:
        S_k = sum_j  q_pos |p - p_ref|^2 + q_vel |v - v_ref|^2 + q_rate |w|^2 + q_yaw (r_x . e_y)^2
    r_x . e_y is the y component of the body x axis, which is sin(yaw) when level.
    Position and velocity do not depend on yaw, so this term stops yaw drifting.
(4) Weights, softmax per flight, with the temperature scaled by that flight's cost spread:
        lambda  = lambda_rel (median S - min S)
        w_k     = exp(-(S_k - min S) / lambda) / sum_k' exp(-(S_k' - min S) / lambda)
    Subtracting min S changes no weight; it only stops exp() underflowing.
    Why scale lambda: cost gaps grow with the square of the tracking error. A fixed
    lambda small enough to track to 2 cm put all the weight on one sample (effective
    sample size 1) once the error passed about 10 cm. The plan then became as noisy
    as one sample, and 2 of 10 circle flights ran away (one to 1.2 m RMS). Divided by
    the spread, the softmax keeps a similar share of samples at any error size. The
    median, unlike the max or mean, ignores the few rollouts that tumble.
(5) New plan: U = sum_k w_k V_k. This is a weighted mean of clamped samples, so it
    is inside [0, max_thrust] too. Apply U_0 for 50 ms. Then shift U one step
    forward for the next decision (warm start), repeating its last action.
"""
import torch

from control import pid
from sim import quad


def physics_model(p, dt):
    """f(x, u) -> state after dt: one RK4 step of the simulator's equations, then the R projection."""
    return lambda x, u: quad.orthonormalise(quad.rk4(x, u, p, dt))


class MPPI:
    def __init__(self, batch, cfg, device="cpu", dtype=torch.float32, model=None):
        c = cfg["mppi"]
        self.B, self.K, self.H, self.every = batch, c["samples"], c["horizon"], c["decide_every"]
        self.c = c
        kw = dict(dtype=dtype, device=device)
        nominal = quad.load_params(1, **kw)                          # never the plant's parameters
        self.max_thrust = nominal.max_thrust
        self.model = model or physics_model(quad.load_params(batch * self.K, **kw), c["dt"])
        self.U = ((nominal.mass + nominal.payload) * quad.G / 4).expand(batch, self.H, 4).clone()  # hover
        # Row i: the four motor thrusts of a one-sigma push on channel i of (F, tau_x, tau_y, tau_z).
        eye = torch.eye(4, **kw)
        self.noise = torch.tensor(c["noise"], **kw)[:, None] * pid.mix(eye[:, 0], eye[:, 1:], nominal)
        self.gen = torch.Generator(device).manual_seed(c["seed"])
        self.horizon_times = torch.arange(1, self.H + 1, dtype=torch.float64) * c["dt"]
        self.calls, self.u, self.ess = 0, None, None

    def __call__(self, x, t, ref):
        """Motor thrusts (B, 4) for state x (B, 18) at time t (s). ref(t_tensor) gives p, v, a of shape (B, T, 3)."""
        if self.calls % self.every == 0:
            self.u = self.decide(x.to(self.U), t, ref)
        self.calls += 1
        return self.u

    def decide(self, x, t, ref):
        B, K, H, c = self.B, self.K, self.H, self.c
        # (1) samples, clamped to the motors' limits
        eps = torch.randn(B, K, H, 4, generator=self.gen, dtype=x.dtype, device=x.device) @ self.noise
        V = torch.minimum((self.U[:, None] + eps).clamp(min=0), self.max_thrust)
        # (2) and (3) roll out and add up the cost
        p_ref, v_ref, _ = (r.to(x)[:, None] for r in ref(t + self.horizon_times))   # (B, 1, H, 3)
        xs, S = x.repeat_interleave(K, 0), 0
        for j in range(H):
            xs = self.model(xs, V[:, :, j].reshape(B * K, 4))
            s = xs.view(B, K, 18)
            S = S + (c["q_pos"] * (s[..., 0:3] - p_ref[:, :, j]).pow(2).sum(-1)
                     + c["q_vel"] * (s[..., 3:6] - v_ref[:, :, j]).pow(2).sum(-1)
                     + c["q_rate"] * s[..., 15:18].pow(2).sum(-1)
                     + c["q_yaw"] * s[..., 7].pow(2))
        # (4) weights per flight, (5) weighted mean, then shift the plan one step
        S_min = S.min(1, keepdim=True).values
        lam = c["temperature"] * (S.median(1, keepdim=True).values - S_min)
        w = torch.softmax(-(S - S_min) / lam, dim=1)                     # (B, K)
        self.ess = 1 / w.pow(2).sum(1)                                   # effective sample size, for tuning
        U = (w[..., None, None] * V).sum(1)
        self.U = torch.cat([U[:, 1:], U[:, -1:]], 1)
        return U[:, 0]


if __name__ == "__main__":
    # Timing evidence for PLAN.md Step 1.3, not a test: median wall time of one MPPI
    # decision (K samples x H model steps, cost, weights), float32, hover reference.
    # Run from the repo root: .venv/Scripts/python.exe -m control.mppi
    import time

    from control import track

    cfg = track.load_config()
    c = cfg["mppi"]
    print(f"torch {torch.__version__}, CPU threads {torch.get_num_threads()}"
          + (f", GPU {torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else ""))
    print(f"K = {c['samples']} samples, H = {c['horizon']} steps of {c['dt'] * 1e3:.0f} ms, one decision per {c['decide_every'] * 10} ms")
    print("| device | flights B | rollouts B x K | ms per decision |")
    print("| --- | --- | --- | --- |")
    for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
        sync = torch.cuda.synchronize if device == "cuda" else (lambda: None)
        for B in (1, 20):
            ctrl = MPPI(B, cfg, device=device)
            ref = lambda t: track.references(["hover"] * B, t, cfg)
            x = torch.zeros(B, 18)
            x[:, [6, 10, 14]] = 1.0
            x[:, 2] = 1.0
            times = []
            with torch.inference_mode():
                for i in range(30):  # the first 5 are warm-up
                    sync()
                    t0 = time.perf_counter()
                    ctrl.decide(x.to(device), 0.0, ref)
                    sync()
                    if i >= 5:
                        times.append(time.perf_counter() - t0)
            ms = sorted(times)[len(times) // 2] * 1e3
            print(f"| {device} | {B} | {B * c['samples']:,} | {ms:.1f} |")
