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
(4) Weights, softmax per flight with temperature lambda:
        w_k = exp(-(S_k - min S) / lambda) / sum_k' exp(-(S_k' - min S) / lambda)
    Subtracting min S changes no weight; it only stops exp() underflowing.
(5) New plan: U = sum_k w_k V_k. This is a weighted mean of clamped samples, so it
    is inside [0, max_thrust] too. Apply U_0 for 50 ms. Then shift U one step
    forward for the next decision (warm start), repeating its last action.
"""
import torch

from control import pid
from sim import quad


def physics_model(p, dt):
    """f(x, u) -> state after dt: one RK4 step of the simulator's equations, then the R projection."""
    raise NotImplementedError


class MPPI:
    def __init__(self, batch, cfg, device="cpu", dtype=torch.float32, model=None):
        raise NotImplementedError

    def __call__(self, x, t, ref):
        """Motor thrusts (B, 4) for state x (B, 18) at time t (s). ref(t_tensor) gives p, v, a of shape (B, T, 3)."""
        raise NotImplementedError
