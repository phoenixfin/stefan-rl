"""Stefan-Track: a non-trivial, batched variant of the quasi-steady Stefan control task.

Why a second environment?  The original ("v1") task has a fixed start (0.25), a fixed target
(0.60) and known physics, so a constant action (q = 2.225) already achieves a 100 % success rate
with a smaller final-position error than the model-aware PID baseline (see experiments/run_audit.py).
Stefan-Track removes that shortcut:

* the target s* is drawn per episode, so no single constant control works;
* the conductivity K2 of the solid phase is drawn per episode and is NOT observed, so a fixed
  feed-forward q*(s*, K2_nominal) is biased and the controller must infer or integrate it away;
* the velocity in the observation is a finite difference of the measured interface position
  (v1 computed it from the model equation, which leaks K1, K2 and rho*lambda);
* the horizon is fixed (no early termination), which lets every rollout be stepped as one batch.

Dynamics (quasi-steady-state reduction, small Stefan number):

    rho*lambda * sdot = K1 q / s - K2 |T_inf| / (L - s)

with the same numerical velocity limiter |sdot| <= 0.8 as v1 (explicit Euler with dt = 0.04 would
otherwise overshoot early in the episode; the limiter has no physical meaning and is documented
as a numerical safeguard).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Physical constants (identical to v1 except K2, which is randomised)
K1, RL, T_INF, L = 1.0, 1.2, -1.0, 1.0
K2_NOMINAL = 1.5
QMIN, QMAX = 0.3, 2.5
DT = 0.04
SDOT_CLIP = 0.8
S_LO, S_HI = 0.08, 0.92
EPS_DONE = 0.02          # success tolerance on the final position
TAIL = 20                # steps used for the settled tracking error


def qstar(s_star, k2):
    """Constant control that holds the interface at s_star when the solid conductivity is k2."""
    return k2 * abs(T_INF) * s_star / (K1 * (L - s_star))


def s_eq(q, k2):
    return K1 * q / (K1 * q + k2 * abs(T_INF))


def sdot(s, q, k2):
    return np.clip((K1 * q / s - k2 * abs(T_INF) / (L - s)) / RL, -SDOT_CLIP, SDOT_CLIP)


@dataclass(frozen=True)
class V2Config:
    n_actions: int = 17
    horizon: int = 100
    k2_low: float = 1.0
    k2_high: float = 2.0            # set both to K2_NOMINAL for the known-physics variant
    target_low: float = 0.30
    target_high: float = 0.54       # keeps q*(s*, K2) inside [0.43, 2.35] for K2 in [1, 2]
    s0_low: float = 0.20
    s0_high: float = 0.50
    min_gap: float = 0.08           # |s0 - s*| >= min_gap so that every episode needs movement
    integral_obs: bool = False      # append the (clipped) running integral of the tracking error to the observation

    @property
    def actions(self):
        return np.linspace(QMIN, QMAX, self.n_actions)

    @property
    def obs_dim(self):
        return 6 if self.integral_obs else 5


class BatchStefanV2:
    """n independent episodes stepped in lock-step.  All arrays have leading dimension n."""

    def __init__(self, n, cfg: V2Config, seed: int):
        self.n, self.cfg = n, cfg
        self.rng = np.random.default_rng(seed)
        self.actions = cfg.actions
        self.reset()

    # ------------------------------------------------------------------ episode set-up
    def reset(self):
        c, n = self.cfg, self.n
        self.k2 = self.rng.uniform(c.k2_low, c.k2_high, n)
        self.s_star = self.rng.uniform(c.target_low, c.target_high, n)
        s0 = self.rng.uniform(c.s0_low, c.s0_high, n)
        bad = np.abs(s0 - self.s_star) < c.min_gap
        while bad.any():                                    # resample start until the gap is large enough
            s0[bad] = self.rng.uniform(c.s0_low, c.s0_high, bad.sum())
            bad = np.abs(s0 - self.s_star) < c.min_gap
        self.s, self.s_prev = s0.copy(), s0.copy()
        self.q_prev = np.full(n, 0.5 * (QMIN + QMAX))
        self.ierr = np.zeros(n)
        self.t = 0
        self.traj = np.empty((c.horizon + 1, n)); self.traj[0] = self.s
        return self.obs()

    def obs(self):
        vel = np.clip((self.s - self.s_prev) / DT, -SDOT_CLIP, SDOT_CLIP)
        feats = [
            5.0 * (self.s - self.s_star),                   # scaled signed error
            4.0 * (self.s_star - 0.42),                     # target (centred)
            4.0 * (self.s - 0.5),                           # position
            np.clip(5.0 * vel, -2.0, 2.0),                  # measured velocity (finite difference)
            2.0 * (self.q_prev - 0.5 * (QMIN + QMAX)) / (QMAX - QMIN),   # own previous control
        ]
        if self.cfg.integral_obs:
            feats.append(5.0 * np.clip(self.ierr, -1.5, 1.5))   # running integral of (s* - s)
        return np.stack(feats, axis=1)

    # ------------------------------------------------------------------ dynamics
    def step(self, a_idx):
        q = self.actions[a_idx]
        prev = self.s.copy()
        s_new = np.clip(self.s + DT * sdot(self.s, q, self.k2), S_LO, S_HI)
        err = np.abs(s_new - self.s_star)
        r = np.sign(self.s_star - prev) * (s_new - prev) * 8.0 - 3.0 * err - 0.05 * (q / QMAX) ** 2
        r += np.where(err < EPS_DONE, 10.0, np.where(err < 0.10, 2.0, 0.0))
        r -= np.where((s_new <= S_LO + 0.01) | (s_new >= S_HI - 0.01), 10.0, 0.0)
        self.s_prev, self.s, self.q_prev = prev, s_new, q
        self.ierr = np.clip(self.ierr + (self.s_star - s_new) * DT, -1.5, 1.5)
        self.t += 1
        self.traj[self.t] = s_new
        return self.obs(), r, self.t >= self.cfg.horizon

    # ------------------------------------------------------------------ metrics
    def metrics(self):
        """Success = final position within EPS_DONE of the target; tail error = mean |s - s*| over the last TAIL steps."""
        final_err = np.abs(self.traj[-1] - self.s_star)
        tail_err = np.abs(self.traj[-TAIL:] - self.s_star).mean(axis=0)
        return dict(success=(final_err < EPS_DONE).astype(float), final_err=final_err, tail_err=tail_err)


def rollout(env: BatchStefanV2, policy):
    """Run a full episode batch.  policy(obs) -> action indices.  Returns dict of [T, n, ...] arrays."""
    obs = env.reset()
    T = env.cfg.horizon
    O = np.empty((T, env.n, env.cfg.obs_dim)); A = np.empty((T, env.n), dtype=np.int64); R = np.empty((T, env.n))
    for t in range(T):
        a = policy(obs)
        O[t], A[t] = obs, a
        obs, R[t], _ = env.step(a)
    return dict(obs=O, act=A, rew=R, **env.metrics())
