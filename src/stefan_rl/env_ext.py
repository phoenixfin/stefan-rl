"""Extended Stefan-Track plants: the full two-phase PDE, and stress-test regimes (noise, delay, rate limit, K2 step).

BatchStefanV3 with its default configuration reproduces env_v2.BatchStefanV2 bit for bit (tested in
experiments/check_ext_regression.py).  Options (all off by default):

    plant         'qss'        explicit Euler + velocity limiter, as in env_v2
                  'qss_exact'  the same ODE integrated accurately (RK4, 10 sub-steps), no velocity limiter
                  'pde'        two-phase Stefan PDE (pde_stefan.TwoPhaseStefan) at Stefan number `ste`
    noise_sd      Gaussian noise on the measured interface position (controllers and agents see y = s + noise;
                  the reward and the success metric use the true s)
    delay         the control applied at step t is the one commanded at step t - delay (initial queue: mid-range)
    rate_limit    the applied wall temperature may change by at most this amount per step
    k2_step       unobserved step change of the solid conductivity at a random time in [k2_step_t_low, k2_step_t_high),
                  by a relative amount drawn from U(-k2_step, +k2_step)
    queue_obs     append the pending (not yet applied) commands to the observation (state augmentation for delay)
    integral_obs  (inherited) append the running integral of the measured tracking error
Episode draws (K2, target, start) use the same stream as env_v2, so the same seed gives the same episodes in every
regime; noise and the K2 step use separate streams.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .env_v2 import (DT, K1, L, QMAX, QMIN, RL, EPS_DONE, S_HI, S_LO, SDOT_CLIP, T_INF, BatchStefanV2, V2Config, sdot)
from .pde_stefan import TwoPhaseStefan

MID = 0.5 * (QMIN + QMAX)


@dataclass(frozen=True)
class V3Config(V2Config):
    plant: str = "qss"
    ste: float = 0.1
    pde_N: int = 20
    pde_substeps: int = 40
    noise_sd: float = 0.0
    delay: int = 0
    rate_limit: float = 0.0
    k2_step: float = 0.0
    k2_step_t_low: int = 30
    k2_step_t_high: int = 70
    queue_obs: bool = False

    @property
    def obs_dim(self):
        return 5 + int(self.integral_obs) + (self.delay if (self.queue_obs and self.delay > 0) else 0)


def _qss_exact_step(s, q, k2, dt=DT, sub=10):
    h = dt / sub
    f = lambda x: (K1 * q / x - k2 * abs(T_INF) / (L - x)) / RL
    for _ in range(sub):
        a = f(s); b = f(s + 0.5 * h * a); c = f(s + 0.5 * h * b); d = f(s + h * c)
        s = np.clip(s + h * (a + 2 * b + 2 * c + d) / 6.0, 1e-3, 1 - 1e-3)
    return s


class BatchStefanV3(BatchStefanV2):
    def __init__(self, n, cfg: V3Config, seed: int):
        self.nrng = np.random.default_rng(seed + 99_991)
        self.drng = np.random.default_rng(seed + 77_777)
        super().__init__(n, cfg, seed)

    # ------------------------------------------------------------------ set-up (episode draws identical to env_v2)
    def reset(self):
        c, n = self.cfg, self.n
        self.k2 = self.rng.uniform(c.k2_low, c.k2_high, n)
        self.s_star = self.rng.uniform(c.target_low, c.target_high, n)
        s0 = self.rng.uniform(c.s0_low, c.s0_high, n)
        bad = np.abs(s0 - self.s_star) < c.min_gap
        while bad.any():
            s0[bad] = self.rng.uniform(c.s0_low, c.s0_high, bad.sum())
            bad = np.abs(s0 - self.s_star) < c.min_gap
        self.s, self.s_prev = s0.copy(), s0.copy()
        self.q_prev = np.full(n, MID)
        self.ierr = np.zeros(n)
        self.t = 0
        self.traj = np.empty((c.horizon + 1, n)); self.traj[0] = self.s
        # --- extras
        self.y = self.s + c.noise_sd * self.nrng.standard_normal(n) if c.noise_sd > 0 else self.s.copy()
        self.y_prev = self.y.copy()
        self.q_app = np.full(n, MID)
        self.limited = np.zeros(n, dtype=bool)
        self.queue = np.full((n, c.delay), MID) if c.delay > 0 else None
        if c.k2_step > 0:
            self.dk = self.drng.uniform(-c.k2_step, c.k2_step, n)
            self.t_d = self.drng.integers(c.k2_step_t_low, c.k2_step_t_high, n)
        self.pde = (TwoPhaseStefan(self.s.copy(), self.k2, c.ste, N=c.pde_N, substeps=c.pde_substeps, q0=MID)
                    if c.plant == "pde" else None)
        return self.obs()

    def obs(self):
        c = self.cfg
        vel = np.clip((self.y - self.y_prev) / DT, -SDOT_CLIP, SDOT_CLIP)
        feats = [
            5.0 * (self.y - self.s_star),
            4.0 * (self.s_star - 0.42),
            4.0 * (self.y - 0.5),
            np.clip(5.0 * vel, -2.0, 2.0),
            2.0 * (self.q_prev - MID) / (QMAX - QMIN),
        ]
        if c.integral_obs:
            feats.append(5.0 * np.clip(self.ierr, -1.5, 1.5))
        if c.queue_obs and c.delay > 0:
            for k in range(c.delay):
                feats.append(2.0 * (self.queue[:, k] - MID) / (QMAX - QMIN))
        return np.stack(feats, axis=1)

    # ------------------------------------------------------------------ dynamics
    def step(self, a_idx):
        c = self.cfg
        q_cmd = self.actions[a_idx]
        if c.delay > 0:
            q_in = self.queue[:, 0].copy()
            self.queue = np.concatenate([self.queue[:, 1:], q_cmd[:, None]], axis=1)
        else:
            q_in = q_cmd
        if c.rate_limit > 0:
            q = np.clip(q_in, self.q_app - c.rate_limit, self.q_app + c.rate_limit)
        else:
            q = q_in
        self.limited = np.abs(q - q_in) > 1e-12
        self.q_app = q
        k2 = self.k2
        if c.k2_step > 0:
            k2 = self.k2 * (1.0 + np.where(self.t >= self.t_d, self.dk, 0.0))
        prev = self.s.copy()
        if c.plant == "qss":
            s_new = np.clip(self.s + DT * sdot(self.s, q, k2), S_LO, S_HI)
        elif c.plant == "qss_exact":
            s_new = np.clip(_qss_exact_step(self.s, q, k2), S_LO, S_HI)
        elif c.plant == "pde":
            self.pde.k2 = np.broadcast_to(k2, (self.n,)).copy()
            s_new = self.pde.advance(q)
        else:
            raise ValueError(c.plant)
        err = np.abs(s_new - self.s_star)
        r = np.sign(self.s_star - prev) * (s_new - prev) * 8.0 - 3.0 * err - 0.05 * (q / QMAX) ** 2
        r += np.where(err < EPS_DONE, 10.0, np.where(err < 0.10, 2.0, 0.0))
        r -= np.where((s_new <= S_LO + 0.01) | (s_new >= S_HI - 0.01), 10.0, 0.0)
        self.s_prev, self.s, self.q_prev = prev, s_new, q_cmd
        self.y_prev = self.y
        self.y = s_new + c.noise_sd * self.nrng.standard_normal(self.n) if c.noise_sd > 0 else s_new
        self.ierr = np.clip(self.ierr + (self.s_star - self.y) * DT, -1.5, 1.5)
        self.t += 1
        self.traj[self.t] = s_new
        return self.obs(), r, self.t >= c.horizon
