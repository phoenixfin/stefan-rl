"""Classical reference controllers for Stefan-Track (all vectorised over the episode batch).

Fairness rule: every controller that has free gains is tuned on *tuning* episodes (seeds disjoint
from the evaluation seeds) by grid search on the same objective (mean settled tracking error),
so that the learned policies are compared with well-tuned, not hand-picked, baselines.
"""
from __future__ import annotations

import itertools

import numpy as np

from .env_v2 import (DT, K2_NOMINAL, QMAX, QMIN, V2Config, BatchStefanV2, qstar)


def quantise(q, actions):
    """Nearest admissible control level."""
    return np.abs(q[:, None] - actions[None, :]).argmin(axis=1)


class Constant:
    name = "constant (mid)"

    def __init__(self, cfg: V2Config, idx=None):
        self.idx = cfg.n_actions // 2 if idx is None else idx

    def reset(self, env): pass

    def __call__(self, env, obs): return np.full(env.n, self.idx)


class BangBang:
    name = "bang-bang"

    def reset(self, env): pass

    def __call__(self, env, obs): return np.where(env.s < env.s_star, env.cfg.n_actions - 1, 0)


class PID:
    """q = q_ff + Kp e + Ki int(e) + Kd de/dt, quantised to the action grid.

    feedforward = 'none'    -> q_ff = mid-range constant (model-free PI/PID)
                  'nominal' -> q_ff = q*(s*, K2_NOMINAL)   (model-aware, but with a wrong K2)
                  'oracle'  -> q_ff = q*(s*, K2_true)      (knows the hidden parameter)
    """

    def __init__(self, kp, ki, kd=0.0, feedforward="none"):
        self.kp, self.ki, self.kd, self.ff = kp, ki, kd, feedforward
        self.name = f"PID[{feedforward}]" if kd else f"PI[{feedforward}]"

    def reset(self, env):
        self.integral = np.zeros(env.n)
        self.prev_e = env.s_star - env.s

    def __call__(self, env, obs):
        e = env.s_star - env.s
        self.integral = np.clip(self.integral + e * DT, -1.5, 1.5)
        de = (e - self.prev_e) / DT
        self.prev_e = e
        if self.ff == "oracle":
            q_ff = qstar(env.s_star, env.k2)
        elif self.ff == "nominal":
            q_ff = qstar(env.s_star, K2_NOMINAL)
        else:
            q_ff = np.full(env.n, 0.5 * (QMIN + QMAX))
        q = np.clip(q_ff + self.kp * e + self.ki * self.integral + self.kd * de, QMIN, QMAX)
        return quantise(q, env.actions)


def run_controller(ctrl, cfg: V2Config, n_eps: int, seed: int):
    env = BatchStefanV2(n_eps, cfg, seed)
    ctrl.reset(env)
    obs = env.obs()
    for _ in range(cfg.horizon):
        obs, _, _ = env.step(ctrl(env, obs))
    return env.metrics()


def tune_pid(feedforward, cfg: V2Config, seed=777, n_eps=200, use_kd=False):
    """Grid-search gains on tuning episodes; objective = mean settled tracking error."""
    kps = [0.5, 1, 2, 4, 8, 16]
    kis = [0.0, 0.5, 1, 2, 4, 8]
    kds = [0.0, 0.05, 0.15] if use_kd else [0.0]
    best = (np.inf, None)
    for kp, ki, kd in itertools.product(kps, kis, kds):
        m = run_controller(PID(kp, ki, kd, feedforward), cfg, n_eps, seed)
        score = m["tail_err"].mean()
        if score < best[0]:
            best = (score, (kp, ki, kd))
    kp, ki, kd = best[1]
    return PID(kp, ki, kd, feedforward), dict(kp=kp, ki=ki, kd=kd, tuning_tail_err=float(best[0]))
