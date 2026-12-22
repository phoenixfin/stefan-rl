"""Controllers, runners and trainers that work with any plant factory (env_ext.BatchStefanV3)."""
from __future__ import annotations

import itertools

import numpy as np

from .agents_v2 import PGAgent
from .controllers_v2 import quantise
from .env_v2 import DT, K2_NOMINAL, QMAX, QMIN, qstar
from .env_ext import BatchStefanV3, V3Config


class PIMeas:
    """q = q_ff + Kp e + Ki int(e), computed from the *measured* position env.y (identical to controllers_v2.PID with
    kd = 0 when there is no noise).  anti_windup: freeze the integrator while the actuator is rate limited."""

    def __init__(self, kp, ki, feedforward="none", anti_windup=False):
        self.kp, self.ki, self.ff, self.aw = kp, ki, feedforward, anti_windup
        self.name = f"PI[{feedforward}]" + ("+aw" if anti_windup else "")

    def reset(self, env):
        self.integral = np.zeros(env.n)

    def __call__(self, env, obs):
        e = env.s_star - env.y
        new = self.integral + e * DT
        if self.aw:
            new = np.where(env.limited, self.integral, new)
        self.integral = np.clip(new, -1.5, 1.5)
        if self.ff == "oracle":
            q_ff = qstar(env.s_star, env.k2)
        elif self.ff == "nominal":
            q_ff = qstar(env.s_star, K2_NOMINAL)
        else:
            q_ff = np.full(env.n, 0.5 * (QMIN + QMAX))
        q = np.clip(q_ff + self.kp * e + self.ki * self.integral, QMIN, QMAX)
        return quantise(q, env.actions)


def run_on(ctrl, cfg: V3Config, n_eps: int, seed: int):
    env = BatchStefanV3(n_eps, cfg, seed)
    ctrl.reset(env)
    obs = env.obs()
    for _ in range(cfg.horizon):
        obs, _, _ = env.step(ctrl(env, obs))
    return env.metrics()


KPS = [0.5, 1, 2, 4, 8, 16]
KIS = [0.0, 0.5, 1, 2, 4, 8]


def tune_pi(cfg: V3Config, feedforward="none", anti_windup=False, seed=777, n_eps=200):
    """Grid search of (Kp, Ki) on tuning episodes (same grid and objective as controllers_v2.tune_pid)."""
    best = (np.inf, None)
    for kp, ki in itertools.product(KPS, KIS):
        m = run_on(PIMeas(kp, ki, feedforward, anti_windup), cfg, n_eps, seed)
        score = m["tail_err"].mean()
        if score < best[0]:
            best = (score, (kp, ki))
    kp, ki = best[1]
    return PIMeas(kp, ki, feedforward, anti_windup), dict(kp=kp, ki=ki, tuning_tail_err=float(best[0]),
                                                           on_grid_edge=bool(kp in (KPS[0], KPS[-1]) or ki in (KIS[0], KIS[-1]) and ki > 0))


def train_ext(cfg: V3Config, seed: int, total_episodes=4000, eps_per_iter=16, eval_every=40, **agent_kw):
    """Same loop as agents_v2.train, on an arbitrary V3 plant."""
    from .agents_v2 import EVAL_EPISODES, EVAL_SEED
    agent = PGAgent(cfg.obs_dim, cfg.n_actions, seed=seed, **agent_kw)
    env = BatchStefanV3(eps_per_iter, cfg, seed=seed * 7919 + 1)
    n_iters = total_episodes // eps_per_iter
    curve = []
    for it in range(n_iters):
        obs = env.reset()
        T = cfg.horizon
        O = np.empty((T, env.n, cfg.obs_dim)); A = np.empty((T, env.n), dtype=np.int64); R = np.empty((T, env.n))
        for t in range(T):
            a = agent.act(obs)
            O[t], A[t] = obs, a
            obs, R[t], _ = env.step(a)
        agent.update(O, A, R, obs)
        if (it + 1) % eval_every == 0 or it == n_iters - 1:
            m = evaluate_ext(agent.greedy, cfg, EVAL_EPISODES, EVAL_SEED)
            curve.append(((it + 1) * eps_per_iter, float(m["success"].mean()), float(m["tail_err"].mean()),
                          float(m["final_err"].mean())))
    return agent, curve


def evaluate_ext(policy_fn, cfg: V3Config, n_eps, seed):
    env = BatchStefanV3(n_eps, cfg, seed)
    obs = env.obs()
    for _ in range(cfg.horizon):
        obs, _, _ = env.step(policy_fn(obs))
    return env.metrics()
