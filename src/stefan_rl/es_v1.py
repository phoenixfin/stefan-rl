"""Evolution Strategies on the v1 task, vectorised over the population in plain NumPy.

This is a port of the TensorFlow implementation in stefan_rl_complete.py (same dynamics, reward,
observation, mirrored sampling, centred-rank shaping, Adam ascent, greedy argmax policy) that
removes the TensorFlow dependency and, unlike the original diagnostic, MEASURES the on-trajectory
action agreement instead of assuming it.

Known differences from the TF version (documented, not hidden): random numbers come from NumPy's
Generator, so individual seeds do not reproduce the TF numbers bit-for-bit.
"""
from __future__ import annotations

import numpy as np

from . import legacy_v1

lg = legacy_v1.load()
S0, ST, DT, EPS_DONE, MAX_STEPS = lg.S0, lg.ST, lg.DT, lg.EPS_DONE, lg.MAX_STEPS
ACTIONS, QSTAR_IDX, OBS_DIM, NA = lg.ACTIONS, lg.QSTAR_IDX, lg.OBS_DIM, lg.NA


def n_params(h): return OBS_DIM * h + h + h * h + h + h * NA + NA


def init_theta(h, seed):
    rng = np.random.default_rng(seed)
    s1, s2 = np.sqrt(2 / OBS_DIM), np.sqrt(2 / h)
    return np.concatenate([rng.normal(0, s1, (OBS_DIM, h)).ravel(), np.zeros(h),
                           rng.normal(0, s2, (h, h)).ravel(), np.zeros(h),
                           rng.normal(0, s2, (h, NA)).ravel(), np.zeros(NA)])


def unflatten(theta, h):
    """theta: [N, P] -> weight tensors with leading population axis."""
    N = theta.shape[0]
    sizes = [OBS_DIM * h, h, h * h, h, h * NA, NA]
    parts = np.split(theta, np.cumsum(sizes)[:-1], axis=1)
    return (parts[0].reshape(N, OBS_DIM, h), parts[1], parts[2].reshape(N, h, h), parts[3],
            parts[4].reshape(N, h, NA), parts[5])


def forward(x, W):
    W1, b1, W2, b2, W3, b3 = W
    h1 = np.maximum(np.matmul(x[:, None, :], W1)[:, 0] + b1, 0)
    h2 = np.maximum(np.matmul(h1[:, None, :], W2)[:, 0] + b2, 0)
    return np.matmul(h2[:, None, :], W3)[:, 0] + b3


def make_obs(s, q):
    sd = np.clip(np.clip((lg.K1 * q / s - lg.K2 * abs(lg.TI) / (lg.L - s)) / lg.RL, -0.8, 0.8) * 5.0, -2, 2)
    return np.stack([(s - ST) * 5.0, np.clip((s - S0) / (ST - S0), 0, 1.5), sd, (s - 0.5) * 4.0], axis=1)


def reward(s, prev, q):
    err = np.abs(s - ST)
    r = np.sign(ST - prev) * (s - prev) * 8.0 - err * 3.0 - (q / lg.QX) ** 2 * 0.05
    r += np.where(err < EPS_DONE, 10.0, np.where(err < 0.10, 2.0, 0.0))
    r += np.where((s <= 0.09) | (s >= 0.91), -10.0, 0.0)
    return r


def run_population(theta, h, rng, record_obs=False):
    """One episode per population member (each with its own initial jitter). Greedy argmax policy.
    Mirrors the TF implementation, including its one-step-late death mask."""
    N = theta.shape[0]
    W = unflatten(theta, h)
    s = S0 + rng.uniform(-0.02, 0.02, N)
    q = np.full(N, ACTIONS[QSTAR_IDX])
    alive = np.ones(N); total = np.zeros(N)
    obs_rec, act_rec, alive_rec = [], [], []
    for _ in range(MAX_STEPS):
        obs = make_obs(s, q)
        a = forward(obs, W).argmax(axis=1)
        if record_obs:
            obs_rec.append(obs.copy()); act_rec.append(a.copy()); alive_rec.append(alive.copy())
        q_new = ACTIONS[a]
        s_new = np.clip(s + DT * np.clip((lg.K1 * q_new / s - lg.K2 * abs(lg.TI) / (lg.L - s)) / lg.RL, -0.8, 0.8),
                        0.08, 0.92)
        r = reward(s_new, s, q_new)
        newly_dead = ((s <= 0.081) | (s >= 0.919)).astype(float)
        total += alive * r
        alive = alive * (1 - newly_dead)
        s = np.where(alive > 0, s_new, s)
        q = np.where(alive > 0, q_new, q)
    out = dict(fitness=total, s_final=s, success=(np.abs(s - ST) < EPS_DONE).astype(float))
    if record_obs:
        out.update(obs=np.stack(obs_rec), act=np.stack(act_rec), alive=np.stack(alive_rec))
    return out


def centered_ranks(x):
    ranks = np.argsort(np.argsort(x)).astype(float)
    return ranks / (len(x) - 1.0) - 0.5


def evaluate(theta_vec, h, n_eval=100, seed=999_999, record_obs=False):
    rng = np.random.default_rng(seed)
    res = run_population(np.tile(theta_vec[None, :], (n_eval, 1)), h, rng, record_obs=record_obs)
    res["SR"] = float(res["success"].mean()); res["MAE"] = float(np.abs(res["s_final"] - ST).mean())
    return res


def train_es(h, n_generations, n_pairs, sigma=0.1, lr=0.03, seed=0, snapshot_gens=()):
    theta = init_theta(h, seed)
    rng = np.random.default_rng(seed + 777)
    env_rng = np.random.default_rng(seed + 31_337)
    m = np.zeros_like(theta); v = np.zeros_like(theta); t = 0
    snaps = {}
    for gen in range(n_generations):
        eps = rng.normal(0, 1, (n_pairs, theta.size))
        pop_eps = np.concatenate([eps, -eps], axis=0)
        fit = run_population(theta[None, :] + sigma * pop_eps, h, env_rng)["fitness"]
        grad = pop_eps.T @ centered_ranks(fit) / (pop_eps.shape[0] * sigma)
        t += 1                                   # Adam ascent
        m = 0.9 * m + 0.1 * grad; v = 0.999 * v + 0.001 * grad ** 2
        theta = theta + lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        if (gen + 1) in snapshot_gens:
            snaps[gen + 1] = theta.copy()
    return theta, snaps
