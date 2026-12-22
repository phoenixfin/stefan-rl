"""Batched NumPy policy-gradient agents for Stefan-Track.

One code path implements both REINFORCE-style and PPO-style updates, so that the two are separated
by explicit, individually switchable ingredients rather than by two unrelated code bases:

    baseline : 'std'  per-episode standardised discounted return-to-go (no critic)
               'gae'  learned critic + generalised advantage estimation
    clip     : None   plain (importance-weighted) policy-gradient objective
               float  PPO clipped surrogate
    epochs   : passes over each batch (1 = a single gradient step per batch when minibatch=None)
    ent      : entropy-bonus coefficient
    hidden   : 0 -> linear softmax policy; >0 -> two-hidden-layer ReLU MLP of that width

Everything is on-policy: actions are sampled from the softmax policy and no epsilon-greedy
mixing is applied (mixing a behaviour policy into a score-function update without importance
weights makes the gradient biased; see the audit in the paper).
"""
from __future__ import annotations

import numpy as np

from .env_v2 import BatchStefanV2, V2Config

EVAL_SEED = 10_000_019      # shared by every method and every training seed (paired comparison)
EVAL_EPISODES = 200


class Adam:
    def __init__(self, params, lr, b1=0.9, b2=0.999, eps=1e-8):
        self.p, self.lr, self.b1, self.b2, self.eps = params, lr, b1, b2, eps
        self.m = [np.zeros_like(x) for x in params]
        self.v = [np.zeros_like(x) for x in params]
        self.t = 0

    def step(self, grads):
        self.t += 1
        for x, g, m, v in zip(self.p, grads, self.m, self.v):
            m *= self.b1; m += (1 - self.b1) * g
            v *= self.b2; v += (1 - self.b2) * g * g
            x -= self.lr * (m / (1 - self.b1 ** self.t)) / (np.sqrt(v / (1 - self.b2 ** self.t)) + self.eps)


class Net:
    """Fully connected ReLU network; `sizes=[in, out]` is a linear map."""

    def __init__(self, sizes, rng, out_scale=1.0):
        self.W, self.b = [], []
        n = len(sizes) - 1
        for i in range(n):
            std = np.sqrt(2.0 / sizes[i]) * (out_scale if i == n - 1 else 1.0)
            self.W.append(rng.normal(0.0, std, (sizes[i], sizes[i + 1])))
            self.b.append(np.zeros(sizes[i + 1]))

    @property
    def params(self):
        return [x for pair in zip(self.W, self.b) for x in pair]

    def forward(self, x):
        acts = [x]
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = acts[-1] @ W + b
            acts.append(np.maximum(z, 0.0) if i < len(self.W) - 1 else z)
        return acts

    def backward(self, acts, dout):
        grads = [None] * (2 * len(self.W))
        d = dout
        for i in reversed(range(len(self.W))):
            grads[2 * i] = acts[i].T @ d
            grads[2 * i + 1] = d.sum(axis=0)
            if i > 0:
                d = (d @ self.W[i].T) * (acts[i] > 0)
        return grads


def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


class PGAgent:
    def __init__(self, obs_dim, n_actions, hidden=32, seed=0, lr=4e-3, clip=0.2, ent=0.01, vf=0.5,
                 epochs=4, minibatch=64, baseline="gae", gamma=0.99, lam=0.95):
        rng = np.random.default_rng(seed)
        self.rng = np.random.default_rng(seed + 10_007)       # agent-private stream: sampling + shuffling
        sizes = [obs_dim, n_actions] if hidden == 0 else [obs_dim, hidden, hidden, n_actions]
        self.actor = Net(sizes, rng, out_scale=0.1)
        ch = hidden if hidden > 0 else 32
        self.critic = Net([obs_dim, ch, ch, 1], rng, out_scale=1.0)
        self.opt_a = Adam(self.actor.params, lr)
        self.opt_c = Adam(self.critic.params, lr)
        self.clip, self.ent, self.vf = clip, ent, vf
        self.epochs, self.minibatch, self.baseline = epochs, minibatch, baseline
        self.gamma, self.lam = gamma, lam

    # ---- acting
    def logits(self, obs): return self.actor.forward(obs)[-1]

    def act(self, obs):
        p = softmax(self.logits(obs))
        u = self.rng.random(p.shape[0])
        return (p.cumsum(axis=1) > u[:, None]).argmax(axis=1)

    def greedy(self, obs): return self.logits(obs).argmax(axis=1)

    def value(self, obs): return self.critic.forward(obs)[-1][:, 0]

    # ---- learning
    def _advantages(self, O, R, last_obs):
        T, n = R.shape
        if self.baseline == "std":
            G = np.zeros_like(R); run = np.zeros(n)
            for t in reversed(range(T)):
                run = R[t] + self.gamma * run; G[t] = run
            adv = (G - G.mean(axis=0)) / (G.std(axis=0) + 1e-8)
            V = self.value(O.reshape(T * n, -1)).reshape(T, n)
            return adv, G                       # critic (unused by the actor) regresses on G
        V = self.value(O.reshape(T * n, -1)).reshape(T, n)
        V_last = self.value(last_obs)
        adv = np.zeros_like(R); last = np.zeros(n)
        for t in reversed(range(T)):
            v_next = V_last if t == T - 1 else V[t + 1]
            delta = R[t] + self.gamma * v_next - V[t]
            last = delta + self.gamma * self.lam * last
            adv[t] = last
        return adv, adv + V

    def update(self, O, A, R, last_obs):
        T, n = R.shape
        adv, ret = self._advantages(O, R, last_obs)
        obs, act = O.reshape(T * n, -1), A.reshape(-1)
        adv, ret = adv.reshape(-1), ret.reshape(-1)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        old_logp = np.log(softmax(self.logits(obs))[np.arange(T * n), act] + 1e-10)
        N = T * n
        mb = N if self.minibatch is None else self.minibatch
        for _ in range(self.epochs):
            idx = self.rng.permutation(N)
            for st in range(0, N, mb):
                b = idx[st:st + mb]; B = len(b)
                self._step(obs[b], act[b], adv[b], ret[b], old_logp[b], B)

    def _step(self, ob, ab, advb, retb, olp, B):
        acts = self.actor.forward(ob)
        p = softmax(acts[-1])
        logp = np.log(p[np.arange(B), ab] + 1e-10)
        ratio = np.exp(logp - olp)
        if self.clip is None:
            use = np.ones(B)
        else:
            unclipped = ratio * advb
            clipped = np.clip(ratio, 1 - self.clip, 1 + self.clip) * advb
            use = (unclipped <= clipped).astype(float)
        onehot = np.zeros_like(p); onehot[np.arange(B), ab] = 1.0
        coef = -(use * ratio * advb)
        ent_grad = self.ent * (p * np.log(p + 1e-10) - p * (p * np.log(p + 1e-10)).sum(axis=1, keepdims=True))
        dz = (coef[:, None] * (onehot - p) + ent_grad) / B
        self.opt_a.step(self.actor.backward(acts, dz))
        cacts = self.critic.forward(ob)
        dv = (2.0 * self.vf * (cacts[-1][:, 0] - retb) / B)[:, None]
        self.opt_c.step(self.critic.backward(cacts, dv))


# ---------------------------------------------------------------------- training / evaluation
def evaluate(policy_fn, cfg: V2Config, n_eps=EVAL_EPISODES, seed=EVAL_SEED):
    """Greedy evaluation on a fixed episode set. policy_fn(obs) -> action indices."""
    env = BatchStefanV2(n_eps, cfg, seed)
    obs = env.obs()
    for _ in range(cfg.horizon):
        obs, _, _ = env.step(policy_fn(obs))
    return env.metrics(), env


def train(cfg: V2Config, seed: int, total_episodes=4000, eps_per_iter=16, eval_every=40, **agent_kw):
    """Train one agent; evaluates greedily every `eval_every` iterations. Returns (agent, curve rows)."""
    agent = PGAgent(cfg.obs_dim, cfg.n_actions, seed=seed, **agent_kw)
    env = BatchStefanV2(eps_per_iter, cfg, seed=seed * 7919 + 1)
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
            m, _ = evaluate(agent.greedy, cfg)
            curve.append(((it + 1) * eps_per_iter, float(m["success"].mean()), float(m["tail_err"].mean()),
                          float(m["final_err"].mean())))
    return agent, curve
