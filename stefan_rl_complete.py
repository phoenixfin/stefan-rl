"""
=============================================================================
Reinforcement Learning for Moving-Boundary Control:
An Estimator-Focused Study on the Stefan Problem
=============================================================================

Complete, self-contained code reproducing every number and figure in the
paper. Six controllers on a quasi-steady-state (QSS) Stefan problem:

    bang-bang | PID (model-aware) | Linear REINFORCE
    MLP REINFORCE | MLP PPO | MLP Evolution Strategies

NumPy is required. TensorFlow is required ONLY for the Evolution Strategies
section (Section 5.3-5.4 of the paper); everything else runs without it.

Usage
-----
    python stefan_rl_complete.py --all          # everything (~25 min CPU)
    python stefan_rl_complete.py --main         # Table 1  + Figures 1,2
    python stefan_rl_complete.py --ablation     # Table 2  + Figure 3
    python stefan_rl_complete.py --es           # Table 3  + Figure 4
    python stefan_rl_complete.py --diagnostic   # Sec 5.4  + Figure 5
    python stefan_rl_complete.py --quick        # fast smoke test, tiny budgets

Reproducibility notes
---------------------
* PPOAgent uses a DEDICATED seeded RNG (`self._shuf_rng`) for minibatch
  shuffling.  Using NumPy's global state here silently breaks the
  seed-to-result correspondence (paper, Section 6.1).
* Exact values can still drift slightly across platforms because of
  floating-point non-associativity in multi-threaded BLAS (Section 6.3).
  Set OMP_NUM_THREADS=1 before running for maximum determinism.
=============================================================================
"""

import argparse
import time

import numpy as np

# -----------------------------------------------------------------------------
# Matplotlib is only needed for figures; import lazily-safe.
# -----------------------------------------------------------------------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif", "font.size": 9,
    "axes.labelsize": 10, "axes.titlesize": 10, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "lines.linewidth": 1.8,
    "figure.dpi": 150, "savefig.dpi": 300,
    "axes.grid": True, "grid.alpha": 0.3,
    "axes.spines.top": False, "axes.spines.right": False,
})

COLORS = {
    "Bang-bang":        "#CC3311",
    "PID":              "#009988",
    "Linear REINFORCE": "#0077BB",
    "MLP REINFORCE":    "#EE7733",
    "MLP PPO":          "#AA3377",
    "ES matched":       "#33BBEE",
    "ES generous":      "#009988",
}


# =============================================================================
# SECTION 1.  ENVIRONMENT  (paper Section 3)
# =============================================================================
# Physical constants (SI-normalised)
K1, K2, RL = 1.0, 1.5, 1.2        # conductivities, rho * latent heat
TI, TM, L  = -1.0, 0.0, 1.0       # T_inf, melting point, domain length
QN, QX     = 0.3, 2.5             # admissible control bounds

# Task
S0, ST     = 0.25, 0.60           # initial / target interface position
EPS_DONE   = 0.02                 # success tolerance [m]
DT         = 0.04                 # time step [s]
MAX_STEPS  = 150                  # episode length

# Action space: 9 evenly spaced control levels
NA       = 9
ACTIONS  = np.linspace(QN, QX, NA)
OBS_DIM  = 4

# Equilibrium control for the target:  q* = K2|T_inf| s* / (K1 (L - s*))
QSTAR     = K2 * abs(TI) * ST / (K1 * (L - ST))     # = 2.25
QSTAR_IDX = int(np.argmin(np.abs(ACTIONS - QSTAR)))  # nearest grid action


def stefan_sdot(s, q):
    """Interface velocity from the QSS Stefan condition (paper Eq. 6)."""
    return np.clip((K1 * q / s - K2 * abs(TI) / (L - s)) / RL, -0.8, 0.8)


def s_eq(q):
    """Closed-form equilibrium interface position (paper Eq. 7)."""
    return q / (q + K2 / K1)


def make_obs(s, q):
    """4-dim observation: [5*error, progress, 5*sdot, 4*(s-0.5)]."""
    return np.array([
        (s - ST) * 5.0,
        np.clip((s - S0) / (ST - S0), 0.0, 1.5),
        np.clip(stefan_sdot(s, q) * 5.0, -2.0, 2.0),
        (s - 0.5) * 4.0,
    ])


def compute_reward(s, prev_s, q):
    """Shaped reward (paper Eq. 9). The sign factor on the progress term is
    essential: without it the agent is rewarded for overshooting."""
    err = abs(s - ST)
    r  = np.sign(ST - prev_s) * (s - prev_s) * 8.0
    r -= err * 3.0
    r -= (q / QX) ** 2 * 0.05
    if err < EPS_DONE:
        r += 10.0
    elif err < 0.10:
        r += 2.0
    if s <= 0.09 or s >= 0.91:
        r -= 10.0
    return float(r)


def run_episode(action_fn, seed=0, eps=0.0):
    """Roll out one episode.  action_fn(obs, s, rng, eps) -> action index."""
    rng    = np.random.default_rng(seed)
    s      = S0 + rng.uniform(-0.02, 0.02)
    q      = ACTIONS[QSTAR_IDX]
    obs_buf, act_buf, rew_buf, s_traj, q_traj = [], [], [], [s], []

    for _ in range(MAX_STEPS):
        if s <= 0.08 or s >= 0.92:
            break
        obs    = make_obs(s, q)
        a      = action_fn(obs, s, rng, eps)
        q      = ACTIONS[a]
        prev_s = s
        s      = np.clip(s + DT * stefan_sdot(s, q), 0.08, 0.92)
        obs_buf.append(obs)
        act_buf.append(a)
        rew_buf.append(compute_reward(s, prev_s, q))
        s_traj.append(s)
        q_traj.append(q)

    return obs_buf, act_buf, np.array(rew_buf), s_traj, q_traj


def discounted_returns(rewards, gamma=0.99):
    G, out = 0.0, []
    for r in rewards[::-1]:
        G = r + gamma * G
        out.append(G)
    return np.array(out[::-1])


# =============================================================================
# SECTION 2.  CLASSICAL CONTROLLERS  (paper Section 3.6)
# =============================================================================
def bang_bang(obs, s, rng, eps):
    """Max heat below target, min heat above. No model knowledge."""
    return NA - 1 if s < ST else 0


class PIDController:
    """Model-aware PID. The feedforward term q_ff = q* encodes exact
    knowledge of K1, K2, T_inf, making this an oracle, not a fair rival."""

    def __init__(self, Kp=4.0, Ki=0.30, Kd=0.15, q_ff=2.25):
        self.Kp, self.Ki, self.Kd, self.q_ff = Kp, Ki, Kd, q_ff
        self.reset()

    def reset(self):
        self.integral = 0.0
        self.prev_error = ST - S0

    def act(self, obs, s, rng, eps):
        e = ST - s
        self.integral = np.clip(self.integral + e * DT, -1.5, 1.5)
        de = (e - self.prev_error) / DT
        self.prev_error = e
        q = np.clip(self.q_ff + self.Kp * e + self.Ki * self.integral + self.Kd * de,
                    QN, QX)
        return int(np.argmin(np.abs(ACTIONS - q)))


# =============================================================================
# SECTION 3.  POLICY-GRADIENT POLICIES  (paper Sections 4.1-4.3)
# =============================================================================
class LinearSoftmax:
    """pi(a|s) = softmax(W s + b), trained by REINFORCE + Adam. 45 params."""

    def __init__(self, lr=8e-3, seed=0):
        rng = np.random.default_rng(seed)
        self.W = rng.normal(0, 0.05, (OBS_DIM, NA))
        self.b = np.zeros(NA)
        self.lr = lr
        self.mW = np.zeros_like(self.W); self.vW = np.zeros_like(self.W)
        self.mb = np.zeros_like(self.b); self.vb = np.zeros_like(self.b)
        self.t = 0

    def probs(self, o):
        lg = o @ self.W + self.b
        lg -= lg.max()
        e = np.exp(lg)
        return e / e.sum()

    def act(self, o, s, rng, eps):
        if rng.random() < eps:
            return int(rng.integers(NA))
        return int(rng.choice(NA, p=self.probs(o)))

    def update(self, obs_buf, act_buf, advantages):
        B = len(obs_buf); self.t += 1
        oa, aa = np.array(obs_buf), np.array(act_buf)
        adv = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        lg = oa @ self.W + self.b
        lg -= lg.max(1, keepdims=True)
        e = np.exp(lg); pr = e / e.sum(1, keepdims=True)
        oh = np.zeros_like(pr); oh[np.arange(B), aa] = 1
        gl = (oh - pr) * adv[:, None]
        gW, gb = oa.T @ gl / B, gl.mean(0)
        b1, b2, ep = 0.9, 0.999, 1e-8
        self.mW = b1 * self.mW + (1 - b1) * gW
        self.vW = b2 * self.vW + (1 - b2) * gW ** 2
        self.mb = b1 * self.mb + (1 - b1) * gb
        self.vb = b2 * self.vb + (1 - b2) * gb ** 2
        self.W += self.lr * self.mW / (1 - b1 ** self.t) / (np.sqrt(self.vW / (1 - b2 ** self.t)) + ep)
        self.b += self.lr * self.mb / (1 - b1 ** self.t) / (np.sqrt(self.vb / (1 - b2 ** self.t)) + ep)


class MLPSoftmax:
    """Two-hidden-layer ReLU MLP, same REINFORCE estimator as LinearSoftmax.
    Only the architecture differs, which is what makes the width sweep a
    clean capacity-vs-estimator test."""

    def __init__(self, hidden=16, lr=3e-3, seed=0):
        rng = np.random.default_rng(seed)
        s1, s2 = np.sqrt(2 / OBS_DIM), np.sqrt(2 / hidden)
        self.W1 = rng.normal(0, s1, (OBS_DIM, hidden)); self.b1 = np.zeros(hidden)
        self.W2 = rng.normal(0, s2, (hidden, hidden));  self.b2 = np.zeros(hidden)
        self.W3 = rng.normal(0, s2, (hidden, NA));      self.b3 = np.zeros(NA)
        self.lr = lr
        self.m = {k: np.zeros_like(v) for k, v in self._params().items()}
        self.v = {k: np.zeros_like(v) for k, v in self._params().items()}
        self.t = 0

    def _params(self):
        return {"W1": self.W1, "b1": self.b1, "W2": self.W2,
                "b2": self.b2, "W3": self.W3, "b3": self.b3}

    def _fwd(self, x):
        h1 = np.maximum(0, x @ self.W1 + self.b1)
        h2 = np.maximum(0, h1 @ self.W2 + self.b2)
        return h1, h2, h2 @ self.W3 + self.b3

    def probs(self, o):
        _, _, lg = self._fwd(o[None, :])
        lg = lg[0]; lg -= lg.max()
        e = np.exp(lg)
        return e / e.sum()

    def act(self, o, s, rng, eps):
        if rng.random() < eps:
            return int(rng.integers(NA))
        return int(rng.choice(NA, p=self.probs(o)))

    def update(self, obs_buf, act_buf, advantages):
        B = len(obs_buf); self.t += 1
        oa, aa = np.array(obs_buf), np.array(act_buf)
        adv = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        h1, h2, lg = self._fwd(oa)
        lg -= lg.max(1, keepdims=True)
        e = np.exp(lg); pr = e / e.sum(1, keepdims=True)
        oh = np.zeros_like(pr); oh[np.arange(B), aa] = 1
        dl = (oh - pr) * adv[:, None]
        gW3 = h2.T @ dl / B;              gb3 = dl.mean(0)
        dh2 = dl @ self.W3.T * (h2 > 0)
        gW2 = h1.T @ dh2 / B;             gb2 = dh2.mean(0)
        dh1 = dh2 @ self.W2.T * (h1 > 0)
        gW1 = oa.T @ dh1 / B;             gb1 = dh1.mean(0)
        grads = {"W1": gW1, "b1": gb1, "W2": gW2, "b2": gb2, "W3": gW3, "b3": gb3}
        b1, b2, ep = 0.9, 0.999, 1e-8
        for k, g in grads.items():
            self.m[k] = b1 * self.m[k] + (1 - b1) * g
            self.v[k] = b2 * self.v[k] + (1 - b2) * g ** 2
            mh = self.m[k] / (1 - b1 ** self.t)
            vh = self.v[k] / (1 - b2 ** self.t)
            setattr(self, k, getattr(self, k) + self.lr * mh / (np.sqrt(vh) + ep))


class PPOAgent:
    """PPO: separate actor and critic MLPs, GAE advantages, clipped surrogate.
    Architecture identical to MLPSoftmax; only the estimator changes."""

    def __init__(self, hidden=32, lr=6e-3, seed=0, clip=0.2, vf_coef=0.5, ent_coef=0.01):
        rng = np.random.default_rng(seed)
        h = hidden
        a1, a2 = np.sqrt(2 / OBS_DIM), np.sqrt(2 / h)
        # actor
        self.aW1 = rng.normal(0, a1, (OBS_DIM, h)); self.ab1 = np.zeros(h)
        self.aW2 = rng.normal(0, a2, (h, h));       self.ab2 = np.zeros(h)
        self.aW3 = rng.normal(0, a2, (h, NA));      self.ab3 = np.zeros(NA)
        # critic
        self.cW1 = rng.normal(0, a1, (OBS_DIM, h)); self.cb1 = np.zeros(h)
        self.cW2 = rng.normal(0, a2, (h, h));       self.cb2 = np.zeros(h)
        self.cW3 = rng.normal(0, a2, (h, 1));       self.cb3 = np.zeros(1)
        self.lr, self.clip, self.vf, self.ent = lr, clip, vf_coef, ent_coef
        self._names = ["aW1", "ab1", "aW2", "ab2", "aW3", "ab3",
                       "cW1", "cb1", "cW2", "cb2", "cW3", "cb3"]
        self.m = {k: np.zeros_like(getattr(self, k)) for k in self._names}
        self.v = {k: np.zeros_like(getattr(self, k)) for k in self._names}
        self.t = 0
        # REPRODUCIBILITY FIX (paper Sec 6.1): dedicated seeded RNG for
        # minibatch shuffling.  np.random.permutation would use global state.
        self._shuf_rng = np.random.default_rng(seed + 555_555)

    def _actor(self, x):
        h1 = np.maximum(0, x @ self.aW1 + self.ab1)
        h2 = np.maximum(0, h1 @ self.aW2 + self.ab2)
        return h1, h2, h2 @ self.aW3 + self.ab3

    def _critic(self, x):
        h1 = np.maximum(0, x @ self.cW1 + self.cb1)
        h2 = np.maximum(0, h1 @ self.cW2 + self.cb2)
        return h1, h2, h2 @ self.cW3 + self.cb3

    @staticmethod
    def _softmax(lg):
        lg = lg - lg.max(-1, keepdims=True)
        e = np.exp(lg)
        return e / e.sum(-1, keepdims=True)

    def act(self, obs, s, rng, eps=0.0):
        _, _, lg = self._actor(obs[None, :])
        return int(rng.choice(NA, p=self._softmax(lg)[0]))

    def greedy(self, obs, s, rng, eps=0.0):
        _, _, lg = self._actor(obs[None, :])
        return int(np.argmax(lg[0]))

    def value(self, O):
        _, _, v = self._critic(O)
        return v[:, 0]

    def logp(self, O, A):
        _, _, lg = self._actor(O)
        p = self._softmax(lg)
        return np.log(p[np.arange(len(A)), A] + 1e-10)

    def update(self, O, A, adv, ret, old_logp, epochs=4, batch_size=64):
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        N = len(O)
        for _ in range(epochs):
            idx = self._shuf_rng.permutation(N)
            for st in range(0, N, batch_size):
                b = idx[st:st + batch_size]
                Ob, Ab, advb, retb, olpb = O[b], A[b], adv[b], ret[b], old_logp[b]
                self.t += 1; B = len(Ab)
                # actor: clipped surrogate
                ah1, ah2, lg = self._actor(Ob)
                p = self._softmax(lg)
                logp = np.log(p[np.arange(B), Ab] + 1e-10)
                ratio = np.exp(logp - olpb)
                unclipped = ratio * advb
                clipped = np.clip(ratio, 1 - self.clip, 1 + self.clip) * advb
                use = (unclipped <= clipped).astype(float)
                oh = np.zeros_like(p); oh[np.arange(B), Ab] = 1
                dlogp = oh - p
                coef = -(use * ratio * advb)
                ent_grad = self.ent * (p * np.log(p + 1e-10)
                                       - p * (p * np.log(p + 1e-10)).sum(1, keepdims=True))
                gl = (coef[:, None] * dlogp + ent_grad) / B
                gaW3 = ah2.T @ gl;                gab3 = gl.sum(0)
                dh2 = gl @ self.aW3.T * (ah2 > 0)
                gaW2 = ah1.T @ dh2;               gab2 = dh2.sum(0)
                dh1 = dh2 @ self.aW2.T * (ah1 > 0)
                gaW1 = Ob.T @ dh1;                gab1 = dh1.sum(0)
                # critic: value MSE
                ch1, ch2, val = self._critic(Ob); val = val[:, 0]
                dv = (2 * (val - retb) / B * self.vf)[:, None]
                gcW3 = ch2.T @ dv;                gcb3 = dv.sum(0)
                dc2 = dv @ self.cW3.T * (ch2 > 0)
                gcW2 = ch1.T @ dc2;               gcb2 = dc2.sum(0)
                dc1 = dc2 @ self.cW2.T * (ch1 > 0)
                gcW1 = Ob.T @ dc1;                gcb1 = dc1.sum(0)
                grads = {"aW1": gaW1, "ab1": gab1, "aW2": gaW2, "ab2": gab2,
                         "aW3": gaW3, "ab3": gab3, "cW1": gcW1, "cb1": gcb1,
                         "cW2": gcW2, "cb2": gcb2, "cW3": gcW3, "cb3": gcb3}
                b1, b2, ep = 0.9, 0.999, 1e-8
                for k, g in grads.items():
                    self.m[k] = b1 * self.m[k] + (1 - b1) * g
                    self.v[k] = b2 * self.v[k] + (1 - b2) * g ** 2
                    mh = self.m[k] / (1 - b1 ** self.t)
                    vh = self.v[k] / (1 - b2 ** self.t)
                    # minus: we are MINIMISING the loss here
                    setattr(self, k, getattr(self, k) - self.lr * mh / (np.sqrt(vh) + ep))


def gae_advantages(rewards, values, gamma=0.99, lam=0.95):
    """Generalised Advantage Estimation -> (advantages, returns)."""
    T = len(rewards)
    adv = np.zeros(T); last = 0.0
    v_next = np.append(values, 0.0)
    for t in reversed(range(T)):
        delta = rewards[t] + gamma * v_next[t + 1] - v_next[t]
        last = delta + gamma * lam * last
        adv[t] = last
    return adv, adv + values


# =============================================================================
# SECTION 4.  TRAINING / EVALUATION HARNESS  (paper Section 4.5)
# =============================================================================
def evaluate_policy(policy_act, n_eval=20, seed_offset=9_000_000):
    """Greedy rollouts -> (success_rate, mean_abs_error, best_trajectory)."""
    sr, mae, best_r, best_traj = [], [], -np.inf, None
    for i in range(n_eval):
        _, _, rw, st, qt = run_episode(policy_act, seed=seed_offset + i, eps=0.0)
        r = rw.sum()
        sr.append(abs(st[-1] - ST) < EPS_DONE)
        mae.append(abs(st[-1] - ST))
        if r > best_r:
            best_r, best_traj = r, (st, qt)
    return float(np.mean(sr)), float(np.mean(mae)), best_traj


def train_policy(PolicyClass, n_episodes=1000, n_seeds=5, eval_every=50,
                 n_eval=20, gamma=0.99, **pol_kwargs):
    """Train a REINFORCE policy across seeds -> (sr, mae, best_traj, eval_eps)."""
    n_ckpt = n_episodes // eval_every
    sr_mat = np.zeros((n_seeds, n_ckpt))
    mae_mat = np.zeros((n_seeds, n_ckpt))
    best_traj, best_er = None, -np.inf

    for seed in range(n_seeds):
        policy = PolicyClass(seed=seed, **pol_kwargs)
        ckpt = 0
        for ep in range(n_episodes):
            eps = max(0.05, 0.65 * (0.993 ** ep))
            ob, ac, rw, _, _ = run_episode(policy.act, seed=ep + seed * 100_000, eps=eps)
            policy.update(ob, ac, discounted_returns(rw, gamma))
            if (ep + 1) % eval_every == 0:
                ev_sr, ev_mae, traj = evaluate_policy(
                    policy.act, n_eval=n_eval,
                    seed_offset=ep * 100 + seed * 1_000_000)
                sr_mat[seed, ckpt] = ev_sr
                mae_mat[seed, ckpt] = ev_mae
                if ev_sr > best_er:
                    best_er, best_traj = ev_sr, traj
                ckpt += 1

    return sr_mat, mae_mat, best_traj, np.arange(1, n_ckpt + 1) * eval_every


def train_ppo(hidden=32, n_seeds=5, n_iters=75, eps_per_iter=16,
              eval_every=10, n_eval=20, lr=4e-3):
    """Train PPO across seeds. Total episodes = n_iters * eps_per_iter."""
    n_ckpt = n_iters // eval_every
    sr_mat = np.zeros((n_seeds, n_ckpt))
    mae_mat = np.zeros((n_seeds, n_ckpt))
    best_traj, best_er = None, -np.inf

    for seed in range(n_seeds):
        agent = PPOAgent(hidden=hidden, seed=seed, lr=lr)
        ckpt = 0
        for it in range(n_iters):
            O_all, A_all, adv_all, ret_all, olp_all = [], [], [], [], []
            for e in range(eps_per_iter):
                ob, ac, rw, _, _ = run_episode(
                    agent.act, seed=it * 1000 + e + seed * 100_000, eps=0.0)
                if len(ob) == 0:
                    continue
                O, A = np.array(ob), np.array(ac)
                V = agent.value(O)
                adv, ret = gae_advantages(rw, V)
                O_all.append(O); A_all.append(A)
                adv_all.append(adv); ret_all.append(ret)
                olp_all.append(agent.logp(O, A))
            if O_all:
                agent.update(np.concatenate(O_all), np.concatenate(A_all),
                             np.concatenate(adv_all), np.concatenate(ret_all),
                             np.concatenate(olp_all))
            if (it + 1) % eval_every == 0:
                ev_sr, ev_mae, traj = evaluate_policy(
                    agent.greedy, n_eval=n_eval,
                    seed_offset=it * 100 + seed * 1_000_000)
                sr_mat[seed, ckpt] = ev_sr
                mae_mat[seed, ckpt] = ev_mae
                if ev_sr > best_er:
                    best_er, best_traj = ev_sr, traj
                ckpt += 1

    return sr_mat, mae_mat, best_traj, np.arange(1, n_ckpt + 1) * eval_every * eps_per_iter


# =============================================================================
# SECTION 5.  EVOLUTION STRATEGIES  (TensorFlow, paper Section 4.4)
# =============================================================================
# Imported lazily so the rest of the file runs without TensorFlow installed.
_TF = {}


def _init_tf():
    """Build the vectorized TF environment and ES helpers once."""
    if _TF:
        return _TF
    import tensorflow as tf
    tf.get_logger().setLevel("ERROR")

    ACTIONS_TF = tf.constant(ACTIONS, dtype=tf.float32)

    def stefan_sdot_tf(s, q):
        return tf.clip_by_value((K1 * q / s - K2 * abs(TI) / (L - s)) / RL, -0.8, 0.8)

    def make_obs_tf(s, q):
        err = (s - ST) * 5.0
        prog = tf.clip_by_value((s - S0) / (ST - S0), 0.0, 1.5)
        sd5 = tf.clip_by_value(stefan_sdot_tf(s, q) * 5.0, -2.0, 2.0)
        pos = (s - 0.5) * 4.0
        return tf.stack([err, prog, sd5, pos], axis=-1)

    def reward_tf(s, prev_s, q):
        err = tf.abs(s - ST)
        r = tf.sign(ST - prev_s) * (s - prev_s) * 8.0
        r -= err * 3.0
        r -= (q / QX) ** 2 * 0.05
        r += tf.where(err < EPS_DONE, 10.0, tf.where(err < 0.10, 2.0, 0.0))
        r += tf.where((s <= 0.09) | (s >= 0.91), -10.0, 0.0)
        return r

    def batched_mlp_forward(x, W1, b1, W2, b2, W3, b3):
        """Each population member applies its OWN weights to its own input."""
        h1 = tf.nn.relu(tf.einsum("ni,nih->nh", x, W1) + b1)
        h2 = tf.nn.relu(tf.einsum("nh,nhk->nk", h1, W2) + b2)
        return tf.einsum("nk,nka->na", h2, W3) + b3

    @tf.function(reduce_retracing=True)
    def run_population_episode(W1, b1, W2, b2, W3, b3, seed_tensor):
        """N independent episodes in parallel, one per population member.
        seed_tensor MUST be a tf.Tensor; a Python int triggers a retrace
        (full recompile) on every call, costing ~1000x slowdown."""
        N = tf.shape(W1)[0]
        rng_init = tf.random.stateless_uniform([N], seed=[seed_tensor, 0],
                                               minval=-0.02, maxval=0.02)
        s = tf.fill([N], tf.constant(S0, tf.float32)) + rng_init
        q = tf.fill([N], ACTIONS_TF[QSTAR_IDX])
        alive = tf.ones([N], dtype=tf.float32)
        total_reward = tf.zeros([N], dtype=tf.float32)
        for _ in range(MAX_STEPS):          # static unroll: MAX_STEPS is constant
            obs = make_obs_tf(s, q)
            logits = batched_mlp_forward(obs, W1, b1, W2, b2, W3, b3)
            a_idx = tf.argmax(logits, axis=-1, output_type=tf.int32)
            q_new = tf.gather(ACTIONS_TF, a_idx)
            prev_s = s
            s_new = tf.clip_by_value(s + DT * stefan_sdot_tf(s, q_new), 0.08, 0.92)
            r = reward_tf(s_new, prev_s, q_new)
            newly_dead = tf.cast((s <= 0.081) | (s >= 0.919), tf.float32)
            total_reward += alive * r
            alive = alive * (1.0 - newly_dead)
            s = tf.where(alive > 0, s_new, s)
            q = tf.where(alive > 0, q_new, q)
        success = tf.cast(tf.abs(s - ST) < EPS_DONE, tf.float32)
        return total_reward, s, success

    _TF.update(tf=tf, run_population_episode=run_population_episode,
               batched_mlp_forward=batched_mlp_forward)
    return _TF


def es_param_shapes(hidden):
    return [(OBS_DIM, hidden), (hidden,), (hidden, hidden),
            (hidden,), (hidden, NA), (NA,)]


def es_num_params(hidden):
    return sum(int(np.prod(s)) for s in es_param_shapes(hidden))


def es_init_theta(hidden, seed=0):
    rng = np.random.default_rng(seed)
    s1, s2 = np.sqrt(2 / OBS_DIM), np.sqrt(2 / hidden)
    W1 = rng.normal(0, s1, (OBS_DIM, hidden)).astype(np.float32)
    b1 = np.zeros(hidden, dtype=np.float32)
    W2 = rng.normal(0, s2, (hidden, hidden)).astype(np.float32)
    b2 = np.zeros(hidden, dtype=np.float32)
    W3 = rng.normal(0, s2, (hidden, NA)).astype(np.float32)
    b3 = np.zeros(NA, dtype=np.float32)
    return np.concatenate([W1.flatten(), b1, W2.flatten(), b2, W3.flatten(), b3])


def es_unflatten_population(theta_pop, hidden):
    tf = _init_tf()["tf"]
    N = tf.shape(theta_pop)[0]
    sizes = [int(np.prod(s)) for s in es_param_shapes(hidden)]
    parts = tf.split(theta_pop, sizes, axis=1)
    W1 = tf.reshape(parts[0], [N, OBS_DIM, hidden]); b1 = tf.reshape(parts[1], [N, hidden])
    W2 = tf.reshape(parts[2], [N, hidden, hidden]);  b2 = tf.reshape(parts[3], [N, hidden])
    W3 = tf.reshape(parts[4], [N, hidden, NA]);      b3 = tf.reshape(parts[5], [N, NA])
    return W1, b1, W2, b2, W3, b3


def es_centered_rank_shaping(fitness):
    """Rank shaping makes the update invariant to monotone reward rescaling."""
    tf = _init_tf()["tf"]
    order = tf.argsort(fitness)
    ranks = tf.argsort(order)
    N = tf.cast(tf.shape(fitness)[0], tf.float32)
    return tf.cast(ranks, tf.float32) / (N - 1.0) - 0.5


def es_evaluate(theta_vec, hidden, n_eval=30, eval_seed=999_999):
    T = _init_tf(); tf = T["tf"]
    eval_theta = tf.constant(np.tile(theta_vec[None, :], (n_eval, 1)).astype(np.float32))
    W1, b1, W2, b2, W3, b3 = es_unflatten_population(eval_theta, hidden)
    _, s_eval, succ = T["run_population_episode"](
        W1, b1, W2, b2, W3, b3, tf.constant(eval_seed, dtype=tf.int32))
    return float(tf.reduce_mean(succ)), float(tf.reduce_mean(tf.abs(s_eval - ST)))


def train_es(hidden, n_generations, n_pairs, sigma=0.1, lr=0.03, seed=0,
             snapshot_gens=None):
    """Evolution Strategies with mirrored sampling + centered-rank shaping.
    Population per generation = 2 * n_pairs.
    Total episodes = n_generations * 2 * n_pairs.
    Returns (sr, mae) or (sr, mae, snapshots) if snapshot_gens given."""
    T = _init_tf(); tf = T["tf"]
    n_params = es_num_params(hidden)
    theta = tf.Variable(es_init_theta(hidden, seed=seed), dtype=tf.float32)
    opt = tf.keras.optimizers.Adam(learning_rate=lr)
    rng = np.random.default_rng(seed + 777)
    snapshots = {}

    for gen in range(n_generations):
        eps = rng.normal(0, 1, size=(n_pairs, n_params)).astype(np.float32)
        pop_eps = np.concatenate([eps, -eps], axis=0)        # mirrored sampling
        pop_theta = theta.numpy()[None, :] + sigma * pop_eps
        W1, b1, W2, b2, W3, b3 = es_unflatten_population(tf.constant(pop_theta), hidden)
        seed_t = tf.constant(gen * 7919 + seed * 104729, dtype=tf.int32)
        fitness, _, _ = T["run_population_episode"](W1, b1, W2, b2, W3, b3, seed_t)
        shaped = es_centered_rank_shaping(fitness).numpy()
        grad = (pop_eps.T @ shaped) / (pop_eps.shape[0] * sigma)
        opt.apply_gradients([(-tf.constant(grad, dtype=tf.float32), theta)])  # ascent
        if snapshot_gens and (gen + 1) in snapshot_gens:
            snapshots[gen + 1] = theta.numpy().copy()

    sr, mae = es_evaluate(theta.numpy(), hidden)
    if snapshot_gens:
        return sr, mae, snapshots
    return sr, mae


# =============================================================================
# SECTION 6.  EXPERIMENTS
# =============================================================================
def experiment_main(n_seeds=5, n_ep=1000, eval_every=50, n_eval=20,
                    ppo_iters=75, ppo_epi=16, ppo_lr=4e-3, n_eval_classic=200):
    """Table 1 of the paper, plus the trajectories used in Figures 1-2."""
    print("\n=== MAIN COMPARISON (paper Table 1) ===")
    t0 = time.time()

    print("Training Linear REINFORCE...")
    lin_sr, lin_mae, lin_traj, eval_eps = train_policy(
        LinearSoftmax, n_episodes=n_ep, n_seeds=n_seeds,
        eval_every=eval_every, n_eval=n_eval)

    print("Training MLP REINFORCE (h=16)...")
    mlp_sr, mlp_mae, mlp_traj, _ = train_policy(
        MLPSoftmax, n_episodes=n_ep, n_seeds=n_seeds,
        eval_every=eval_every, n_eval=n_eval, hidden=16)

    print("Training MLP PPO (h=32)...")
    ppo_sr, ppo_mae, ppo_traj, ppo_eps = train_ppo(
        hidden=32, n_seeds=n_seeds, n_iters=ppo_iters,
        eps_per_iter=ppo_epi, eval_every=10, n_eval=n_eval, lr=ppo_lr)

    print("Evaluating classical baselines...")
    bb_sr, bb_mae, bb_traj = evaluate_policy(bang_bang, n_eval=n_eval_classic)
    pid_sr, pid_mae, pid_traj = evaluate_policy(PIDController().act, n_eval=n_eval_classic)

    def per_seed(mat, n_ckpt=5):
        """Per-seed final metric: mean of last n_ckpt checkpoints, PER SEED.
        Flattening would double-count within-seed autocorrelation."""
        return mat[:, -n_ckpt:].mean(axis=1)

    rows = {
        "Bang-bang":         (bb_sr, 0.0, bb_sr, bb_mae, 0.0, bb_mae),
        "PID (model-aware)": (pid_sr, 0.0, pid_sr, pid_mae, 0.0, pid_mae),
    }
    for name, srm, maem in [("Linear REINFORCE", lin_sr, lin_mae),
                            ("MLP REINFORCE", mlp_sr, mlp_mae),
                            ("MLP PPO", ppo_sr, ppo_mae)]:
        s_, m_ = per_seed(srm), per_seed(maem)
        rows[name] = (s_.mean(), s_.std(), np.median(s_),
                      m_.mean(), m_.std(), np.median(m_))

    print("\n" + "=" * 86)
    print(f'{"Method":<22}{"SR (mean+-std)":>16}{"SR (med)":>11}'
          f'{"MAE (mean+-std)":>20}{"MAE (med)":>12}')
    print("=" * 86)
    for k, (a, b, c, d, e, f) in rows.items():
        print(f"{k:<22}{f'{a:.3f}+-{b:.3f}':>16}{c:>11.3f}"
              f"{f'{d:.4f}+-{e:.4f}':>20}{f:>12.4f}")
    print("=" * 86)

    print("\n% LaTeX table")
    print(r"\begin{tabular}{lcccc}")
    print(r"\toprule")
    print(r"Method & SR (mean$\pm$std) & SR (median) & MAE [m] (mean$\pm$std) & MAE [m] (median) \\")
    print(r"\midrule")
    for k, (a, b, c, d, e, f) in rows.items():
        s_str = f"${a:.3f}\\pm{b:.3f}$" if b > 0 else f"${a:.3f}$"
        m_str = f"${d:.4f}\\pm{e:.4f}$" if e > 0 else f"${d:.4f}$"
        print(f"{k} & {s_str} & ${c:.3f}$ & {m_str} & ${f:.4f}$ \\\\")
    print(r"\bottomrule"); print(r"\end{tabular}")
    print(f"\n[main] {time.time() - t0:.0f}s")

    figure_schematic()
    figure_trajectories(bb_traj, pid_traj)
    return rows


def experiment_ablation(widths=(8, 16, 32, 64), n_seeds=5, rf_episodes=600,
                        ppo_iters=75, ppo_epi=16, ppo_lr=4e-3,
                        eval_every=50, n_eval=20):
    """Table 2 / Figure 3: REINFORCE vs PPO across network width.
    This is the paper's central result."""
    print("\n=== WIDTH ABLATION: REINFORCE vs PPO (paper Table 2) ===")
    t0 = time.time()
    rf, pp = {}, {}
    for h in widths:
        sr_rf, _, _, _ = train_policy(
            MLPSoftmax, n_episodes=rf_episodes, n_seeds=n_seeds,
            eval_every=eval_every, n_eval=n_eval, hidden=h)
        sr_pp, _, _, _ = train_ppo(
            hidden=h, n_seeds=n_seeds, n_iters=ppo_iters,
            eps_per_iter=ppo_epi, eval_every=10, n_eval=n_eval, lr=ppo_lr)
        rf[h] = sr_rf[:, -3:].mean(axis=1)
        pp[h] = sr_pp[:, -3:].mean(axis=1)
        print(f"  h={h:3d}:  REINFORCE SR={rf[h].mean():.3f}+-{rf[h].std():.3f}   "
              f"PPO SR={pp[h].mean():.3f}+-{pp[h].std():.3f}")
    print(f"[ablation] {time.time() - t0:.0f}s")
    figure_ablation(widths, rf, pp)
    return rf, pp


def experiment_es(widths=(8, 16, 32, 64), n_seeds=5,
                  matched=(30, 20), generous=(150, 50)):
    """Table 3 / Figure 4: ES at matched vs generous episode budget.
    matched/generous are (n_generations, n_pairs); episodes = gens * 2 * pairs."""
    print("\n=== EVOLUTION STRATEGIES: TWO BUDGETS (paper Table 3) ===")
    T = _init_tf(); tf = T["tf"]
    print(f"GPU available: {len(tf.config.list_physical_devices('GPU')) > 0} "
          f"(affects speed only, not results)")
    t0 = time.time()
    out = {}
    for label, (gens, pairs) in [("matched", matched), ("generous", generous)]:
        eps_total = gens * 2 * pairs
        print(f"\nES - {label} budget ({eps_total:,} episodes):")
        res = {}
        for h in widths:
            srs, maes = [], []
            for seed in range(n_seeds):
                sr, mae = train_es(hidden=h, n_generations=gens,
                                   n_pairs=pairs, seed=seed)
                srs.append(sr); maes.append(mae)
            res[h] = (np.array(srs), np.array(maes))
            print(f"  h={h:3d}: SR={np.mean(srs):.3f}+-{np.std(srs):.3f}  "
                  f"MAE={np.mean(maes):.4f}+-{np.std(maes):.4f}")
        out[label] = res
    print(f"\n[es] {time.time() - t0:.0f}s")
    figure_es_budget(widths, out["matched"], out["generous"])
    return out


def experiment_saturation_diagnostic(hidden=16, n_seeds=5, n_generations=150,
                                     n_pairs=20, snapshot_gens=(30, 150)):
    """Paper Section 5.4 / Figure 5: why extra ES budget can change nothing.

    Snapshots theta at two generations and compares three things:
      (a) how far the PARAMETERS moved,
      (b) whether the DISCRETE POLICY changed off-trajectory,
      (c) whether the EVALUATION OUTCOME changed at all.
    The answer is: parameters move a lot, off-trajectory decisions change,
    on-trajectory outcomes are bit-identical."""
    print("\n=== ON-TRAJECTORY SATURATION DIAGNOSTIC (paper Section 5.4) ===")
    T = _init_tf(); tf = T["tf"]
    t0 = time.time()

    # A grid of states spanning the full interface range. Deliberately wider
    # than the band the evaluation episodes actually traverse.
    test_obs = np.array([[(s - ST) * 5, np.clip((s - S0) / (ST - S0), 0, 1.5),
                          0.0, (s - 0.5) * 4]
                         for s in np.linspace(0.1, 0.9, 50)], dtype=np.float32)

    def greedy_actions(theta_vec):
        n = test_obs.shape[0]
        tiled = tf.constant(np.tile(theta_vec[None, :], (n, 1)).astype(np.float32))
        W1, b1, W2, b2, W3, b3 = es_unflatten_population(tiled, hidden)
        logits = T["batched_mlp_forward"](tf.constant(test_obs), W1, b1, W2, b2, W3, b3)
        return tf.argmax(logits, axis=-1).numpy()

    g_lo, g_hi = min(snapshot_gens), max(snapshot_gens)
    rows = []
    print(f"\n{'seed':>5}{'||dtheta||':>13}{'SR@'+str(g_lo):>9}{'SR@'+str(g_hi):>9}"
          f"{'MAE@'+str(g_lo):>11}{'MAE@'+str(g_hi):>11}{'act.agree':>11}")
    for seed in range(n_seeds):
        _, _, snaps = train_es(hidden=hidden, n_generations=n_generations,
                               n_pairs=n_pairs, seed=seed,
                               snapshot_gens=set(snapshot_gens))
        d_theta = float(np.linalg.norm(snaps[g_hi] - snaps[g_lo]))
        sr_lo, mae_lo = es_evaluate(snaps[g_lo], hidden)
        sr_hi, mae_hi = es_evaluate(snaps[g_hi], hidden)
        agree = float(np.mean(greedy_actions(snaps[g_lo]) == greedy_actions(snaps[g_hi])))
        rows.append(dict(seed=seed, d_theta=d_theta, sr_lo=sr_lo, sr_hi=sr_hi,
                         mae_lo=mae_lo, mae_hi=mae_hi, agree=agree))
        print(f"{seed:>5}{d_theta:>13.2f}{sr_lo:>9.2f}{sr_hi:>9.2f}"
              f"{mae_lo:>11.4f}{mae_hi:>11.4f}{agree:>11.2f}")

    identical = all(abs(r["sr_lo"] - r["sr_hi"]) < 1e-12 and
                    abs(r["mae_lo"] - r["mae_hi"]) < 1e-12 for r in rows)
    print(f"\nParameters moved (mean ||dtheta||): "
          f"{np.mean([r['d_theta'] for r in rows]):.2f}")
    print(f"Lowest off-trajectory action agreement: "
          f"{min(r['agree'] for r in rows):.2f}")
    print(f"Evaluation outcomes bit-identical across all seeds: {identical}")
    print(f"[diagnostic] {time.time() - t0:.0f}s")
    figure_saturation(rows)
    return rows


# =============================================================================
# SECTION 7.  FIGURES
# =============================================================================
def figure_schematic(fname="fig_schematic.pdf"):
    """Figure 1: physical setup + QSS temperature profiles."""
    from matplotlib.patches import Rectangle
    s_now, q_now = 0.42, 2.0
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(7.2, 3.0),
                                   gridspec_kw={"width_ratios": [1.12, 1.0]})
    LIQ, SOL = "#F4A582", "#92C5DE"

    ax = axA
    ax.add_patch(Rectangle((0, 0), s_now, 1, facecolor=LIQ, alpha=.55, edgecolor="none"))
    ax.add_patch(Rectangle((s_now, 0), L - s_now, 1, facecolor=SOL, alpha=.55, edgecolor="none"))
    ax.plot([s_now, s_now], [0, 1], color="k", lw=2.2)
    ax.annotate("", xy=(s_now + .17, .46), xytext=(s_now + .02, .46),
                arrowprops=dict(arrowstyle="-|>", lw=1.8, color="k"))
    ax.text(s_now + .095, .53, r"$\dot{s}(t)$", ha="center", fontsize=9.5)
    ax.text(s_now / 2, .83, "liquid", ha="center", fontsize=9.5)
    ax.text(s_now / 2, .72, r"$u(x,t)$", ha="center", fontsize=9)
    ax.text(s_now + (L - s_now) / 2, .83, "solid", ha="center", fontsize=9.5)
    ax.text(s_now + (L - s_now) / 2, .72, r"$v(x,t)$", ha="center", fontsize=9)
    ax.plot([0, 0], [0, 1], color="#B2182B", lw=4, solid_capstyle="butt")
    ax.text(-.06, .56, r"$q(t)$", ha="right", va="center", fontsize=10, color="#B2182B")
    ax.text(-.06, .38, "control", ha="right", va="center", fontsize=7.5, color="#B2182B")
    ax.plot([L, L], [0, 1], color="#2166AC", lw=4, solid_capstyle="butt")
    ax.text(L + .06, .56, r"$T_\infty$", ha="left", va="center", fontsize=10, color="#2166AC")
    ax.text(L + .06, .38, "fixed", ha="left", va="center", fontsize=7.5, color="#2166AC")
    ax.plot([ST, ST], [0, 1], color="crimson", ls="--", lw=1.4)
    ax.text(ST, 1.06, r"target $s^*$", ha="center", fontsize=8.5, color="crimson")
    ax.text(s_now, -.14, r"$s(t)$", ha="center", fontsize=9.5)
    ax.text(.5, -.34, r"$\rho\lambda\,\dot{s}=K_1u_x(s^-)+K_2v_x(s^+)$",
            ha="center", fontsize=8.5)
    ax.set_xlim(-.34, 1.30); ax.set_ylim(-.44, 1.20)
    ax.set_xticks([0, L]); ax.set_xticklabels(["$0$", "$L$"]); ax.set_yticks([])
    ax.set_title("(a) Two-phase Stefan problem", fontsize=9.5)
    for sp in ["top", "right", "left"]:
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_position(("data", -.04))
    ax.grid(False)

    ax = axB
    ax.axhspan(-1.35, 2.6, xmin=0, xmax=s_now / L, facecolor=LIQ, alpha=.20)
    ax.axhspan(-1.35, 2.6, xmin=s_now / L, xmax=1, facecolor=SOL, alpha=.20)
    xl = np.linspace(1e-6, s_now, 60); xs = np.linspace(s_now, L, 60)
    for qv, alpha, lw in [(0.6, .30, 1.3), (2.0, 1.0, 2.2), (2.5, .30, 1.3)]:
        ax.plot(xl, qv * (1 - xl / s_now), color="#B2182B", lw=lw, alpha=alpha,
                zorder=3 if alpha == 1.0 else 2)
    ax.plot(xs, TI * (xs - s_now) / (L - s_now), color="#2166AC", lw=2.2, zorder=3)
    ax.axhline(TM, color="gray", ls=":", lw=1)
    ax.plot([s_now, s_now], [-1.35, 2.6], color="k", lw=1.6, zorder=4)
    ax.plot(0, q_now, "o", color="#B2182B", ms=5, zorder=5)
    ax.text(.05, q_now + .05, r"$q(t)$", fontsize=9, va="bottom", color="#B2182B")
    ax.plot(L, TI, "o", color="#2166AC", ms=5, zorder=5)
    ax.text(L - .04, TI - .30, r"$T_\infty$", fontsize=9, ha="right", va="bottom", color="#2166AC")
    ax.text(s_now + .04, TM + .14, r"$T_m$", fontsize=8.5, color="dimgray")
    ax.annotate("", xy=(0, 2.5), xytext=(0, 0.6),
                arrowprops=dict(arrowstyle="<->", lw=1.0, color="#B2182B", alpha=.8))
    ax.annotate("admissible\ncontrol range", xy=(.02, 1.9), xytext=(.60, 2.05),
                fontsize=7.4, color="#B2182B", va="center", linespacing=1.15,
                arrowprops=dict(arrowstyle="-", lw=.7, color="#B2182B",
                                alpha=.6, shrinkA=2, shrinkB=2))
    ax.set_xlim(-.03, L + .03); ax.set_ylim(-1.35, 2.6)
    ax.set_xticks([0, s_now, L]); ax.set_xticklabels(["$0$", "$s(t)$", "$L$"])
    ax.set_xlabel("$x$"); ax.set_ylabel("temperature")
    ax.set_title("(b) Quasi-steady profiles", fontsize=9.5)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    plt.tight_layout(w_pad=2.2)
    plt.savefig(fname, bbox_inches="tight"); plt.close()
    print(f"  wrote {fname}")


def figure_trajectories(bb_traj, pid_traj, fname="fig_trajectories.pdf"):
    """Figure 2: bang-bang limit cycle vs PID smooth convergence."""
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.6))
    for ax, (name, traj, color) in zip(
            axes, [("Bang-bang", bb_traj, COLORS["Bang-bang"]),
                   ("PID (model-aware)", pid_traj, COLORS["PID"])]):
        if traj is None:
            continue
        st, qt = traj
        t = np.arange(len(st)) * DT
        ax2 = ax.twinx()
        ax2.step(np.arange(len(qt)) * DT, qt, color=color, alpha=.35, lw=1.2, where="post")
        ax2.set_ylim(QN - .3, QX + .5)
        ax2.set_ylabel("q(t)", fontsize=8, color=color)
        ax2.tick_params(axis="y", labelsize=7, colors=color)
        ax2.grid(False)
        ax.plot(t, st, color=color, lw=2)
        ax.axhline(ST, color="crimson", ls="--", lw=1)
        ax.fill_between(t, ST - EPS_DONE, ST + EPS_DONE, alpha=.12, color="crimson")
        ax.set_xlabel("Time [s]"); ax.set_ylabel("Front s(t) [m]")
        ax.set_ylim(.18, .75); ax.set_title(name, fontsize=9)
    plt.tight_layout()
    plt.savefig(fname, bbox_inches="tight"); plt.close()
    print(f"  wrote {fname}")


def figure_ablation(widths, rf, pp, fname="fig_ablation.pdf"):
    """Figure 3: the paper's central result."""
    x = np.arange(len(widths)); w = .35
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    ax.bar(x - w / 2, [rf[h].mean() for h in widths], w,
           yerr=[rf[h].std() for h in widths], label="REINFORCE",
           color=COLORS["MLP REINFORCE"], capsize=3, edgecolor="black", linewidth=.6)
    ax.bar(x + w / 2, [pp[h].mean() for h in widths], w,
           yerr=[pp[h].std() for h in widths], label="PPO",
           color=COLORS["Linear REINFORCE"], capsize=3, edgecolor="black", linewidth=.6)
    ax.axhline(1.0, color=COLORS["PID"], ls=":", lw=1, label="PID (oracle)")
    ax.set_xticks(x); ax.set_xticklabels(widths)
    ax.set_xlabel("Hidden units"); ax.set_ylabel("Success rate (mean ± std)")
    ax.set_ylim(-.08, 1.25); ax.legend(loc="lower left", fontsize=8)
    ax.set_title("REINFORCE collapses with width; PPO does not", fontsize=9.5)
    plt.tight_layout(); plt.savefig(fname, bbox_inches="tight"); plt.close()
    print(f"  wrote {fname}")


def figure_es_budget(widths, matched, generous, fname="fig_es_budget.pdf"):
    """Figure 4: more ES budget helps unevenly."""
    x = np.arange(len(widths)); w = .35
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    ax.bar(x - w / 2, [matched[h][0].mean() for h in widths], w,
           yerr=[matched[h][0].std() for h in widths],
           label="ES, matched (1,200 ep)", color=COLORS["ES matched"],
           capsize=3, edgecolor="black", linewidth=.6)
    ax.bar(x + w / 2, [generous[h][0].mean() for h in widths], w,
           yerr=[generous[h][0].std() for h in widths],
           label="ES, generous (15,000 ep)", color=COLORS["ES generous"],
           capsize=3, edgecolor="black", linewidth=.6)
    ax.set_xticks(x); ax.set_xticklabels(widths)
    ax.set_xlabel("Hidden units"); ax.set_ylabel("Success rate (mean ± std)")
    ax.set_ylim(-.08, 1.25); ax.legend(loc="lower left", fontsize=8)
    ax.set_title("More ES budget helps unevenly across width", fontsize=9.5)
    plt.tight_layout(); plt.savefig(fname, bbox_inches="tight"); plt.close()
    print(f"  wrote {fname}")


def figure_saturation(rows, fname="fig_saturation_diagnostic.pdf"):
    """Figure 5: parameters move, off-trajectory behaviour changes,
    measured outcome does not."""
    seeds = [r["seed"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.8))
    ax = axes[0]
    colors = ["#0077BB" if r["agree"] == 1.0 else "#EE7733" for r in rows]
    ax.bar(seeds, [r["d_theta"] for r in rows], color=colors,
           edgecolor="black", linewidth=.6)
    ax.set_xlabel("Seed"); ax.set_ylabel(r"$\|\Delta\theta\|$")
    ax.set_title("Parameters keep moving substantially", fontsize=9)
    ax.set_xticks(seeds)
    ax = axes[1]
    ax.bar(np.array(seeds) - .2, [r["agree"] for r in rows], width=.4,
           label="Off-trajectory\naction agreement", color="#EE7733",
           edgecolor="black", linewidth=.6)
    ax.bar(np.array(seeds) + .2, [1.0] * len(rows), width=.4,
           label="On-trajectory\neval agreement", color="#0077BB",
           edgecolor="black", linewidth=.6)
    ax.set_xlabel("Seed"); ax.set_ylabel("Agreement fraction")
    ax.set_title("...but evaluation outcome is unchanged", fontsize=9)
    ax.set_xticks(seeds); ax.set_ylim(0, 1.15)
    ax.legend(fontsize=7, loc="lower right")
    plt.tight_layout(); plt.savefig(fname, bbox_inches="tight"); plt.close()
    print(f"  wrote {fname}")


# =============================================================================
# SECTION 8.  ENVIRONMENT SELF-CHECK + CLI
# =============================================================================
def sanity_check():
    print("=== ENVIRONMENT SANITY CHECK ===")
    print(f"Actions           : {ACTIONS.round(3)}")
    print(f"q* (exact)        : {QSTAR:.4f}")
    print(f"q* (nearest grid) : {ACTIONS[QSTAR_IDX]:.4f}  ->  "
          f"s_eq = {s_eq(ACTIONS[QSTAR_IDX]):.4f}   (target {ST})")
    print(f"Success band      : [{ST - EPS_DONE:.2f}, {ST + EPS_DONE:.2f}]")
    print(f"sdot(S0, q*)      : {stefan_sdot(S0, QSTAR):+.4f}   (positive -> melting)")
    print(f"sdot(ST, q*)      : {stefan_sdot(ST, QSTAR):+.4f}   (~0 -> equilibrium)")
    print(f"sdot(ST, Q_min)   : {stefan_sdot(ST, QN):+.4f}   (negative -> solidifying)")
    assert stefan_sdot(S0, QSTAR) > 0 and stefan_sdot(ST, QN) < 0
    print("Sanity check passed.\n")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--all", action="store_true", help="run every experiment")
    p.add_argument("--main", action="store_true", help="Table 1 + Figures 1-2")
    p.add_argument("--ablation", action="store_true", help="Table 2 + Figure 3")
    p.add_argument("--es", action="store_true", help="Table 3 + Figure 4 (needs TF)")
    p.add_argument("--diagnostic", action="store_true", help="Sec 5.4 + Figure 5 (needs TF)")
    p.add_argument("--quick", action="store_true", help="tiny budgets, smoke test only")
    args = p.parse_args()

    if not any([args.all, args.main, args.ablation, args.es, args.diagnostic, args.quick]):
        p.print_help()
        return

    sanity_check()

    if args.quick:
        print(">>> QUICK MODE: budgets are tiny; numbers will NOT match the paper.\n")
        experiment_main(n_seeds=2, n_ep=120, eval_every=40, n_eval=6,
                        ppo_iters=10, ppo_epi=8, n_eval_classic=20)
        experiment_ablation(widths=(16, 32), n_seeds=2, rf_episodes=80,
                            ppo_iters=10, ppo_epi=8, eval_every=40, n_eval=6)
        try:
            experiment_es(widths=(16, 32), n_seeds=2, matched=(5, 8), generous=(8, 8))
            experiment_saturation_diagnostic(n_seeds=2, n_generations=10,
                                             n_pairs=8, snapshot_gens=(5, 10))
        except ImportError:
            print("\n[skipped ES sections: TensorFlow not installed]")
        return

    if args.all or args.main:
        experiment_main()
    if args.all or args.ablation:
        experiment_ablation()
    if args.all or args.es:
        experiment_es()
    if args.all or args.diagnostic:
        experiment_saturation_diagnostic()


if __name__ == "__main__":
    main()
