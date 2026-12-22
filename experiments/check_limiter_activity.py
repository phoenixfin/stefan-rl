"""How often does the velocity limiter of the benchmark plant act in closed loop?
    python experiments/check_limiter_activity.py  -> results/limiter_activity.csv
For each classical controller on the Stefan-Track evaluation episodes: share of episodes in which the unlimited QSS speed
exceeds the limiter (|sdot| > 0.8) at least once, and share of (episode, step) pairs in which it does."""
import csv, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import numpy as np
from stefan_rl.agents_v2 import EVAL_EPISODES, EVAL_SEED
from stefan_rl.controllers_v2 import BangBang, Constant, PID
from stefan_rl.env_v2 import BatchStefanV2, K1, L, RL, SDOT_CLIP, T_INF, V2Config

cfg = V2Config()
rows = []
for name, mk in (("PI (tuned)", lambda: PID(0.5, 8.0, 0.0, "none")), ("bang-bang", lambda: BangBang()), ("constant (mid)", lambda: Constant(cfg))):
    env = BatchStefanV2(EVAL_EPISODES, cfg, EVAL_SEED)
    ctrl = mk(); ctrl.reset(env); obs = env.obs()
    act = np.zeros((cfg.horizon, env.n), bool)
    for t in range(cfg.horizon):
        a = ctrl(env, obs)
        q = env.actions[a]
        raw = (K1 * q / env.s - env.k2 * abs(T_INF) / (L - env.s)) / RL
        act[t] = np.abs(raw) > SDOT_CLIP
        obs, _, _ = env.step(a)
    rows.append([name, float(act.any(axis=0).mean()), float(act.mean())])
    print(rows[-1])
with open(os.path.join(HERE, "..", "results", "limiter_activity.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["controller", "frac_episodes_limiter_active", "frac_steps_limiter_active"]); w.writerows(rows)
