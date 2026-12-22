"""PI-only severity sweep: where does a re-tuned PI controller stop being adequate?  (exploratory; no learned agent involved)

    python experiments/sweep_pi_severity.py            -> results/pi_severity.csv
One-factor sweeps (noise, delay, rate limit, K2 step) and a joint scaling of all four.
"""
import csv, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from stefan_rl.agents_v2 import EVAL_EPISODES, EVAL_SEED
from stefan_rl.controllers_ext import run_on, tune_pi
from stefan_rl.env_ext import V3Config

SWEEPS = {
    "noise": [dict(noise_sd=v) for v in (0.0, 0.01, 0.02, 0.04, 0.08)],
    "delay": [dict(delay=v) for v in (0, 4, 8, 12, 16, 24)],
    "ratelim": [dict(rate_limit=v) for v in (0.0, 0.04, 0.02, 0.01, 0.005)],
    "k2step": [dict(k2_step=v) for v in (0.0, 0.3, 0.6)],
    "joint": [dict(noise_sd=0.01 * k, delay=int(round(4 * k)), rate_limit=0.04 / k, k2_step=min(0.3 * k, 0.6)) for k in (0.5, 1, 2, 3, 4)],
}
rows = []
for name, cfgs in SWEEPS.items():
    for kw in cfgs:
        cfg = V3Config(**kw)
        out = {}
        for aw in (False, True):
            pi, info = tune_pi(cfg, anti_windup=aw)
            m = run_on(pi, cfg, EVAL_EPISODES, EVAL_SEED)
            out[aw] = (float(m["success"].mean()), float(m["tail_err"].mean()), info["kp"], info["ki"])
        best = max(out.values(), key=lambda t: (t[0], -t[1]))
        rows.append([name, ";".join(f"{k}={v}" for k, v in kw.items()), out[False][0], out[False][1], out[False][2], out[False][3],
                     out[True][0], out[True][1], best[0]])
        print(rows[-1], flush=True)
with open(os.path.join(HERE, "..", "results", "pi_severity.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["sweep", "setting", "pi_success", "pi_tail", "pi_kp", "pi_ki", "pi_aw_success", "pi_aw_tail", "best_success"])
    w.writerows(rows)
