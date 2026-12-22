"""Stress tests: regimes in which a tuned PI controller is not trivially adequate.

    python experiments/run_stress.py --seeds 10 --workers 6

The regimes are fixed here, before any result was seen:
    base      Stefan-Track as in run_v2.py (reference)
    noise     Gaussian noise (sd 0.01 = half the success tolerance) on the measured position
    delay     the control reaches the plant 4 steps (0.16 time units) after it is commanded
    ratelim   the wall temperature may move by at most 0.04 per step (1.8 % of the 2.2 range)
    k2step    the solid conductivity changes by up to +-30 % at an unobserved random step in [30, 70)
    combined  noise + delay + rate limit + K2 step
    severe    twice the severity of `combined` on every factor (noise 0.02, delay 8, rate limit 0.02, K2 step 60 %);
              chosen from the PI-only sweep because tuned PI is clearly inadequate there
For each regime, PI gains (and PI with conditional-integration anti-windup) are re-tuned on separate tuning
episodes and PPO (64 units) is re-trained from scratch with 10 seeds, in two versions: the standard observation
(`PPO_MLP64`) and an augmented one with the integral of the measured error and the pending commands
(`PPO_MLP64_aug`).  Everything is scored on the same 200 evaluation episodes (same noise realisations).
Output: results/stress_runs.csv (learned), results/stress_classical.csv
"""
import argparse
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

from _parallel import add_args, pmap
from stefan_rl.agents_v2 import EVAL_EPISODES, EVAL_SEED
from stefan_rl.controllers_ext import PIMeas, evaluate_ext, run_on, train_ext, tune_pi
from stefan_rl.env_ext import V3Config

REGIMES = {
    "base": {},
    "noise": dict(noise_sd=0.01),
    "delay": dict(delay=4),
    "ratelim": dict(rate_limit=0.04),
    "k2step": dict(k2_step=0.3),
    "combined": dict(noise_sd=0.01, delay=4, rate_limit=0.04, k2_step=0.3),
    # added after the PI-only severity sweep (experiments/sweep_pi_severity.py, joint factor 2), before any learned run:
    "severe": dict(noise_sd=0.02, delay=8, rate_limit=0.02, k2_step=0.6),
}


def make_cfg(regime, variant="plain"):
    kw = dict(REGIMES[regime])
    if variant == "aug":
        kw.update(integral_obs=True, queue_obs=True)
    return V3Config(**kw)


class ConstMid:
    def reset(self, env): pass
    def __call__(self, env, obs): return np.full(env.n, env.cfg.n_actions // 2)


def job(args):
    if args[0] == "classical":
        regime = args[1]
        cfg = make_cfg(regime)
        out = []
        m = run_on(ConstMid(), cfg, EVAL_EPISODES, EVAL_SEED)
        out.append((regime, "constant (mid)", "", m))
        m = run_on(PIMeas(0.0, 0.0, "nominal"), cfg, EVAL_EPISODES, EVAL_SEED)
        out.append((regime, "open-loop nominal feed-forward", "", m))
        for aw in (False, True):
            pi, info = tune_pi(cfg, anti_windup=aw)
            m = run_on(pi, cfg, EVAL_EPISODES, EVAL_SEED)
            out.append((regime, "PI + anti-windup" if aw else "PI", f"kp={info['kp']};ki={info['ki']}", m))
        pi, info = tune_pi(cfg, feedforward="oracle")
        m = run_on(pi, cfg, EVAL_EPISODES, EVAL_SEED)
        out.append((regime, "PI + oracle feed-forward", f"kp={info['kp']};ki={info['ki']}", m))
        return [(r, n, "", -1, float(m["success"].mean()), float(m["tail_err"].mean()), float(m["final_err"].mean()), note)
                for r, n, note, m in out]
    _, regime, variant, seed, episodes = args
    cfg = make_cfg(regime, variant)
    agent, _ = train_ext(cfg, seed=seed, total_episodes=episodes, eps_per_iter=16,
                         eval_every=max(1, episodes // 16 // 10), hidden=64)
    m = evaluate_ext(agent.greedy, cfg, EVAL_EPISODES, EVAL_SEED)
    return [(regime, f"PPO_MLP64{'_aug' if variant == 'aug' else ''}", variant, seed, float(m["success"].mean()),
             float(m["tail_err"].mean()), float(m["final_err"].mean()), "")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--episodes", type=int, default=4000)
    ap.add_argument("--regimes", nargs="*", default=[r for r in REGIMES if r != "base"])
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default=os.path.join(HERE, "..", "results"))
    add_args(ap)
    a = ap.parse_args()
    jobs = [("classical", r) for r in REGIMES]
    jobs += [("agent", r, v, s, a.episodes) for r in a.regimes for v in ("plain", "aug") for s in range(a.seeds)]
    res = pmap(job, jobs, a, os.path.abspath(__file__))
    if res is None:
        return
    with open(os.path.join(a.out, f"stress{a.tag}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["regime", "method", "variant", "seed", "success", "tail_err", "final_err", "note"])
        for block in res:
            w.writerows(block)
    print(f"wrote stress{a.tag}.csv")


if __name__ == "__main__":
    main()
