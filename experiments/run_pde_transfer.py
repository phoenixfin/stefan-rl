"""Closed-loop comparison on the two-phase PDE plant (Stefan-Track episodes, same 200 evaluation episodes).

    python experiments/run_pde_transfer.py --seeds 10 --workers 5

* classical controllers on the benchmark QSS plant (explicit Euler + velocity limiter), on the exact QSS ODE
  (no limiter) and on the PDE plant at several Stefan numbers; PI gains from the QSS
  benchmark (results/v2_baselines.json) and PI gains re-tuned on the PDE plant (100 tuning episodes, seed 777);
* PPO (64 hidden units, with and without the integral of the error in the observation) trained on the QSS plant
  exactly as in run_v2.py and then evaluated, greedy and without further training, on the PDE plant.
Output: results/pde_transfer.csv
"""
import argparse
import csv
import json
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
from stefan_rl.controllers_v2 import BangBang, Constant
from stefan_rl.env_ext import V3Config

STES = [0.01, 0.03, 0.1, 0.3, 1.0]
AGENTS = {"PPO_MLP64": dict(hidden=64), "PPO_MLP64_integral": dict(hidden=64)}
PLANTS = [("qss", None), ("qss_exact", None)] + [("pde", s) for s in STES]


def cfg_for(plant, ste, integral=False, substeps=40):
    return V3Config(plant=plant, ste=(ste if ste else 0.1), pde_substeps=substeps, integral_obs=integral)


def row(kind, method, seed, plant, ste, m, extra=""):
    return [kind, method, seed, plant, "" if ste is None else ste, float(m["success"].mean()),
            float(m["tail_err"].mean()), float(m["final_err"].mean()), extra]


def job(args):
    kind = args[0]
    if kind == "classical":
        plant, ste = args[1], args[2]
        base = json.load(open(os.path.join(HERE, "..", "results", "v2_baselines.json")))["tuned_gains"]["PI[none]"]
        cfg = cfg_for(plant, ste)
        out = []
        ctrls = [("constant (mid)", Constant(cfg)), ("bang-bang", BangBang()),
                 ("PI (gains tuned on QSS)", PIMeas(base["kp"], base["ki"])),
                 ("open-loop nominal feed-forward", PIMeas(0.0, 0.0, "nominal")),
                 ("PI + oracle feed-forward (gains from QSS)", PIMeas(base["kp"], base["ki"], "oracle"))]
        for name, c in ctrls:
            m = run_on(_Adapt(c), cfg, EVAL_EPISODES, EVAL_SEED)
            out.append(row("classical", name, -1, plant, ste, m))
        tune_cfg = cfg_for(plant, ste, substeps=20)
        pi, info = tune_pi(tune_cfg, n_eps=100)
        m = run_on(pi, cfg, EVAL_EPISODES, EVAL_SEED)
        out.append(row("classical", "PI (re-tuned on this plant)", -1, plant, ste, m, f"kp={info['kp']};ki={info['ki']}"))
        return out
    name, seed, episodes = args[1], args[2], args[3]
    integral = name.endswith("integral")
    cfg_q = cfg_for("qss", None, integral)
    agent, curve = train_ext(cfg_q, seed=seed, total_episodes=episodes, eps_per_iter=16,
                             eval_every=max(1, episodes // 16 // 10), **AGENTS[name])
    out = []
    for plant, ste in PLANTS:
        m = evaluate_ext(agent.greedy, cfg_for(plant, ste, integral), EVAL_EPISODES, EVAL_SEED)
        out.append(row("agent", name, seed, plant, ste, m))
    return out


class _Adapt:
    """Make controllers that read env.s (Constant, BangBang) usable through run_on (they only need env.n / env.s)."""
    def __init__(self, c): self.c = c
    def reset(self, env): self.c.reset(env)
    def __call__(self, env, obs): return self.c(env, obs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--episodes", type=int, default=4000)
    ap.add_argument("--out", default=os.path.join(HERE, "..", "results"))
    add_args(ap)
    a = ap.parse_args()
    jobs = [("classical", p, s) for p, s in PLANTS]
    jobs += [("agent", n, s, a.episodes) for n in AGENTS for s in range(a.seeds)]
    res = pmap(job, jobs, a, os.path.abspath(__file__))
    if res is None:
        return
    with open(os.path.join(a.out, "pde_transfer.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["kind", "method", "seed", "plant", "ste", "success", "tail_err", "final_err", "note"])
        for block in res:
            w.writerows(block)
    print("wrote pde_transfer.csv")


if __name__ == "__main__":
    main()
