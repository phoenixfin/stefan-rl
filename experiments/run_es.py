"""Evolution Strategies on the v1 task (NumPy port) -- matched vs generous budget + saturation diagnostic.

    python experiments/run_es.py --stage budget     --seeds 10 --workers 7
    python experiments/run_es.py --stage saturation --seeds 10 --workers 7

Outputs: results/es_budget.csv  (one row per width x budget x seed)
         results/es_saturation.csv  (one row per seed: parameter movement, off-/on-trajectory action
                                     agreement, outcome identity between generation 30 and 150)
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
from stefan_rl import es_v1 as es

BUDGETS = {"matched": (30, 20), "generous": (150, 50)}      # (generations, mirrored pairs); episodes = gens*2*pairs


def job_budget(args):
    budget, h, seed = args
    gens, pairs = BUDGETS[budget]
    theta, _ = es.train_es(h, gens, pairs, seed=seed)
    r = es.evaluate(theta, h, n_eval=100)
    return dict(budget=budget, episodes=gens * 2 * pairs, hidden=h, seed=seed, SR=r["SR"], MAE=r["MAE"])


def job_saturation(args):
    """Train one seed for 150 generations (population 40) and compare the generation-30 and generation-150 policies."""
    h, seed = args
    _, snaps = es.train_es(h, 150, 20, seed=seed, snapshot_gens={30, 150})
    a, b = snaps[30], snaps[150]
    ra, rb = es.evaluate(a, h, n_eval=100, record_obs=True), es.evaluate(b, h, n_eval=100, record_obs=True)
    # (1) broad off-trajectory grid of 50 states (as in the submitted diagnostic; velocity feature = 0)
    grid = np.array([[(s - es.ST) * 5, np.clip((s - es.S0) / (es.ST - es.S0), 0, 1.5), 0.0, (s - 0.5) * 4]
                     for s in np.linspace(0.1, 0.9, 50)])
    act = lambda th: es.forward(grid, es.unflatten(np.tile(th[None], (50, 1)), h)).argmax(1)
    grid_agree = float((act(a) == act(b)).mean())

    # (2) agreement on the states the evaluation episodes actually visit (measured, not assumed):
    #     replay the visited observations of policy A and of policy B through BOTH networks.
    def agree_on(rec, other_theta):
        O, alive = rec["obs"], rec["alive"] > 0                 # [T, n, 4], [T, n]
        flat = O[alive]                                          # visited, still-alive observations
        W = es.unflatten(np.tile(other_theta[None], (len(flat), 1)), h)
        return float((es.forward(flat, W).argmax(1) == rec["act"][alive]).mean())
    on_agree = 0.5 * (agree_on(ra, b) + agree_on(rb, a))
    same_outcome = bool(abs(ra["SR"] - rb["SR"]) < 1e-12 and abs(ra["MAE"] - rb["MAE"]) < 1e-12)
    return dict(hidden=h, seed=seed, dtheta=float(np.linalg.norm(b - a)), grid_agreement=grid_agree,
                on_trajectory_agreement=on_agree, SR30=ra["SR"], SR150=rb["SR"], MAE30=ra["MAE"], MAE150=rb["MAE"],
                identical_outcome=same_outcome)


def write(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--widths", type=int, nargs="+", default=[8, 16, 32, 64])
    ap.add_argument("--stage", choices=["budget", "saturation"], required=True,
                    help="run one stage per invocation (each stage is sharded across --workers processes)")
    ap.add_argument("--out", default=os.path.join(HERE, "..", "results"))
    add_args(ap)
    a = ap.parse_args()
    if a.stage == "budget":
        jobs = [(b, h, s) for h in sorted(a.widths, reverse=True) for b in BUDGETS for s in range(a.seeds)]
        rows = pmap(job_budget, jobs, a, os.path.abspath(__file__))
        if rows is not None:
            write(os.path.join(a.out, "es_budget.csv"), rows)
            print("wrote es_budget.csv")
    else:
        rows = pmap(job_saturation, [(16, s) for s in range(a.seeds)], a, os.path.abspath(__file__))
        if rows is not None:
            write(os.path.join(a.out, "es_saturation.csv"), rows)
            print("wrote es_saturation.csv")


if __name__ == "__main__":
    main()
