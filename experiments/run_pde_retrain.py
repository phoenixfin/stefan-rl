"""PPO trained on the plant it is tested on (no zero-shot transfer): exact QSS ODE (no velocity limiter) and the PDE at Ste = 0.1.

    python experiments/run_pde_retrain.py --seeds 10 --workers 4        -> results/pde_retrain.csv
The PDE target uses 5 seeds (training takes ~9 min per run), the exact QSS 10. Training on the PDE uses 10 sub-steps per control step (N = 20); evaluation uses 40 (as in run_pde_transfer.py).
"""
import argparse
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)
os.environ.setdefault("OMP_NUM_THREADS", "1")

from _parallel import add_args, pmap
from stefan_rl.agents_v2 import EVAL_EPISODES, EVAL_SEED
from stefan_rl.controllers_ext import evaluate_ext, train_ext
from stefan_rl.env_ext import V3Config

TARGETS = [("qss_exact", None), ("pde", 0.1)]
VARIANTS = {"PPO_MLP64": False, "PPO_MLP64_integral": True}


def job(args):
    plant, ste, name, seed, episodes = args
    integral = VARIANTS[name]
    kw = dict(plant=plant, ste=(ste or 0.1), integral_obs=integral)
    cfg_train = V3Config(pde_substeps=10, **kw)
    cfg_eval = V3Config(pde_substeps=40, **kw)
    agent, _ = train_ext(cfg_train, seed=seed, total_episodes=episodes, eps_per_iter=16,
                         eval_every=max(1, episodes // 16 // 10), hidden=64)
    m = evaluate_ext(agent.greedy, cfg_eval, EVAL_EPISODES, EVAL_SEED)
    return [["agent_retrained", name, seed, plant, "" if ste is None else ste, float(m["success"].mean()),
             float(m["tail_err"].mean()), float(m["final_err"].mean()), "trained on the evaluation plant"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--episodes", type=int, default=4000)
    ap.add_argument("--out", default=os.path.join(HERE, "..", "results"))
    add_args(ap)
    a = ap.parse_args()
    jobs = [(p, s, n, seed, a.episodes) for seed in range(a.seeds) for (p, s) in TARGETS for n in VARIANTS
            if not (p == 'pde' and seed >= 5)]      # PDE training is ~4x slower: 5 seeds there, 10 on the exact QSS
    res = pmap(job, jobs, a, os.path.abspath(__file__))
    if res is None:
        return
    with open(os.path.join(a.out, "pde_retrain.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["kind", "method", "seed", "plant", "ste", "success", "tail_err", "final_err", "note"])
        for block in res:
            w.writerows(block)
    print("wrote pde_retrain.csv")


if __name__ == "__main__":
    main()
