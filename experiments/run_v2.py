"""Learned controllers on Stefan-Track (v2): PPO / REINFORCE variants, linear vs MLP, 10 seeds each.

    python experiments/run_v2.py --seeds 10 --workers 7 --episodes 4000

Outputs: results/v2_runs.csv     final greedy evaluation of every (method, seed) on the shared 200 episodes
         results/v2_curves.csv   learning curves (episodes, success rate, settled tracking error)
All methods use the same environment, reward, 17-level action grid, and total training-episode budget.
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
from stefan_rl.agents_v2 import train
from stefan_rl.env_v2 import V2Config

# name -> (episodes per iteration, agent kwargs)
CONFIGS = {
    "PPO_MLP16":          (16, dict(hidden=16)),
    "PPO_MLP64":          (16, dict(hidden=64)),
    "PPO_linear":         (16, dict(hidden=0)),
    "PPO_MLP64_nocritic": (16, dict(hidden=64, baseline="std")),
    "PPO_MLP64_noclip":   (16, dict(hidden=64, clip=None)),
    "REINFORCE_MLP64":    (4,  dict(hidden=64, baseline="std", clip=None, ent=0.0, epochs=1, minibatch=None, lr=3e-3)),
    "REINFORCE_MLP16":    (4,  dict(hidden=16, baseline="std", clip=None, ent=0.0, epochs=1, minibatch=None, lr=3e-3)),
    "REINFORCE_linear":   (4,  dict(hidden=0,  baseline="std", clip=None, ent=0.0, epochs=1, minibatch=None, lr=3e-3)),
    # same agents, observation extended with the running integral of the tracking error (memory, as in a PI controller)
    "PPO_MLP64_integral": (16, dict(hidden=64)),
    "PPO_linear_integral": (16, dict(hidden=0)),
}
ENV_OVERRIDES = {"PPO_MLP64_integral": dict(integral_obs=True), "PPO_linear_integral": dict(integral_obs=True)}


def job(args):
    name, seed, episodes = args
    epi, kw = CONFIGS[name]
    cfg = V2Config(**ENV_OVERRIDES.get(name, {}))
    n_iters = episodes // epi
    _, curve = train(cfg, seed=seed, total_episodes=episodes, eps_per_iter=epi,
                     eval_every=max(1, n_iters // 10), **kw)
    return name, seed, curve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--episodes", type=int, default=4000)
    ap.add_argument("--methods", nargs="*", default=list(CONFIGS))
    ap.add_argument("--out", default=os.path.join(HERE, "..", "results"))
    ap.add_argument("--tag", default="", help="suffix for output files, e.g. '_integral'")
    add_args(ap)
    a = ap.parse_args()
    jobs = [(m, s, a.episodes) for m in a.methods for s in range(a.seeds)]
    res = pmap(job, jobs, a, os.path.abspath(__file__))
    if res is None:
        return
    out = a.out
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, f"v2_runs{a.tag}.csv"), "w", newline="") as f1, \
         open(os.path.join(out, f"v2_curves{a.tag}.csv"), "w", newline="") as f2:
        w1, w2 = csv.writer(f1), csv.writer(f2)
        w1.writerow(["method", "seed", "episodes", "success", "tail_err", "final_err"])
        w2.writerow(["method", "seed", "episodes", "success", "tail_err", "final_err"])
        for name, seed, curve in res:
            for row in curve:
                w2.writerow([name, seed, *row])
            w1.writerow([name, seed, *curve[-1]])
    print(f"wrote v2_runs{a.tag}.csv and v2_curves{a.tag}.csv to {out}")


if __name__ == "__main__":
    main()
