"""Classical reference controllers on Stefan-Track (v2).

Gains of PI/PID controllers are tuned by grid search on tuning episodes (seed 777) and evaluated on
the shared evaluation episodes (EVAL_SEED), so every method, learned or classical, is scored on the
same 200 episodes.

    python experiments/run_v2_baselines.py            -> results/v2_baselines.csv + .json
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import numpy as np

from stefan_rl.agents_v2 import EVAL_SEED, EVAL_EPISODES
from stefan_rl.controllers_v2 import BangBang, Constant, PID, run_controller, tune_pid
from stefan_rl.env_v2 import K2_NOMINAL, V2Config


def main():
    cfg = V2Config()
    rows, tuned = [], {}
    fixed = [Constant(cfg), BangBang()]
    # best constant level chosen in hindsight on the evaluation episodes themselves (an optimistic bound)
    scan = [(float(run_controller(Constant(cfg, i), cfg, EVAL_EPISODES, EVAL_SEED)["success"].mean()), i)
            for i in range(cfg.n_actions)]
    best_sr, best_i = max(scan)
    best_const = Constant(cfg, best_i)
    best_const.name = "constant (best level, hindsight)"
    tuned["constant_scan"] = {str(i): s for s, i in scan}
    fixed.insert(1, best_const)
    for ff in ("none", "nominal", "oracle"):
        ctrl, info = tune_pid(ff, cfg)
        tuned[ctrl.name] = info
        fixed.append(ctrl)
    # untuned reference: nominal feed-forward with no feedback at all (pure model-based open loop)
    open_loop = PID(0.0, 0.0, 0.0, "nominal")
    open_loop.name = "open-loop nominal feed-forward"
    fixed.append(open_loop)
    for ctrl in fixed:
        m = run_controller(ctrl, cfg, EVAL_EPISODES, EVAL_SEED)
        rows.append(dict(method=ctrl.name, success=float(m["success"].mean()),
                         tail_err=float(m["tail_err"].mean()), final_err=float(m["final_err"].mean())))
        print(f"{ctrl.name:34s} SR={rows[-1]['success']:.3f}  tail MAE={rows[-1]['tail_err']:.4f}  "
              f"final MAE={rows[-1]['final_err']:.4f}")
    out = os.path.join(HERE, "..", "results")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "v2_baselines.json"), "w") as f:
        json.dump(dict(config=cfg.__dict__, k2_nominal=K2_NOMINAL, tuned_gains=tuned, results=rows), f, indent=2)
    with open(os.path.join(out, "v2_baselines.csv"), "w") as f:
        f.write("method,success,tail_err,final_err\n")
        for r in rows:
            f.write(f"{r['method']},{r['success']:.4f},{r['tail_err']:.5f},{r['final_err']:.5f}\n")


if __name__ == "__main__":
    main()
