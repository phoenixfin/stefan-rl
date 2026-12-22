"""Does the submitted evaluation of the model-aware PID carry controller state across episodes?

The submitted `evaluate_policy(PIDController().act, n_eval=200)` builds ONE controller and runs 200 episodes with it;
`run_episode` never calls `reset()`, so the clipped integral term (and the previous-error term) of one episode
is the initial state of the next.  This script evaluates the PID (a) as submitted and (b) with a fresh controller
per episode, on the same 200 episodes.

    python experiments/check_pid_reset.py       -> prints both rows and writes results/audit_pid_reset.csv
"""
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import numpy as np

from stefan_rl import legacy_v1

lg = legacy_v1.load()


def run(fresh_each_episode, n_eval=200, offset=9_000_000):
    ctrl = lg.PIDController()
    sr, mae = [], []
    for i in range(n_eval):
        if fresh_each_episode:
            ctrl = lg.PIDController()
        _, _, _, st, _ = lg.run_episode(ctrl.act, seed=offset + i, eps=0.0)
        sr.append(abs(st[-1] - lg.ST) < lg.EPS_DONE)
        mae.append(abs(st[-1] - lg.ST))
    return float(np.mean(sr)), float(np.mean(mae))


def main():
    rows = [("as submitted (state carried across episodes)", *run(False)),
            ("fresh controller per episode", *run(True))]
    for name, sr, mae in rows:
        print(f"{name:48s} success {sr:.3f}   mean abs. error {mae:.5f}")
    os.makedirs(os.path.join(HERE, "..", "results"), exist_ok=True)
    with open(os.path.join(HERE, "..", "results", "audit_pid_reset.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["evaluation", "success", "mae"])
        for name, sr, mae in rows:
            w.writerow([name, f"{sr:.3f}", f"{mae:.5f}"])


if __name__ == "__main__":
    main()
