"""Is the submitted PPO job reproducible bit-for-bit?  Compare a re-run with stored shard pickles.

    OMP_NUM_THREADS=1 python experiments/check_determinism.py --src <dir with diag1_shard*.pkl>
    OMP_NUM_THREADS=8 python experiments/check_determinism.py --src <dir with diag1_shard*.pkl>

Prints, for the PPO job at hidden=16, seed=0, the checkpoint-by-checkpoint differences from the stored run
(0 everywhere means bit-identical) and the BLAS thread settings that were in effect.
"""
import argparse
import glob
import os
import pickle
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import numpy as np

from stefan_rl import audit_v1 as au


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--hidden", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    stored = None
    for f in sorted(glob.glob(os.path.join(a.src, "diag1_shard*.pkl"))):
        for kind, (h, seed, rows) in pickle.load(open(f, "rb")):
            if kind == "ppo" and h == a.hidden and seed == a.seed:
                stored = np.array(rows, float)
    res = au.job_diag_ppo((a.hidden, a.seed, 75, 16, 10, 20, 4e-3))
    new = np.array(res[3], float)
    print("threads:", {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")})
    print("checkpoints (episodes):", new[:, 0].astype(int).tolist())
    print("max |difference| per column (sampled SR, sampled MAE, greedy SR, greedy MAE):",
          np.abs(new[:, 1:] - stored[:, 1:]).max(axis=0).round(6).tolist())
    print("greedy SR stored:", stored[:, 3].round(3).tolist())
    print("greedy SR re-run:", new[:, 3].round(3).tolist())
    print("bit-identical:", bool(np.array_equal(new, stored)))


if __name__ == "__main__":
    main()
