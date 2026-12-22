"""Convert audit shard pickles (from the first diag/bridge runs) into results/audit_diag.csv / audit_bridge.csv.

The first two audit rounds (`diag`, `bridge`) were run with an earlier, functionally identical copy of the job
functions that now live in src/stefan_rl/audit_v1.py.  To keep provenance honest this tool

  1. converts those pickles into the CSV schema written by run_audit.py, and
  2. with --verify, re-runs a few jobs through the repository code and checks that the numbers are
     bit-identical to the stored ones.

    python experiments/import_shard_pickles.py --src <dir with diag1_shard*.pkl and bridge_shard*.pkl> [--verify]
"""
import argparse
import csv
import glob
import os
import pickle
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
os.environ.setdefault("OMP_NUM_THREADS", "1")


def load(src, prefix):
    out = []
    for f in sorted(glob.glob(os.path.join(src, f"{prefix}_shard*.pkl"))):
        with open(f, "rb") as fh:
            out += pickle.load(fh)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", default=os.path.join(HERE, "..", "results"))
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    diag = load(a.src, "diag1")            # items: (kind, (hidden, seed, rows))
    with open(os.path.join(a.out, "audit_diag.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "hidden", "seed", "episodes", "sampled_SR", "sampled_MAE", "greedy_SR", "greedy_MAE"])
        for kind, (h, seed, rows) in diag:
            for r in rows:
                w.writerow([kind, h, seed, *r])
    bridge = load(a.src, "bridge")         # items: (cfg, rows)
    with open(os.path.join(a.out, "audit_bridge.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["config", "hidden", "seed", "episodes", "sampled_SR", "sampled_MAE", "sampled_sfinal", "sampled_len",
                    "greedy_SR", "greedy_MAE", "greedy_sfinal", "greedy_len"])
        for cfg, rows in bridge:
            for r in rows:
                w.writerow([cfg["name"], cfg["h"], cfg["seed"], *r])
    print(f"converted {len(diag)} diag jobs and {len(bridge)} bridge jobs")

    if a.verify:
        from stefan_rl import audit_v1 as au
        checks = []
        stored_diag = {(k, h, s): rows for k, (h, s, rows) in diag}
        for kind, args in [("rf", (16, 0, 1200, 50, 20)), ("ppo", (16, 0, 75, 16, 10, 20, 4e-3))]:
            res = au.job_diag_reinforce(args) if kind == "rf" else au.job_diag_ppo(args)
            same = [tuple(map(float, x)) for x in res[3]] == [tuple(map(float, x)) for x in stored_diag[(kind, 16, 0)]]
            checks.append((f"diag {kind} h=16 seed=0", same))
        stored_b = {(c["name"], c["h"], c["seed"]): rows for c, rows in bridge}
        for name in ("RF_noeps", "PG_gae_clip_1ep"):
            cfg = dict(au.BRIDGE_CONFIGS[name], name=name, h=32, seed=0)
            _, rows = au.job_bridge(cfg)
            same = [tuple(map(float, x)) for x in rows] == [tuple(map(float, x)) for x in stored_b[(name, 32, 0)]]
            checks.append((f"bridge {name} h=32 seed=0", same))
        for label, ok in checks:
            print(("IDENTICAL  " if ok else "MISMATCH   ") + label)
        if not all(ok for _, ok in checks):
            sys.exit(1)


if __name__ == "__main__":
    main()
