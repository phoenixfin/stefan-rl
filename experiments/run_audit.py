"""Audit of the submitted v1 experiments (REINFORCE vs PPO width ablation) -- four stages.

    python experiments/run_audit.py --stage constant                       (seconds)
    python experiments/run_audit.py --stage diag   --seeds 10 --workers 7  (about 100 CPU-minutes x workers^-1)
    python experiments/run_audit.py --stage bridge --seeds 10 --workers 7
    python experiments/run_audit.py --stage grid   --seeds 10 --workers 7

constant : success rate / error of every constant-action policy on the submitted task.
diag     : the submitted REINFORCE (widths 0=linear,8,16,32,64; 1,200 episodes) and PPO loops, unchanged,
           evaluated with sampled AND greedy actions at every checkpoint.
bridge   : REINFORCE -> PPO bridge at h=64 (all variants) and h=32 (subset), one ingredient at a time.
grid     : REINFORCE learning-rate x epsilon-greedy grid at h in {16, 32, 64}.
Every learned run uses episode seeds identical to the submitted code, so seeds 0-4 are directly comparable
with the submitted tables.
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
from stefan_rl import audit_v1 as au

H32_SUBSET = ["RF_noeps", "RF_lr3e-4", "PG_std_noclip_4ep", "PG_std_clip_4ep", "PG_gae_noclip_4ep", "PG_gae_clip_1ep"]

GRID = {   # name -> (hidden widths, config)
    "RF_noeps_lr3e-4": ([16, 32, 64], dict(kind="rf", eps_greedy=False, lr=3e-4)),
    "RF_noeps_lr1e-3": ([64],         dict(kind="rf", eps_greedy=False, lr=1e-3)),
    "RF_noeps":        ([8, 16],      dict(kind="rf", eps_greedy=False)),
    "RF_lr3e-4":       ([16],         dict(kind="rf", lr=3e-4)),
}


def run_job(job):
    kind, payload = job
    if kind == "diag_rf":
        return au.job_diag_reinforce(payload)
    if kind == "diag_ppo":
        return au.job_diag_ppo(payload)
    return au.job_bridge(payload)


def build_jobs(stage, seeds, start=0):
    S = range(start, start + seeds)
    jobs = []
    if stage == "diag":
        for h in (64, 32, 16, 8, 0):
            jobs += [("diag_rf", (h, s, 1200, 50, 20)) for s in S]
        for h in (64, 32, 16, 8):
            jobs += [("diag_ppo", (h, s, 75, 16, 10, 20, 4e-3)) for s in S]
    elif stage == "bridge":
        for name, c in au.BRIDGE_CONFIGS.items():
            jobs += [("bridge", dict(c, name=name, h=64, seed=s)) for s in S]
        for name in H32_SUBSET:
            jobs += [("bridge", dict(au.BRIDGE_CONFIGS[name], name=name, h=32, seed=s)) for s in S]
    elif stage == "grid":
        for name, (widths, c) in GRID.items():
            for h in widths:
                jobs += [("bridge", dict(c, name=name, h=h, seed=s)) for s in S]
    elif stage == "extra":      # more seeds for the three arms that carry the central claim, h = 64
        jobs += [("diag_rf", (64, s, 1200, 50, 20)) for s in S]
        jobs += [("diag_ppo", (64, s, 75, 16, 10, 20, 4e-3)) for s in S]
        jobs += [("bridge", dict(au.BRIDGE_CONFIGS["RF_noeps"], name="RF_noeps", h=64, seed=s)) for s in S]
    return jobs


def write(path, header, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)
    print("wrote", os.path.relpath(path, os.path.join(HERE, "..")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["constant", "diag", "bridge", "grid", "extra"], required=True)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(HERE, "..", "results"))
    add_args(ap)
    a = ap.parse_args()

    if a.stage == "constant":
        rows = au.constant_policy_table(200)
        write(os.path.join(a.out, "audit_constant.csv"), ["action", "q", "s_eq", "success", "mae"],
              [[r["action"], f"{r['q']:.4f}", f"{r['s_eq']:.4f}", f"{r['success']:.3f}", f"{r['mae']:.5f}"] for r in rows])
        write(os.path.join(a.out, "audit_classical.csv"), ["method", "success", "mae"],
              [[r["method"], f"{r['success']:.3f}", f"{r['mae']:.5f}"] for r in au.classical_table(200)])
        return

    jobs = build_jobs(a.stage, a.seeds, a.seed_start)
    res = pmap(run_job, jobs, a, os.path.abspath(__file__))
    if res is None:
        return
    diag_res = [r for r in res if isinstance(r[0], str)]       # ("rf"|"ppo", hidden, seed, rows)
    bridge_res = [r for r in res if not isinstance(r[0], str)]  # (cfg, rows)
    suffix = "" if a.stage in ("diag", "bridge", "grid") else f"_{a.stage}"
    if diag_res:
        rows = [[kind, h, seed, *r] for kind, h, seed, rr in diag_res for r in rr]
        write(os.path.join(a.out, f"audit_diag{suffix}.csv"),
              ["method", "hidden", "seed", "episodes", "sampled_SR", "sampled_MAE", "greedy_SR", "greedy_MAE"], rows)
    if bridge_res:
        rows = [[c["name"], c["h"], c["seed"], *r] for c, rr in bridge_res for r in rr]
        name = "audit_bridge_extra.csv" if a.stage == "extra" else f"audit_{a.stage}.csv"
        write(os.path.join(a.out, name),
              ["config", "hidden", "seed", "episodes", "sampled_SR", "sampled_MAE", "sampled_sfinal", "sampled_len",
               "greedy_SR", "greedy_MAE", "greedy_sfinal", "greedy_len"], rows)


if __name__ == "__main__":
    main()
