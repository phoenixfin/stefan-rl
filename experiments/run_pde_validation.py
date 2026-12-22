"""Validation of the QSS reduction against the two-phase Stefan PDE.

    python experiments/run_pde_validation.py

Writes results/pde_validation.csv (key,value), results/pde_openloop.csv and results/pde_traj_examples.csv.
Checks of the solver (S1-S4) and the open-loop comparison QSS versus PDE (O1).
"""
import csv
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
from scipy.integrate import solve_ivp

from stefan_rl.agents_v2 import EVAL_SEED
from stefan_rl.env_v2 import (DT, K1, L, QMAX, QMIN, RL, S_HI, S_LO, T_INF, BatchStefanV2, V2Config, s_eq, sdot)
from stefan_rl.pde_stefan import TwoPhaseStefan, qss_exact, ste_to_rc

STES = [0.01, 0.03, 0.1, 0.3, 1.0]
ACTS = np.linspace(QMIN, QMAX, 17)
OUT = os.path.join(HERE, "..", "results")
rows = []                       # (key, value)


def put(k, v):
    rows.append((k, float(v)))
    print(f"{k:55s} {float(v):.4g}", flush=True)


def pde_traj(s0, k2, Q, ste, N, m):
    p = TwoPhaseStefan(s0, k2, ste, N=N, substeps=m)
    out = [p.s.copy()]
    for k in range(Q.shape[0]):
        out.append(p.advance(Q[k]))
    return np.array(out), p                                     # [T+1, B]


def bdf_traj(s0, k2, qseq, ste, N, q0=1.4):
    """Same semi-discretisation as TwoPhaseStefan, integrated with an adaptive BDF method (independent time stepper)."""
    h = 1.0 / N
    xi = np.linspace(0, 1, N + 1)[1:-1]
    rc = ste_to_rc(ste)

    def rhs(t, y, q):
        s = y[0]; u = y[1:N]; w = y[N:]
        ux = (u[-2] - 4.0 * u[-1]) / (2 * h); wx = (4.0 * w[0] - w[1]) / (2 * h)
        sd = (-K1 * ux / s + k2 * wx / (L - s)) / RL
        ue = np.concatenate([[q], u, [0.0]])
        du = (K1 / rc) / s ** 2 * (ue[2:] - 2 * ue[1:-1] + ue[:-2]) / h ** 2 + xi * sd / s * (ue[2:] - ue[:-2]) / (2 * h)
        we = np.concatenate([[0.0], w, [T_INF]])
        dw = (k2 / rc) / (L - s) ** 2 * (we[2:] - 2 * we[1:-1] + we[:-2]) / h ** 2 + sd * (1 - xi) / (L - s) * (we[2:] - we[:-2]) / (2 * h)
        return np.concatenate([[sd], du, dw])

    y = np.concatenate([[s0], q0 * (1 - xi), T_INF * xi])
    out = [s0]
    for q in qseq:
        sol = solve_ivp(rhs, (0.0, DT), y, args=(q,), method="BDF", rtol=1e-9, atol=1e-12)
        y = sol.y[:, -1]
        out.append(y[0])
    return np.array(out)


def main():
    t_start = time.time()
    rng = np.random.default_rng(5)
    B = 24
    s0 = rng.uniform(0.2, 0.5, B); k2 = rng.uniform(1, 2, B)
    Q = ACTS[rng.integers(0, 17, (100, B))]                     # random control level at every step

    # ---------------------------------------------------------------- S1 equilibrium of the discrete PDE scheme
    qs = rng.uniform(0.4, 2.4, B)
    for ste in STES:
        p = TwoPhaseStefan(s0, k2, ste, N=20, substeps=40)
        for _ in range(80):
            p.advance(qs, dt=0.5)                               # t = 40
        put(f"S1.steady_state_error.ste{ste}", np.abs(p.s - s_eq(qs, k2)).max())
        ul, vl = p.profiles()
        xi = np.linspace(0, 1, 21)[:, None]
        put(f"S1.profile_linearity_error.ste{ste}", max(np.abs(ul - qs[None, :] * (1 - xi)).max(), np.abs(vl - T_INF * xi).max()))

    # ---------------------------------------------------------------- S2 time-step convergence against a Richardson reference
    for ste in (0.01, 0.1, 1.0):
        r80, _ = pde_traj(s0, k2, Q, ste, 80, 80)
        r160, _ = pde_traj(s0, k2, Q, ste, 80, 160)
        ref = 2.0 * r160 - r80                                  # first-order scheme: Richardson extrapolation
        put(f"S2.richardson_vs_m160.ste{ste}", np.abs(ref - r160).max())
        for (N, m) in [(20, 10), (20, 20), (20, 40), (20, 80), (40, 40)]:
            tr, _ = pde_traj(s0, k2, Q, ste, N, m)
            put(f"S2.err_max.ste{ste}.N{N}.m{m}", np.abs(tr - ref).max())
            put(f"S2.err_mean.ste{ste}.N{N}.m{m}", np.abs(tr - ref).mean())

    # ---------------------------------------------------------------- S3 independent adaptive BDF integrator, same semi-discretisation
    for ste in (0.1, 1.0):
        tr, p = pde_traj(s0[:4], k2[:4], Q[:, :4], ste, 20, 40)
        worst = 0.0
        for j in range(4):
            ref = bdf_traj(s0[j], k2[j], Q[:, j], ste, 20)
            worst = max(worst, np.abs(tr[:, j] - ref).max())
        put(f"S3.bdf_vs_production.max_err.ste{ste}", worst)

    # ---------------------------------------------------------------- S4 QSS limit: Ste -> 0 recovers the exact QSS ODE
    for ste in (1e-3, 1e-2):
        tr, _ = pde_traj(s0, k2, Q, ste, 20, 40)
        ex = np.empty_like(tr); ex[0] = s0
        cur = s0.copy()
        for k in range(100):                                    # exact ODE, piecewise-constant q
            cur = qss_exact(cur, Q[k], k2, DT, 1)[:, -1]
            ex[k + 1] = cur
        put(f"S4.pde_vs_exact_qss.max_err.ste{ste}", np.abs(tr - ex.T.T).max())

    # ---------------------------------------------------------------- O1 open loop: constant control levels from evaluation-set starts
    env = BatchStefanV2(200, V2Config(), EVAL_SEED)
    n_ep = 40
    s0e, k2e, sst = env.s[:n_ep].copy(), env.k2[:n_ep].copy(), env.s_star[:n_ep].copy()
    S0 = np.tile(s0e, 17); K2 = np.tile(k2e, 17); QQ = np.repeat(ACTS, n_ep)
    # QSS as in env_v2 (explicit Euler + limiter) and exact continuous QSS
    qss = [S0.copy()]; cur = S0.copy(); lim_active = np.zeros(S0.shape, bool)
    for k in range(100):
        raw = (K1 * QQ / cur - K2 * abs(T_INF) / (L - cur)) / RL
        lim_active |= np.abs(raw) > 0.8
        cur = np.clip(cur + DT * sdot(cur, QQ, K2), S_LO, S_HI); qss.append(cur.copy())
    qss = np.array(qss)
    ex = qss_exact(S0, QQ, K2, 100 * DT, 100).T                # [101, B]
    put("O1.frac_episodes_with_active_velocity_limiter", lim_active.mean())
    put("O1.max_abs_qss_euler_limiter_vs_exact_qss", np.abs(qss - ex).max())
    put("O1.mean_abs_qss_euler_limiter_vs_exact_qss", np.abs(qss - ex).mean())
    ol = []
    traj_rows = []
    for ste in STES:
        t0 = time.time()
        tr, p = pde_traj(S0, K2, np.tile(QQ, (100, 1)), ste, 20, 40)
        d_env = np.abs(tr - qss); d_ex = np.abs(tr - ex)
        # time (in control steps) to reach within 0.02 of the final value of the same trajectory type
        def settle(traj):
            fin = traj[-1]
            out = np.empty(traj.shape[1])
            for j in range(traj.shape[1]):
                bad = np.nonzero(np.abs(traj[:, j] - fin[j]) > 0.02)[0]
                out[j] = (bad.max() + 1) if bad.size else 0
            return out
        st_pde, st_qss = settle(tr), settle(qss)
        ol.append(dict(ste=ste, max_dev_env=d_env.max(), p95_dev_env=np.percentile(d_env.max(axis=0), 95),
                       mean_maxdev_env=d_env.max(axis=0).mean(), max_dev_exact=d_ex.max(),
                       mean_maxdev_exact=d_ex.max(axis=0).mean(), final_dev=np.abs(tr[-1] - qss[-1]).max(),
                       settle_pde_mean=st_pde.mean(), settle_qss_mean=st_qss.mean(),
                       frac_dev_gt_002=float((d_env.max(axis=0) > 0.02).mean()), clipped=p.n_clipped))
        for k, v in ol[-1].items():
            if k != "ste":
                put(f"O1.{k}.ste{ste}", v)
        # example trajectories for a figure: three episodes (target-driven constant control at the three levels nearest q*)
        for ex_id, (j) in enumerate([int(np.argmin(np.abs(S0 - 0.30) + np.abs(K2 - 1.5) + np.abs(QQ - 2.0875))),
                                      int(np.argmin(np.abs(S0 - 0.45) + np.abs(K2 - 1.5) + np.abs(QQ - 0.7)))]):
            for t in range(101):
                traj_rows.append((ste, ex_id, t * DT, tr[t, j], qss[t, j], ex[t, j], QQ[j], S0[j], K2[j]))
        print(f"   open loop Ste={ste} done in {time.time()-t0:.0f}s", flush=True)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "pde_validation.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["key", "value"]); w.writerows(rows)
    with open(os.path.join(OUT, "pde_openloop.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ol[0].keys())); w.writeheader(); w.writerows(ol)
    with open(os.path.join(OUT, "pde_traj_examples.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["ste", "example", "t", "s_pde", "s_qss_euler", "s_qss_exact", "q", "s0", "k2"]); w.writerows(traj_rows)
    print(f"total {time.time()-t_start:.0f}s")


if __name__ == "__main__":
    main()
