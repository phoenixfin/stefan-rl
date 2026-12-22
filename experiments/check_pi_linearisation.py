"""Linearised PI loop on the QSS plant (Proposition 2 of the RINAM manuscript), checked on the Stefan-Track evaluation episodes.
    python experiments/check_pi_linearisation.py  -> results/pi_poles.csv
For every evaluation episode (target s*, conductivity K2) the closed loop  rho*lambda*sdot = g(s,q),  q = q_ff + Kp (s*-s) + Ki z,
zdot = s*-s  has the equilibrium s = s*, q = q*(s*).  Its Jacobian is  [[-(a+b*Kp)/RL, b*Ki/RL],[-1, 0]]  with
a = K1 q*/s*^2 + K2|T_inf|/(L-s*)^2 and b = K1/s*.  We compare the closed-form poles with those of a finite-difference Jacobian
of the full nonlinear right-hand side and report the slowest and fastest decay rates over the episodes (gains of Table 3)."""
import csv, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import numpy as np
from stefan_rl.agents_v2 import EVAL_EPISODES, EVAL_SEED
from stefan_rl.env_v2 import BatchStefanV2, K1, L, RL, T_INF, V2Config, qstar

gains = json.load(open(os.path.join(HERE, "..", "results", "v2_baselines.json")))["tuned_gains"]["PI[none]"]
Kp, Ki = float(gains["kp"]), float(gains["ki"])
env = BatchStefanV2(EVAL_EPISODES, V2Config(), EVAL_SEED)
ss, k2 = env.s_star, env.k2
qs = qstar(ss, k2)
a = K1 * qs / ss ** 2 + k2 * abs(T_INF) / (L - ss) ** 2
b = K1 / ss
rows, worst_fd, max_re, min_re, cplx = [], 0.0, -np.inf, np.inf, 0
for i in range(len(ss)):
    J = np.array([[-(a[i] + b[i] * Kp) / RL, b[i] * Ki / RL], [-1.0, 0.0]])
    lam = np.linalg.eigvals(J)
    # finite-difference Jacobian of the nonlinear closed loop at the equilibrium
    zstar = (qs[i] - 0.5 * (0.3 + 2.5)) / Ki          # q_ff = mid-range level
    def f(x):
        s, z = x
        q = 0.5 * (0.3 + 2.5) + Kp * (ss[i] - s) + Ki * z
        return np.array([(K1 * q / s - k2[i] * abs(T_INF) / (L - s)) / RL, ss[i] - s])
    x0 = np.array([ss[i], zstar]); h = 1e-6
    Jfd = np.column_stack([(f(x0 + h * e) - f(x0 - h * e)) / (2 * h) for e in np.eye(2)])
    lam_fd = np.linalg.eigvals(Jfd)
    worst_fd = max(worst_fd, np.abs(np.sort_complex(lam) - np.sort_complex(lam_fd)).max())
    re = lam.real.max()
    max_re, min_re = max(max_re, re), min(min_re, re)
    cplx += int(np.iscomplex(lam).any() and abs(lam.imag).max() > 1e-12)
    rows.append((i, float(ss[i]), float(k2[i]), float(qs[i]), float(lam.real.max()), float(abs(lam.imag).max())))
out = {"kp": Kp, "ki": Ki, "episodes": len(ss), "slowest_decay_rate": float(-max_re), "fastest_decay_rate": float(-min_re),
       "frac_complex_poles": cplx / len(ss), "max_pole_difference_vs_finite_difference_jacobian": float(worst_fd),
       "all_stable": int(max_re < 0)}
print(out)
with open(os.path.join(HERE, "..", "results", "pi_poles.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["key", "value"]); [w.writerow([k, v]) for k, v in out.items()]
