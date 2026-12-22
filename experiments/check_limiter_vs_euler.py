"""Which part of the benchmark plant distorts the open-loop dynamics: the velocity limiter or the explicit Euler step?
    python experiments/check_limiter_vs_euler.py -> results/limiter_vs_euler.csv
680 open-loop runs (17 constant levels x 40 evaluation episodes), 100 control steps.  Columns: mean over runs of the largest
deviation in s, and the largest deviation of any run."""

import sys, os, csv
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'src'))
import numpy as np
from stefan_rl.agents_v2 import EVAL_SEED
from stefan_rl.env_v2 import *
from stefan_rl.env_ext import _qss_exact_step
ACTS=np.linspace(QMIN,QMAX,17)
env=BatchStefanV2(200,V2Config(),EVAL_SEED); n=40
S0=np.tile(env.s[:n],17); K2=np.tile(env.k2[:n],17); Q=np.repeat(ACTS,n)
def run(step):
    s=S0.copy(); out=[s.copy()]
    for _ in range(100): s=step(s); out.append(s.copy())
    return np.array(out)
raw=lambda s:(K1*Q/s-K2*abs(T_INF)/(L-s))/RL
bench=run(lambda s: np.clip(s+DT*np.clip(raw(s),-SDOT_CLIP,SDOT_CLIP),S_LO,S_HI))                 # benchmark: Euler 0.04 + limiter
euler_nolim=run(lambda s: np.clip(s+DT*raw(s),S_LO,S_HI))                                          # Euler 0.04, no limiter
def lim_fine(s):                                                                                      # accurate integration WITH the limiter (sub-steps 0.002, speed clipped)
    for _ in range(20): s=np.clip(s+(DT/20)*np.clip(raw(s),-SDOT_CLIP,SDOT_CLIP),S_LO,S_HI)
    return s
fine_lim=run(lim_fine)
exact=run(lambda s: np.clip(_qss_exact_step(s,Q,K2),S_LO,S_HI))
m=lambda a,b:(np.abs(a-b).max(axis=0).mean(), np.abs(a-b).max())
rows=[]
for name,a,b in (("benchmark_vs_exact",bench,exact),("euler_nolimiter_vs_exact",euler_nolim,exact),("fine_with_limiter_vs_exact",fine_lim,exact),("benchmark_vs_fine_with_limiter",bench,fine_lim)):
    rows.append([name,*m(a,b)]); print(rows[-1])
with open(os.path.join(HERE,'..','results','limiter_vs_euler.csv'),'w',newline='') as f:
    w=csv.writer(f); w.writerow(['comparison','mean_largest_dev','max_dev']); w.writerows(rows)
