
"""Regression: defaults of the extended environment reproduce env_v2 / controllers_v2 / agents_v2 exactly."""
import sys, os
sys.path.insert(0, 'src')
import numpy as np
from stefan_rl.env_v2 import BatchStefanV2, V2Config
from stefan_rl.env_ext import BatchStefanV3, V3Config
from stefan_rl.controllers_v2 import PID, run_controller
from stefan_rl.controllers_ext import PIMeas, run_on, train_ext
from stefan_rl.agents_v2 import train, EVAL_SEED, EVAL_EPISODES
rng = np.random.default_rng(1)
for integ in (False, True):
    a = BatchStefanV2(50, V2Config(integral_obs=integ), 3); b = BatchStefanV3(50, V3Config(integral_obs=integ), 3)
    assert np.array_equal(a.obs(), b.obs()) and np.array_equal(a.k2, b.k2) and np.array_equal(a.s_star, b.s_star)
    for t in range(100):
        act = rng.integers(0, 17, 50)
        oa, ra, _ = a.step(act); ob, rb, _ = b.step(act)
        assert np.array_equal(oa, ob) and np.array_equal(ra, rb), t
    ma, mb = a.metrics(), b.metrics()
    assert all(np.array_equal(ma[k], mb[k]) for k in ma)
print('env defaults: bit-identical (obs, rewards, metrics), with and without integral_obs')
for kp, ki in [(0.5, 8), (2, 1)]:
    m1 = run_controller(PID(kp, ki, 0.0, 'none'), V2Config(), 200, EVAL_SEED)
    m2 = run_on(PIMeas(kp, ki), V3Config(), 200, EVAL_SEED)
    assert all(np.array_equal(m1[k], m2[k]) for k in m1)
print('PI: bit-identical to controllers_v2.PID')
_, c1 = train(V2Config(), seed=0, total_episodes=320, eps_per_iter=16, eval_every=5, hidden=16)
_, c2 = train_ext(V3Config(), seed=0, total_episodes=320, eps_per_iter=16, eval_every=5, hidden=16)
assert c1 == c2
print('training loop: identical learning curve (320 episodes, hidden=16, seed 0)')
