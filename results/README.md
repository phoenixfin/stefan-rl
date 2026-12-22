# Results: provenance and schema

Every table, figure and number in `paper/` is generated from these files by `experiments/analyze.py`.
Unit of replication = training seed. "Greedy" = arg-max action, "sampled" = stochastic policy.

| File | Produced by | Content |
|---|---|---|
| `audit_constant.csv` | `run_audit.py --stage constant` | outcome of each constant-action policy on the submitted task (200 episodes) |
| `audit_classical.csv` | `run_audit.py --stage constant` | bang-bang and the model-aware PID of the submitted code, evaluated as submitted (one PID object reused for all episodes, so its integral state carries over) |
| `audit_pid_reset.csv` | `check_pid_reset.py` | the same PID evaluated as submitted and with a fresh controller per episode (error 0.0115 vs 0.0027) |
| `audit_diag.csv` | `run_audit.py --stage diag` (see note 1) | submitted REINFORCE (widths 0=linear, 8, 16, 32, 64; 1,200 episodes) and PPO loops, seeds 0-9, every checkpoint, sampled and greedy |
| `audit_bridge.csv` | `run_audit.py --stage bridge` (see note 1) | REINFORCE-to-PPO bridge, seeds 0-9, last three checkpoints |
| `audit_grid.csv` | `run_audit.py --stage grid` | REINFORCE learning-rate x exploration grid |
| `audit_diag_extra.csv`, `audit_bridge_extra.csv` | `run_audit.py --stage extra --seeds 20 --seed-start 10` | seeds 10-29 for the three arms at 64 units |
| `es_budget.csv`, `es_saturation.csv` | `run_es.py` | NumPy evolution strategies, two budgets, saturation diagnostic |
| `v2_baselines.csv/.json` | `run_v2_baselines.py` | classical controllers on Stefan-Track, tuned gains; the "best constant level" is chosen in hindsight on the evaluation episodes (an optimistic bound) |
| `v2_runs.csv`, `v2_curves.csv` (+ `_integral`) | `run_v2.py` | learned controllers on Stefan-Track |
| `summary.json` | `analyze.py` | all statistics used in the paper |

## Notes

1. **Thread settings.** `audit_diag.csv` and `audit_bridge.csv` were first produced by an earlier copy of the job
   functions that now live in `src/stefan_rl/audit_v1.py`, converted by `experiments/import_shard_pickles.py`.
   The `diag` round ran with the default BLAS thread count (8 MKL threads), the `bridge`, `grid`, `extra`, ES and
   Stefan-Track rounds with one thread. Results are bit-reproducible only for a fixed thread count
   (`experiments/check_determinism.py`); a re-run with another thread count gives statistically equivalent, not
   identical, numbers. Three of four verification jobs re-run through the repository code were bit-identical to the
   stored numbers when run with the stored thread settings (see the paper, Section 7); the fourth differed only
   because it was run with one thread instead of the stored eight.
2. **Seeds.** Seeds 0-9 everywhere; 10-29 only for the `extra` stage.
3. **Per-seed metric.** Mean over the last three evaluation checkpoints (20 greedy episodes each), except ES (one
   final evaluation, 100 episodes) and Stefan-Track (final policy, 200 shared evaluation episodes).
4. The ES figures come from a NumPy port with different random-number streams than the TensorFlow code of the
   submitted version; individual seeds are not comparable with the submitted numbers.

## Additional studies (PDE validation, transfer and stress tests)

Analysed by `experiments/analyze_ext.py`, which writes `summary_ext.csv`.

| File | Produced by | Content |
|---|---|---|
| `pde_validation.csv` | `run_pde_validation.py` | solver checks (equilibrium, time-step convergence, independent stiff integrator, QSS limit) as key/value pairs |
| `pde_openloop.csv` | `run_pde_validation.py` | open-loop deviation of the QSS ODE from the PDE across Stefan numbers |
| `pde_traj_examples.csv` | `run_pde_validation.py` | example trajectories for the open-loop figure |
| `pde_transfer.csv` | `run_pde_transfer.py` | closed loop on the benchmark QSS plant, exact QSS ODE and PDE plants; classical controllers and zero-shot PPO |
| `pde_retrain.csv` | `run_pde_retrain.py` | PPO trained on the exact QSS ODE (10 seeds) and on the PDE at Ste = 0.1 (5 seeds) |
| `stress.csv` | `run_stress.py` | base, noise, delay, rate limit, K2 step, combined and severe regimes |
| `pi_severity.csv` | `sweep_pi_severity.py` | PI-only severity sweep used to choose the severe regime (no learned controller) |
| `limiter_activity.csv` | `check_limiter_activity.py` | share of episodes and steps in which the velocity limiter acts in closed loop |
| `limiter_vs_euler.csv` | `check_limiter_vs_euler.py` | open-loop deviation attributable to the limiter versus the Euler step |
| `pi_poles.csv` | `check_pi_linearisation.py` | closed-form and finite-difference poles of the PI loop |
| `summary_ext.csv` | `analyze_ext.py` | all statistics of the additional studies (key, value) |
