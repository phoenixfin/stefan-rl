# Reinforcement learning for moving-boundary control on the Stefan problem

Code and per-seed results for the manuscript *"Reinforcement learning for moving-boundary control: a benchmark checked
against the two-phase Stefan problem, and an audit of policy-gradient training"* (under review).

The study has three parts:

1. an audit of REINFORCE and PPO on a quasi-steady (QSS) Stefan control task, including a REINFORCE to PPO bridge and
   evolution strategies;
2. **Stefan-Track**, a harder benchmark (random target, unknown conductivity, finite-difference velocity) with tuned
   classical baselines (constant, bang-bang, PI, PID);
3. two checks of the benchmark: validation of the QSS reduction against a full two-phase PDE solver, and stress tests
   (noise, delay, rate limit, conductivity step) where a tuned PI controller is not trivially adequate.

## Data availability

No external datasets are used. All data are simulated by the code in this repository. The per-seed outputs of every
experiment are stored in `results/` (see `results/README.md` for provenance and schema), so every table, figure and
number in the manuscript can be regenerated without re-running the training jobs.

## Layout

```
src/stefan_rl/
  legacy_v1.py          loads stefan_rl_complete.py unmodified
  audit_v1.py           audit jobs: sampled/greedy evaluation, REINFORCE to PPO bridge, constant policies
  es_v1.py              evolution strategies (NumPy, no TensorFlow)
  env_v2.py             Stefan-Track: batched environment
  controllers_v2.py     constant, bang-bang, PI and PID baselines with grid-tuned gains
  agents_v2.py          batched REINFORCE- and PPO-style agents from one code path
  pde_stefan.py         batched solver of the two-phase Stefan PDE (front-fixing discretisation, first order in time)
  env_ext.py            extended environment: exact QSS, PDE plant, noise, delay, rate limit, K2 step
  controllers_ext.py    classical controllers for the extended environment
stefan_rl_complete.py   initial single-file implementation (unchanged; imported by the audit code)
experiments/            run, check and analysis scripts (see below)
results/                per-seed CSV and JSON outputs (CC BY 4.0)
```

## Installation

```bash
pip install -r requirements.txt
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1      # needed for bit-reproducibility
```

Tested with Python 3.11, NumPy 2.4, pandas 2.3, SciPy 1.17 and Matplotlib 3.11. TensorFlow is not required.
On Windows PowerShell use `$env:OMP_NUM_THREADS=1` and so on.

## Reproducing the results

`--workers N` relaunches a script as N subprocess shards and merges the results in the original job order.
Times below are rough, on one core per worker.

**Audit and Stefan-Track** (about 15 core-hours for the audit stages)

```bash
python experiments/run_audit.py --stage constant
python experiments/run_audit.py --stage diag   --seeds 10 --workers 7
python experiments/run_audit.py --stage bridge --seeds 10 --workers 7
python experiments/run_audit.py --stage grid   --seeds 10 --workers 7
python experiments/run_audit.py --stage extra  --seeds 20 --seed-start 10 --workers 7
python experiments/run_es.py --stage budget     --seeds 10 --workers 7
python experiments/run_es.py --stage saturation --seeds 10 --workers 7
python experiments/run_v2_baselines.py
python experiments/run_v2.py --seeds 10 --workers 7 --episodes 4000      # about 90 s per PPO run
python experiments/make_figures_v1.py
python experiments/analyze.py --section all
```

**PDE validation and stress tests** (need the Stefan-Track outputs above, in particular `results/v2_baselines.json`)

```bash
python experiments/check_ext_regression.py                    # defaults of the extended environment reproduce env_v2 exactly
python experiments/run_pde_validation.py                      # solver checks and open-loop QSS versus PDE
python experiments/run_pde_transfer.py --seeds 10 --workers 5 # classical and zero-shot PPO on QSS, exact QSS and PDE plants
python experiments/run_pde_retrain.py  --seeds 10 --workers 4 # PPO retrained on the plant (PDE target uses 5 seeds, ~9 min per run)
python experiments/sweep_pi_severity.py                       # PI-only severity sweep (no learned agent)
python experiments/run_stress.py --seeds 10 --workers 6       # five regimes plus the severe regime
python experiments/check_limiter_activity.py
python experiments/check_limiter_vs_euler.py
python experiments/check_pi_linearisation.py                  # closed-form PI poles versus finite-difference Jacobians
python experiments/analyze_ext.py                             # summary_ext.csv and LaTeX macros, tables and figures
```

`analyze_ext.py` writes tables and figures to `--dest` (default `submission_nca/`, which is not part of this repository).
Pass `--dest <folder>` to choose another location.

## Reproducibility notes

- Seeds are 0 to 9 everywhere, and 10 to 29 only for the `extra` audit stage. The unit of replication is the training seed;
  intervals are percentile bootstraps over seeds.
- Results are bit-reproducible only for a fixed BLAS thread count (`experiments/check_determinism.py`). See `results/README.md`
  for which files were produced with which setting.
- All controllers are evaluated on the same 200 Stefan-Track evaluation episodes, so comparisons between controllers are paired.

## License

Code: MIT (`LICENSE`). Results in `results/`: CC BY 4.0 (`LICENSE-RESULTS.md`). Citation details are in `CITATION.cff`.
