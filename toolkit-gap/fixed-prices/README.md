# DolARK's own route for the Aiyagari (1994) REMARK

Runs for the toolkit-gap work in `econ-ark/Aiyagari1994QJE`: what DolARK itself computes for three cells of
Table II, at a fixed capital stock and at its own steady state. The REMARK's working records supplied the
cells, their fixed prices and the model files: the corrected Euler equation, Aiyagari's seven-state Tauchen
chain, β = 0.96, α = 0.36, δ = 0.08, no borrowing. Those records are not public. Each cell's fixed capital
stock is HARK's equilibrium at the REMARK's finest settings, so the results here leave it out:
- the `fixed_prices` field of every result file;
- in the runs at the fixed K, the capital, interest rate and wage, and mean assets (from which K would
  follow).
Those runs keep mean assets minus K.

## Environment

Python 3.9.23 with dolark at b0eef38 (installed from this checkout, not editable), dolo 0.4.9.20,
dolang 0.0.20 and numpy 1.26.4, the versions the REMARK's `dolark-environment/pyproject.toml` forces. Every
run is one process with one thread (`NUMBA_NUM_THREADS`, `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and
`MKL_NUM_THREADS` all 1).

```bash
PYTHON=<that environment's python> INPUTS=<the inputs folder> JOBS=10 ./run_batch.sh jobs_R1_first.txt
python3 summarize.py results/R1 > SUMMARY_R1.md
```

## Routes

- **R1, as released.** Each input file's grid is replaced by a uniform `!Cartesian` grid over
  [-B, 150]. Time iteration and improved time iteration use their default cubic interpolation, and the
  population is computed on the rule's grid by dolo's `ergodic_distribution` (a dense solve).
- **R2, one change.** `interp_method="linear"` in `equilibrium()`'s two solver calls, with the rule on the
  input file's uneven grid and the population on a uniform `grids=` of its own. Stopped on 2026-11-28 after
  three timing runs, when the question changed to each toolkit at its own defaults. Those three runs are
  kept: baseline cell, 200 rule points, at HARK's fixed K. With the population on 1,000, 1,500 and 2,000
  uniform points, mean assets minus K is +0.077, +0.047 and +0.041, against +0.30 for R1 at 400 points.
  Each `equilibrium()` call took 20, 55 and 120 s, with peaks of 1.6, 3.1 and 5.1 GB.

## What R1 found

- **DolARK as released cannot solve this model from the model file's starting rule.** `find_steady_state`
  starts from `get_starting_rule()`, which runs improved time iteration (cubic) from the rule in the model
  file, saving nothing. On the baseline cell with 100 points it reaches NaN by its 19th iteration and runs
  all 1,000 iterations, 1,295 s, before returning a NaN rule without an error. `equilibrium()` from that
  rule then runs another 1,000 iterations (1,202 s) and returns NaN
  (`results/R1/baseline-100-fixed-startdefault.json`). The runs in the tables use
  `get_starting_rule(method="time_iteration")`, the released alternative, passed to `find_steady_state` as
  `dr0`; everything after that is as released.
- With that start, every solve converged: improved time iteration's `x_converged` is true, and
  `scipy.optimize.root` reports success, with 8 to 21 evaluations.
- **DolARK's steady-state interest rate rises as the grid is refined, toward HARK's from below.** At 100,
  200 and 400 points it is 3.730%, 3.822% and 3.862% at the baseline, -0.206%, -0.138% and -0.108% in the
  riskiest cell, and 3.929%, 4.029% and 4.072% in the low-risk cell.
- **At HARK's fixed K, DolARK's mean assets are far above K on coarse grids:** +2.51, +1.00 and +0.30 at the
  baseline, and +8.04, +3.46 and +1.04 in the low-risk cell. The uniform grid's first cell (1.5, 0.75 and
  0.38 wide) and the lottery onto it shape the bottom of the distribution: the mass at the bottom node
  (5.0%, 2.8% and 1.4% at the baseline) is several times the share of households who choose to save
  nothing (0.58%, 1.31% and 0.77%).
- The share choosing i ≤ t is the same at t = 1e-12, 1e-10, 1e-8 and 1e-6 in every run.
- Cost: at 400 points a steady state takes about 5 minutes and 0.53 GB. About 100 s of that is the
  time-iteration starting rule.

## DolARK's test suite

`dolark/tests` in the same environment: 4 passed in 5 h 59 min, with numba's default threading (about 13
cores busy). `test_steady_state_non_ex_ante_ha` alone took 21,356 s, and it printed "Computing Steady
State... failed". The tests make no assertions, so a `find_steady_state` that fails still passes.
