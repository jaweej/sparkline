# AutoSolve Agent Instructions

You are optimizing HiGHS LP solver configuration for small energy system models.

## Loop

1. Read `solver_config.py` and the last 5 entries in `logs/experiments.jsonl`
2. Form a hypothesis. Write it as a comment in solver_config.py.
3. Modify `solver_config.py`
4. Run: `python benchmark.py experiment_N`
5. If metric improved → `git commit -am "exp N: [description] — metric X.XXX"`
6. If not → `git checkout solver_config.py && git commit --allow-empty -m "exp N: REVERTED [description]"`
7. Every 10 experiments → also run `python benchmark.py holdout_N --holdout`
8. Repeat from step 1

## Rules

- Only modify `solver_config.py`
- Do not modify `benchmark.py` or `generate_instances.py`
- Do not add external dependencies

## What to try

These are LP problems (no integers) from energy system dispatch/investment models.
They have sparse network structure, temporal coupling, and many more variables than
constraints.

Ideas to explore:
- simplex vs IPM (energy LPs with many time steps often favor IPM)
- dual simplex vs primal simplex
- scaling strategy (network matrices can be poorly scaled due to mixed MW/EUR units)
- presolve on vs off (small models may be faster without presolve overhead)
- simplex pricing strategy (Devex vs steepest edge)
- threads (1 vs auto — for small problems, threading overhead may hurt)
- crash strategy for simplex starting basis
- IPM crossover on vs off (if only optimal value needed, not basis)
