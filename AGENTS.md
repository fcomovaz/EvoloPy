# AGENTS.md

This is the working contract for agents and contributors changing EvoloPy. It
records the behavior verified against the current tree. Follow it unless the
user explicitly asks otherwise; call out conflicts instead of silently breaking
the contract.

**Before adding an optimizer or its tests, copy the skeleton and test template
from `docs/optimizer_template.md`.**

## 1. Project map

- `EvoloPy/optimizers/` — one module per algorithm; 29 registered: PSO, GWO,
  MVO, MFO, CS, BAT, WOA, FFA, SSA, GA, HHO, SCA, JAYA, DE, CMAES, LSHADE, JSO,
  LMMAES, CEM, SNES, TPE, CBO, DYCORS, TURBO, BIPOP_CMAES, PTSA, PGPE,
  SHADE_ILS, DIRECT.
- `EvoloPy/benchmarks.py` — F1-F23 plus `ackley`, `rosenbrock`, `rastrigin`,
  `griewank`, and `getFunctionDetails`.
- `EvoloPy/api.py` — public API and dynamic optimizer/benchmark registries.
- `EvoloPy/optimizer.py` — legacy engine, `selector`, and parallel dispatch.
- `EvoloPy/solution.py` — result object returned by every optimizer.
- `EvoloPy/cli.py`, `parallel_utils.py`, `plot_convergence.py`,
  `plot_boxplot.py`, `plot_bar.py`.
- `tests/`, `examples/`.
- Declared support is Python >= 3.6; keep new syntax 3.6-compatible.
- There is no configured linter, formatter, type checker, or CI workflow. Do
  not add one unless the task asks.

## 2. Setup and commands

```bash
python -m venv .venv
.venv\Scripts\python.exe -m pip install -e . pytest pytest-mock   # Windows
# . .venv/bin/activate && python -m pip install -e . pytest pytest-mock  # POSIX
```

GPU support is optional: `python -m pip install -e ".[gpu]"`. Run checks:

```bash
python -m pytest tests -q                                  # full suite
python -m pytest tests/test_optimizers/test_PSO.py -q      # targeted
python -m EvoloPy.cli --list
```

Set `MPLBACKEND=Agg` for headless plotting. Running examples/tests can create
timestamped result directories, plots, `.pytest_cache`, and `__pycache__`;
remove generated artifacts before finishing and never commit them.

## 3. Data flow and public API shapes

```
CLI / user code -> EvoloPy/api.py -> EvoloPy/optimizer.py
  -> selector() or parallel_utils.run_optimizer_parallel()
  -> EvoloPy/optimizers/<NAME>.py -> EvoloPy.solution.solution
  -> CSV / plots under <results_directory>/<function>/
```

- Direct calls to `EvoloPy.optimizers.<NAME>.<NAME>(...)` return a `solution`.
- `run_optimizer(...)` returns a dict containing `best_solution`,
  `best_fitness`, `convergence`, `execution_time`, and `plots`.
- `run_multiple_optimizers(...)` returns
  `{optimizer: {function: result_dict}}`; the benchmark path also adds
  `raw_results`, and both paths add `results_directory`.
- `EvoloPy.optimizer.run(...)` returns one `solution` when there is exactly one
  optimizer/function result, otherwise a list. Preserve this cardinality.
- For a benchmark-name objective, the API uses the dimension and bounds from
  `benchmarks.getFunctionDetails()` and ignores the caller's `lb`, `ub`, and
  `dim`; `run_optimizer` still records the caller's values in its config file.
  For a callable objective, the caller's bounds and dimension are used.

## 4. The `solution` contract

New optimizers must populate every field:

| Field            | Required value                                                |
| ---------------- | ------------------------------------------------------------- |
| `bestIndividual` | NumPy `(dim,)` array, a copy, inside `[lb, ub]`               |
| `best_score`     | finite `float` for normal objectives; minimum value found     |
| `best`           | same value as `best_score`                                    |
| `convergence`    | NumPy `(iters,)` array, best-so-far after each iteration      |
| `optimizer`      | registered algorithm key, e.g. `"PSO"`                        |
| `objfname`       | `objf.__name__`                                               |
| `executionTime`  | elapsed seconds from `time.time()`                            |
| `startTime`      | `time.strftime("%Y-%m-%d-%H-%M-%S")`                          |
| `endTime`        | same format as `startTime`                                    |
| `lb`, `ub`       | bounds used, NumPy arrays of shape `(dim,)`                   |
| `dim`            | `int`                                                         |
| `popnum`         | population size                                               |
| `maxiers`        | iteration count; the spelling is intentional                  |

- `convergence` is non-increasing and its last value equals `best_score`
  (`np.diff(sol.convergence) <= 1e-12`).
- Never alias `bestIndividual` to the live population; use `.copy()`.
- Do not rename or remove existing `solution` fields.
- Current modules: only PSO sets `lb`, `ub`, `dim`, `popnum`, and `maxiers`;
  none set `best` (the engine fills it). New code must set all fields.

## 5. Optimizer rules

- One algorithm per module: `EvoloPy/optimizers/<NAME>.py`, with a public
  function of the same name.
- New code: `def NAME(objf, lb, ub, dim, PopSize, iters, verbose=True):`. The
  first six positional parameters are fixed; `verbose` is optional and trailing.
  Six-argument calls and parallel workers must keep working.
- `verbose=True` preserves upstream per-iteration output; `verbose=False` lets
  direct batch experiments suppress stdout. No logging framework; guard the
  banner and per-iteration lines.
- Minimize only. Initialize with `float("inf")`; never add a maximize flag or
  invert the objective.
- Bounds may be scalar or per-dimension sequences. Normalize to arrays, validate
  length and `lb <= ub`, and clip per dimension; never index a scalar bound.
- Clip the initial population, then set `best_pos = population[0].copy()` (not
  `np.zeros(dim)`), so `bestIndividual` stays valid when `0` is outside bounds
  and early fitness is `inf`/`nan`. Clip updated candidates before evaluation;
  return `bestIndividual = best_pos.copy()`.
- Use NumPy's global RNG (no seed plumbing). Evaluate one individual with
  `objf(individual)`. New modules use NumPy and the standard library only—no
  pandas, scipy, sklearn, matplotlib, or torch; legacy MVO imports sklearn.
- Record timestamps and `executionTime` with `time.time()`.
- Start each module with a docstring citing the source paper. Keep
  algorithm-specific parameters near the top of the function.
- No classes, global mutable state, or extra required parameters. Copy the
  canonical skeleton from `docs/optimizer_template.md`.

## 6. Mandatory registration checklist

Adding the module is not enough; update all three registration files (four locations):

1. Add `EvoloPy/optimizers/NEW.py`.
2. Add `"NEW"` to `optimizer_modules` in `EvoloPy/optimizers/__init__.py`.
3. Add `"NEW"` to the duplicated `optimizer_modules` list in
   `EvoloPy/api.py::get_optimizer_map`.
4. In `EvoloPy/optimizer.py`, import the module and add `"NEW"` branches to
   both `selector()` and `get_optimizer_function()`.
5. Add `tests/test_optimizers/test_NEW.py` from the template.
6. Update the optimizer table, algorithm detail section, and counts in
   `README.md`.
7. Update algorithm lists in examples only if they enumerate optimizers;
   update notebooks only when the task asks.
8. No packaging edit is needed: `pyproject.toml` and `setup.py` list packages,
   not individual modules.

The dynamic loaders in `optimizers/__init__.py` and `api.get_optimizer_map`
swallow `ImportError` and `AttributeError`, so a broken module can silently
disappear from those maps. `optimizer.py` imports modules directly and fails
loudly. Verify:

```bash
python -c "from EvoloPy.api import available_optimizers; assert 'NEW' in available_optimizers(); print('API ok')"
python -c "from EvoloPy.optimizer import get_optimizer_function; assert get_optimizer_function('NEW'); print('function registry ok')"
python -c "from EvoloPy.optimizer import selector; s = selector('NEW', ('F1', -100, 100, 30), 10, 5); assert s.optimizer == 'NEW'; print('selector ok')"
```

## 7. Testing rules

- pytest is the framework; some legacy files use `unittest` style.
- Per-optimizer tests go in `tests/test_optimizers/test_<NAME>.py`, with the
  existing `sys.path` bootstrap; keep dimension 5, population 10, iterations 30.
- Cover registration in all registries, six-positional compatibility, the full
  `solution` contract including monotonic convergence, scalar/per-dimension/
  asymmetric non-zero bounds, degeneracy, verbosity, and
  `run_optimizer(..., results_directory=str(tmp_path))`. Assert the returned
  keys and that no timestamped directory appears in the repository root. Use
  `docs/optimizer_template.md`.
- Use `best_score`/`convergence`, not `sol.best` alone (legacy default `0`).
  New benchmarks need known-value tests in `tests/test_benchmarks.py`; never
  compare a function to itself.
- Verified legacy failures on the current commit: all three tests in
  `tests/test_plot_convergence.py`, all three in `tests/test_plot_boxplot.py`,
  and `tests/test_optimizer.py::test_run_function` use stale signatures/output.
  These are pre-existing; do not rewrite unrelated tests unless asked.

## 8. API, CLI, output, and parallel invariants

- Preserve API parameter names, defaults, and return shapes from section 3.
  Validate user-facing names with `ValueError` listing available options.
- CLI: add flags in `parse_args()` and thread them to the API; keep `--list`,
  `--optimizer list`, `--function list`, `--hw-info`, and scalar/comma-list
  bounds parsing working.
- Keep the result layout stable:

```text
<results_directory>/<function>/
  results/{best.csv,avg.csv,details.csv,<OPTIMIZER>_config.txt}
  plots/<OPTIMIZER>/{convergence.png,boxplot.png}
  plots/comparison/{convergence_avg.png,convergence_best.png,boxplot.png,bar_best.png}
```

- Plot helpers create directories, save with `bbox_inches="tight"`, close the
  figure, and return the filename. Library code must not call `plt.show()`.
- If adding an export flag, update API defaults, the CLI, the `export_flags`
  dict passed to `EvoloPy.optimizer.run`, README, and relevant examples.
- CPU parallel runs use `ProcessPoolExecutor`. Worker callables must be
  module-level and picklable; avoid lambdas, closures, local classes, locks, and
  global mutable state. Optimizers stay stateless and keep the six-argument
  contract. Tests should not enable parallel unless specifically testing it.

## 9. Adding or changing benchmarks

1. Implement `def F<N>(x):` in `EvoloPy/benchmarks.py`; accept a 1-D NumPy
   array, return a scalar, vectorize with NumPy, and do not clip or print.
2. Add `"F<N>": ["F<N>", lb, ub, dim]` to `getFunctionDetails()`.
3. Add `"F<N>"` to `available_benchmarks()` in `EvoloPy/api.py`.
4. Add a README table row and known-value tests.
5. For standalone aliases, add the callable, `getFunctionDetails` entry, and
   `available_benchmarks()` entry.

The benchmark registry is duplicated between `benchmarks.py` and `api.py`.
Current mismatch: `available_benchmarks()` lists `"F24"`, but no `F24` callable
or `getFunctionDetails("F24")` entry exists. README says 24 benchmark functions,
while 27 callables are implemented (F1-F23 plus four standalone functions).
Do not change existing formulas, bounds, or dimensions unless asked.

## 10. Verified quirks and pitfalls

- Version strings disagree (`pyproject.toml`/`setup.py` 4.0.6, `setup.cfg` 3.0.0,
  `EvoloPy/__init__.py` 1.1.1), and entry points differ (`evolopy` vs
  `evolopy-run`). Treat `pyproject.toml` as canonical; leave packaging alone
  unless asked.
- `run_optimizer` and `run_multiple_optimizers` force `export_boxplot = True`
  whenever `num_runs > 1`, even if the caller passed `False`.
- The `"cuda"` parallel backend uses `ThreadPoolExecutor` and only calls
  `torch.cuda.set_device`; the optimizer still executes CPU/NumPy code. It is
  not GPU vectorization.
- `getFunctionDetails()` returns `"nothing"` for unknown names instead of
  raising; callers index `[0]`, so `getattr(benchmarks, "n")` raises
  `AttributeError` (the existing test expects it).
- `F13` has special 2-D input handling; do not copy it. `EvoloPy/__init__.py`
  exports `get_optimizer_class` but not `get_hardware_info`; import it from
  `EvoloPy.api`.

## 11. Definition of done

- [ ] Module and public function names match; six required positional
      parameters in order, optional trailing `verbose=True`.
- [ ] Bounds work as scalars and per-dimension sequences, including
      asymmetric non-zero bounds; length and `lb <= ub` are validated.
- [ ] Initial population and every updated candidate are clipped.
- [ ] Initial best position is a clipped in-bounds candidate, not
      `np.zeros(dim)`; returned `bestIndividual` is copied.
- [ ] `convergence` has shape `(iters,)`, is finite for normal objectives,
      satisfies `np.diff(convergence) <= 1e-12`, and ends at `best_score`.
- [ ] All `solution` fields are set, including both `best` and `best_score`.
- [ ] All three registration files (four locations) are updated and verified.
- [ ] `README.md` lists and describes the optimizer.
- [ ] Optimizer tests cover direct calls, scalar/per-dimension/distinct non-zero
      bounds, the degenerate `inf` case, monotonicity, metadata, registration in
      all registries, verbosity, and the public API with `tmp_path`; no
      timestamped directories appear in the repository root.
- [ ] Targeted tests pass:
      `python -m pytest tests/test_optimizers/test_<NAME>.py -q`.
- [ ] No generated results, plots, caches, or unrelated refactors remain.
