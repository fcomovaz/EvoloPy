# Optimizer Implementation Template

Use this file when adding `EvoloPy/optimizers/<NAME>.py` and
`tests/test_optimizers/test_<NAME>.py`. Replace `NEW`, `New Algorithm`, and the
paper reference. Register the optimizer everywhere listed in `AGENTS.md`.

## Canonical optimizer skeleton

The six required positional parameters must stay in this order. The trailing
`verbose=True` is optional and preserves compatibility with six-argument calls
and parallel workers.

```python
"""New Algorithm (NEW).

Reference:
    Author(s), "Paper title", Venue, Year.
"""
import time

import numpy as np

from EvoloPy.solution import solution


def _as_bounds(bound, dim, name):
    if np.isscalar(bound):
        values = np.full(dim, float(bound))
    else:
        values = np.asarray(bound, dtype=float).reshape(-1)
        if values.size == 1:
            values = np.full(dim, values.item())
    if values.size != dim:
        raise ValueError(
            "{} must be a scalar or a sequence of length dim".format(name)
        )
    return values


def NEW(objf, lb, ub, dim, PopSize, iters, verbose=True):
    if dim < 1 or PopSize < 1 or iters < 1:
        raise ValueError("dim, PopSize, and iters must be positive")

    lb = _as_bounds(lb, dim, "lb")
    ub = _as_bounds(ub, dim, "ub")
    if np.any(lb > ub):
        raise ValueError("lb must be less than or equal to ub")

    s = solution()
    convergence = np.zeros(iters, dtype=float)
    best_score = float("inf")

    population = np.random.uniform(0.0, 1.0, (PopSize, dim)) * (ub - lb) + lb
    population = np.clip(population, lb, ub)
    # Start from a clipped, in-bounds candidate. This keeps bestIndividual
    # valid even if every objective evaluation returns inf or nan.
    best_pos = population[0].copy()

    if verbose:
        print('NEW is optimizing  "' + objf.__name__ + '"')

    timer_start = time.time()
    s.startTime = time.strftime("%Y-%m-%d-%H-%M-%S")

    for iteration in range(iters):
        population = np.clip(population, lb, ub)

        for i in range(PopSize):
            fitness = float(objf(population[i]))
            if fitness < best_score:
                best_score = fitness
                best_pos = population[i].copy()

        # ... algorithm-specific position update goes here ...
        # Clip updated candidates before the next evaluation.
        population = np.clip(population, lb, ub)

        convergence[iteration] = best_score
        if verbose:
            print(
                ["At iteration " + str(iteration + 1)
                 + " the best fitness is " + str(best_score)]
            )

    timer_end = time.time()
    s.endTime = time.strftime("%Y-%m-%d-%H-%M-%S")
    s.executionTime = timer_end - timer_start
    s.convergence = convergence
    s.optimizer = "NEW"
    s.objfname = objf.__name__
    s.bestIndividual = best_pos.copy()
    s.best_score = float(best_score)
    s.best = s.best_score
    s.lb = lb.copy()
    s.ub = ub.copy()
    s.dim = dim
    s.popnum = PopSize
    s.maxiers = iters
    return s
```

Contract notes:

- `convergence` is best-so-far after each iteration, so it is non-increasing.
- `bestIndividual` is a copy and is always inside `[lb, ub]`.
- `best_score` and `best` are the same value.
- If a degenerate objective never returns a finite value, `best_score` may
  remain `inf`; do not fabricate a finite score.
- Keep per-iteration prints behind `verbose`. Default `True` preserves upstream
  behavior; direct batch calls may pass `verbose=False`.

## Test suite template

Use small parameters (dimension 5, population 10, iterations 30) so the suite
stays fast. The tests below cover all registries, the solution contract,
scalar/per-dimension/non-zero bounds, degeneracy, verbosity, and the public API.

```python
import os
import re
import sys
from pathlib import Path

base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.append(base_dir)

import numpy as np
import pytest

from EvoloPy.api import available_optimizers, run_optimizer
from EvoloPy.optimizer import get_optimizer_function
from EvoloPy.optimizers import optimizer_map
from EvoloPy.optimizers.NEW import NEW

TIMESTAMP_RE = re.compile(r"^\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2}$")
REPO_ROOT = Path(base_dir)


@pytest.fixture
def sample_bounds():
    return [-10.0] * 5, [10.0] * 5


@pytest.fixture
def sample_objective_function():
    def objective_function(x):
        return np.sum(x ** 2)

    return objective_function


def _repo_timestamp_dirs():
    return {
        path.name
        for path in REPO_ROOT.iterdir()
        if path.is_dir() and TIMESTAMP_RE.match(path.name)
    }


def test_NEW_is_registered():
    assert "NEW" in available_optimizers()
    assert "NEW" in optimizer_map
    assert get_optimizer_function("NEW") is not None


def test_NEW_contract(sample_objective_function, sample_bounds):
    lb, ub = sample_bounds
    sol = NEW(sample_objective_function, lb, ub, 5, 10, 30)

    assert sol.optimizer == "NEW"
    assert sol.objfname == "objective_function"
    assert np.asarray(sol.bestIndividual).shape == (5,)
    assert np.asarray(sol.convergence).shape == (30,)
    assert np.all(np.isfinite(sol.convergence))
    assert np.all(np.diff(sol.convergence) <= 1e-12)
    assert float(sol.best_score) == pytest.approx(float(sol.convergence[-1]))
    assert float(sol.best) == pytest.approx(float(sol.best_score))
    assert float(sol.best_score) >= 0.0
    assert np.all(np.asarray(sol.bestIndividual) >= np.asarray(lb) - 1e-12)
    assert np.all(np.asarray(sol.bestIndividual) <= np.asarray(ub) + 1e-12)
    assert np.asarray(sol.lb).shape == (5,)
    assert np.asarray(sol.ub).shape == (5,)
    assert sol.dim == 5
    assert sol.popnum == 10
    assert sol.maxiers == 30


def test_NEW_accepts_scalar_bounds(sample_objective_function):
    sol = NEW(sample_objective_function, -10, 10, 5, 10, 5)

    assert np.asarray(sol.bestIndividual).shape == (5,)
    assert np.all(np.asarray(sol.bestIndividual) >= -10.0 - 1e-12)
    assert np.all(np.asarray(sol.bestIndividual) <= 10.0 + 1e-12)


def test_NEW_accepts_nonzero_bounds(sample_objective_function):
    lb = [5.0, -4.0, 1.0, 2.0, 8.0]
    ub = [10.0, -1.0, 4.0, 6.0, 12.0]
    sol = NEW(sample_objective_function, lb, ub, 5, 10, 10)

    assert np.all(np.asarray(sol.bestIndividual) >= np.asarray(lb) - 1e-12)
    assert np.all(np.asarray(sol.bestIndividual) <= np.asarray(ub) + 1e-12)
    assert np.allclose(sol.lb, lb)
    assert np.allclose(sol.ub, ub)


def test_NEW_verbose_false_is_silent(capsys, sample_objective_function):
    NEW(sample_objective_function, -10, 10, 5, 10, 2, verbose=False)
    assert capsys.readouterr().out == ""


def test_NEW_initial_candidate_respects_nonzero_bounds():
    def never_finite(x):
        return np.inf

    lb, ub = [5.0] * 5, [10.0] * 5
    sol = NEW(never_finite, lb, ub, 5, 10, 2)

    # bestIndividual must not be the zero vector when 0 is outside the bounds.
    assert np.all(np.asarray(sol.bestIndividual) >= 5.0 - 1e-12)
    assert np.all(np.asarray(sol.bestIndividual) <= 10.0 + 1e-12)


def test_NEW_via_public_api(tmp_path, sample_objective_function):
    before = _repo_timestamp_dirs()

    result = run_optimizer(
        optimizer="NEW",
        objective_func=sample_objective_function,
        dim=5,
        lb=[-10.0] * 5,
        ub=[10.0] * 5,
        population_size=10,
        iterations=3,
        num_runs=1,
        export_results=False,
        export_details=False,
        export_convergence=False,
        export_boxplot=False,
        display_plots=False,
        results_directory=str(tmp_path),
    )

    required = {
        "best_solution",
        "best_fitness",
        "convergence",
        "execution_time",
    }
    assert required <= set(result)
    assert _repo_timestamp_dirs() == before
```

Test notes:

- Keep the six positional arguments in direct-call tests to prove backward
  compatibility. The `verbose=False` test verifies stdout is suppressed.
- The public-API test must use `tmp_path`. `run_optimizer` otherwise creates a
  timestamped directory in the current working directory when
  `results_directory=None`.
- Do not assert exact stochastic fitness values. Assert shapes, bounds,
  finiteness, monotonicity, metadata, and final-score consistency.
- Never use `sol.best` alone; it defaults to `0` in legacy modules. New
  optimizers set both `best` and `best_score`.
