import os
import pickle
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
from EvoloPy.optimizers.CEM import CEM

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


def test_CEM_is_registered():
    assert "CEM" in available_optimizers()
    assert "CEM" in optimizer_map
    assert get_optimizer_function("CEM") is not None


def test_CEM_contract(sample_objective_function, sample_bounds):
    lb, ub = sample_bounds
    sol = CEM(sample_objective_function, lb, ub, 5, 10, 30)

    assert pickle.loads(pickle.dumps(CEM)) is CEM
    assert sol.optimizer == "CEM"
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
    assert isinstance(sol.executionTime, float)
    assert sol.executionTime >= 0.0
    assert TIMESTAMP_RE.match(sol.startTime)
    assert TIMESTAMP_RE.match(sol.endTime)


def test_CEM_accepts_scalar_bounds(sample_objective_function):
    sol = CEM(sample_objective_function, -10, 10, 5, 10, 5)

    assert np.asarray(sol.bestIndividual).shape == (5,)
    assert np.all(np.asarray(sol.bestIndividual) >= -10.0 - 1e-12)
    assert np.all(np.asarray(sol.bestIndividual) <= 10.0 + 1e-12)


def test_CEM_accepts_nonzero_bounds(sample_objective_function):
    lb = [5.0, -4.0, 1.0, 2.0, 8.0]
    ub = [10.0, -1.0, 4.0, 6.0, 12.0]
    sol = CEM(sample_objective_function, lb, ub, 5, 10, 10)

    assert np.all(np.asarray(sol.bestIndividual) >= np.asarray(lb) - 1e-12)
    assert np.all(np.asarray(sol.bestIndividual) <= np.asarray(ub) + 1e-12)
    assert np.allclose(sol.lb, lb)
    assert np.allclose(sol.ub, ub)


def test_CEM_edge_cases_and_validation(sample_objective_function):
    lb_zero = [3.0, -5.0, 2.0]
    ub_zero = [3.0, 5.0, 2.0]
    sol_zero = CEM(sample_objective_function, lb_zero, ub_zero, 3, 10, 10, verbose=False)
    assert np.all(np.isfinite(sol_zero.bestIndividual))
    assert sol_zero.bestIndividual[0] == pytest.approx(3.0)
    assert sol_zero.bestIndividual[2] == pytest.approx(2.0)
    assert -5.0 - 1e-12 <= sol_zero.bestIndividual[1] <= 5.0 + 1e-12
    assert np.all(np.isfinite(sol_zero.convergence))

    sol_small = CEM(sample_objective_function, -5.0, 5.0, 1, 4, 10, verbose=False)
    assert np.asarray(sol_small.bestIndividual).shape == (1,)
    assert np.asarray(sol_small.convergence).shape == (10,)
    assert np.all(np.isfinite(sol_small.convergence))
    assert -5.0 - 1e-12 <= sol_small.bestIndividual[0] <= 5.0 + 1e-12

    with pytest.raises(ValueError):
        CEM(sample_objective_function, [5.0, 0.0], [1.0, 2.0], 2, 10, 5, verbose=False)
    with pytest.raises(ValueError):
        CEM(sample_objective_function, [0.0, 1.0], [5.0, 6.0, 7.0], 3, 10, 5, verbose=False)
    with pytest.raises(ValueError):
        CEM(sample_objective_function, -1.0, 1.0, 0, 10, 5, verbose=False)


def test_CEM_verbose_false_is_silent(capsys, sample_objective_function):
    CEM(sample_objective_function, -10, 10, 5, 10, 2, verbose=False)
    assert capsys.readouterr().out == ""


def test_CEM_degenerate_objectives():
    lb, ub = [5.0] * 5, [10.0] * 5

    def never_finite_inf(x):
        return np.inf

    sol_inf = CEM(never_finite_inf, lb, ub, 5, 10, 2, verbose=False)
    assert np.isposinf(sol_inf.best_score)
    assert np.isposinf(sol_inf.best)
    assert np.all(np.isposinf(sol_inf.convergence))
    assert np.all(np.asarray(sol_inf.bestIndividual) >= 5.0 - 1e-12)
    assert np.all(np.asarray(sol_inf.bestIndividual) <= 10.0 + 1e-12)

    def never_finite_nan(x):
        return np.nan

    sol_nan = CEM(never_finite_nan, lb, ub, 5, 10, 2, verbose=False)
    assert np.isposinf(sol_nan.best_score)
    assert np.isposinf(sol_nan.best)
    assert np.all(np.isposinf(sol_nan.convergence))
    assert np.all(np.asarray(sol_nan.bestIndividual) >= 5.0 - 1e-12)
    assert np.all(np.asarray(sol_nan.bestIndividual) <= 10.0 + 1e-12)

    calls = {"count": 0}

    def sometimes_finite(x):
        calls["count"] += 1
        if calls["count"] % 7 == 0:
            return float(np.sum(x ** 2))
        return np.nan if calls["count"] % 2 == 0 else np.inf

    sol_some = CEM(sometimes_finite, lb, ub, 5, 10, 4, verbose=False)
    assert np.isfinite(sol_some.best_score)
    assert float(sol_some.best_score) == pytest.approx(float(sol_some.convergence[-1]))
    assert float(sol_some.best) == pytest.approx(float(sol_some.best_score))
    assert all(
        sol_some.convergence[i + 1] <= sol_some.convergence[i] + 1e-12
        for i in range(sol_some.convergence.size - 1)
    )
    assert np.all(np.asarray(sol_some.bestIndividual) >= 5.0 - 1e-12)
    assert np.all(np.asarray(sol_some.bestIndividual) <= 10.0 + 1e-12)


def test_CEM_optimization_sanity():
    def sphere(x):
        return float(np.sum(x ** 2))

    rng_state = np.random.get_state()
    try:
        np.random.seed(42)
        sol = CEM(sphere, -10.0, 10.0, 5, 20, 50, verbose=False)
    finally:
        np.random.set_state(rng_state)

    assert np.isfinite(sol.best_score)
    assert sol.best_score < sol.convergence[0]


def test_CEM_via_public_api(tmp_path, sample_objective_function):
    before = _repo_timestamp_dirs()

    result = run_optimizer(
        optimizer="CEM",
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
