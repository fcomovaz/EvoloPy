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
from EvoloPy.optimizers.SNES import SNES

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


def test_SNES_is_registered():
    assert "SNES" in available_optimizers()
    assert "SNES" in optimizer_map
    assert get_optimizer_function("SNES") is not None


def test_SNES_contract(sample_objective_function, sample_bounds):
    lb, ub = sample_bounds
    sol = SNES(sample_objective_function, lb, ub, 5, 10, 30)

    assert pickle.loads(pickle.dumps(SNES)) is SNES
    assert sol.optimizer == "SNES"
    assert sol.objfname == "objective_function"
    assert isinstance(sol.bestIndividual, np.ndarray)
    assert sol.bestIndividual.shape == (5,)
    assert isinstance(sol.convergence, np.ndarray)
    assert sol.convergence.shape == (30,)
    assert np.issubdtype(sol.convergence.dtype, np.floating)
    assert np.all(np.isfinite(sol.convergence))
    assert np.all(np.diff(sol.convergence) <= 1e-12)
    assert float(sol.best_score) == pytest.approx(float(sol.convergence[-1]))
    assert float(sol.best) == pytest.approx(float(sol.best_score))
    assert float(sol.best_score) >= 0.0
    assert np.all(sol.bestIndividual >= np.asarray(lb) - 1e-12)
    assert np.all(sol.bestIndividual <= np.asarray(ub) + 1e-12)
    assert isinstance(sol.executionTime, float)
    assert sol.executionTime >= 0.0
    assert TIMESTAMP_RE.match(sol.startTime)
    assert TIMESTAMP_RE.match(sol.endTime)
    assert isinstance(sol.lb, np.ndarray)
    assert isinstance(sol.ub, np.ndarray)
    assert sol.lb.shape == (5,)
    assert sol.ub.shape == (5,)
    assert np.allclose(sol.lb, lb)
    assert np.allclose(sol.ub, ub)
    assert sol.dim == 5
    assert isinstance(sol.dim, int)
    assert sol.popnum == 10
    assert isinstance(sol.popnum, int)
    assert sol.maxiers == 30
    assert isinstance(sol.maxiers, int)


def test_SNES_accepts_scalar_bounds(sample_objective_function):
    sol = SNES(sample_objective_function, -10, 10, 5, 10, 5)

    assert np.asarray(sol.bestIndividual).shape == (5,)
    assert np.all(np.asarray(sol.bestIndividual) >= -10.0 - 1e-12)
    assert np.all(np.asarray(sol.bestIndividual) <= 10.0 + 1e-12)


def test_SNES_accepts_nonzero_bounds(sample_objective_function):
    lb = [5.0, -4.0, 1.0, 2.0, 8.0]
    ub = [10.0, -1.0, 4.0, 6.0, 12.0]
    sol = SNES(sample_objective_function, lb, ub, 5, 10, 10)

    assert np.all(np.asarray(sol.bestIndividual) >= np.asarray(lb) - 1e-12)
    assert np.all(np.asarray(sol.bestIndividual) <= np.asarray(ub) + 1e-12)
    assert np.allclose(sol.lb, lb)
    assert np.allclose(sol.ub, ub)


def test_SNES_edge_cases_and_validation(sample_objective_function):
    # Zero-width dimensions
    lb_zw = [3.0, -5.0, 2.0]
    ub_zw = [3.0, 5.0, 2.0]
    sol_zw = SNES(sample_objective_function, lb_zw, ub_zw, 3, 10, 10, verbose=False)
    assert sol_zw.bestIndividual.shape == (3,)
    assert np.isfinite(sol_zw.best_score)
    assert sol_zw.bestIndividual[0] == pytest.approx(3.0)
    assert sol_zw.bestIndividual[2] == pytest.approx(2.0)
    assert -5.0 - 1e-12 <= sol_zw.bestIndividual[1] <= 5.0 + 1e-12

    # 1-D problem
    sol_1d = SNES(sample_objective_function, -5.0, 5.0, 1, 4, 10, verbose=False)
    assert sol_1d.bestIndividual.shape == (1,)
    assert sol_1d.convergence.shape == (10,)
    assert np.all(np.isfinite(sol_1d.convergence))
    assert np.all(np.diff(sol_1d.convergence) <= 1e-12)

    # Validation errors
    with pytest.raises(ValueError):
        SNES(sample_objective_function, [5.0, 0.0], [1.0, 2.0], 2, 4, 2, verbose=False)
    with pytest.raises(ValueError):
        SNES(sample_objective_function, [0.0, 1.0], [2.0, 3.0], 3, 4, 2, verbose=False)
    with pytest.raises(ValueError):
        SNES(sample_objective_function, -10.0, 10.0, 0, 4, 2, verbose=False)


def test_SNES_verbose_false_is_silent(capsys, sample_objective_function):
    SNES(sample_objective_function, -10, 10, 5, 10, 2, verbose=False)
    assert capsys.readouterr().out == ""


def test_SNES_degenerate_objectives():
    lb, ub = [5.0] * 5, [10.0] * 5

    def never_finite_inf(x):
        return np.inf

    sol_inf = SNES(never_finite_inf, lb, ub, 5, 10, 2, verbose=False)
    assert sol_inf.best_score == float("inf")
    assert sol_inf.best == float("inf")
    assert np.all(np.isinf(sol_inf.convergence))
    assert np.all(sol_inf.bestIndividual >= 5.0 - 1e-12)
    assert np.all(sol_inf.bestIndividual <= 10.0 + 1e-12)

    def never_finite_nan(x):
        return np.nan

    sol_nan = SNES(never_finite_nan, lb, ub, 5, 10, 2, verbose=False)
    assert sol_nan.best_score == float("inf")
    assert sol_nan.best == float("inf")
    assert np.all(np.isinf(sol_nan.convergence))
    assert np.all(sol_nan.bestIndividual >= 5.0 - 1e-12)
    assert np.all(sol_nan.bestIndividual <= 10.0 + 1e-12)

    state = {"calls": 0}

    def sometimes_finite(x):
        state["calls"] += 1
        if state["calls"] % 5 == 1:
            return float(np.sum(x ** 2))
        return np.nan if state["calls"] % 2 == 0 else np.inf

    sol_some = SNES(sometimes_finite, lb, ub, 5, 10, 4, verbose=False)
    assert np.isfinite(sol_some.best_score)
    assert sol_some.best == pytest.approx(sol_some.best_score)
    assert sol_some.convergence[-1] == pytest.approx(sol_some.best_score)
    assert np.all(np.diff(sol_some.convergence) <= 1e-12)
    assert np.all(sol_some.bestIndividual >= 5.0 - 1e-12)
    assert np.all(sol_some.bestIndividual <= 10.0 + 1e-12)


def test_SNES_optimization_sanity():
    def sphere(x):
        return np.sum(x ** 2)

    rng_state = np.random.get_state()
    try:
        np.random.seed(42)
        sol = SNES(sphere, -10.0, 10.0, 5, 20, 50, verbose=False)
    finally:
        np.random.set_state(rng_state)

    assert np.isfinite(sol.best_score)
    assert sol.best_score < sol.convergence[0]


def test_SNES_via_public_api(tmp_path, sample_objective_function):
    before = _repo_timestamp_dirs()

    result = run_optimizer(
        optimizer="SNES",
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
