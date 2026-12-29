"""Cross-Entropy Method (CEM).

References:
    R. Y. Rubinstein, "The Cross-Entropy Method for Combinatorial and
    Continuous Optimization", Methodology and Computing in Applied
    Probability, 1(2):127-190, 1999.
    P.-T. de Boer, D. P. Kroese, S. Mannor, and R. Y. Rubinstein,
    "A Tutorial on the Cross-Entropy Method", Annals of Operations
    Research, 134(1):19-67, 2005.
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


def CEM(objf, lb, ub, dim, PopSize, iters, verbose=True):
    if dim < 1 or PopSize < 1 or iters < 1:
        raise ValueError("dim, PopSize, and iters must be positive")

    lb = _as_bounds(lb, dim, "lb")
    ub = _as_bounds(ub, dim, "ub")
    if np.any(lb > ub):
        raise ValueError("lb must be less than or equal to ub")

    # Algorithm hyperparameters
    elite_frac = 0.25
    n_elite = min(PopSize, max(2, int(round(elite_frac * PopSize))))
    alpha = 0.7
    init_std = 0.3
    var_floor = 1e-8
    var_ceil = 1.0

    span = ub - lb
    s = solution()
    convergence = np.zeros(iters, dtype=float)
    best_score = float("inf")

    mean = np.random.uniform(0.2, 0.8, dim)
    var = np.full(dim, init_std ** 2, dtype=float)
    # Start from a clipped, in-bounds candidate so bestIndividual remains
    # valid even if every objective evaluation returns inf or nan.
    best_pos = np.clip(lb + mean * span, lb, ub).copy()

    one_minus_alpha = 1.0 - alpha
    U_clipped = np.empty((PopSize, dim), dtype=float)
    X = np.empty((PopSize, dim), dtype=float)
    fitness = np.empty(PopSize, dtype=float)

    if verbose:
        print('CEM is optimizing  "' + objf.__name__ + '"')

    timer_start = time.time()
    s.startTime = time.strftime("%Y-%m-%d-%H-%M-%S")

    for iteration in range(iters):
        Z = np.random.standard_normal((PopSize, dim))
        np.multiply(Z, np.sqrt(var), out=U_clipped)
        U_clipped += mean
        np.clip(U_clipped, 0.0, 1.0, out=U_clipped)
        np.multiply(U_clipped, span, out=X)
        X += lb
        np.clip(X, lb, ub, out=X)

        for i in range(PopSize):
            candidate = X[i]
            val = float(objf(candidate))
            fitness[i] = val
            if np.isfinite(val) and val < best_score:
                best_score = val
                best_pos = candidate.copy()

        finite_idx = np.where(np.isfinite(fitness))[0]
        if finite_idx.size > 0:
            k = min(n_elite, finite_idx.size)
            if k < finite_idx.size:
                f_fin = fitness[finite_idx]
                elite_idx = finite_idx[np.argpartition(f_fin, k - 1)[:k]]
            else:
                elite_idx = finite_idx
            elites = U_clipped[elite_idx]
            elite_mean = np.mean(elites, axis=0)
            elite_var = np.var(elites, axis=0, ddof=0) if k >= 2 else var
            mean = np.clip(
                alpha * elite_mean + one_minus_alpha * mean, 0.0, 1.0
            )
            var = np.clip(
                alpha * elite_var + one_minus_alpha * var, var_floor, var_ceil
            )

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
    s.optimizer = "CEM"
    s.objfname = objf.__name__
    s.bestIndividual = best_pos.copy()
    s.best_score = float(best_score)
    s.best = s.best_score
    s.lb = lb.copy()
    s.ub = ub.copy()
    s.dim = int(dim)
    s.popnum = int(PopSize)
    s.maxiers = int(iters)
    return s
