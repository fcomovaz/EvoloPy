"""Separable Natural Evolution Strategies (SNES).

Reference:
    T. Schaul, T. Glasmachers & J. Schmidhuber (2011),
    "High Dimensions and Heavy Tails for Natural Evolution Strategies",
    GECCO 2011, pp. 845-852.
"""
import math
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


def _utility_weights(n):
    if n <= 1:
        return np.zeros(n, dtype=float)
    raw = np.maximum(
        0.0,
        math.log(n / 2.0 + 1.0) - np.log(np.arange(1, n + 1, dtype=float)),
    )
    return raw / np.sum(raw) - 1.0 / float(n)


def SNES(objf, lb, ub, dim, PopSize, iters, verbose=True):
    if dim < 1 or PopSize < 1 or iters < 1:
        raise ValueError("dim, PopSize, and iters must be positive")

    lb = _as_bounds(lb, dim, "lb")
    ub = _as_bounds(ub, dim, "ub")
    if np.any(lb > ub):
        raise ValueError("lb must be less than or equal to ub")

    # Algorithm-specific hyperparameters
    lam = PopSize
    d = float(dim)
    eta_mu = 1.0
    eta_sigma = min(
        1.0, (3.0 + math.log(max(1, dim))) / (5.0 * math.sqrt(d))
    )
    init_std = 0.3
    log_sigma_min = math.log(1e-10)
    log_sigma_max = math.log(2.0)

    s = solution()
    convergence = np.zeros(iters, dtype=float)
    best_score = float("inf")
    span = ub - lb

    # Work in normalized [0, 1]^dim coordinates to handle arbitrary spans
    # (including zero-width dimensions without dividing by span).
    mean = np.random.uniform(0.2, 0.8, dim)
    log_sigma = np.full(dim, math.log(init_std), dtype=float)
    best_pos = np.clip(lb + mean * span, lb, ub).copy()

    u_full = _utility_weights(lam)
    U_clipped = np.empty((lam, dim), dtype=float)
    X = np.empty((lam, dim), dtype=float)
    fitness = np.empty(lam, dtype=float)

    if verbose:
        print('SNES is optimizing  "' + objf.__name__ + '"')

    timer_start = time.time()
    s.startTime = time.strftime("%Y-%m-%d-%H-%M-%S")

    for iteration in range(iters):
        sigma = np.exp(log_sigma)
        S = np.random.standard_normal((lam, dim))
        np.multiply(S, sigma, out=U_clipped)
        U_clipped += mean
        np.clip(U_clipped, 0.0, 1.0, out=U_clipped)
        np.multiply(U_clipped, span, out=X)
        X += lb
        np.clip(X, lb, ub, out=X)

        for i in range(lam):
            val = float(objf(X[i]))
            fitness[i] = val
            if np.isfinite(val) and val < best_score:
                best_score = val
                best_pos = X[i].copy()

        finite_idx = np.where(np.isfinite(fitness))[0]
        if finite_idx.size >= 2:
            if finite_idx.size == lam:
                order = np.argsort(fitness)
                u = u_full
            else:
                order = finite_idx[np.argsort(fitness[finite_idx])]
                u = _utility_weights(order.size)
            S_ord = S[order]
            grad_mu = u @ S_ord
            grad_M = u @ (S_ord * S_ord) - float(np.sum(u))
            mean = np.clip(mean + eta_mu * sigma * grad_mu, 0.0, 1.0)
            log_sigma = np.clip(
                log_sigma + np.clip(0.5 * eta_sigma * grad_M, -1.0, 1.0),
                log_sigma_min,
                log_sigma_max,
            )
        elif finite_idx.size == 1:
            mean = U_clipped[finite_idx[0]].copy()

        convergence[iteration] = best_score
        if verbose:
            print(
                [
                    "At iteration "
                    + str(iteration + 1)
                    + " the best fitness is "
                    + str(best_score)
                ]
            )

    timer_end = time.time()
    s.endTime = time.strftime("%Y-%m-%d-%H-%M-%S")
    s.executionTime = timer_end - timer_start
    s.convergence = convergence
    s.optimizer = "SNES"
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
