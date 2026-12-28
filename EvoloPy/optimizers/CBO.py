"""Consensus-Based Optimization (CBO).

References:
    Pinnau, Totzeck, Tse & Watzenig (2017).
    Carrillo, Choi, Totzeck & Tse (2021).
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


def CBO(objf, lb, ub, dim, PopSize, iters, verbose=True):
    if dim < 1 or PopSize < 1 or iters < 1:
        raise ValueError("dim, PopSize, and iters must be positive")

    lb = _as_bounds(lb, dim, "lb")
    ub = _as_bounds(ub, dim, "ub")
    if np.any(lb > ub):
        raise ValueError("lb must be less than or equal to ub")

    # Algorithm-specific hyperparameters
    lam = 1.0
    dt = 0.1
    alpha_start = 5.0
    alpha_end = 50.0
    sigma_start = 1.2
    sigma_end = 0.5
    noise_floor_start = 1e-3
    noise_floor_end = 1e-4

    s = solution()
    convergence = np.zeros(iters, dtype=float)
    best_score = float("inf")

    span = ub - lb
    U = np.random.uniform(0.0, 1.0, (PopSize, dim))
    # Start from a clipped, in-bounds candidate. This keeps bestIndividual
    # valid even if every objective evaluation returns inf or nan.
    best_pos = np.clip(lb + U[0] * span, lb, ub).copy()

    if verbose:
        print('CBO is optimizing  "' + objf.__name__ + '"')

    timer_start = time.time()
    s.startTime = time.strftime("%Y-%m-%d-%H-%M-%S")

    sqrt_dt = math.sqrt(dt)
    denom_t = float(max(1, iters - 1))

    for t in range(iters):
        frac = float(t) / denom_t
        alpha = alpha_start + frac * (alpha_end - alpha_start)
        sigma = sigma_start + frac * (sigma_end - sigma_start)
        noise_floor = noise_floor_start + frac * (
            noise_floor_end - noise_floor_start
        )

        U = np.clip(U, 0.0, 1.0)
        X = np.clip(lb + U * span, lb, ub)

        fitness = np.empty(PopSize, dtype=float)
        for i in range(PopSize):
            fit = float(objf(X[i]))
            fitness[i] = fit
            if np.isfinite(fit) and fit < best_score:
                best_score = fit
                best_pos = X[i].copy()

        finite_idx = np.where(np.isfinite(fitness))[0]
        if finite_idx.size > 0:
            f_fin = fitness[finite_idx]
            f_min = float(np.min(f_fin))
            f_scale = float(np.std(f_fin))

            if f_scale <= 1e-12:
                w = np.full(
                    finite_idx.size, 1.0 / float(finite_idx.size), dtype=float
                )
            else:
                log_w = -alpha * (f_fin - f_min) / f_scale
                log_w = log_w - float(np.max(log_w))
                w = np.exp(log_w)
                w = w / float(np.sum(w))

            v_alpha = np.sum(w[:, np.newaxis] * U[finite_idx], axis=0)
            diff = U - v_alpha
            aniso = np.maximum(np.abs(diff), noise_floor)
            noise = np.random.standard_normal((PopSize, dim))
            U = np.clip(
                U - lam * dt * diff + sigma * sqrt_dt * aniso * noise,
                0.0,
                1.0,
            )

        convergence[t] = best_score
        if verbose:
            print(
                [
                    "At iteration "
                    + str(t + 1)
                    + " the best fitness is "
                    + str(best_score)
                ]
            )

    timer_end = time.time()
    s.endTime = time.strftime("%Y-%m-%d-%H-%M-%S")
    s.executionTime = timer_end - timer_start
    s.convergence = convergence
    s.optimizer = "CBO"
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
