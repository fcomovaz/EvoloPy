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
    dim_int = int(dim)
    pop_int = int(PopSize)
    iters_int = int(iters)
    U = np.random.uniform(0.0, 1.0, (pop_int, dim_int))
    # Start from a clipped, in-bounds candidate. This keeps bestIndividual
    # valid even if every objective evaluation returns inf or nan.
    best_pos = np.clip(lb + U[0] * span, lb, ub).copy()

    # Pre-allocated work buffers
    X = np.empty((pop_int, dim_int), dtype=float)
    fitness = np.empty(pop_int, dtype=float)
    diff = np.empty((pop_int, dim_int), dtype=float)
    aniso = np.empty((pop_int, dim_int), dtype=float)
    noise = np.empty((pop_int, dim_int), dtype=float)

    if verbose:
        print('CBO is optimizing  "' + objf.__name__ + '"')

    timer_start = time.time()
    s.startTime = time.strftime("%Y-%m-%d-%H-%M-%S")

    sqrt_dt = math.sqrt(dt)
    lam_dt = lam * dt
    denom_t = float(max(1, iters_int - 1))

    for t in range(iters_int):
        frac = float(t) / denom_t
        alpha = alpha_start + frac * (alpha_end - alpha_start)
        sigma = sigma_start + frac * (sigma_end - sigma_start)
        noise_floor = noise_floor_start + frac * (
            noise_floor_end - noise_floor_start
        )

        np.clip(U, 0.0, 1.0, out=U)
        np.multiply(U, span, out=X)
        np.add(X, lb, out=X)
        np.clip(X, lb, ub, out=X)

        for i in range(pop_int):
            fit = float(objf(X[i]))
            fitness[i] = fit
            if math.isfinite(fit) and fit < best_score:
                best_score = fit
                best_pos = X[i].copy()

        finite_mask = np.isfinite(fitness)
        n_fin = int(np.count_nonzero(finite_mask))
        if n_fin > 0:
            if n_fin == pop_int:
                f_fin = fitness
                u_fin = U
            else:
                finite_idx = np.flatnonzero(finite_mask)
                f_fin = fitness[finite_idx]
                u_fin = U[finite_idx]

            f_min = float(np.min(f_fin))
            f_scale = float(np.std(f_fin))

            if f_scale <= 1e-12:
                v_alpha = np.mean(u_fin, axis=0)
            else:
                log_w = (-alpha / f_scale) * (f_fin - f_min)
                log_w -= float(np.max(log_w))
                w = np.exp(log_w)
                w /= float(np.sum(w))
                v_alpha = w @ u_fin

            np.subtract(U, v_alpha, out=diff)
            np.abs(diff, out=aniso)
            np.maximum(aniso, noise_floor, out=aniso)
            np.multiply(
                np.random.standard_normal((pop_int, dim_int)),
                sigma * sqrt_dt,
                out=noise,
            )
            np.multiply(noise, aniso, out=noise)
            diff *= lam_dt
            U -= diff
            U += noise
            np.clip(U, 0.0, 1.0, out=U)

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
    s.dim = dim_int
    s.popnum = pop_int
    s.maxiers = iters_int
    return s
