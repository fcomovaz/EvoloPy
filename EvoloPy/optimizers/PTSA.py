"""Parallel Tempering / Replica Exchange Monte Carlo (PTSA).

References:
    R. H. Swendsen & J.-S. Wang (1986), "Replica Monte Carlo Simulation of
    Spin-Glasses", Physical Review Letters 57(21):2607-2609.
    D. J. Earl & M. W. Deem (2005), "Parallel tempering: Theory, applications,
    and new perspectives", Physical Chemistry Chemical Physics 7(23):3910-3916.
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


def _build_ladder(fitness, M, temp_ratio_min, temp_ratio_max):
    finite_vals = fitness[np.isfinite(fitness)]
    if finite_vals.size >= 2:
        spread = float(np.std(finite_vals))
        if not math.isfinite(spread) or spread <= 1e-12:
            q75, q25 = np.percentile(finite_vals, [75.0, 25.0])
            spread = float(q75 - q25)
        if not math.isfinite(spread) or spread <= 1e-12:
            spread = 1.0
    else:
        spread = 1.0

    t_min = max(1e-12, spread * temp_ratio_min)
    t_max = max(t_min * 10.0, spread * temp_ratio_max)
    if M == 1:
        return np.array([t_min], dtype=float)
    return np.geomspace(t_min, t_max, M)


def PTSA(objf, lb, ub, dim, PopSize, iters, verbose=True):
    if dim < 1 or PopSize < 1 or iters < 1:
        raise ValueError("dim, PopSize, and iters must be positive")

    lb = _as_bounds(lb, dim, "lb")
    ub = _as_bounds(ub, dim, "ub")
    if np.any(lb > ub):
        raise ValueError("lb must be less than or equal to ub")

    # Algorithm-specific hyperparameters
    step_base = 0.05
    step_min = 1e-4
    step_max = 0.4
    temp_ratio_min = 1e-3
    temp_ratio_max = 2.0
    target_acc = 0.35
    adapt_rate = 0.1

    M = int(PopSize)
    dim_int = int(dim)
    iters_int = int(iters)
    span = ub - lb

    s = solution()
    convergence = np.zeros(iters_int, dtype=float)
    best_score = float("inf")

    U = np.random.uniform(0.0, 1.0, (M, dim_int))
    X = np.clip(lb + U * span, lb, ub)
    # Start from a clipped, in-bounds candidate. This keeps bestIndividual
    # valid even if every objective evaluation returns inf or nan.
    best_pos = X[0].copy()

    if verbose:
        print('PTSA is optimizing  "' + objf.__name__ + '"')

    timer_start = time.time()
    s.startTime = time.strftime("%Y-%m-%d-%H-%M-%S")

    fitness = np.empty(M, dtype=float)
    for m in range(M):
        fit = float(objf(X[m]))
        fitness[m] = fit
        if np.isfinite(fit) and fit < best_score:
            best_score = fit
            best_pos = X[m].copy()

    ladder_initialized = bool(np.sum(np.isfinite(fitness)) >= 2)
    temps = _build_ladder(fitness, M, temp_ratio_min, temp_ratio_max)
    step = np.clip(
        step_base * np.sqrt(temps / temps[-1]) * 2.0, step_min, step_max
    )

    for iteration in range(iters_int):
        for m in range(M):
            u_prop = np.clip(
                U[m] + step[m] * np.random.standard_normal(dim_int), 0.0, 1.0
            )
            x_prop = np.clip(lb + u_prop * span, lb, ub)
            f_prop = float(objf(x_prop))

            if np.isfinite(f_prop) and f_prop < best_score:
                best_score = f_prop
                best_pos = x_prop.copy()

            accepted = False
            if np.isfinite(f_prop) and not np.isfinite(fitness[m]):
                accepted = True
            elif np.isfinite(f_prop) and np.isfinite(fitness[m]):
                df = f_prop - fitness[m]
                if df <= 0.0:
                    accepted = True
                else:
                    arg = -df / max(temps[m], 1e-300)
                    if arg > -700.0 and np.random.random() < math.exp(
                        min(0.0, arg)
                    ):
                        accepted = True

            if accepted:
                U[m] = u_prop
                fitness[m] = f_prop
                step[m] = min(
                    step_max,
                    step[m] * (1.0 + adapt_rate * (1.0 - target_acc)),
                )
            else:
                step[m] = max(
                    step_min,
                    step[m] * (1.0 - adapt_rate * target_acc),
                )

        if not ladder_initialized and int(np.sum(np.isfinite(fitness))) >= 2:
            temps = _build_ladder(fitness, M, temp_ratio_min, temp_ratio_max)
            step = np.clip(
                step_base * np.sqrt(temps / temps[-1]) * 2.0, step_min, step_max
            )
            ladder_initialized = True

        # Alternating even/odd adjacent replica exchanges
        start = iteration % 2
        for i in range(start, M - 1, 2):
            j = i + 1
            do_swap = False
            if np.isfinite(fitness[i]) and np.isfinite(fitness[j]):
                log_p = (1.0 / temps[i] - 1.0 / temps[j]) * (
                    fitness[i] - fitness[j]
                )
                if log_p >= 0.0:
                    do_swap = True
                elif log_p > -700.0 and np.random.random() < math.exp(log_p):
                    do_swap = True
            elif not np.isfinite(fitness[i]) and np.isfinite(fitness[j]):
                do_swap = True

            if do_swap:
                u_tmp = U[i].copy()
                U[i] = U[j]
                U[j] = u_tmp
                f_tmp = fitness[i]
                fitness[i] = fitness[j]
                fitness[j] = f_tmp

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
    s.optimizer = "PTSA"
    s.objfname = objf.__name__
    s.bestIndividual = best_pos.copy()
    s.best_score = float(best_score)
    s.best = s.best_score
    s.lb = lb.copy()
    s.ub = ub.copy()
    s.dim = dim_int
    s.popnum = M
    s.maxiers = iters_int
    return s
