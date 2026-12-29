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

    acc_up_factor = 1.0 + adapt_rate * (1.0 - target_acc)
    acc_down_factor = 1.0 - adapt_rate * target_acc

    ladder_initialized = bool(np.sum(np.isfinite(fitness)) >= 2)
    temps = _build_ladder(fitness, M, temp_ratio_min, temp_ratio_max)
    inv_temps = 1.0 / temps
    neg_inv_temps = -1.0 / np.maximum(temps, 1e-300)
    step = np.clip(
        step_base * np.sqrt(temps / temps[-1]) * 2.0, step_min, step_max
    )

    U_prop = np.empty((M, dim_int), dtype=float)
    X_prop = np.empty((M, dim_int), dtype=float)
    f_prop = np.empty(M, dtype=float)

    for iteration in range(iters_int):
        # Vectorized proposals for all M replicas
        noise = np.random.standard_normal((M, dim_int))
        noise *= step[:, None]
        np.add(U, noise, out=U_prop)
        np.clip(U_prop, 0.0, 1.0, out=U_prop)
        np.multiply(U_prop, span, out=X_prop)
        np.add(X_prop, lb, out=X_prop)
        np.clip(X_prop, lb, ub, out=X_prop)

        # Objective evaluation (only Python loop)
        for m in range(M):
            f_prop[m] = float(objf(X_prop[m]))

        prop_fin = np.isfinite(f_prop)
        if np.any(prop_fin):
            best_rel = int(np.argmin(np.where(prop_fin, f_prop, np.inf)))
            best_cand = float(f_prop[best_rel])
            if best_cand < best_score:
                best_score = best_cand
                best_pos = X_prop[best_rel].copy()

        # Vectorized Metropolis acceptance and step-size adaptation
        fit_fin = np.isfinite(fitness)
        accepted = prop_fin & (~fit_fin)
        both_fin = prop_fin & fit_fin
        if np.any(both_fin):
            df = f_prop[both_fin] - fitness[both_fin]
            down = df <= 0.0
            up_accept = np.zeros(df.shape, dtype=bool)
            up = ~down
            if np.any(up):
                arg = df[up] * neg_inv_temps[both_fin][up]
                can_exp = arg > -700.0
                if np.any(can_exp):
                    draws = np.random.random(int(np.count_nonzero(can_exp)))
                    up_acc_sub = np.zeros(arg.shape, dtype=bool)
                    up_acc_sub[can_exp] = draws < np.exp(
                        np.minimum(0.0, arg[can_exp])
                    )
                    up_accept[up] = up_acc_sub
            accepted[both_fin] = down | up_accept

        if np.any(accepted):
            U[accepted] = U_prop[accepted]
            fitness[accepted] = f_prop[accepted]

        step *= np.where(accepted, acc_up_factor, acc_down_factor)
        np.clip(step, step_min, step_max, out=step)

        if not ladder_initialized and int(np.sum(np.isfinite(fitness))) >= 2:
            temps = _build_ladder(fitness, M, temp_ratio_min, temp_ratio_max)
            inv_temps = 1.0 / temps
            neg_inv_temps = -1.0 / np.maximum(temps, 1e-300)
            step = np.clip(
                step_base * np.sqrt(temps / temps[-1]) * 2.0, step_min, step_max
            )
            ladder_initialized = True

        # Vectorized alternating even/odd adjacent replica exchanges
        start = iteration % 2
        if M - 1 > start:
            idx_i = np.arange(start, M - 1, 2)
            idx_j = idx_i + 1
            fi = fitness[idx_i]
            fj = fitness[idx_j]
            fi_fin = np.isfinite(fi)
            fj_fin = np.isfinite(fj)
            swap = (~fi_fin) & fj_fin
            both = fi_fin & fj_fin
            if np.any(both):
                log_p = (inv_temps[idx_i[both]] - inv_temps[idx_j[both]]) * (
                    fi[both] - fj[both]
                )
                both_swap = log_p >= 0.0
                need_rand = (~both_swap) & (log_p > -700.0)
                if np.any(need_rand):
                    draws = np.random.random(int(np.count_nonzero(need_rand)))
                    both_swap[need_rand] = draws < np.exp(log_p[need_rand])
                swap[both] = both_swap
            if np.any(swap):
                si = idx_i[swap]
                sj = idx_j[swap]
                u_tmp = U[si].copy()
                U[si] = U[sj]
                U[sj] = u_tmp
                f_tmp = fitness[si].copy()
                fitness[si] = fitness[sj]
                fitness[sj] = f_tmp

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
