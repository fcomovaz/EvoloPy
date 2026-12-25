"""jSO (JSO) Differential Evolution.

Reference:
    J. Brest, M. S. Maučec & B. Bošković (2017),
    "Single Objective Real-Parameter Optimization: Algorithm jSO",
    IEEE Congress on Evolutionary Computation (CEC 2017), pp. 1311-1318.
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


def JSO(objf, lb, ub, dim, PopSize, iters, verbose=True):
    if dim < 1 or PopSize < 1 or iters < 1:
        raise ValueError("dim, PopSize, and iters must be positive")

    lb = _as_bounds(lb, dim, "lb")
    ub = _as_bounds(ub, dim, "ub")
    if np.any(lb > ub):
        raise ValueError("lb must be less than or equal to ub")

    # Algorithm-specific hyperparameters
    H = 5
    p_max = 0.25
    p_min = 0.125
    archive_rate = 1.4
    N_init = int(PopSize)
    N_min = min(4, N_init)
    N = N_init

    M_F = np.full(H, 0.3, dtype=float)
    M_F[H - 1] = 0.9
    M_CR = np.full(H, 0.8, dtype=float)
    M_CR[H - 1] = 0.9
    # Cycle over 0 .. H - 2 so slot H - 1 stays permanently fixed at (0.9, 0.9).
    mem_idx = 0
    archive = []

    s = solution()
    convergence = np.zeros(iters, dtype=float)
    best_score = float("inf")

    population = np.random.uniform(0.0, 1.0, (N, dim)) * (ub - lb) + lb
    population = np.clip(population, lb, ub)
    # Start from a clipped, in-bounds candidate. This keeps bestIndividual
    # valid even if every objective evaluation returns inf or nan.
    best_pos = population[0].copy()

    if verbose:
        print('JSO is optimizing  "' + objf.__name__ + '"')

    timer_start = time.time()
    s.startTime = time.strftime("%Y-%m-%d-%H-%M-%S")

    fitness = np.full(N, np.inf, dtype=float)
    for i in range(N):
        fit_i = float(objf(population[i]))
        fitness[i] = fit_i
        if np.isfinite(fit_i) and fit_i < best_score:
            best_score = fit_i
            best_pos = population[i].copy()

    for t in range(iters):
        p_eval = float(t + 1) / float(iters)
        sort_key = np.where(np.isfinite(fitness), fitness, np.inf)
        sorted_idx = np.argsort(sort_key)

        p_rate = p_max - (p_max - p_min) * p_eval
        p_num = min(N, max(2, int(round(p_rate * N))))

        archive_len = len(archive)
        pool_size = N + archive_len
        trials = np.empty((N, dim), dtype=float)
        trial_fits = np.empty(N, dtype=float)
        trial_F = np.empty(N, dtype=float)
        trial_CR = np.empty(N, dtype=float)

        # Synchronous trial generation
        for i in range(N):
            r_i = np.random.randint(0, H)

            if M_CR[r_i] < 0.0:
                CR = 0.0
            else:
                CR = float(np.clip(np.random.normal(M_CR[r_i], 0.1), 0.0, 1.0))
            if p_eval < 0.25:
                CR = max(CR, 0.7)
            elif p_eval < 0.5:
                CR = max(CR, 0.6)

            F = -1.0
            for _ in range(100):
                cand_f = M_F[r_i] + 0.1 * np.random.standard_cauchy()
                if cand_f > 0.0:
                    F = float(cand_f)
                    break
            if F <= 0.0:
                F = float(max(0.1, min(1.0, M_F[r_i])))
            F = min(F, 1.0)
            if p_eval < 0.6:
                F = min(F, 0.7)

            if p_eval < 0.2:
                F_w = 0.7 * F
            elif p_eval < 0.4:
                F_w = 0.8 * F
            else:
                F_w = 1.2 * F

            pbest_idx = sorted_idx[np.random.randint(0, p_num)]

            if N == 1:
                r1 = 0
            else:
                r1 = np.random.randint(0, N - 1)
                if r1 >= i:
                    r1 += 1

            excluded_count = 1 if r1 == i else 2
            if pool_size <= excluded_count:
                x_r2 = population[r1]
            else:
                if r1 == i:
                    r2 = N + np.random.randint(0, archive_len)
                else:
                    excl0, excl1 = (i, r1) if i < r1 else (r1, i)
                    r2 = np.random.randint(0, pool_size - 2)
                    if r2 >= excl0:
                        r2 += 1
                    if r2 >= excl1:
                        r2 += 1
                if r2 < N:
                    x_r2 = population[r2]
                else:
                    x_r2 = archive[r2 - N]

            v = (
                population[i]
                + F_w * (population[pbest_idx] - population[i])
                + F * (population[r1] - x_r2)
            )

            low_mask = v < lb
            if np.any(low_mask):
                v[low_mask] = 0.5 * (lb[low_mask] + population[i, low_mask])
            high_mask = v > ub
            if np.any(high_mask):
                v[high_mask] = 0.5 * (ub[high_mask] + population[i, high_mask])
            v = np.clip(v, lb, ub)

            j_rand = np.random.randint(0, dim)
            mask = np.random.random(dim) <= CR
            mask[j_rand] = True
            u = np.clip(np.where(mask, v, population[i]), lb, ub)

            u_fit = float(objf(u))
            trials[i] = u
            trial_fits[i] = u_fit
            trial_F[i] = F
            trial_CR[i] = CR

        # Synchronous selection and success recording
        S_F = []
        S_CR = []
        delta_f = []
        for i in range(N):
            u = trials[i]
            u_fit = trial_fits[i]
            if np.isfinite(u_fit) and u_fit < best_score:
                best_score = u_fit
                best_pos = u.copy()
            if np.isfinite(u_fit):
                if not np.isfinite(fitness[i]):
                    population[i] = u
                    fitness[i] = u_fit
                elif u_fit <= fitness[i]:
                    if u_fit < fitness[i]:
                        archive.append(population[i].copy())
                        S_F.append(trial_F[i])
                        S_CR.append(trial_CR[i])
                        delta_f.append(fitness[i] - u_fit)
                    population[i] = u
                    fitness[i] = u_fit

        max_archive = max(0, int(round(archive_rate * N)))
        if max_archive == 0:
            archive = []
        elif len(archive) > max_archive:
            keep_arch = np.random.choice(len(archive), size=max_archive, replace=False)
            archive = [archive[idx] for idx in keep_arch]

        # Smoothed weighted Lehmer memory update
        if len(S_F) > 0:
            sf = np.asarray(S_F, dtype=float)
            scr = np.asarray(S_CR, dtype=float)
            df = np.asarray(delta_f, dtype=float)
            df_sum = float(np.sum(df))
            if np.all(np.isfinite(df)) and np.isfinite(df_sum) and df_sum > 0.0:
                w = df / df_sum
                denom_f = float(np.sum(w * sf))
                if denom_f > 0.0:
                    mean_wl_f = float(
                        np.clip(np.sum(w * (sf ** 2)) / denom_f, 1e-6, 1.0)
                    )
                    M_F[mem_idx] = 0.5 * (M_F[mem_idx] + mean_wl_f)
                if M_CR[mem_idx] < 0.0 or float(np.max(scr)) == 0.0:
                    M_CR[mem_idx] = -1.0
                else:
                    denom_cr = float(np.sum(w * scr))
                    if denom_cr > 0.0:
                        mean_wl_cr = float(
                            np.clip(np.sum(w * (scr ** 2)) / denom_cr, 0.0, 1.0)
                        )
                        M_CR[mem_idx] = 0.5 * (M_CR[mem_idx] + mean_wl_cr)
                mem_idx = (mem_idx + 1) % (H - 1)

        # Linear Population Size Reduction (LPSR)
        N_next = max(
            N_min, min(N, int(round(((N_min - N_init) * p_eval) + N_init)))
        )
        if N_next < N:
            sort_key = np.where(np.isfinite(fitness), fitness, np.inf)
            keep = np.argsort(sort_key)[:N_next]
            population = population[keep]
            fitness = fitness[keep]
            N = N_next
            max_archive = max(0, int(round(archive_rate * N)))
            if max_archive == 0:
                archive = []
            elif len(archive) > max_archive:
                keep_arch = np.random.choice(
                    len(archive), size=max_archive, replace=False
                )
                archive = [archive[idx] for idx in keep_arch]

        convergence[t] = best_score
        if verbose:
            print(
                ["At iteration " + str(t + 1)
                 + " the best fitness is " + str(best_score)]
            )

    timer_end = time.time()
    s.endTime = time.strftime("%Y-%m-%d-%H-%M-%S")
    s.executionTime = timer_end - timer_start
    s.convergence = convergence
    s.optimizer = "JSO"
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
