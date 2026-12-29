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


def _ensure_archive_cap(archive_buf, arch_len, needed):
    cap = archive_buf.shape[0]
    if needed <= cap:
        return archive_buf
    new_cap = max(needed, cap * 2)
    new_buf = np.empty((new_cap, archive_buf.shape[1]), dtype=float)
    if arch_len > 0:
        new_buf[:arch_len] = archive_buf[:arch_len]
    return new_buf


def _trim_archive_inplace(archive_buf, arch_len, max_size):
    if arch_len > max_size:
        if max_size == 0:
            return 0
        keep_arch = np.random.choice(arch_len, size=max_size, replace=False)
        archive_buf[:max_size] = archive_buf[keep_arch]
        return max_size
    return arch_len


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
    dim_int = int(dim)
    iters_int = int(iters)

    M_F = np.full(H, 0.3, dtype=float)
    M_F[H - 1] = 0.9
    M_CR = np.full(H, 0.8, dtype=float)
    M_CR[H - 1] = 0.9
    # Cycle over 0 .. H - 2 so slot H - 1 stays permanently fixed at (0.9, 0.9).
    mem_idx = 0

    arch_cap = max(16, int(round(archive_rate * N_init)) + N_init)
    archive_buf = np.empty((arch_cap, dim_int), dtype=float)
    arch_len = 0

    s = solution()
    convergence = np.zeros(iters_int, dtype=float)
    best_score = float("inf")

    population = np.random.uniform(0.0, 1.0, (N, dim_int)) * (ub - lb) + lb
    population = np.clip(population, lb, ub)
    # Start from a clipped, in-bounds candidate. This keeps bestIndividual
    # valid even if every objective evaluation returns inf or nan.
    best_pos = population[0].copy()

    trial_fits_buf = np.empty(N_init, dtype=float)
    idx_n_buf = np.arange(N_init, dtype=np.intp)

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

    for t in range(iters_int):
        p_eval = float(t + 1) / float(iters_int)
        sort_key = np.where(np.isfinite(fitness), fitness, np.inf)
        sorted_idx = np.argsort(sort_key)

        p_rate = p_max - (p_max - p_min) * p_eval
        p_num = min(N, max(2, int(round(p_rate * N))))
        idx_n = idx_n_buf[:N]
        pool_size = N + arch_len

        # Vectorized parameter generation
        r_i = np.random.randint(0, H, size=N)
        m_cr = M_CR[r_i]
        CR = np.clip(np.random.normal(m_cr, 0.1), 0.0, 1.0)
        CR[m_cr < 0.0] = 0.0
        if p_eval < 0.25:
            np.maximum(CR, 0.7, out=CR)
        elif p_eval < 0.5:
            np.maximum(CR, 0.6, out=CR)

        m_f = M_F[r_i]
        F = m_f + 0.1 * np.random.standard_cauchy(N)
        bad = np.flatnonzero(F <= 0.0)
        for _ in range(99):
            if bad.size == 0:
                break
            F[bad] = m_f[bad] + 0.1 * np.random.standard_cauchy(bad.size)
            bad = bad[F[bad] <= 0.0]
        if bad.size > 0:
            F[bad] = np.clip(m_f[bad], 0.1, 1.0)
        np.minimum(F, 0.7 if p_eval < 0.6 else 1.0, out=F)

        if p_eval < 0.2:
            F_w = 0.7 * F
        elif p_eval < 0.4:
            F_w = 0.8 * F
        else:
            F_w = 1.2 * F

        # Vectorized donor indices
        pbest_idx = sorted_idx[np.random.randint(0, p_num, size=N)]
        if N == 1:
            r1 = idx_n
            if arch_len == 0:
                x_r2 = population[r1]
            else:
                r2 = np.random.randint(1, 1 + arch_len, size=1)
                x_r2 = archive_buf[r2 - 1]
        else:
            r1 = np.random.randint(0, N - 1, size=N)
            r1[r1 >= idx_n] += 1
            if pool_size <= 2:
                x_r2 = population[r1]
            else:
                excl0 = np.minimum(idx_n, r1)
                excl1 = np.maximum(idx_n, r1)
                r2 = np.random.randint(0, pool_size - 2, size=N)
                r2[r2 >= excl0] += 1
                r2[r2 >= excl1] += 1
                if arch_len == 0:
                    x_r2 = population[r2]
                else:
                    in_pop = r2 < N
                    x_r2 = np.empty((N, dim_int), dtype=float)
                    if np.any(in_pop):
                        x_r2[in_pop] = population[r2[in_pop]]
                    if np.any(~in_pop):
                        x_r2[~in_pop] = archive_buf[r2[~in_pop] - N]

        # Vectorized mutation, midpoint repair, and binomial crossover
        v = (
            population
            + F_w[:, None] * (population[pbest_idx] - population)
            + F[:, None] * (population[r1] - x_r2)
        )
        below = v < lb
        if np.any(below):
            v = np.where(below, 0.5 * (lb + population), v)
        above = v > ub
        if np.any(above):
            v = np.where(above, 0.5 * (ub + population), v)
        np.clip(v, lb, ub, out=v)

        mask = np.random.random((N, dim_int)) <= CR[:, None]
        mask[idx_n, np.random.randint(0, dim_int, size=N)] = True
        trials = np.where(mask, v, population)
        np.clip(trials, lb, ub, out=trials)

        # Objective evaluation (only Python loop)
        trial_fits = trial_fits_buf[:N]
        for i in range(N):
            trial_fits[i] = float(objf(trials[i]))

        # Vectorized selection and success recording
        finite_trial = np.isfinite(trial_fits)
        if np.any(finite_trial):
            cand_rel = int(np.argmin(np.where(finite_trial, trial_fits, np.inf)))
            cand_fit = float(trial_fits[cand_rel])
            if cand_fit < best_score:
                best_score = cand_fit
                best_pos = trials[cand_rel].copy()

        finite_pop = np.isfinite(fitness)
        strict_imp = finite_trial & finite_pop & (trial_fits < fitness)
        replace_mask = finite_trial & (~finite_pop | (trial_fits <= fitness))

        has_imp = bool(np.any(strict_imp))
        if has_imp:
            imp_idx = np.flatnonzero(strict_imp)
            needed = arch_len + imp_idx.size
            if needed > archive_buf.shape[0]:
                archive_buf = _ensure_archive_cap(archive_buf, arch_len, needed)
            archive_buf[arch_len:needed] = population[imp_idx]
            arch_len = needed
            sf = F[imp_idx]
            scr = CR[imp_idx]
            df = fitness[imp_idx] - trial_fits[imp_idx]

        if np.any(replace_mask):
            population[replace_mask] = trials[replace_mask]
            fitness[replace_mask] = trial_fits[replace_mask]

        arch_len = _trim_archive_inplace(
            archive_buf, arch_len, max(0, int(round(archive_rate * N)))
        )

        # Smoothed weighted Lehmer memory update
        if has_imp:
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
            arch_len = _trim_archive_inplace(
                archive_buf, arch_len, max(0, int(round(archive_rate * N)))
            )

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
    s.dim = dim_int
    s.popnum = N_init
    s.maxiers = iters_int
    return s
