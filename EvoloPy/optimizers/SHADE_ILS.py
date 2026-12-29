"""SHADE with Iterative Local Search (SHADE_ILS).

Reference:
    D. Molina, A. LaTorre & F. Herrera (2018), "SHADE with Iterative Local
    Search for Large-Scale Global Optimization", IEEE Congress on Evolutionary
    Computation (CEC 2018), pp. 1-8.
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


def _build_restarted_population(best_pos, lb, ub, span, pop_size):
    dim = lb.size
    population = np.empty((pop_size, dim), dtype=float)
    population[0] = best_pos.copy()
    if pop_size > 1:
        n_rest = pop_size - 1
        n_local = n_rest // 2
        if n_local > 0:
            local = best_pos + np.random.normal(0.0, 0.2, (n_local, dim)) * span
            population[1 : 1 + n_local] = np.clip(local, lb, ub)
        n_uniform = n_rest - n_local
        if n_uniform > 0:
            uniform = np.random.uniform(0.0, 1.0, (n_uniform, dim)) * span + lb
            population[1 + n_local :] = np.clip(uniform, lb, ub)
    return np.clip(population, lb, ub)


def SHADE_ILS(objf, lb, ub, dim, PopSize, iters, verbose=True):
    # Algorithm-specific hyperparameters (Molina, LaTorre & Herrera, 2018)
    H = 5
    p_best_rate = 0.11
    archive_rate = 1.4
    ls_period = 5
    stag_limit = 15
    sr_init_frac = 0.2
    sr_min_frac = 1e-12

    if dim < 1 or PopSize < 1 or iters < 1:
        raise ValueError("dim, PopSize, and iters must be positive")

    lb = _as_bounds(lb, dim, "lb")
    ub = _as_bounds(ub, dim, "ub")
    if np.any(lb > ub):
        raise ValueError("lb must be less than or equal to ub")

    span = ub - lb
    active_dims = np.flatnonzero(span > 0.0)
    N = int(PopSize)
    dim_int = int(dim)
    iters_int = int(iters)
    max_arch = max(0, int(round(archive_rate * N)))
    p_num = min(N, max(2, int(round(p_best_rate * N))))

    s = solution()
    convergence = np.zeros(iters_int, dtype=float)
    best_score = float("inf")

    # SHADE state
    M_F = np.full(H, 0.5, dtype=float)
    M_CR = np.full(H, 0.5, dtype=float)
    mem_idx = 0

    arch_cap = max(16, max_arch + N)
    archive_buf = np.empty((arch_cap, dim_int), dtype=float)
    arch_len = 0

    population = np.random.uniform(0.0, 1.0, (N, dim_int)) * span + lb
    population = np.clip(population, lb, ub)
    fitness = np.full(N, np.inf, dtype=float)
    # Start from a clipped, in-bounds candidate so bestIndividual remains valid
    # even when every objective evaluation returns inf or nan.
    best_pos = population[0].copy()

    trial_fits = np.empty(N, dtype=float)
    idx_n = np.arange(N, dtype=np.intp)

    # MTS-LS1 state
    sr = sr_init_frac * span
    ls_dim = 0
    ls_phase = 0
    ls_cycle_improved = False

    # Restart state
    need_restart_eval = False
    stag_count = 0

    if verbose:
        print('SHADE_ILS is optimizing  "' + objf.__name__ + '"')

    timer_start = time.time()
    s.startTime = time.strftime("%Y-%m-%d-%H-%M-%S")

    for t in range(iters_int):
        iter_best_before = best_score
        was_eval_phase = t == 0 or need_restart_eval

        if was_eval_phase:
            # Case A: Initial or post-restart population evaluation (exact PopSize evals)
            np.clip(population, lb, ub, out=population)
            for i in range(N):
                f_val = float(objf(population[i]))
                fitness[i] = f_val
                if math.isfinite(f_val) and f_val < best_score:
                    best_score = f_val
                    best_pos = population[i].copy()
            need_restart_eval = False
            stag_count = 0

        elif (
            (t % ls_period == 0)
            and math.isfinite(best_score)
            and active_dims.size > 0
        ):
            # Case B: Persistent coordinate-wise MTS-LS1 local search (exact PopSize evals)
            improved_in_ls = False
            cand = best_pos.copy()
            n_active = active_dims.size
            for _ in range(N):
                d = int(active_dims[ls_dim])
                old_v = cand[d]
                lb_d = lb[d]
                ub_d = ub[d]
                if ls_phase == 0:
                    new_v = old_v - sr[d]
                    if new_v < lb_d:
                        new_v = lb_d
                    elif new_v > ub_d:
                        new_v = ub_d
                    cand[d] = new_v
                    f_val = float(objf(cand))
                    if math.isfinite(f_val) and f_val < best_score:
                        best_score = f_val
                        best_pos[d] = new_v
                        ls_cycle_improved = True
                        improved_in_ls = True
                        ls_dim += 1
                        ls_phase = 0
                    else:
                        cand[d] = old_v
                        ls_phase = 1
                else:
                    new_v = old_v + 0.5 * sr[d]
                    if new_v < lb_d:
                        new_v = lb_d
                    elif new_v > ub_d:
                        new_v = ub_d
                    cand[d] = new_v
                    f_val = float(objf(cand))
                    if math.isfinite(f_val) and f_val < best_score:
                        best_score = f_val
                        best_pos[d] = new_v
                        ls_cycle_improved = True
                        improved_in_ls = True
                    else:
                        cand[d] = old_v
                    ls_dim += 1
                    ls_phase = 0

                if ls_dim >= n_active:
                    ls_dim = 0
                    if not ls_cycle_improved:
                        sr[active_dims] *= 0.5
                        too_small = sr[active_dims] < (
                            sr_min_frac * span[active_dims]
                        )
                        if np.any(too_small):
                            reset_dims = active_dims[too_small]
                            sr[reset_dims] = sr_init_frac * span[reset_dims]
                    ls_cycle_improved = False

            if improved_in_ls:
                sort_key = np.where(np.isfinite(fitness), fitness, np.inf)
                worst_idx = int(np.argmax(sort_key))
                population[worst_idx] = best_pos.copy()
                fitness[worst_idx] = best_score

        else:
            # Case C: Vectorized SHADE iteration (current-to-pbest/1/bin + archive)
            sort_key = np.where(np.isfinite(fitness), fitness, np.inf)
            sorted_idx = np.argsort(sort_key)

            r_i = np.random.randint(0, H, size=N)
            m_cr = M_CR[r_i]
            CR = np.clip(np.random.normal(m_cr, 0.1), 0.0, 1.0)
            CR[m_cr < 0.0] = 0.0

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
            np.minimum(F, 1.0, out=F)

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
                total_pool = N + arch_len
                if total_pool <= 2:
                    x_r2 = population[r1]
                else:
                    excl0 = np.minimum(idx_n, r1)
                    excl1 = np.maximum(idx_n, r1)
                    r2 = np.random.randint(0, total_pool - 2, size=N)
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

            f_col = F[:, None]
            v = (
                population
                + f_col * (population[pbest_idx] - population)
                + f_col * (population[r1] - x_r2)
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
                    archive_buf = _ensure_archive_cap(
                        archive_buf, arch_len, needed
                    )
                archive_buf[arch_len:needed] = population[imp_idx]
                arch_len = needed
                sf = F[imp_idx]
                scr = CR[imp_idx]
                df = fitness[imp_idx] - trial_fits[imp_idx]

            if np.any(replace_mask):
                population[replace_mask] = trials[replace_mask]
                fitness[replace_mask] = trial_fits[replace_mask]

            arch_len = _trim_archive_inplace(archive_buf, arch_len, max_arch)

            # Memory update via weighted Lehmer mean
            if has_imp:
                df_sum = float(np.sum(df))
                if (
                    np.all(np.isfinite(df))
                    and np.isfinite(df_sum)
                    and df_sum > 0.0
                ):
                    w = df / df_sum
                    denom_f = float(np.sum(w * sf))
                    if denom_f > 0.0:
                        M_F[mem_idx] = float(
                            np.clip(np.sum(w * (sf ** 2)) / denom_f, 1e-6, 1.0)
                        )
                    if M_CR[mem_idx] < 0.0 or float(np.max(scr)) == 0.0:
                        M_CR[mem_idx] = -1.0
                    else:
                        denom_cr = float(np.sum(w * scr))
                        if denom_cr > 0.0:
                            M_CR[mem_idx] = float(
                                np.clip(
                                    np.sum(w * (scr ** 2)) / denom_cr, 0.0, 1.0
                                )
                            )
                    mem_idx = (mem_idx + 1) % H

        # Stagnation tracking and restart preparation
        if not was_eval_phase:
            improved_iter = math.isfinite(best_score) and (
                not math.isfinite(iter_best_before)
                or best_score < iter_best_before
            )
            if improved_iter:
                stag_count = 0
            else:
                stag_count += 1

            if stag_count >= stag_limit:
                need_restart_eval = True
                stag_count = 0
                M_F.fill(0.5)
                M_CR.fill(0.5)
                mem_idx = 0
                arch_len = 0
                sr = sr_init_frac * span
                ls_dim = 0
                ls_phase = 0
                ls_cycle_improved = False
                population = _build_restarted_population(
                    best_pos, lb, ub, span, N
                )
                fitness.fill(np.inf)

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
    s.optimizer = "SHADE_ILS"
    s.objfname = objf.__name__
    s.bestIndividual = best_pos.copy()
    s.best_score = float(best_score)
    s.best = s.best_score
    s.lb = lb.copy()
    s.ub = ub.copy()
    s.dim = dim_int
    s.popnum = N
    s.maxiers = iters_int
    return s
