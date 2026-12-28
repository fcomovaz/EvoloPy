"""SHADE with Iterative Local Search (SHADE_ILS).

Reference:
    D. Molina, A. LaTorre & F. Herrera (2018), "SHADE with Iterative Local
    Search for Large-Scale Global Optimization", IEEE Congress on Evolutionary
    Computation (CEC 2018), pp. 1-8.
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


def _trim_archive(archive, max_size):
    if len(archive) > max_size:
        if max_size == 0:
            return []
        keep_arch = np.random.choice(len(archive), size=max_size, replace=False)
        return [archive[idx] for idx in keep_arch]
    return archive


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

    s = solution()
    convergence = np.zeros(iters, dtype=float)
    best_score = float("inf")

    # SHADE state
    M_F = np.full(H, 0.5, dtype=float)
    M_CR = np.full(H, 0.5, dtype=float)
    mem_idx = 0
    archive = []

    population = np.random.uniform(0.0, 1.0, (N, dim)) * span + lb
    population = np.clip(population, lb, ub)
    fitness = np.full(N, np.inf, dtype=float)
    # Start from a clipped, in-bounds candidate so bestIndividual remains valid
    # even when every objective evaluation returns inf or nan.
    best_pos = population[0].copy()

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

    for t in range(iters):
        iter_best_before = best_score
        was_eval_phase = t == 0 or need_restart_eval

        if was_eval_phase:
            # Case A: Initial or post-restart population evaluation (exact PopSize evals)
            population = np.clip(population, lb, ub)
            for i in range(N):
                f_val = float(objf(population[i]))
                fitness[i] = f_val
                if np.isfinite(f_val) and f_val < best_score:
                    best_score = f_val
                    best_pos = population[i].copy()
            need_restart_eval = False
            stag_count = 0

        elif (
            (t % ls_period == 0)
            and np.isfinite(best_score)
            and active_dims.size > 0
        ):
            # Case B: Persistent coordinate-wise MTS-LS1 local search (exact PopSize evals)
            improved_in_ls = False
            for _ in range(N):
                d = int(active_dims[ls_dim])
                cand = best_pos.copy()
                if ls_phase == 0:
                    cand[d] = np.clip(cand[d] - sr[d], lb[d], ub[d])
                    f_val = float(objf(cand))
                    if np.isfinite(f_val) and f_val < best_score:
                        best_score = f_val
                        best_pos = cand.copy()
                        ls_cycle_improved = True
                        improved_in_ls = True
                        ls_dim += 1
                        ls_phase = 0
                    else:
                        ls_phase = 1
                else:
                    cand[d] = np.clip(cand[d] + 0.5 * sr[d], lb[d], ub[d])
                    f_val = float(objf(cand))
                    if np.isfinite(f_val) and f_val < best_score:
                        best_score = f_val
                        best_pos = cand.copy()
                        ls_cycle_improved = True
                        improved_in_ls = True
                    ls_dim += 1
                    ls_phase = 0

                if ls_dim >= active_dims.size:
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
            # Case C: Standard SHADE iteration (current-to-pbest/1/bin + archive)
            sort_key = np.where(np.isfinite(fitness), fitness, np.inf)
            sorted_idx = np.argsort(sort_key)
            p_num = min(N, max(2, int(round(p_best_rate * N))))

            trials = []
            trial_fits = []
            trial_F = []
            trial_CR = []

            for i in range(N):
                r_i = np.random.randint(0, H)
                if M_CR[r_i] < 0.0:
                    CR = 0.0
                else:
                    CR = float(np.clip(np.random.normal(M_CR[r_i], 0.1), 0.0, 1.0))

                F = -1.0
                for _ in range(100):
                    cand_F = M_F[r_i] + 0.1 * np.random.standard_cauchy()
                    if cand_F > 0.0:
                        F = float(cand_F)
                        break
                if F <= 0.0:
                    F = float(max(0.1, min(1.0, M_F[r_i])))
                F = min(F, 1.0)

                pbest_idx = sorted_idx[np.random.randint(0, p_num)]

                if N == 1:
                    r1 = 0
                else:
                    r1 = np.random.randint(0, N - 1)
                    if r1 >= i:
                        r1 += 1

                total_pool = N + len(archive)
                if i == r1:
                    excluded = (i,)
                elif i < r1:
                    excluded = (i, r1)
                else:
                    excluded = (r1, i)
                valid_count = total_pool - len(excluded)
                if valid_count <= 0:
                    x_r2 = population[r1]
                else:
                    r2 = np.random.randint(0, valid_count)
                    for ex in excluded:
                        if r2 >= ex:
                            r2 += 1
                    if r2 < N:
                        x_r2 = population[r2]
                    else:
                        x_r2 = archive[r2 - N]

                v = (
                    population[i]
                    + F * (population[pbest_idx] - population[i])
                    + F * (population[r1] - x_r2)
                )
                below = v < lb
                above = v > ub
                v = np.where(below, 0.5 * (lb + population[i]), v)
                v = np.where(above, 0.5 * (ub + population[i]), v)
                v = np.clip(v, lb, ub)

                j_rand = np.random.randint(0, dim)
                mask = np.random.random(dim) <= CR
                mask[j_rand] = True
                u = np.clip(np.where(mask, v, population[i]), lb, ub)

                u_fit = float(objf(u))
                trials.append(u)
                trial_fits.append(u_fit)
                trial_F.append(F)
                trial_CR.append(CR)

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

            archive = _trim_archive(
                archive, max(0, int(round(archive_rate * N)))
            )

            # Memory update via weighted Lehmer mean
            if len(S_F) > 0:
                df = np.asarray(delta_f, dtype=float)
                sf = np.asarray(S_F, dtype=float)
                scr = np.asarray(S_CR, dtype=float)
                if np.all(np.isfinite(df)) and np.sum(df) > 0.0:
                    w = df / np.sum(df)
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
            improved_iter = np.isfinite(best_score) and (
                not np.isfinite(iter_best_before)
                or best_score < iter_best_before
            )
            if improved_iter:
                stag_count = 0
            else:
                stag_count += 1

            if stag_count >= stag_limit:
                need_restart_eval = True
                stag_count = 0
                M_F = np.full(H, 0.5, dtype=float)
                M_CR = np.full(H, 0.5, dtype=float)
                mem_idx = 0
                archive = []
                sr = sr_init_frac * span
                ls_dim = 0
                ls_phase = 0
                ls_cycle_improved = False
                population = _build_restarted_population(
                    best_pos, lb, ub, span, N
                )
                fitness = np.full(N, np.inf, dtype=float)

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
    s.dim = int(dim)
    s.popnum = int(PopSize)
    s.maxiers = int(iters)
    return s
