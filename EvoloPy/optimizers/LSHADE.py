"""Linear Population Size Reduction Success-History based Adaptive Differential Evolution (LSHADE).

Reference:
    R. Tanabe & A. S. Fukunaga (2014), "Improving the Search Performance of
    SHADE Using Linear Population Size Reduction", IEEE Congress on
    Evolutionary Computation (CEC 2014), pp. 1658-1665.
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


def LSHADE(objf, lb, ub, dim, PopSize, iters, verbose=True):
    # Algorithm-specific hyperparameters (Tanabe & Fukunaga, 2014)
    H = 5
    p_best_rate = 0.11
    archive_rate = 1.4

    if dim < 1 or PopSize < 1 or iters < 1:
        raise ValueError("dim, PopSize, and iters must be positive")

    lb = _as_bounds(lb, dim, "lb")
    ub = _as_bounds(ub, dim, "ub")
    if np.any(lb > ub):
        raise ValueError("lb must be less than or equal to ub")

    N_init = PopSize
    N_min = min(4, PopSize)
    N = N_init

    s = solution()
    convergence = np.zeros(iters, dtype=float)
    best_score = float("inf")

    M_F = np.full(H, 0.5, dtype=float)
    M_CR = np.full(H, 0.5, dtype=float)
    mem_idx = 0
    archive = []

    population = np.random.uniform(0.0, 1.0, (N, dim)) * (ub - lb) + lb
    population = np.clip(population, lb, ub)
    # Start from a clipped, in-bounds candidate so bestIndividual remains valid
    # even when every objective evaluation returns inf or nan.
    best_pos = population[0].copy()

    if verbose:
        print('LSHADE is optimizing  "' + objf.__name__ + '"')

    timer_start = time.time()
    s.startTime = time.strftime("%Y-%m-%d-%H-%M-%S")

    fitness = np.full(N, np.inf, dtype=float)
    for i in range(N):
        f_val = float(objf(population[i]))
        fitness[i] = f_val
        if np.isfinite(f_val) and f_val < best_score:
            best_score = f_val
            best_pos = population[i].copy()

    for t in range(iters):
        sort_key = np.where(np.isfinite(fitness), fitness, np.inf)
        sorted_idx = np.argsort(sort_key)
        p_num = min(N, max(2, int(round(p_best_rate * N))))

        trials = []
        trial_fits = []
        trial_F = []
        trial_CR = []

        # Synchronous trial generation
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

        archive = _trim_archive(archive, max(0, int(round(archive_rate * N))))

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
                            np.clip(np.sum(w * (scr ** 2)) / denom_cr, 0.0, 1.0)
                        )
                mem_idx = (mem_idx + 1) % H

        # Linear Population Size Reduction (LPSR)
        N_next = max(
            N_min,
            min(
                N,
                int(round(((N_min - N_init) * float(t + 1) / float(iters)) + N_init)),
            ),
        )
        if N_next < N:
            sort_key = np.where(np.isfinite(fitness), fitness, np.inf)
            keep = np.argsort(sort_key)[:N_next]
            population = population[keep]
            fitness = fitness[keep]
            N = N_next
            archive = _trim_archive(archive, max(0, int(round(archive_rate * N))))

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
    s.optimizer = "LSHADE"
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
