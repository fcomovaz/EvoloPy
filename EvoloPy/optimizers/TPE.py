"""Tree-Structured Parzen Estimator (TPE).

Reference:
    J. Bergstra, R. Bardenet, Y. Bengio & B. Kégl (2011),
    "Algorithms for Hyper-Parameter Optimization", NeurIPS 24, pp. 2546-2554.
    S. Watanabe (2023),
    "Tree-Structured Parzen Estimator: Understanding Its Algorithm Components
    and Their Roles for Better Empirical Performance", arXiv:2304.11127.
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


def _compute_bandwidths(points, bw_floor, bw_ceil):
    n_points, dim = points.shape
    if n_points > 1:
        std = np.std(points, axis=0, ddof=1)
    else:
        std = np.full(dim, 0.2, dtype=float)
    bw = 1.06 * std * (n_points ** (-0.2))
    return np.clip(bw, bw_floor, bw_ceil)


def _log_parzen_density(candidates, centers, bandwidths, prior_weight):
    n_candidates, dim = candidates.shape
    n_centers = centers.shape[0]
    log_density = np.zeros(n_candidates, dtype=float)
    log_prior_term = math.log(prior_weight)
    log_kernel_weight = math.log((1.0 - prior_weight) / n_centers)
    log_sqrt_2pi = 0.5 * math.log(2.0 * math.pi)

    for d in range(dim):
        bw = bandwidths[d]
        diff = (candidates[:, d:d + 1] - centers[:, d].reshape(1, -1)) / bw
        log_kernels = (
            log_kernel_weight
            - log_sqrt_2pi
            - math.log(bw)
            - 0.5 * (diff ** 2)
        )
        prior_col = np.full((n_candidates, 1), log_prior_term, dtype=float)
        log_terms = np.hstack((log_kernels, prior_col))
        row_max = np.max(log_terms, axis=1, keepdims=True)
        log_density += row_max[:, 0] + np.log(
            np.sum(np.exp(log_terms - row_max), axis=1)
        )

    return log_density


def TPE(objf, lb, ub, dim, PopSize, iters, verbose=True):
    if dim < 1 or PopSize < 1 or iters < 1:
        raise ValueError("dim, PopSize, and iters must be positive")

    lb = _as_bounds(lb, dim, "lb")
    ub = _as_bounds(ub, dim, "ub")
    if np.any(lb > ub):
        raise ValueError("lb must be less than or equal to ub")

    # TPE hyperparameters
    n_startup = max(4, PopSize)
    gamma_quantile = 0.2
    max_history = 200
    prior_weight = 0.05
    bw_floor = 1e-3
    bw_ceil = 0.5
    n_candidates = max(24, PopSize * 4)

    s = solution()
    convergence = np.zeros(iters, dtype=float)
    best_score = float("inf")
    span = ub - lb

    init_u = np.random.uniform(0.0, 1.0, (PopSize, dim))
    best_pos = np.clip(lb + np.clip(init_u[0], 0.0, 1.0) * span, lb, ub).copy()
    hist_u = []
    hist_y = []

    if verbose:
        print('TPE is optimizing  "' + objf.__name__ + '"')

    timer_start = time.time()
    s.startTime = time.strftime("%Y-%m-%d-%H-%M-%S")

    for iteration in range(iters):
        if iteration == 0 or len(hist_y) < n_startup:
            if iteration == 0:
                batch_u = init_u
            else:
                batch_u = np.random.uniform(0.0, 1.0, (PopSize, dim))
        else:
            obs_u = np.asarray(hist_u, dtype=float)
            obs_y = np.asarray(hist_y, dtype=float)
            n = obs_y.size
            order = np.argsort(obs_y)
            n_good = min(n - 1, max(2, int(gamma_quantile * n)))
            good_u = obs_u[order[:n_good]]
            bad_u = obs_u[order[n_good:]]

            bw_l = _compute_bandwidths(good_u, bw_floor, bw_ceil)
            bw_g = _compute_bandwidths(bad_u, bw_floor, bw_ceil)

            candidates_u = np.empty((n_candidates, dim), dtype=float)
            n_good_actual = good_u.shape[0]
            for d in range(dim):
                use_prior = (
                    np.random.uniform(0.0, 1.0, n_candidates) < prior_weight
                )
                comp_idx = np.random.randint(
                    0, n_good_actual, size=n_candidates
                )
                samples = good_u[comp_idx, d] + np.random.normal(
                    0.0, bw_l[d], size=n_candidates
                )
                prior_samples = np.random.uniform(0.0, 1.0, size=n_candidates)
                samples[use_prior] = prior_samples[use_prior]
                candidates_u[:, d] = np.clip(samples, 0.0, 1.0)

            scores = _log_parzen_density(
                candidates_u, good_u, bw_l, prior_weight
            ) - _log_parzen_density(candidates_u, bad_u, bw_g, prior_weight)
            top_idx = np.argsort(scores)[::-1][:PopSize]
            batch_u = candidates_u[top_idx]

        batch_x = np.clip(lb + np.clip(batch_u, 0.0, 1.0) * span, lb, ub)

        for i in range(PopSize):
            fitness = float(objf(batch_x[i]))
            if np.isfinite(fitness):
                hist_u.append(batch_u[i].copy())
                hist_y.append(fitness)
                if fitness < best_score:
                    best_score = fitness
                    best_pos = batch_x[i].copy()

        if len(hist_y) > max_history:
            n_best = max_history // 2
            n_recent = max_history - n_best
            best_idx = np.argsort(np.asarray(hist_y, dtype=float))[:n_best]
            recent_idx = np.arange(len(hist_y) - n_recent, len(hist_y))
            keep_idx = np.sort(np.unique(np.concatenate((best_idx, recent_idx))))
            hist_u = [hist_u[idx] for idx in keep_idx]
            hist_y = [hist_y[idx] for idx in keep_idx]

        convergence[iteration] = best_score
        if verbose:
            print(
                ["At iteration " + str(iteration + 1)
                 + " the best fitness is " + str(best_score)]
            )

    timer_end = time.time()
    s.endTime = time.strftime("%Y-%m-%d-%H-%M-%S")
    s.executionTime = timer_end - timer_start
    s.convergence = convergence
    s.optimizer = "TPE"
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
