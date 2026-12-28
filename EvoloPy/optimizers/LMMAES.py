"""Limited-Memory Matrix Adaptation Evolution Strategy (LM-MA-ES).

Reference:
    I. Loshchilov, T. Glasmachers & H.-G. Beyer (2019), "Large Scale
    Black-Box Optimization by Limited-Memory Matrix Adaptation", IEEE
    Transactions on Evolutionary Computation 23(2):353-358.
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


def LMMAES(objf, lb, ub, dim, PopSize, iters, verbose=True):
    if dim < 1 or PopSize < 1 or iters < 1:
        raise ValueError("dim, PopSize, and iters must be positive")

    lb = _as_bounds(lb, dim, "lb")
    ub = _as_bounds(ub, dim, "ub")
    if np.any(lb > ub):
        raise ValueError("lb must be less than or equal to ub")

    # Algorithm-specific hyperparameters
    lam = int(PopSize)
    mu = max(1, lam // 2)
    d = float(dim)
    raw_w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1, dtype=float))
    weights = raw_w / np.sum(raw_w)
    mu_eff = 1.0 / float(np.sum(weights ** 2))
    m = max(1, 4 + int(math.floor(3.0 * math.log(max(1, dim)))))
    c_sigma = (mu_eff + 2.0) / (d + mu_eff + 5.0)
    c_d = np.array(
        [
            min(0.5, 1.0 / ((1.5 ** j) * max(d, float(lam), 2.0)))
            for j in range(m)
        ],
        dtype=float,
    )
    c_c = np.array(
        [float(lam) / ((4.0 ** j) * d + float(lam)) for j in range(m)],
        dtype=float,
    )
    sigma = 0.3
    sigma_min = 1e-12
    sigma_max = 0.5
    max_norm = 2.5 * math.sqrt(d)
    max_sample_norm = 3.0 * math.sqrt(d)

    s = solution()
    convergence = np.zeros(iters, dtype=float)
    best_score = float("inf")

    span = ub - lb
    mean = np.random.uniform(0.2, 0.8, dim)
    best_pos = np.clip(lb + mean * span, lb, ub).copy()
    p_sigma = np.zeros(dim, dtype=float)
    M = np.zeros((m, dim), dtype=float)
    t_step = 0

    if verbose:
        print('LMMAES is optimizing  "' + objf.__name__ + '"')

    timer_start = time.time()
    s.startTime = time.strftime("%Y-%m-%d-%H-%M-%S")

    for iteration in range(iters):
        Z = np.random.standard_normal((lam, dim))
        D_samples = Z.copy()
        for j in range(min(t_step, m)):
            proj = D_samples @ M[j]
            D_samples = (1.0 - c_d[j]) * D_samples + c_d[j] * np.outer(proj, M[j])

        sample_norms = np.linalg.norm(D_samples, axis=1)
        excess = sample_norms > max_sample_norm
        if np.any(excess):
            D_samples[excess] *= (
                max_sample_norm / sample_norms[excess]
            )[:, np.newaxis]

        U_raw = mean + sigma * D_samples
        U_clipped = np.clip(U_raw, 0.0, 1.0)
        X = np.clip(lb + U_clipped * span, lb, ub)

        fitness = np.empty(lam, dtype=float)
        for i in range(lam):
            val = float(objf(X[i]))
            fitness[i] = val
            if np.isfinite(val) and val < best_score:
                best_score = val
                best_pos = X[i].copy()

        finite_idx = np.where(np.isfinite(fitness))[0]
        if finite_idx.size > 0:
            order = finite_idx[np.argsort(fitness[finite_idx])]
            k = min(mu, order.size)
            sel = order[:k]
            if k == mu:
                w = weights
                mu_eff_cur = mu_eff
            else:
                w = weights[:k] / np.sum(weights[:k])
                mu_eff_cur = 1.0 / float(np.sum(w ** 2))

            mean_old = mean.copy()
            mean = np.clip(
                np.sum(w[:, np.newaxis] * U_clipped[sel], axis=0), 0.0, 1.0
            )
            sel_raw = U_raw[sel]
            clip_ratio = float(np.mean((sel_raw < 0.0) | (sel_raw > 1.0)))
            if clip_ratio > 0.15:
                raw_step = sel_raw - mean_old
                real_step = U_clipped[sel] - mean_old
                nonzero = np.abs(raw_step) > 1e-12
                safe_denom = np.where(nonzero, raw_step, 1.0)
                step_ratio = np.where(nonzero, real_step / safe_denom, 1.0)
                step_ratio = np.clip(step_ratio, 0.0, 1.0)
                z_w = np.sum(w[:, np.newaxis] * (Z[sel] * step_ratio), axis=0)
            else:
                z_w = np.sum(w[:, np.newaxis] * Z[sel], axis=0)
            p_sigma = (
                (1.0 - c_sigma) * p_sigma
                + math.sqrt(mu_eff_cur * c_sigma * (2.0 - c_sigma)) * z_w
            )

            for j in range(m):
                M[j] = (
                    (1.0 - c_c[j]) * M[j]
                    + math.sqrt(mu_eff_cur * c_c[j] * (2.0 - c_c[j])) * z_w
                )
                norm_j = float(np.linalg.norm(M[j]))
                if norm_j > max_norm:
                    M[j] *= max_norm / norm_j

            if not np.all(np.isfinite(M)) or not np.all(np.isfinite(p_sigma)):
                M = np.zeros((m, dim), dtype=float)
                p_sigma = np.zeros(dim, dtype=float)

            exp_arg = float(
                np.clip(
                    (c_sigma / 2.0) * (float(np.dot(p_sigma, p_sigma)) / d - 1.0),
                    -0.5,
                    0.5,
                )
            )
            if clip_ratio > 0.25 and exp_arg > 0.0:
                exp_arg = 0.0
            sigma = float(np.clip(sigma * math.exp(exp_arg), sigma_min, sigma_max))
            t_step += 1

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
    s.optimizer = "LMMAES"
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
