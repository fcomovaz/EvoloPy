"""Policy Gradients with Parameter-based Exploration (PGPE) with ClipUp.

References:
    F. Sehnke, C. Osendorfer, T. Ruckstiess, A. Graves, J. Peters, and
    J. Schmidhuber (2010), "Parameter-exploring policy gradients", Neural
    Networks 23(4):551-559.
    N. E. Toklu, P. Liskowski, and R. K. Srivastava (2020), "ClipUp: A Simple
    and Powerful Optimizer for Distribution-Based Policy Evolution", Parallel
    Problem Solving from Nature - PPSN XVI, pp. 515-527.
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


def PGPE(objf, lb, ub, dim, PopSize, iters, verbose=True):
    if dim < 1 or PopSize < 1 or iters < 1:
        raise ValueError("dim, PopSize, and iters must be positive")

    lb = _as_bounds(lb, dim, "lb")
    ub = _as_bounds(ub, dim, "ub")
    if np.any(lb > ub):
        raise ValueError("lb must be less than or equal to ub")

    # Algorithm-specific hyperparameters (PGPE + ClipUp)
    init_sigma = 0.25
    sigma_min = 1e-4
    sigma_max = 0.5
    center_lr = 0.15
    stdev_lr = 0.1
    stdev_max_change = 0.2
    momentum = 0.9
    max_speed = 2.0 * center_lr

    s = solution()
    convergence = np.zeros(iters, dtype=float)
    best_score = float("inf")

    span = ub - lb
    mu = np.random.uniform(0.2, 0.8, dim)
    sigma = np.full(dim, init_sigma, dtype=float)
    velocity = np.zeros(dim, dtype=float)
    # Start from a clipped, in-bounds candidate. This keeps bestIndividual
    # valid even if every objective evaluation returns inf or nan.
    best_pos = np.clip(lb + mu * span, lb, ub).copy()

    n_pairs = PopSize // 2
    U = np.empty((PopSize, dim), dtype=float)
    X = np.empty((PopSize, dim), dtype=float)
    fitness = np.empty(PopSize, dtype=float)
    rank_full = (
        np.zeros(1, dtype=float)
        if PopSize == 1
        else np.linspace(0.5, -0.5, PopSize)
    )

    if verbose:
        print('PGPE is optimizing  "' + objf.__name__ + '"')

    timer_start = time.time()
    s.startTime = time.strftime("%Y-%m-%d-%H-%M-%S")

    for t in range(iters):
        if n_pairs > 0:
            eps = sigma * np.random.standard_normal((n_pairs, dim))
            np.add(mu, eps, out=U[:n_pairs])
            np.subtract(mu, eps, out=U[n_pairs:2 * n_pairs])
            if PopSize % 2 == 1:
                U[2 * n_pairs] = mu
            np.clip(U, 0.0, 1.0, out=U)
        else:
            U[0] = mu

        np.multiply(U, span, out=X)
        X += lb
        np.clip(X, lb, ub, out=X)

        for i in range(PopSize):
            fit = float(objf(X[i]))
            fitness[i] = fit
            if np.isfinite(fit) and fit < best_score:
                best_score = fit
                best_pos = X[i].copy()

        # Centered rank-based fitness shaping (lower objective -> higher rank)
        if n_pairs > 0:
            finite_mask = np.isfinite(fitness)
            if np.all(finite_mask):
                r_vec = np.empty(PopSize, dtype=float)
                r_vec[np.argsort(fitness)] = rank_full
                r_pos_v = r_vec[:n_pairs]
                r_neg_v = r_vec[n_pairs:2 * n_pairs]
                eps_v = eps
                n_valid = n_pairs
            else:
                r_vec = np.full(PopSize, np.nan, dtype=float)
                finite_idx = np.where(finite_mask)[0]
                n_fin = finite_idx.size
                if n_fin == 1:
                    r_vec[finite_idx[0]] = 0.0
                elif n_fin > 1:
                    order = finite_idx[np.argsort(fitness[finite_idx])]
                    r_vec[order] = np.linspace(0.5, -0.5, n_fin)

                r_pos = r_vec[:n_pairs]
                r_neg = r_vec[n_pairs:2 * n_pairs]
                valid = np.isfinite(r_pos) & np.isfinite(r_neg)
                n_valid = int(np.sum(valid))
                if n_valid > 0:
                    r_pos_v = r_pos[valid]
                    r_neg_v = r_neg[valid]
                    eps_v = eps[valid]

            if n_valid > 0:
                r_t = r_pos_v - r_neg_v
                grad_mu = (0.5 / n_valid) * (r_t @ eps_v)

                r_s = 0.5 * (r_pos_v + r_neg_v)
                r_s_centered = r_s - float(np.mean(r_s))
                safe_sigma = np.maximum(sigma, sigma_min)
                grad_sigma = (r_s_centered @ (eps_v * eps_v)) / (
                    n_valid * safe_sigma
                )

                # ClipUp update for distribution center mu
                g_norm = math.sqrt(float(np.dot(grad_mu, grad_mu)))
                if np.isfinite(g_norm) and g_norm > 1e-12:
                    step = center_lr * (grad_mu / g_norm)
                    velocity = momentum * velocity + step
                    v_norm = math.sqrt(float(np.dot(velocity, velocity)))
                    if v_norm > max_speed:
                        velocity = velocity * (max_speed / v_norm)
                    mu = np.clip(mu + velocity, 0.0, 1.0)

                # Clipped relative update for exploration std sigma
                if np.all(np.isfinite(grad_sigma)):
                    rel = np.clip(
                        stdev_lr * grad_sigma / safe_sigma,
                        -stdev_max_change,
                        stdev_max_change,
                    )
                    sigma = np.clip(sigma * (1.0 + rel), sigma_min, sigma_max)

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
    s.optimizer = "PGPE"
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
