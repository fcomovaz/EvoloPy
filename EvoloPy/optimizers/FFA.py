# -*- coding: utf-8 -*-
"""Firefly Algorithm (FFA).

Reference:
    Xin-She Yang, "Nature-Inspired Metaheuristic Algorithms",
    Second Edition, Luniver Press, 2010.
    Xin-She Yang, "Firefly Algorithm for constrained optimization",
    Cambridge University, 2009.
"""

import time

import numpy as np

from EvoloPy.solution import solution


def _as_bounds(bound, dim, name):
    if np.isscalar(bound):
        values = np.full(dim, float(bound), dtype=float)
    else:
        values = np.asarray(bound, dtype=float).reshape(-1)
        if values.size == 1:
            values = np.full(dim, float(values.item()), dtype=float)
    if values.size != dim:
        raise ValueError(
            "{} must be a scalar or a sequence of length dim".format(name)
        )
    return values


def alpha_new(alpha, NGen):
    """Decay the randomization parameter alpha over NGen generations."""
    delta = 1.0 - (1e-4 / 0.9) ** (1.0 / NGen)
    return (1.0 - delta) * alpha


def FFA(objf, lb, ub, dim, PopSize, iters, verbose=True):
    dim = int(dim)
    n = int(PopSize)
    MaxGeneration = int(iters)
    if dim < 1 or n < 1 or MaxGeneration < 1:
        raise ValueError("dim, PopSize, and iters must be positive")

    lb = _as_bounds(lb, dim, "lb")
    ub = _as_bounds(ub, dim, "ub")
    if np.any(lb > ub):
        raise ValueError("lb must be less than or equal to ub")

    # FFA parameters
    alpha = 0.5  # Randomness 0--1 (highly random)
    betamin = 0.20  # Minimum attractiveness
    gamma = 1.0  # Absorption coefficient

    delta = 1.0 - (1e-4 / 0.9) ** (1.0 / MaxGeneration)
    one_minus_delta = 1.0 - delta
    span = ub - lb
    scale = np.abs(span)

    ns = np.random.uniform(0.0, 1.0, (n, dim)) * span + lb
    np.clip(ns, lb, ub, out=ns)

    zn = np.full(n, float("inf"), dtype=float)
    best_pos = ns[0].copy()
    best_score = float("inf")

    convergence = np.zeros(MaxGeneration, dtype=float)
    s = solution()

    if verbose:
        print('FFA is optimizing  "' + objf.__name__ + '"')

    timer_start = time.time()
    s.startTime = time.strftime("%Y-%m-%d-%H-%M-%S")

    for k in range(MaxGeneration):
        alpha *= one_minus_delta

        np.clip(ns, lb, ub, out=ns)
        for i in range(n):
            zn[i] = float(objf(ns[i]))

        # Rank fireflies by light intensity (treat NaN as +inf).
        sort_key = np.where(np.isnan(zn), np.inf, zn)
        index = np.argsort(sort_key)
        lightn = sort_key[index]
        ns = ns[index]

        if lightn[0] < best_score:
            best_score = float(lightn[0])
            best_pos = ns[0].copy()

        # Vectorized pairwise squared distances via Gram matrix.
        sq = np.einsum("ij,ij->i", ns, ns)
        r2 = np.maximum(0.0, sq[:, None] + sq[None, :] - 2.0 * (ns @ ns.T))
        mask = lightn[:, None] > lightn[None, :]
        beta = np.where(
            mask, (1.0 - betamin) * np.exp(-gamma * r2) + betamin, 0.0
        )

        # Exact closed-form convex weights matching sequential updates:
        # x <- (1 - b_j) * x + b_j * y_j + tmpf_j
        one_minus_b = 1.0 - beta
        suffix_prod = np.ones_like(beta)
        if n > 1:
            suffix_prod[:, :-1] = np.cumprod(one_minus_b[:, :0:-1], axis=1)[
                :, ::-1
            ]
        w_self = one_minus_b[:, 0] * suffix_prod[:, 0]
        weights = beta * suffix_prod
        noise_mag = np.sqrt(
            np.sum(np.where(mask, suffix_prod * suffix_prod, 0.0), axis=1)
        )
        noise = (
            (alpha * noise_mag)[:, None]
            * (np.random.random((n, dim)) - 0.5)
            * scale
        )
        ns = w_self[:, None] * ns + (weights @ ns) + noise

        convergence[k] = best_score

        if verbose:
            print(
                [
                    "At iteration "
                    + str(k)
                    + " the best fitness is "
                    + str(best_score)
                ]
            )

    timer_end = time.time()
    s.endTime = time.strftime("%Y-%m-%d-%H-%M-%S")
    s.executionTime = timer_end - timer_start
    s.convergence = convergence
    s.optimizer = "FFA"
    s.objfname = objf.__name__
    s.bestIndividual = best_pos.copy()
    s.best_score = float(best_score)
    s.best = s.best_score
    s.lb = lb.copy()
    s.ub = ub.copy()
    s.dim = dim
    s.popnum = n
    s.maxiers = MaxGeneration

    return s
