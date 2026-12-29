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

    proj = np.empty(lam, dtype=float)
    tmp_outer = np.empty((lam, dim), dtype=float)
    D_samples = np.empty((lam, dim), dtype=float)
    U_raw = np.empty((lam, dim), dtype=float)
    U_clipped = np.empty((lam, dim), dtype=float)
    X = np.empty((lam, dim), dtype=float)
    fitness = np.empty(lam, dtype=float)
    one_minus_cd = 1.0 - c_d
    one_minus_cc = (1.0 - c_c)[:, None]
    sqrt_cc = np.sqrt(c_c * (2.0 - c_c))[:, None]
    one_minus_cs = 1.0 - c_sigma
    sqrt_cs = math.sqrt(c_sigma * (2.0 - c_sigma))

    if verbose:
        print('LMMAES is optimizing  "' + objf.__name__ + '"')

    timer_start = time.time()
    s.startTime = time.strftime("%Y-%m-%d-%H-%M-%S")

    for iteration in range(iters):
        Z = np.random.standard_normal((lam, dim))
        np.copyto(D_samples, Z)
        for j in range(min(t_step, m)):
            mj = M[j]
            np.dot(D_samples, mj, out=proj)
            D_samples *= one_minus_cd[j]
            proj *= c_d[j]
            np.multiply.outer(proj, mj, out=tmp_outer)
            D_samples += tmp_outer

        sample_norms = np.sqrt(np.einsum("ij,ij->i", D_samples, D_samples))
        excess = sample_norms > max_sample_norm
        if np.any(excess):
            D_samples[excess] *= (
                max_sample_norm / sample_norms[excess]
            )[:, np.newaxis]

        np.multiply(D_samples, sigma, out=U_raw)
        U_raw += mean
        np.clip(U_raw, 0.0, 1.0, out=U_clipped)
        np.multiply(U_clipped, span, out=X)
        X += lb
        np.clip(X, lb, ub, out=X)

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

            mean_old = mean
            u_sel = U_clipped[sel]
            mean = np.clip(w @ u_sel, 0.0, 1.0)
            sel_raw = U_raw[sel]
            clip_ratio = float(np.mean((sel_raw < 0.0) | (sel_raw > 1.0)))
            if clip_ratio > 0.15:
                raw_step = sel_raw - mean_old
                real_step = u_sel - mean_old
                nonzero = np.abs(raw_step) > 1e-12
                safe_denom = np.where(nonzero, raw_step, 1.0)
                step_ratio = np.where(nonzero, real_step / safe_denom, 1.0)
                np.clip(step_ratio, 0.0, 1.0, out=step_ratio)
                z_w = w @ (Z[sel] * step_ratio)
            else:
                z_w = w @ Z[sel]
            sqrt_mu_eff = math.sqrt(mu_eff_cur)
            p_sigma = (
                one_minus_cs * p_sigma
                + (sqrt_mu_eff * sqrt_cs) * z_w
            )

            M *= one_minus_cc
            M += (sqrt_mu_eff * sqrt_cc) * z_w
            norms = np.sqrt(np.einsum("ij,ij->i", M, M))
            over = norms > max_norm
            if np.any(over):
                M[over] *= (max_norm / norms[over])[:, None]

            if not np.all(np.isfinite(M)) or not np.all(np.isfinite(p_sigma)):
                M.fill(0.0)
                p_sigma.fill(0.0)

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
