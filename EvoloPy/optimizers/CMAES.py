"""Covariance Matrix Adaptation Evolution Strategy (CMAES).

References:
    N. Hansen & A. Ostermeier (2001), "Completely Derandomized Self-Adaptation
    in Evolution Strategies", Evolutionary Computation 9(2):159-195.
    N. Hansen (2016), "The CMA Evolution Strategy: A Tutorial",
    arXiv:1604.00772.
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


def CMAES(objf, lb, ub, dim, PopSize, iters, verbose=True):
    if dim < 1 or PopSize < 1 or iters < 1:
        raise ValueError("dim, PopSize, and iters must be positive")

    lb = _as_bounds(lb, dim, "lb")
    ub = _as_bounds(ub, dim, "ub")
    if np.any(lb > ub):
        raise ValueError("lb must be less than or equal to ub")

    # Algorithm-specific hyperparameters (Hansen 2016 tutorial defaults)
    lam = PopSize
    mu = max(1, lam // 2)
    d = float(dim)

    raw_w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1, dtype=float))
    weights = raw_w / np.sum(raw_w)
    mu_eff = 1.0 / float(np.sum(weights ** 2))

    c_sigma = (mu_eff + 2.0) / (d + mu_eff + 5.0)
    d_sigma = (
        1.0
        + 2.0
        * max(0.0, math.sqrt(max(0.0, (mu_eff - 1.0) / (d + 1.0))) - 1.0)
        + c_sigma
    )
    chi_n = math.sqrt(d) * (1.0 - 1.0 / (4.0 * d) + 1.0 / (21.0 * d * d))
    c_c = (4.0 + mu_eff / d) / (d + 4.0 + 2.0 * mu_eff / d)
    c_1 = 2.0 / ((d + 1.3) ** 2 + mu_eff)
    c_mu = max(
        0.0,
        min(
            1.0 - c_1,
            2.0
            * (mu_eff - 2.0 + 1.0 / mu_eff)
            / ((d + 2.0) ** 2 + mu_eff),
        ),
    )

    sigma = 0.3
    sigma_min = 1e-12
    sigma_max = 10.0
    eigen_min = 1e-12
    eigen_max = 1e12
    eigen_eval_interval = max(1, int(1.0 / (c_1 + c_mu) / d / 10.0))

    s = solution()
    convergence = np.zeros(iters, dtype=float)
    best_score = float("inf")

    span = ub - lb
    mean = np.random.uniform(0.2, 0.8, dim)
    # Start from a clipped, in-bounds candidate. This keeps bestIndividual
    # valid even if every objective evaluation returns inf or nan.
    best_pos = np.clip(lb + mean * span, lb, ub).copy()

    eye_d = np.eye(dim, dtype=float)
    p_sigma = np.zeros(dim, dtype=float)
    p_c = np.zeros(dim, dtype=float)
    C = eye_d.copy()
    B = eye_d.copy()
    D = np.ones(dim, dtype=float)
    BD_T = B.T.copy()
    B_div_D = B.copy()
    last_eigen_iter = -eigen_eval_interval

    U_clipped = np.empty((lam, dim), dtype=float)
    X = np.empty((lam, dim), dtype=float)
    fitness = np.empty(lam, dtype=float)
    one_minus_cs = 1.0 - c_sigma
    sqrt_cs = math.sqrt(c_sigma * (2.0 - c_sigma))
    one_minus_cc = 1.0 - c_c
    sqrt_cc = math.sqrt(c_c * (2.0 - c_c))
    h_thresh = (1.4 + 2.0 / (d + 1.0)) * chi_n

    if verbose:
        print('CMAES is optimizing  "' + objf.__name__ + '"')

    timer_start = time.time()
    s.startTime = time.strftime("%Y-%m-%d-%H-%M-%S")

    for iteration in range(iters):
        Z = np.random.standard_normal((lam, dim))
        Y = Z @ BD_T
        np.multiply(Y, sigma, out=U_clipped)
        U_clipped += mean
        np.clip(U_clipped, 0.0, 1.0, out=U_clipped)
        np.multiply(U_clipped, span, out=X)
        X += lb
        np.clip(X, lb, ub, out=X)

        for i in range(lam):
            fit = float(objf(X[i]))
            fitness[i] = fit
            if np.isfinite(fit) and fit < best_score:
                best_score = fit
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
            step_sigma = max(sigma, sigma_min)
            y_w = (mean - mean_old) / step_sigma
            invsqrt_y_w = B_div_D @ (B.T @ y_w)

            sqrt_mu_eff = math.sqrt(mu_eff_cur)
            p_sigma = (
                one_minus_cs * p_sigma
                + (sqrt_cs * sqrt_mu_eff) * invsqrt_y_w
            )
            p_sigma_norm = math.sqrt(float(np.dot(p_sigma, p_sigma)))
            denom_h = math.sqrt(
                max(1e-16, 1.0 - one_minus_cs ** (2 * (iteration + 1)))
            )
            h_sigma = 1.0 if (p_sigma_norm / denom_h) < h_thresh else 0.0
            p_c = (
                one_minus_cc * p_c
                + (h_sigma * sqrt_cc * sqrt_mu_eff) * y_w
            )
            delta_h = (1.0 - h_sigma) * c_c * (2.0 - c_c)

            Y_sel = (u_sel - mean_old) / step_sigma
            rank_mu = (Y_sel * w[:, np.newaxis]).T @ Y_sel
            C = (
                (1.0 - c_1 - c_mu + c_1 * delta_h) * C
                + c_1 * np.outer(p_c, p_c)
                + c_mu * rank_mu
            )

            exp_arg = (c_sigma / d_sigma) * (p_sigma_norm / chi_n - 1.0)
            if exp_arg > 1.0:
                exp_arg = 1.0
            elif exp_arg < -1.0:
                exp_arg = -1.0
            sigma_val = sigma * math.exp(exp_arg)
            if sigma_val < sigma_min:
                sigma = sigma_min
            elif sigma_val > sigma_max:
                sigma = sigma_max
            elif math.isfinite(sigma_val):
                sigma = sigma_val

            C = 0.5 * (C + C.T)
            if not np.all(np.isfinite(C)):
                C = eye_d.copy()
                B = eye_d.copy()
                D = np.ones(dim, dtype=float)
                BD_T = B.T.copy()
                B_div_D = B.copy()
                p_sigma = np.zeros(dim, dtype=float)
                p_c = np.zeros(dim, dtype=float)
                last_eigen_iter = iteration
            elif (iteration - last_eigen_iter) >= eigen_eval_interval:
                eigvals = None
                eigvecs = None
                for jitter in (0.0, 1e-6, 1e-4):
                    try:
                        C_try = C if jitter == 0.0 else C + jitter * eye_d
                        vals, vecs = np.linalg.eigh(C_try)
                        if np.all(np.isfinite(vals)) and np.all(
                            np.isfinite(vecs)
                        ):
                            eigvals = vals
                            eigvecs = vecs
                            break
                    except np.linalg.LinAlgError:
                        continue

                if eigvals is None:
                    C = eye_d.copy()
                    B = eye_d.copy()
                    D = np.ones(dim, dtype=float)
                    BD_T = B.T.copy()
                    B_div_D = B.copy()
                    p_sigma = np.zeros(dim, dtype=float)
                    p_c = np.zeros(dim, dtype=float)
                else:
                    raw_min = float(np.min(eigvals))
                    raw_max = float(np.max(eigvals))
                    if (
                        raw_min < eigen_min
                        or raw_max > eigen_max
                        or raw_min < raw_max * 1e-14
                    ):
                        eigvals = np.clip(eigvals, eigen_min, eigen_max)
                        eigvals = np.maximum(
                            eigvals, float(np.max(eigvals)) * 1e-14
                        )
                        B = eigvecs
                        C_raw = (B * eigvals) @ B.T
                        C = 0.5 * (C_raw + C_raw.T)
                    else:
                        B = eigvecs
                    D = np.sqrt(eigvals)
                    BD_T = (B * D).T
                    B_div_D = B / D
                last_eigen_iter = iteration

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
    s.optimizer = "CMAES"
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
