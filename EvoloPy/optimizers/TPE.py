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


def _log_parzen_density(
    candidates,
    centers,
    bandwidths,
    prior_weight,
    buf=None,
    row_max_k=None,
    m_buf=None,
    tmp_sum=None,
    out=None,
    cand_T=None,
):
    n_candidates, dim = candidates.shape
    n_centers = centers.shape[0]
    if out is None or out.shape[0] != n_candidates:
        log_density = np.zeros(n_candidates, dtype=float)
    else:
        out.fill(0.0)
        log_density = out

    log_prior_term = np.float32(math.log(prior_weight))
    log_kernel_weight = math.log((1.0 - prior_weight) / n_centers)
    log_sqrt_2pi = 0.5 * math.log(2.0 * math.pi)
    clamp_lo = np.float32(-40.0)

    inv_neg2bw2 = (-0.5 / (bandwidths * bandwidths)).astype(np.float32)
    log_const = (
        (log_kernel_weight - log_sqrt_2pi) - np.log(bandwidths)
    ).astype(np.float32)

    if cand_T is None:
        cand_T = np.ascontiguousarray(candidates.T, dtype=np.float32)
    cent_T = np.ascontiguousarray(centers.T, dtype=np.float32)

    if (
        buf is None
        or buf.shape != (n_candidates, n_centers)
        or buf.dtype != np.float32
    ):
        buf = np.empty((n_candidates, n_centers), dtype=np.float32)
    if (
        row_max_k is None
        or row_max_k.shape[0] != n_candidates
        or row_max_k.dtype != np.float32
    ):
        row_max_k = np.empty(n_candidates, dtype=np.float32)
    if (
        m_buf is None
        or m_buf.shape[0] != n_candidates
        or m_buf.dtype != np.float32
    ):
        m_buf = np.empty(n_candidates, dtype=np.float32)
    if (
        tmp_sum is None
        or tmp_sum.shape[0] != n_candidates
        or tmp_sum.dtype != np.float32
    ):
        tmp_sum = np.empty(n_candidates, dtype=np.float32)

    for d in range(dim):
        np.subtract(cand_T[d][:, None], cent_T[d][None, :], out=buf)
        np.multiply(buf, buf, out=buf)
        np.multiply(buf, inv_neg2bw2[d], out=buf)
        np.maximum.reduce(buf, axis=1, out=row_max_k)
        c_d = log_const[d]
        np.add(row_max_k, c_d, out=row_max_k)
        np.maximum(row_max_k, log_prior_term, out=m_buf)
        np.subtract(c_d, m_buf, out=row_max_k)
        np.add(buf, row_max_k[:, None], out=buf)
        np.maximum(buf, clamp_lo, out=buf)
        np.exp(buf, out=buf)
        np.add.reduce(buf, axis=1, out=tmp_sum)
        np.subtract(log_prior_term, m_buf, out=row_max_k)
        np.exp(row_max_k, out=row_max_k)
        np.add(tmp_sum, row_max_k, out=tmp_sum)
        np.log(tmp_sum, out=tmp_sum)
        log_density += m_buf
        log_density += tmp_sum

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

    buf_cap = max_history + PopSize
    hist_u = np.empty((buf_cap, dim), dtype=float)
    hist_y = np.empty(buf_cap, dtype=float)
    n_hist = 0

    dim_arange = np.arange(dim)
    row_max_k = np.empty(n_candidates, dtype=np.float32)
    m_buf = np.empty(n_candidates, dtype=np.float32)
    tmp_sum = np.empty(n_candidates, dtype=np.float32)
    log_l = np.empty(n_candidates, dtype=float)
    log_g = np.empty(n_candidates, dtype=float)
    parzen_buf_l = None
    parzen_buf_g = None

    if verbose:
        print('TPE is optimizing  "' + objf.__name__ + '"')

    timer_start = time.time()
    s.startTime = time.strftime("%Y-%m-%d-%H-%M-%S")

    for iteration in range(iters):
        if iteration == 0 or n_hist < n_startup:
            if iteration == 0:
                batch_u = init_u
            else:
                batch_u = np.random.uniform(0.0, 1.0, (PopSize, dim))
        else:
            obs_u = hist_u[:n_hist]
            obs_y = hist_y[:n_hist]
            n = n_hist
            n_good = min(n - 1, max(2, int(gamma_quantile * n)))
            part = np.argpartition(obs_y, n_good)
            good_u = obs_u[part[:n_good]]
            bad_u = obs_u[part[n_good:]]

            bw_l = _compute_bandwidths(good_u, bw_floor, bw_ceil)
            bw_g = _compute_bandwidths(bad_u, bw_floor, bw_ceil)

            n_good_actual = good_u.shape[0]
            n_bad_actual = bad_u.shape[0]
            comp_idx = np.random.randint(
                0, n_good_actual, size=(n_candidates, dim)
            )
            candidates_u = good_u[comp_idx, dim_arange]
            candidates_u += np.random.standard_normal(
                (n_candidates, dim)
            ) * bw_l
            use_prior = np.random.random((n_candidates, dim)) < prior_weight
            n_prior = int(np.count_nonzero(use_prior))
            if n_prior > 0:
                candidates_u[use_prior] = np.random.random(n_prior)
            np.clip(candidates_u, 0.0, 1.0, out=candidates_u)

            if (
                parzen_buf_l is None
                or parzen_buf_l.shape != (n_candidates, n_good_actual)
            ):
                parzen_buf_l = np.empty(
                    (n_candidates, n_good_actual), dtype=np.float32
                )
            if (
                parzen_buf_g is None
                or parzen_buf_g.shape != (n_candidates, n_bad_actual)
            ):
                parzen_buf_g = np.empty(
                    (n_candidates, n_bad_actual), dtype=np.float32
                )

            cand_T = np.ascontiguousarray(candidates_u.T, dtype=np.float32)
            _log_parzen_density(
                candidates_u,
                good_u,
                bw_l,
                prior_weight,
                buf=parzen_buf_l,
                row_max_k=row_max_k,
                m_buf=m_buf,
                tmp_sum=tmp_sum,
                out=log_l,
                cand_T=cand_T,
            )
            _log_parzen_density(
                candidates_u,
                bad_u,
                bw_g,
                prior_weight,
                buf=parzen_buf_g,
                row_max_k=row_max_k,
                m_buf=m_buf,
                tmp_sum=tmp_sum,
                out=log_g,
                cand_T=cand_T,
            )
            scores = log_l
            scores -= log_g
            if n_candidates > PopSize:
                top_idx = np.argpartition(scores, -PopSize)[-PopSize:]
            else:
                top_idx = np.arange(n_candidates)
            batch_u = candidates_u[top_idx]

        batch_x = np.clip(lb + np.clip(batch_u, 0.0, 1.0) * span, lb, ub)

        for i in range(PopSize):
            fitness = float(objf(batch_x[i]))
            if np.isfinite(fitness):
                if n_hist >= buf_cap:
                    y_view = hist_y[:n_hist]
                    n_best = max_history // 2
                    n_recent = max_history - n_best
                    best_idx = np.argpartition(y_view, n_best)[:n_best]
                    keep_mask = np.zeros(n_hist, dtype=bool)
                    keep_mask[best_idx] = True
                    keep_mask[n_hist - n_recent:] = True
                    keep_idx = np.flatnonzero(keep_mask)
                    new_n = keep_idx.size
                    hist_u[:new_n] = hist_u[keep_idx]
                    hist_y[:new_n] = hist_y[keep_idx]
                    n_hist = new_n
                hist_u[n_hist] = batch_u[i]
                hist_y[n_hist] = fitness
                n_hist += 1
                if fitness < best_score:
                    best_score = fitness
                    best_pos = batch_x[i].copy()

        if n_hist > max_history:
            y_view = hist_y[:n_hist]
            n_best = max_history // 2
            n_recent = max_history - n_best
            best_idx = np.argpartition(y_view, n_best)[:n_best]
            keep_mask = np.zeros(n_hist, dtype=bool)
            keep_mask[best_idx] = True
            keep_mask[n_hist - n_recent:] = True
            keep_idx = np.flatnonzero(keep_mask)
            new_n = keep_idx.size
            hist_u[:new_n] = hist_u[keep_idx]
            hist_y[:new_n] = hist_y[keep_idx]
            n_hist = new_n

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
