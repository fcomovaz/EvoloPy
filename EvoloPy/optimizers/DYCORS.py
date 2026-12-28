"""Dynamic Coordinate Search using Response Surface Models (DYCORS).

Reference:
    R. G. Regis & C. A. Shoemaker (2013), "Combining Radial Basis Function
    Surrogates and Dynamic Coordinate Search in High-Dimensional Expensive
    Black-Box Optimization", Engineering Optimization 45(5):529-555.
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


def _latin_hypercube(n, dim):
    points = np.empty((n, dim), dtype=float)
    for j in range(dim):
        perm = np.random.permutation(n)
        points[:, j] = (perm + np.random.uniform(0.0, 1.0, n)) / float(n)
    return np.clip(points, 0.0, 1.0)


def _pairwise_distances(a, b):
    a_sq = np.sum(a * a, axis=1, keepdims=True)
    b_sq = np.sum(b * b, axis=1, keepdims=True).T
    dist_sq = np.maximum(a_sq + b_sq - 2.0 * (a @ b.T), 0.0)
    return np.sqrt(dist_sq)


def _select_surrogate_subset(hist_u, hist_y, max_surrogate):
    n = hist_y.size
    if n <= max_surrogate:
        return hist_u, hist_y
    half = max_surrogate // 2
    best_idx = np.argsort(hist_y)[:half]
    recent_idx = np.arange(n - (max_surrogate - half), n)
    keep = np.unique(np.concatenate([best_idx, recent_idx]))
    if keep.size < max_surrogate:
        order = np.argsort(hist_y)
        mask = np.ones(n, dtype=bool)
        mask[keep] = False
        extra = order[mask[order]][: max_surrogate - keep.size]
        keep = np.unique(np.concatenate([keep, extra]))
    keep.sort()
    return hist_u[keep], hist_y[keep]


def _fit_cubic_rbf(u_fit, y_fit):
    n, d = u_fit.shape
    if n < d + 1 or d < 1:
        return None
    y_arr = np.asarray(y_fit, dtype=float)
    if y_arr.size != n or not np.all(np.isfinite(y_arr)):
        return None

    y_min = float(np.min(y_arr))
    y_max = float(np.max(y_arr))
    med_y = float(np.median(y_arr))
    y_spread = med_y - y_min
    if np.isfinite(y_spread) and y_max > med_y + 10.0 * (y_spread + 1e-12):
        y_proc = np.minimum(y_arr, med_y)
    else:
        y_proc = y_arr

    y_mean = float(np.mean(y_proc))
    y_scale = max(float(np.std(y_proc)), 1e-12)
    y_std = (y_proc - y_mean) / y_scale
    if not np.all(np.isfinite(y_std)):
        return None

    dist_mat = _pairwise_distances(u_fit, u_fit)
    phi = dist_mat ** 3
    p_mat = np.hstack([np.ones((n, 1), dtype=float), u_fit])
    m = d + 1

    a_mat = np.zeros((n + m, n + m), dtype=float)
    a_mat[:n, n:] = p_mat
    a_mat[n:, :n] = p_mat.T
    rhs = np.zeros(n + m, dtype=float)
    rhs[:n] = y_std

    eye_n = np.eye(n, dtype=float)
    coeffs = None
    for reg in (1e-6, 1e-4, 1e-2):
        a_mat[:n, :n] = phi + reg * eye_n
        try:
            cand = np.linalg.solve(a_mat, rhs)
            if np.all(np.isfinite(cand)):
                coeffs = cand
                break
        except np.linalg.LinAlgError:
            continue

    if coeffs is None:
        a_mat[:n, :n] = phi + 1e-2 * eye_n
        try:
            cand = np.linalg.lstsq(a_mat, rhs, rcond=None)[0]
            if np.all(np.isfinite(cand)):
                coeffs = cand
        except np.linalg.LinAlgError:
            return None

    return coeffs


def _generate_candidates(u_best_active, n_cand, p_perturb, sigma_step):
    d_active = u_best_active.size
    cand = np.tile(u_best_active, (n_cand, 1))
    if d_active == 1:
        mask = np.ones((n_cand, 1), dtype=bool)
    else:
        mask = np.random.random((n_cand, d_active)) < p_perturb
        empty_rows = ~np.any(mask, axis=1)
        if np.any(empty_rows):
            empty_idx = np.where(empty_rows)[0]
            forced_cols = np.random.randint(0, d_active, size=empty_idx.size)
            mask[empty_idx, forced_cols] = True

    sigmas = np.full((n_cand, 1), sigma_step, dtype=float)
    n_wide = max(1, n_cand // 10)
    sigmas[:n_wide, 0] = min(0.4, 2.0 * sigma_step)

    noise = np.random.standard_normal((n_cand, d_active)) * sigmas
    cand[mask] = cand[mask] + noise[mask]
    return np.clip(cand, 0.0, 1.0)


def DYCORS(objf, lb, ub, dim, PopSize, iters, verbose=True):
    if dim < 1 or PopSize < 1 or iters < 1:
        raise ValueError("dim, PopSize, and iters must be positive")

    lb = _as_bounds(lb, dim, "lb")
    ub = _as_bounds(ub, dim, "ub")
    if np.any(lb > ub):
        raise ValueError("lb must be less than or equal to ub")

    # Algorithm-specific hyperparameters (Regis & Shoemaker 2013)
    max_surrogate = 200
    weight_cycle = (0.3, 0.5, 0.8, 0.95)
    sigma_init = 0.2
    sigma_min = 0.005
    sigma_max = 0.2
    fail_tol = max(5, dim)
    succ_tol = 3
    n_weights = len(weight_cycle)
    n_cand = min(300, max(60, PopSize * 8))

    s = solution()
    convergence = np.zeros(iters, dtype=float)
    best_score = float("inf")

    span = ub - lb
    active = span > 0.0
    active_idx = np.where(active)[0]
    d_active = int(active_idx.size)
    min_init = max(d_active + 1, PopSize) if d_active > 0 else max(dim + 1, PopSize)

    # Start from a clipped, in-bounds candidate. This keeps bestIndividual
    # valid even if every objective evaluation returns inf or nan.
    u_best = np.random.uniform(0.0, 1.0, dim)
    u_best[~active] = 0.0
    best_pos = np.clip(lb + u_best * span, lb, ub).copy()

    hist_u = np.empty((0, dim), dtype=float)
    hist_y = np.empty(0, dtype=float)

    sigma_step = sigma_init
    succ_count = 0
    fail_count = 0
    weight_idx = 0
    log_denom = math.log(iters + 1.0)

    if verbose:
        print('DYCORS is optimizing  "' + objf.__name__ + '"')

    timer_start = time.time()
    s.startTime = time.strftime("%Y-%m-%d-%H-%M-%S")

    for iteration in range(iters):
        use_surrogate_step = hist_y.size >= min_init and d_active > 0

        if not use_surrogate_step:
            batch_u = _latin_hypercube(PopSize, dim)
            batch_u[:, ~active] = 0.0
        else:
            p_min = min(1.0, 1.0 / float(d_active))
            if log_denom > 0.0:
                ratio = 1.0 - math.log(iteration + 1.0) / log_denom
            else:
                ratio = 1.0
            p_perturb = max(
                p_min, min(1.0, (20.0 / float(d_active)) * ratio)
            )

            u_fit_act = hist_u[:, active_idx]
            u_best_act = u_best[active_idx]
            cand_act = _generate_candidates(
                u_best_act, n_cand, p_perturb, sigma_step
            )
            coeffs = _fit_cubic_rbf(u_fit_act, hist_y)

            batch_act = None
            if coeffs is not None:
                n_fit = u_fit_act.shape[0]
                d_cand = _pairwise_distances(cand_act, u_fit_act)
                phi_cand = d_cand ** 3
                p_cand = np.hstack(
                    [np.ones((n_cand, 1), dtype=float), cand_act]
                )
                pred = phi_cand @ coeffs[:n_fit] + p_cand @ coeffs[n_fit:]

                if np.all(np.isfinite(pred)):
                    min_dist = np.min(d_cand, axis=1)
                    pred_min = float(np.min(pred))
                    pred_max = float(np.max(pred))
                    s_r = (pred - pred_min) / max(pred_max - pred_min, 1e-12)

                    available = np.ones(n_cand, dtype=bool)
                    n_select = min(PopSize, n_cand)
                    selected = np.empty(n_select, dtype=int)

                    for k in range(n_select):
                        avail_dist = min_dist[available]
                        d_min = float(np.min(avail_dist))
                        d_max = float(np.max(avail_dist))
                        s_d = (d_max - min_dist) / max(d_max - d_min, 1e-12)

                        w_r = weight_cycle[weight_idx % n_weights]
                        weight_idx += 1

                        merit = w_r * s_r + (1.0 - w_r) * s_d
                        merit[~available] = float("inf")
                        pick = int(np.argmin(merit))

                        selected[k] = pick
                        available[pick] = False

                        diff = cand_act - cand_act[pick]
                        dist_to_pick = np.sqrt(np.sum(diff * diff, axis=1))
                        min_dist = np.minimum(min_dist, dist_to_pick)

                    batch_act = cand_act[selected]
                    if PopSize > n_select:
                        extra = _generate_candidates(
                            u_best_act,
                            PopSize - n_select,
                            p_perturb,
                            sigma_step,
                        )
                        batch_act = np.vstack([batch_act, extra])

            if batch_act is None:
                batch_act = (
                    cand_act[:PopSize]
                    if n_cand >= PopSize
                    else _generate_candidates(
                        u_best_act, PopSize, p_perturb, sigma_step
                    )
                )

            batch_u = np.zeros((PopSize, dim), dtype=float)
            batch_u[:, active_idx] = batch_act

        batch_x = np.clip(lb + batch_u * span, lb, ub)
        improved = False
        new_u = []
        new_y = []

        for i in range(PopSize):
            fit = float(objf(batch_x[i]))
            if np.isfinite(fit):
                new_u.append(batch_u[i])
                new_y.append(fit)
                if fit < best_score:
                    best_score = fit
                    best_pos = batch_x[i].copy()
                    u_best = batch_u[i].copy()
                    improved = True

        if new_y:
            add_u = np.asarray(new_u, dtype=float)
            add_y = np.asarray(new_y, dtype=float)
            if hist_y.size == 0:
                hist_u = add_u
                hist_y = add_y
            else:
                hist_u = np.vstack([hist_u, add_u])
                hist_y = np.concatenate([hist_y, add_y])
            if hist_y.size > max_surrogate:
                hist_u, hist_y = _select_surrogate_subset(
                    hist_u, hist_y, max_surrogate
                )

        if use_surrogate_step:
            if improved:
                succ_count += 1
                fail_count = 0
                if succ_count >= succ_tol:
                    sigma_step = min(sigma_max, sigma_step * 2.0)
                    succ_count = 0
            else:
                fail_count += 1
                succ_count = 0
                if fail_count >= fail_tol:
                    sigma_step = max(sigma_min, sigma_step * 0.5)
                    fail_count = 0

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
    s.optimizer = "DYCORS"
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
