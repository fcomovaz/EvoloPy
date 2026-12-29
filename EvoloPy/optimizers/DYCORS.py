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
    u = np.random.random((n, dim))
    u += np.argsort(np.random.random((n, dim)), axis=0)
    u *= (1.0 / float(n))
    np.clip(u, 0.0, 1.0, out=u)
    return u


def _pairwise_distances(a, b):
    a_sq = np.einsum("ij,ij->i", a, a)[:, None]
    b_sq = np.einsum("ij,ij->i", b, b)[None, :]
    dist_sq = a @ b.T
    dist_sq *= -2.0
    dist_sq += a_sq
    dist_sq += b_sq
    np.maximum(dist_sq, 0.0, out=dist_sq)
    np.sqrt(dist_sq, out=dist_sq)
    return dist_sq


def _select_surrogate_indices(hist_y, max_surrogate):
    n = hist_y.size
    half = max_surrogate // 2
    keep_mask = np.zeros(n, dtype=bool)
    keep_mask[n - (max_surrogate - half):] = True
    best_idx = np.argpartition(hist_y, half)[:half]
    keep_mask[best_idx] = True
    missing = max_surrogate - int(np.count_nonzero(keep_mask))
    if missing > 0:
        order = np.argsort(hist_y)
        extra = order[~keep_mask[order]][:missing]
        keep_mask[extra] = True
    return np.flatnonzero(keep_mask)


def _block_solve_saddle(a_mat, rhs, bs=80):
    """Blocked Gaussian elimination avoiding OpenBLAS small-matrix thread cliff."""
    n_total = a_mat.shape[0]
    work = np.empty((n_total, n_total + 1), dtype=float)
    work[:, :n_total] = a_mat
    work[:, n_total] = rhs

    for k0 in range(0, n_total, bs):
        k1 = k0 + bs
        if k1 > n_total:
            k1 = n_total
        if k1 < n_total:
            work[k0:k1, k1:] = np.linalg.solve(
                work[k0:k1, k0:k1], work[k0:k1, k1:]
            )
            work[k1:, k1:] -= work[k1:, k0:k1] @ work[k0:k1, k1:]
        else:
            work[k0:k1, k1:] = np.linalg.solve(
                work[k0:k1, k0:k1], work[k0:k1, k1:]
            )

    last_start = ((n_total - 1) // bs) * bs
    for k0 in range(last_start - bs, -1, -bs):
        k1 = k0 + bs
        work[k0:k1, n_total] -= work[k0:k1, k1:n_total] @ work[k1:n_total, n_total]

    return work[:, n_total]


def _solve_system(a_mat, rhs, rhs_tol):
    if a_mat.shape[0] <= 96:
        return np.linalg.solve(a_mat, rhs)
    try:
        cand = _block_solve_saddle(a_mat, rhs, bs=80)
        if np.all(np.isfinite(cand)):
            res = a_mat @ cand - rhs
            if float(np.max(np.abs(res))) <= rhs_tol:
                return cand
    except np.linalg.LinAlgError:
        pass
    return np.linalg.solve(a_mat, rhs)


def _fit_cubic_rbf(u_fit, y_fit, phi=None):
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

    if phi is None:
        a_sq = np.einsum("ij,ij->i", u_fit, u_fit)
        dist_sq = u_fit @ u_fit.T
        dist_sq *= -2.0
        dist_sq += a_sq[:, None]
        dist_sq += a_sq[None, :]
        np.maximum(dist_sq, 0.0, out=dist_sq)
        dist = np.sqrt(dist_sq)
        dist_sq *= dist
        phi = dist_sq

    m = d + 1
    n_tot = n + m
    a_mat = np.zeros((n_tot, n_tot), dtype=float)
    a_mat[:n, :n] = phi
    a_mat[:n, n] = 1.0
    a_mat[n, :n] = 1.0
    a_mat[:n, n + 1:] = u_fit
    a_mat[n + 1:, :n] = u_fit.T

    rhs = np.zeros(n_tot, dtype=float)
    rhs[:n] = y_std
    rhs_tol = 1e-4 * (1.0 + float(np.max(np.abs(y_std))))

    diag_view = a_mat.ravel()[:: n_tot + 1][:n]
    orig_diag = diag_view.copy()
    coeffs = None
    for reg in (1e-6, 1e-4, 1e-2):
        diag_view[:] = orig_diag + reg
        try:
            cand = _solve_system(a_mat, rhs, rhs_tol)
            if np.all(np.isfinite(cand)):
                coeffs = cand
                break
        except np.linalg.LinAlgError:
            continue

    if coeffs is None:
        diag_view[:] = orig_diag + 1e-2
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

    sigmas_1d = np.full(n_cand, sigma_step, dtype=float)
    n_wide = max(1, n_cand // 10)
    sigmas_1d[:n_wide] = min(0.4, 2.0 * sigma_step)

    if d_active == 1 or p_perturb >= 1.0:
        cand += np.random.standard_normal((n_cand, d_active)) * sigmas_1d[:, None]
    else:
        mask = np.random.random((n_cand, d_active)) < p_perturb
        empty_rows = ~np.any(mask, axis=1)
        if np.any(empty_rows):
            empty_idx = np.flatnonzero(empty_rows)
            forced_cols = np.random.randint(0, d_active, size=empty_idx.size)
            mask[empty_idx, forced_cols] = True
        idx_r, idx_c = np.nonzero(mask)
        if idx_r.size > 0:
            cand[idx_r, idx_c] += (
                np.random.standard_normal(idx_r.size) * sigmas_1d[idx_r]
            )

    np.clip(cand, 0.0, 1.0, out=cand)
    return cand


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

    buf_cap = max_surrogate + PopSize
    hist_u = np.empty((buf_cap, dim), dtype=float)
    hist_y = np.empty(buf_cap, dtype=float)
    n_hist = 0

    if d_active > 0:
        u_act_sq = np.empty(buf_cap, dtype=float)
        phi_hist = np.zeros((buf_cap, buf_cap), dtype=float)
    else:
        u_act_sq = None
        phi_hist = None

    s_d = np.empty(n_cand, dtype=float)
    merit = np.empty(n_cand, dtype=float)
    tmp_d = np.empty(n_cand, dtype=float)
    d_work = np.empty(n_cand, dtype=float)
    avail_mask = np.zeros(n_cand, dtype=float)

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
        use_surrogate_step = n_hist >= min_init and d_active > 0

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

            u_fit_act = hist_u[:n_hist, active_idx]
            y_fit = hist_y[:n_hist]
            u_best_act = u_best[active_idx]
            cand_act = _generate_candidates(
                u_best_act, n_cand, p_perturb, sigma_step
            )
            coeffs = _fit_cubic_rbf(
                u_fit_act, y_fit, phi_hist[:n_hist, :n_hist]
            )

            batch_act = None
            if coeffs is not None:
                cand_sq = np.einsum("ij,ij->i", cand_act, cand_act)
                d2_cand = cand_act @ u_fit_act.T
                d2_cand *= -2.0
                d2_cand += cand_sq[:, None]
                d2_cand += u_act_sq[:n_hist][None, :]
                np.maximum(d2_cand, 0.0, out=d2_cand)
                d_cand = np.sqrt(d2_cand)
                min_dist = np.min(d_cand, axis=1)
                d2_cand *= d_cand  # in-place cubic kernel phi_cand = d^3
                pred = d2_cand @ coeffs[:n_hist]
                pred += coeffs[n_hist]
                pred += cand_act @ coeffs[n_hist + 1:]

                if np.all(np.isfinite(pred)):
                    pred_min = float(np.min(pred))
                    pred_max = float(np.max(pred))
                    s_r = (pred - pred_min) / max(pred_max - pred_min, 1e-12)

                    avail_mask.fill(0.0)
                    n_select = min(PopSize, n_cand)
                    selected = np.empty(n_select, dtype=int)

                    for k in range(n_select):
                        np.add(min_dist, avail_mask, out=d_work)
                        d_min = float(np.minimum.reduce(d_work))
                        np.subtract(min_dist, avail_mask, out=d_work)
                        d_max = float(np.maximum.reduce(d_work))
                        d_span = d_max - d_min
                        inv_d_span = 1.0 / (d_span if d_span > 1e-12 else 1e-12)
                        np.subtract(d_max, min_dist, out=s_d)
                        s_d *= inv_d_span

                        w_r = weight_cycle[weight_idx % n_weights]
                        weight_idx += 1

                        np.multiply(s_r, w_r, out=merit)
                        np.multiply(s_d, 1.0 - w_r, out=tmp_d)
                        merit += tmp_d
                        merit += avail_mask
                        pick = int(merit.argmin())

                        selected[k] = pick
                        avail_mask[pick] = np.inf

                        np.dot(cand_act, cand_act[pick], out=tmp_d)
                        tmp_d *= -2.0
                        tmp_d += cand_sq
                        tmp_d += cand_sq[pick]
                        np.maximum(tmp_d, 0.0, out=tmp_d)
                        np.sqrt(tmp_d, out=tmp_d)
                        np.minimum(min_dist, tmp_d, out=min_dist)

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
        n_old = n_hist

        for i in range(PopSize):
            fit = float(objf(batch_x[i]))
            if np.isfinite(fit):
                if n_hist >= buf_cap:
                    keep = _select_surrogate_indices(
                        hist_y[:n_hist], max_surrogate
                    )
                    new_n = keep.size
                    hist_u[:new_n] = hist_u[keep]
                    hist_y[:new_n] = hist_y[keep]
                    if d_active > 0:
                        u_act_sq[:new_n] = u_act_sq[keep]
                        phi_hist[:new_n, :new_n] = phi_hist[np.ix_(keep, keep)]
                    n_hist = new_n
                    n_old = new_n
                hist_u[n_hist] = batch_u[i]
                hist_y[n_hist] = fit
                n_hist += 1
                if fit < best_score:
                    best_score = fit
                    best_pos = batch_x[i].copy()
                    u_best = batch_u[i].copy()
                    improved = True

        n_added = n_hist - n_old
        if n_added > 0 and d_active > 0:
            u_new_act = hist_u[n_old:n_hist, active_idx]
            new_sq = np.einsum("ij,ij->i", u_new_act, u_new_act)
            u_act_sq[n_old:n_hist] = new_sq

            if n_old > 0:
                u_old_act = hist_u[:n_old, active_idx]
                cross_d2 = u_old_act @ u_new_act.T
                cross_d2 *= -2.0
                cross_d2 += u_act_sq[:n_old, None]
                cross_d2 += new_sq[None, :]
                np.maximum(cross_d2, 0.0, out=cross_d2)
                cross_d = np.sqrt(cross_d2)
                cross_d2 *= cross_d
                phi_hist[:n_old, n_old:n_hist] = cross_d2
                phi_hist[n_old:n_hist, :n_old] = cross_d2.T

            self_d2 = u_new_act @ u_new_act.T
            self_d2 *= -2.0
            self_d2 += new_sq[:, None]
            self_d2 += new_sq[None, :]
            np.maximum(self_d2, 0.0, out=self_d2)
            self_d2.ravel()[:: n_added + 1] = 0.0
            self_d = np.sqrt(self_d2)
            self_d2 *= self_d
            phi_hist[n_old:n_hist, n_old:n_hist] = self_d2

        if n_hist > max_surrogate:
            keep = _select_surrogate_indices(hist_y[:n_hist], max_surrogate)
            new_n = keep.size
            hist_u[:new_n] = hist_u[keep]
            hist_y[:new_n] = hist_y[keep]
            if d_active > 0:
                u_act_sq[:new_n] = u_act_sq[keep]
                phi_hist[:new_n, :new_n] = phi_hist[np.ix_(keep, keep)]
            n_hist = new_n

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
