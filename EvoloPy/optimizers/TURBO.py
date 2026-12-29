"""Trust Region Bayesian Optimization (TURBO).

Reference:
    D. Eriksson, M. Pearce, J. R. Gardner, R. D. Turner, and M. Poloczek
    (2019), "Scalable Global Optimization via Local Bayesian Optimization",
    Advances in Neural Information Processing Systems (NeurIPS) 32.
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


def _lhs(n, dim):
    """Draw n Latin Hypercube samples in [0, 1]^dim."""
    if n <= 0:
        return np.empty((0, dim), dtype=float)
    u = np.random.random((n, dim))
    u += np.argsort(np.random.random((n, dim)), axis=0)
    u *= (1.0 / float(n))
    np.clip(u, 0.0, 1.0, out=u)
    return u


def _matern52_from_d2(d2, lengthscale, out, tmp):
    """Isotropic Matern 5/2 kernel matrix from cached squared distances."""
    ls = max(float(lengthscale), 1e-12)
    scale = math.sqrt(5.0) / ls
    np.sqrt(d2, out=tmp)
    tmp *= scale
    np.multiply(d2, (scale * scale) / 3.0, out=out)
    out += tmp
    out += 1.0
    np.negative(tmp, out=tmp)
    np.exp(tmp, out=tmp)
    out *= tmp
    return out


def _matern52_inplace(d2, lengthscale, tmp=None):
    """Overwrite squared distance matrix d2 with isotropic Matern 5/2 kernel."""
    ls = max(float(lengthscale), 1e-12)
    scale = math.sqrt(5.0) / ls
    if tmp is None or tmp.shape != d2.shape:
        s = np.sqrt(d2)
    else:
        np.sqrt(d2, out=tmp)
        s = tmp
    s *= scale
    d2 *= (scale * scale) / 3.0
    d2 += s
    d2 += 1.0
    np.negative(s, out=s)
    np.exp(s, out=s)
    d2 *= s
    return d2


def _cholesky_with_jitter(mat, base_noise, jitters, inplace=False):
    """Return lower Cholesky factor of mat + (base_noise + jitter) * I."""
    n = mat.shape[0]
    work = mat if inplace else mat.copy()
    diag_view = work.ravel()[:: n + 1]
    orig_diag = diag_view.copy()
    for jitter in jitters:
        diag_view[:] = orig_diag + (base_noise + jitter)
        try:
            L = np.linalg.cholesky(work)
            if np.all(np.isfinite(L)):
                return L
        except np.linalg.LinAlgError:
            continue
    if inplace:
        diag_view[:] = orig_diag
    return None


def _fwd_solve_lower_inplace(L, X, bs=32):
    """Solve lower-triangular L @ Y = X in-place (avoids OpenBLAS dgesv cliff)."""
    n = L.shape[0]
    for k0 in range(0, n, bs):
        k1 = k0 + bs
        if k1 > n:
            k1 = n
        X[k0:k1] = np.linalg.solve(L[k0:k1, k0:k1], X[k0:k1])
        if k1 < n:
            X[k1:] -= L[k1:, k0:k1] @ X[k0:k1]
    return X


def _trim_history_indices(y_arr, max_history):
    """Return sorted indices of best half + recent half, deduplicated & filled."""
    n = y_arr.size
    n_best = max_history // 2
    n_recent = max_history - n_best

    keep_mask = np.zeros(n, dtype=bool)
    keep_mask[n - n_recent:] = True
    order = np.argsort(y_arr)
    keep_mask[order[:n_best]] = True
    missing = max_history - int(np.count_nonzero(keep_mask))
    if missing > 0:
        remaining = order[~keep_mask[order]]
        keep_mask[remaining[:missing]] = True
    return np.flatnonzero(keep_mask)


def _generate_candidates(tr_best_u, tr_lb, tr_ub, n_cand, dim):
    """Generate candidate points in [tr_lb, tr_ub] via LHS + sparse perturb."""
    perturb = tr_lb + _lhs(n_cand, dim) * (tr_ub - tr_lb)
    prob_perturb = min(1.0, 20.0 / float(dim))
    if prob_perturb >= 1.0:
        np.clip(perturb, tr_lb, tr_ub, out=perturb)
        return perturb

    mask = np.random.random((n_cand, dim)) <= prob_perturb
    empty_rows = np.flatnonzero(~np.any(mask, axis=1))
    if empty_rows.size > 0:
        mask[empty_rows, np.random.randint(0, dim, size=empty_rows.size)] = True

    cand = np.tile(np.clip(tr_best_u, tr_lb, tr_ub), (n_cand, 1))
    cand[mask] = perturb[mask]
    np.clip(cand, tr_lb, tr_ub, out=cand)
    return cand


def _select_thompson_batch(
    U_hist,
    u_sq,
    d2_xx,
    y_hist,
    tr_best_u,
    tr_lb,
    tr_ub,
    L,
    dim,
    pop_size,
    noise_var,
    jitters,
    n_cand,
    k_ss_tmp,
):
    """Fit local Matern-5/2 GP and select a batch by Thompson sampling."""
    U_cand = _generate_candidates(tr_best_u, tr_lb, tr_ub, n_cand, dim)

    y_mean = float(np.mean(y_hist))
    y_std = float(np.std(y_hist))
    if not np.isfinite(y_mean) or not np.isfinite(y_std):
        return np.random.uniform(tr_lb, tr_ub, size=(pop_size, dim))
    y_std = max(y_std, 1e-12)
    y_norm = (y_hist - y_mean) / y_std
    if not np.all(np.isfinite(y_norm)):
        return np.random.uniform(tr_lb, tr_ub, size=(pop_size, dim))

    n_hist = U_hist.shape[0]
    lengthscale = max(1e-2, L * math.sqrt(float(dim) / 6.0))

    K_XX = np.empty((n_hist, n_hist), dtype=float)
    k_xx_tmp = np.empty((n_hist, n_hist), dtype=float)
    _matern52_from_d2(d2_xx, lengthscale, out=K_XX, tmp=k_xx_tmp)
    L_k = _cholesky_with_jitter(K_XX, noise_var, jitters, inplace=True)
    if L_k is None:
        return np.random.uniform(tr_lb, tr_ub, size=(pop_size, dim))

    cand_sq = np.einsum("ij,ij->i", U_cand, U_cand)

    d2_xs = U_hist @ U_cand.T
    d2_xs *= -2.0
    d2_xs += u_sq[:, None]
    d2_xs += cand_sq[None, :]
    np.maximum(d2_xs, 0.0, out=d2_xs)
    K_XS = _matern52_inplace(d2_xs, lengthscale)

    d2_ss = U_cand @ U_cand.T
    d2_ss *= -2.0
    d2_ss += cand_sq[:, None]
    d2_ss += cand_sq[None, :]
    np.maximum(d2_ss, 0.0, out=d2_ss)
    d2_ss.ravel()[:: n_cand + 1] = 0.0
    K_SS = _matern52_inplace(d2_ss, lengthscale, tmp=k_ss_tmp)

    rhs = np.empty((n_hist, 1 + n_cand), dtype=float)
    rhs[:, 0] = y_norm
    rhs[:, 1:] = K_XS
    try:
        sol = _fwd_solve_lower_inplace(L_k, rhs)
    except np.linalg.LinAlgError:
        return np.random.uniform(tr_lb, tr_ub, size=(pop_size, dim))

    v_y = sol[:, 0]
    V = sol[:, 1:]
    mu_post = V.T @ v_y
    cov_post = K_SS
    cov_post -= V.T @ V
    cov_post += cov_post.T
    cov_post *= 0.5
    if not np.all(np.isfinite(mu_post)) or not np.all(np.isfinite(cov_post)):
        return np.random.uniform(tr_lb, tr_ub, size=(pop_size, dim))

    n_select = min(pop_size, n_cand)
    selected_u = None

    L_post = _cholesky_with_jitter(cov_post, 0.0, jitters, inplace=True)
    if L_post is not None:
        Z = np.random.standard_normal((n_cand, n_select))
        samples = L_post @ Z
        samples += mu_post[:, None]
        if np.all(np.isfinite(samples)):
            chosen = np.empty(n_select, dtype=int)
            for j in range(n_select):
                idx = int(np.argmin(samples[:, j]))
                chosen[j] = idx
                if j + 1 < n_select:
                    samples[idx, j + 1:] = np.inf
            selected_u = U_cand[chosen]

    if selected_u is None:
        diag = np.maximum(np.diag(cov_post), 0.0)
        lcb = mu_post - 2.0 * np.sqrt(diag)
        if np.all(np.isfinite(lcb)):
            if n_cand > n_select:
                chosen = np.argpartition(lcb, n_select)[:n_select]
            else:
                chosen = np.arange(n_cand)
            selected_u = U_cand[chosen]
        else:
            return np.random.uniform(tr_lb, tr_ub, size=(pop_size, dim))

    if n_select < pop_size:
        extra = np.random.uniform(
            tr_lb, tr_ub, size=(pop_size - n_select, dim)
        )
        selected_u = np.vstack((selected_u, extra))

    np.clip(selected_u, tr_lb, tr_ub, out=selected_u)
    return selected_u


def TURBO(objf, lb, ub, dim, PopSize, iters, verbose=True):
    if dim < 1 or PopSize < 1 or iters < 1:
        raise ValueError("dim, PopSize, and iters must be positive")

    lb = _as_bounds(lb, dim, "lb")
    ub = _as_bounds(ub, dim, "ub")
    if np.any(lb > ub):
        raise ValueError("lb must be less than or equal to ub")

    # Algorithm-specific hyperparameters (Eriksson et al. 2019)
    max_history = 150
    L_init = 0.8
    L_min = 0.5 ** 7
    L_max = 1.6
    succ_tol = 3
    fail_tol = max(3, int(math.ceil(float(dim) / float(max(1, PopSize)))))
    noise_var = 1e-4
    jitters = (1e-4, 1e-3, 1e-2, 1e-1)
    init_threshold = max(4, min(PopSize, dim + 1))
    n_cand = min(150, max(40, PopSize * 4))

    s = solution()
    convergence = np.zeros(iters, dtype=float)
    best_score = float("inf")

    span = ub - lb
    init_u = np.random.uniform(0.0, 1.0, dim)
    # Start from a clipped, in-bounds candidate. This keeps bestIndividual
    # valid even if every objective evaluation returns inf or nan.
    best_pos = np.clip(lb + init_u * span, lb, ub).copy()

    # Local trust-region state (independent of global best)
    buf_cap = max_history + PopSize
    tr_hist_u = np.empty((buf_cap, dim), dtype=float)
    tr_hist_y = np.empty(buf_cap, dtype=float)
    u_sq = np.empty(buf_cap, dtype=float)
    d2_xx = np.zeros((buf_cap, buf_cap), dtype=float)
    k_ss_tmp = np.empty((n_cand, n_cand), dtype=float)
    tr_n = 0

    tr_best_score = float("inf")
    tr_best_u = init_u.copy()
    L = L_init
    succ_count = 0
    fail_count = 0
    need_init = True

    if verbose:
        print('TURBO is optimizing  "' + objf.__name__ + '"')

    timer_start = time.time()
    s.startTime = time.strftime("%Y-%m-%d-%H-%M-%S")

    for iteration in range(iters):
        was_init = need_init
        if need_init:
            U_batch = _lhs(PopSize, dim)
        else:
            if tr_n > max_history:
                keep_idx = _trim_history_indices(
                    tr_hist_y[:tr_n], max_history
                )
                tr_hist_u[:max_history] = tr_hist_u[keep_idx]
                tr_hist_y[:max_history] = tr_hist_y[keep_idx]
                u_sq[:max_history] = u_sq[keep_idx]
                d2_xx[:max_history, :max_history] = d2_xx[
                    np.ix_(keep_idx, keep_idx)
                ]
                tr_n = max_history
            tr_lb = np.clip(tr_best_u - 0.5 * L, 0.0, 1.0)
            tr_ub = np.clip(tr_best_u + 0.5 * L, 0.0, 1.0)
            U_batch = _select_thompson_batch(
                tr_hist_u[:tr_n],
                u_sq[:tr_n],
                d2_xx[:tr_n, :tr_n],
                tr_hist_y[:tr_n],
                tr_best_u,
                tr_lb,
                tr_ub,
                L,
                dim,
                PopSize,
                noise_var,
                jitters,
                n_cand,
                k_ss_tmp,
            )

        np.clip(U_batch, 0.0, 1.0, out=U_batch)
        X_batch = np.clip(lb + U_batch * span, lb, ub)

        prev_tr_best = tr_best_score
        n_old = tr_n
        for i in range(PopSize):
            fit = float(objf(X_batch[i]))
            if np.isfinite(fit):
                if tr_n >= buf_cap:
                    keep_idx = _trim_history_indices(
                        tr_hist_y[:tr_n], max_history
                    )
                    tr_hist_u[:max_history] = tr_hist_u[keep_idx]
                    tr_hist_y[:max_history] = tr_hist_y[keep_idx]
                    u_sq[:max_history] = u_sq[keep_idx]
                    d2_xx[:max_history, :max_history] = d2_xx[
                        np.ix_(keep_idx, keep_idx)
                    ]
                    tr_n = max_history
                    n_old = max_history
                tr_hist_u[tr_n] = U_batch[i]
                tr_hist_y[tr_n] = fit
                tr_n += 1
                if fit < best_score:
                    best_score = fit
                    best_pos = X_batch[i].copy()
                if fit < tr_best_score:
                    tr_best_score = fit
                    tr_best_u = U_batch[i].copy()

        n_added = tr_n - n_old
        if n_added > 0:
            u_new = tr_hist_u[n_old:tr_n]
            new_sq = np.einsum("ij,ij->i", u_new, u_new)
            u_sq[n_old:tr_n] = new_sq
            if n_old > 0:
                u_old = tr_hist_u[:n_old]
                cross = u_old @ u_new.T
                cross *= -2.0
                cross += u_sq[:n_old, None]
                cross += new_sq[None, :]
                np.maximum(cross, 0.0, out=cross)
                d2_xx[:n_old, n_old:tr_n] = cross
                d2_xx[n_old:tr_n, :n_old] = cross.T
            self_d2 = u_new @ u_new.T
            self_d2 *= -2.0
            self_d2 += new_sq[:, None]
            self_d2 += new_sq[None, :]
            np.maximum(self_d2, 0.0, out=self_d2)
            self_d2.ravel()[:: n_added + 1] = 0.0
            d2_xx[n_old:tr_n, n_old:tr_n] = self_d2

        if was_init:
            if tr_n >= init_threshold:
                need_init = False
        else:
            improved = False
            if np.isfinite(tr_best_score):
                if not np.isfinite(prev_tr_best):
                    improved = True
                elif tr_best_score < prev_tr_best - 1e-3 * abs(prev_tr_best):
                    improved = True

            if improved:
                succ_count += 1
                fail_count = 0
            else:
                fail_count += 1
                succ_count = 0

            if succ_count >= succ_tol:
                L = min(2.0 * L, L_max)
                succ_count = 0
            if fail_count >= fail_tol:
                L = 0.5 * L
                fail_count = 0

            if L < L_min:
                L = L_init
                tr_n = 0
                tr_best_score = float("inf")
                tr_best_u = np.random.uniform(0.0, 1.0, dim)
                succ_count = 0
                fail_count = 0
                need_init = True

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
    s.optimizer = "TURBO"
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
