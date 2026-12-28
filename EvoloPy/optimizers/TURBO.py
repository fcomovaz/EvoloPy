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
    result = np.empty((n, dim), dtype=float)
    cuts = np.linspace(0.0, 1.0, n + 1)
    for j in range(dim):
        u = np.random.uniform(cuts[:-1], cuts[1:])
        np.random.shuffle(u)
        result[:, j] = u
    return np.clip(result, 0.0, 1.0)


def _matern52(X1, X2, lengthscale):
    """Isotropic Matern 5/2 kernel matrix between rows of X1 and X2."""
    ls = max(float(lengthscale), 1e-12)
    sq1 = np.sum(X1 * X1, axis=1)[:, np.newaxis]
    sq2 = np.sum(X2 * X2, axis=1)[np.newaxis, :]
    sq_dists = np.maximum(sq1 + sq2 - 2.0 * (X1 @ X2.T), 0.0)
    r = np.sqrt(sq_dists)
    s = math.sqrt(5.0) * r / ls
    return (1.0 + s + (s * s) / 3.0) * np.exp(-s)


def _cholesky_with_jitter(mat, base_noise, jitters):
    """Return lower Cholesky factor of mat + (base_noise + jitter) * I."""
    n = mat.shape[0]
    eye = np.eye(n, dtype=float)
    for jitter in jitters:
        try:
            L = np.linalg.cholesky(mat + (base_noise + jitter) * eye)
            if np.all(np.isfinite(L)):
                return L
        except np.linalg.LinAlgError:
            continue
    return None


def _trim_history(hist_u, hist_y, max_history):
    """Cap trust-region history to best half + recent half, deduplicated."""
    n = len(hist_y)
    if n <= max_history:
        return hist_u, hist_y

    y_arr = np.asarray(hist_y, dtype=float)
    order = np.argsort(y_arr)
    n_best = max_history // 2
    n_recent = max_history - n_best

    keep_set = set()
    keep_idx = []
    for idx in order[:n_best]:
        i = int(idx)
        if i not in keep_set:
            keep_set.add(i)
            keep_idx.append(i)
    for idx in range(max(0, n - n_recent), n):
        if idx not in keep_set:
            keep_set.add(idx)
            keep_idx.append(idx)
    if len(keep_idx) < max_history:
        for idx in order:
            i = int(idx)
            if i not in keep_set:
                keep_set.add(i)
                keep_idx.append(i)
                if len(keep_idx) >= max_history:
                    break

    keep_idx.sort()
    return [hist_u[i] for i in keep_idx], [hist_y[i] for i in keep_idx]


def _generate_candidates(tr_best_u, tr_lb, tr_ub, n_cand, dim):
    """Generate candidate points in [tr_lb, tr_ub] via LHS + sparse perturb."""
    perturb = tr_lb + _lhs(n_cand, dim) * (tr_ub - tr_lb)
    prob_perturb = min(1.0, 20.0 / float(dim))
    if prob_perturb >= 1.0:
        return np.clip(perturb, tr_lb, tr_ub)

    mask = np.random.random((n_cand, dim)) <= prob_perturb
    empty_rows = np.where(~np.any(mask, axis=1))[0]
    if empty_rows.size > 0:
        mask[empty_rows, np.random.randint(0, dim, size=empty_rows.size)] = True

    cand = np.tile(np.clip(tr_best_u, tr_lb, tr_ub), (n_cand, 1))
    cand[mask] = perturb[mask]
    return np.clip(cand, tr_lb, tr_ub)


def _select_thompson_batch(
    tr_hist_u,
    tr_hist_y,
    tr_best_u,
    tr_lb,
    tr_ub,
    L,
    dim,
    pop_size,
    noise_var,
    jitters,
):
    """Fit local Matern-5/2 GP and select a batch by Thompson sampling."""
    n_cand = min(150, max(40, pop_size * 4))
    U_cand = _generate_candidates(tr_best_u, tr_lb, tr_ub, n_cand, dim)

    U_hist = np.asarray(tr_hist_u, dtype=float)
    y_hist = np.asarray(tr_hist_y, dtype=float)

    y_mean = float(np.mean(y_hist))
    y_std = float(np.std(y_hist))
    if not np.isfinite(y_mean) or not np.isfinite(y_std):
        return np.random.uniform(tr_lb, tr_ub, size=(pop_size, dim))
    y_std = max(y_std, 1e-12)
    y_norm = (y_hist - y_mean) / y_std
    if not np.all(np.isfinite(y_norm)):
        return np.random.uniform(tr_lb, tr_ub, size=(pop_size, dim))

    lengthscale = max(1e-2, L * math.sqrt(float(dim) / 6.0))
    K_XX = _matern52(U_hist, U_hist, lengthscale)
    K_XX = 0.5 * (K_XX + K_XX.T)
    L_k = _cholesky_with_jitter(K_XX, noise_var, jitters)
    if L_k is None:
        return np.random.uniform(tr_lb, tr_ub, size=(pop_size, dim))

    K_XS = _matern52(U_hist, U_cand, lengthscale)
    K_SS = _matern52(U_cand, U_cand, lengthscale)

    try:
        v_y = np.linalg.solve(L_k, y_norm)
        V = np.linalg.solve(L_k, K_XS)
    except np.linalg.LinAlgError:
        return np.random.uniform(tr_lb, tr_ub, size=(pop_size, dim))

    mu_post = V.T @ v_y
    cov_post = K_SS - V.T @ V
    cov_post = 0.5 * (cov_post + cov_post.T)
    if not np.all(np.isfinite(mu_post)) or not np.all(np.isfinite(cov_post)):
        return np.random.uniform(tr_lb, tr_ub, size=(pop_size, dim))

    n_select = min(pop_size, n_cand)
    selected_u = None

    L_post = _cholesky_with_jitter(cov_post, 0.0, jitters)
    if L_post is not None:
        Z = np.random.standard_normal((n_cand, n_select))
        samples = mu_post[:, np.newaxis] + L_post @ Z
        if np.all(np.isfinite(samples)):
            chosen = np.empty(n_select, dtype=int)
            used = np.zeros(n_cand, dtype=bool)
            for j in range(n_select):
                col = samples[:, j].copy()
                col[used] = np.inf
                idx = int(np.argmin(col))
                used[idx] = True
                chosen[j] = idx
            selected_u = U_cand[chosen]

    if selected_u is None:
        diag = np.maximum(np.diag(cov_post), 0.0)
        lcb = mu_post - 2.0 * np.sqrt(diag)
        if np.all(np.isfinite(lcb)):
            chosen = np.argsort(lcb)[:n_select]
            selected_u = U_cand[chosen]
        else:
            return np.random.uniform(tr_lb, tr_ub, size=(pop_size, dim))

    if n_select < pop_size:
        extra = np.random.uniform(
            tr_lb, tr_ub, size=(pop_size - n_select, dim)
        )
        selected_u = np.vstack((selected_u, extra))

    return np.clip(selected_u, tr_lb, tr_ub)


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

    s = solution()
    convergence = np.zeros(iters, dtype=float)
    best_score = float("inf")

    span = ub - lb
    init_u = np.random.uniform(0.0, 1.0, dim)
    # Start from a clipped, in-bounds candidate. This keeps bestIndividual
    # valid even if every objective evaluation returns inf or nan.
    best_pos = np.clip(lb + init_u * span, lb, ub).copy()

    # Local trust-region state (independent of global best)
    tr_hist_u = []
    tr_hist_y = []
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
            tr_hist_u, tr_hist_y = _trim_history(
                tr_hist_u, tr_hist_y, max_history
            )
            tr_lb = np.clip(tr_best_u - 0.5 * L, 0.0, 1.0)
            tr_ub = np.clip(tr_best_u + 0.5 * L, 0.0, 1.0)
            U_batch = _select_thompson_batch(
                tr_hist_u,
                tr_hist_y,
                tr_best_u,
                tr_lb,
                tr_ub,
                L,
                dim,
                PopSize,
                noise_var,
                jitters,
            )

        U_batch = np.clip(U_batch, 0.0, 1.0)
        X_batch = np.clip(lb + U_batch * span, lb, ub)

        prev_tr_best = tr_best_score
        for i in range(PopSize):
            fit = float(objf(X_batch[i]))
            if np.isfinite(fit):
                tr_hist_u.append(U_batch[i].copy())
                tr_hist_y.append(fit)
                if fit < best_score:
                    best_score = fit
                    best_pos = X_batch[i].copy()
                if fit < tr_best_score:
                    tr_best_score = fit
                    tr_best_u = U_batch[i].copy()

        if was_init:
            if len(tr_hist_y) >= init_threshold:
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
                tr_hist_u = []
                tr_hist_y = []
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
