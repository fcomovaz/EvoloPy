"""Bi-Population Active Covariance Matrix Adaptation Evolution Strategy (BIPOP_CMAES).

References:
    N. Hansen (2009), "Benchmarking a BI-Population CMA-ES on the BBOB-2009
    Function Testbed", GECCO 2009 Workshop Proceedings, pp. 2389-2396.
    G. A. Jastrebski & D. V. Arnold (2006), "Improving Evolution Strategies
    through Active Covariance Matrix Adaptation", IEEE CEC 2006, pp. 2814-2821.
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


def _init_regime(dim, lam, sigma_init, init_mean):
    """Initialize state dictionary for a single Active CMA-ES regime."""
    d = float(dim)
    lam = int(max(1, lam))

    # Hansen (2016) Eq. 45-47 log weights for positive and negative active updates
    w_prime = np.log((lam + 1.0) / 2.0) - np.log(
        np.arange(1, lam + 1, dtype=float)
    )
    pos_mask = w_prime >= 0.0
    if not np.any(pos_mask) or float(np.sum(w_prime[pos_mask])) <= 0.0:
        pos_mask[0] = True
        w_prime[0] = 1.0

    mu = int(np.sum(pos_mask))
    w_pos = w_prime[pos_mask]
    w_pos_sum = float(np.sum(w_pos))
    if w_pos_sum > 0.0:
        w_pos = w_pos / w_pos_sum
    else:
        w_pos = np.full(mu, 1.0 / float(mu), dtype=float)
    mu_eff = 1.0 / float(np.sum(w_pos ** 2))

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

    alpha_cov = 2.0
    neg_mask = w_prime < 0.0
    if np.any(neg_mask):
        w_neg_raw = w_prime[neg_mask]
        sum_neg_sq = float(np.sum(w_neg_raw ** 2))
        sum_neg = float(np.sum(w_neg_raw))
        abs_sum = float(np.sum(np.abs(w_neg_raw)))
        if sum_neg_sq > 0.0 and abs_sum > 0.0:
            mu_eff_minus = (sum_neg ** 2) / sum_neg_sq
            c_mu_safe = max(c_mu, 1e-12)
            alpha_mu_minus = 1.0 + c_1 / c_mu_safe
            alpha_mueff_minus = 1.0 + (2.0 * mu_eff_minus) / (mu_eff + 2.0)
            alpha_posdef_minus = (1.0 - c_1 - c_mu) / (d * c_mu_safe)
            scale = max(
                0.0,
                min(alpha_mu_minus, alpha_mueff_minus, alpha_posdef_minus),
            )
            if scale > 0.0:
                neg_weights = scale * (w_neg_raw / abs_sum)
            else:
                neg_weights = np.zeros(w_neg_raw.size, dtype=float)
        else:
            neg_weights = np.zeros(w_neg_raw.size, dtype=float)
    else:
        neg_weights = np.zeros(0, dtype=float)

    eigen_eval_interval = max(1, int(1.0 / (c_1 + c_mu) / d / 10.0))
    B = np.eye(dim, dtype=float)
    D = np.ones(dim, dtype=float)

    return {
        "mean": np.clip(np.asarray(init_mean, dtype=float).copy(), 0.0, 1.0),
        "sigma": float(sigma_init),
        "p_sigma": np.zeros(dim, dtype=float),
        "p_c": np.zeros(dim, dtype=float),
        "C": np.eye(dim, dtype=float),
        "B": B,
        "D": D,
        "BD_T": B.T.copy(),
        "B_div_D": B.copy(),
        "lam": lam,
        "mu": mu,
        "weights": w_pos,
        "neg_weights": neg_weights,
        "mu_eff": float(mu_eff),
        "c_sigma": float(c_sigma),
        "d_sigma": float(d_sigma),
        "chi_n": float(chi_n),
        "c_c": float(c_c),
        "c_1": float(c_1),
        "c_mu": float(c_mu),
        "alpha_cov": float(alpha_cov),
        "eigen_eval_interval": eigen_eval_interval,
        "last_eigen_gen": -eigen_eval_interval,
        "gen": 0,
        "hist_best": [],
    }


def _decompose_covariance(
    C, dim, eigen_min, eigen_max, reject_negative=False, eye=None
):
    """Symmetrize and eigendecompose C with jitter fallback.

    Returns (eigvals, eigvecs, was_clipped) on success, or (None, None, False)
    if decomposition fails (or if reject_negative is True and min eigenvalue
    < -1e-6).
    """
    C_sym = 0.5 * (C + C.T)
    if not np.all(np.isfinite(C_sym)):
        return None, None, False

    if eye is None:
        eye = np.eye(dim, dtype=float)
    for jitter in (0.0, 1e-6, 1e-4):
        try:
            C_try = C_sym if jitter == 0.0 else C_sym + jitter * eye
            vals, vecs = np.linalg.eigh(C_try)
        except np.linalg.LinAlgError:
            continue
        if not (np.all(np.isfinite(vals)) and np.all(np.isfinite(vecs))):
            continue
        if reject_negative and float(np.min(vals)) < -1e-6:
            return None, None, False
        raw_min = float(np.min(vals))
        raw_max = float(np.max(vals))
        if (
            raw_min < eigen_min
            or raw_max > eigen_max
            or raw_min < raw_max * 1e-14
        ):
            eigvals = np.clip(vals, eigen_min, eigen_max)
            eigvals = np.maximum(eigvals, float(np.max(eigvals)) * 1e-14)
            return eigvals, vecs, True
        return vals, vecs, False

    return None, None, False


def _update_regime(
    state,
    U_buf,
    f_buf,
    dim,
    sigma_min,
    sigma_max,
    eigen_min,
    eigen_max,
    eye_d=None,
):
    """Perform one Active CMA-ES update using accumulated samples."""
    d = float(dim)
    state["gen"] += 1

    finite_idx = np.where(np.isfinite(f_buf))[0]
    if finite_idx.size == 0:
        prev_best = (
            state["hist_best"][-1] if state["hist_best"] else float("inf")
        )
        state["hist_best"].append(prev_best)
        return

    order = finite_idx[np.argsort(f_buf[finite_idx])]
    gen_best = float(f_buf[order[0]])
    prev_best = state["hist_best"][-1] if state["hist_best"] else float("inf")
    state["hist_best"].append(min(prev_best, gen_best))

    mu = state["mu"]
    weights = state["weights"]
    neg_weights = state["neg_weights"]
    c_sigma = state["c_sigma"]
    d_sigma = state["d_sigma"]
    chi_n = state["chi_n"]
    c_c = state["c_c"]
    c_1 = state["c_1"]
    c_mu = state["c_mu"]

    k_pos = min(mu, order.size)
    sel_pos = order[:k_pos]
    if k_pos == mu:
        w_pos = weights
        mu_eff_cur = state["mu_eff"]
    else:
        w_pos = weights[:k_pos] / np.sum(weights[:k_pos])
        mu_eff_cur = 1.0 / float(np.sum(w_pos ** 2))

    mean_old = state["mean"]
    u_pos = U_buf[sel_pos]
    mean_new = np.clip(w_pos @ u_pos, 0.0, 1.0)
    step_sigma = max(state["sigma"], sigma_min)
    y_w = (mean_new - mean_old) / step_sigma

    B = state["B"]
    B_div_D = state["B_div_D"]
    C = state["C"]
    invsqrt_y_w = B_div_D @ (B.T @ y_w)

    sqrt_mu_eff = math.sqrt(mu_eff_cur)
    p_sigma = (
        (1.0 - c_sigma) * state["p_sigma"]
        + (math.sqrt(c_sigma * (2.0 - c_sigma)) * sqrt_mu_eff) * invsqrt_y_w
    )
    p_sigma_norm = math.sqrt(float(np.dot(p_sigma, p_sigma)))
    denom_h = math.sqrt(
        max(1e-16, 1.0 - (1.0 - c_sigma) ** (2 * state["gen"]))
    )
    h_sigma = (
        1.0
        if (p_sigma_norm / denom_h) < (1.4 + 2.0 / (d + 1.0)) * chi_n
        else 0.0
    )
    p_c = (
        (1.0 - c_c) * state["p_c"]
        + (h_sigma * math.sqrt(c_c * (2.0 - c_c)) * sqrt_mu_eff) * y_w
    )
    delta_h = (1.0 - h_sigma) * c_c * (2.0 - c_c)

    Y_pos = (u_pos - mean_old) / step_sigma
    rank_mu_pos = (Y_pos * w_pos[:, np.newaxis]).T @ Y_pos
    rank_1 = np.outer(p_c, p_c)

    C_pos = (
        (1.0 - c_1 - c_mu + c_1 * delta_h) * C
        + c_1 * rank_1
        + c_mu * rank_mu_pos
    )

    C_active = None
    c_active_old = -1.0
    # Active negative covariance update (Hansen 2016 Eq. 46-47)
    if neg_weights.size > 0 and order.size > mu and c_mu > 0.0:
        n_neg = min(order.size - mu, neg_weights.size)
        sel_neg = order[mu : mu + n_neg]
        w_neg = neg_weights[:n_neg]
        Y_neg = (U_buf[sel_neg] - mean_old) / step_sigma
        proj_neg = Y_neg @ B_div_D
        norm_sq = np.einsum("ij,ij->i", proj_neg, proj_neg)
        safe_norm_sq = np.maximum(norm_sq, 1e-24)
        factors = np.where(
            (norm_sq > 1e-24) & np.isfinite(norm_sq),
            np.minimum(d / safe_norm_sq, 10.0),
            0.0,
        )
        w_neg_scaled = w_neg * factors
        rank_mu_neg = (Y_neg * w_neg_scaled[:, np.newaxis]).T @ Y_neg
        if np.all(np.isfinite(rank_mu_neg)):
            sum_w = float(np.sum(w_pos)) + float(np.sum(w_neg))
            c_active_old = 1.0 - c_1 - c_mu * sum_w + c_1 * delta_h
            C_active = (
                c_active_old * C
                + c_1 * rank_1
                + c_mu * (rank_mu_pos + rank_mu_neg)
            )

    exp_arg = (c_sigma / d_sigma) * (p_sigma_norm / chi_n - 1.0)
    if exp_arg > 1.0:
        exp_arg = 1.0
    elif exp_arg < -1.0:
        exp_arg = -1.0
    sigma_val = state["sigma"] * math.exp(exp_arg)
    if sigma_val < sigma_min:
        sigma_new = sigma_min
    elif sigma_val > sigma_max:
        sigma_new = sigma_max
    elif math.isfinite(sigma_val):
        sigma_new = sigma_val
    else:
        sigma_new = state["sigma"]

    state["mean"] = mean_new
    state["sigma"] = sigma_new

    if eye_d is None:
        eye_d = np.eye(dim, dtype=float)

    do_eigen = (
        state["gen"] - state["last_eigen_gen"]
    ) >= state["eigen_eval_interval"]

    if not do_eigen:
        C_cand = (
            C_active
            if (C_active is not None and c_active_old >= 0.0)
            else C_pos
        )
        C_next = 0.5 * (C_cand + C_cand.T)
        if not np.all(np.isfinite(C_next)):
            state["C"] = eye_d.copy()
            state["B"] = eye_d.copy()
            state["D"] = np.ones(dim, dtype=float)
            state["BD_T"] = state["B"].T.copy()
            state["B_div_D"] = state["B"].copy()
            state["p_sigma"] = np.zeros(dim, dtype=float)
            state["p_c"] = np.zeros(dim, dtype=float)
            state["last_eigen_gen"] = state["gen"]
        else:
            state["C"] = C_next
            state["p_sigma"] = p_sigma
            state["p_c"] = p_c
        return

    eigvals = None
    eigvecs = None
    was_clipped = False
    C_chosen = C_pos

    if C_active is not None:
        eigvals, eigvecs, was_clipped = _decompose_covariance(
            C_active,
            dim,
            eigen_min,
            eigen_max,
            reject_negative=True,
            eye=eye_d,
        )
        if eigvals is not None:
            C_chosen = C_active

    # Fallback cleanly to positive-only CMA-ES update if active update is unsafe
    if eigvals is None:
        eigvals, eigvecs, was_clipped = _decompose_covariance(
            C_pos,
            dim,
            eigen_min,
            eigen_max,
            reject_negative=False,
            eye=eye_d,
        )
        C_chosen = C_pos

    state["last_eigen_gen"] = state["gen"]
    if eigvals is None:
        state["C"] = eye_d.copy()
        state["B"] = eye_d.copy()
        state["D"] = np.ones(dim, dtype=float)
        state["BD_T"] = state["B"].T.copy()
        state["B_div_D"] = state["B"].copy()
        state["p_sigma"] = np.zeros(dim, dtype=float)
        state["p_c"] = np.zeros(dim, dtype=float)
    else:
        D_new = np.sqrt(eigvals)
        state["D"] = D_new
        state["B"] = eigvecs
        state["BD_T"] = (eigvecs * D_new).T
        state["B_div_D"] = eigvecs / D_new
        if was_clipped:
            C_raw = (eigvecs * eigvals) @ eigvecs.T
            state["C"] = 0.5 * (C_raw + C_raw.T)
        else:
            state["C"] = 0.5 * (C_chosen + C_chosen.T)
        state["p_sigma"] = p_sigma
        state["p_c"] = p_c


def BIPOP_CMAES(objf, lb, ub, dim, PopSize, iters, verbose=True):
    """Run Bi-Population Active CMA-ES to minimize ``objf``."""
    if dim < 1 or PopSize < 1 or iters < 1:
        raise ValueError("dim, PopSize, and iters must be positive")

    lb = _as_bounds(lb, dim, "lb")
    ub = _as_bounds(ub, dim, "ub")
    if np.any(lb > ub):
        raise ValueError("lb must be less than or equal to ub")

    # Algorithm-specific hyperparameters
    sigma_default = 0.3
    sigma_min = 1e-12
    sigma_max = 10.0
    sigma_restart_min = 1e-10
    sigma_restart_max = 5.0
    cond_restart_max = 1e7
    stag_tol = 1e-12
    max_large_mult = 8
    eigen_min = 1e-12
    eigen_max = 1e12

    s = solution()
    convergence = np.zeros(iters, dtype=float)
    best_score = float("inf")

    span = ub - lb
    init_mean = np.random.uniform(0.1, 0.9, dim)
    # Start from a clipped, in-bounds candidate. This keeps bestIndividual
    # valid even if every objective evaluation returns inf or nan.
    best_pos = np.clip(lb + init_mean * span, lb, ub).copy()

    eye_d = np.eye(dim, dtype=float)
    U_clipped = np.empty((PopSize, dim), dtype=float)
    X = np.empty((PopSize, dim), dtype=float)
    fitness = np.empty(PopSize, dtype=float)

    budget_large = 0
    budget_small = 0
    large_mult = 1
    regime = "initial"
    k_accum = 1
    state = _init_regime(dim, k_accum * PopSize, sigma_default, init_mean)

    u_chunks = []
    f_chunks = []
    buf_count = 0

    if verbose:
        print('BIPOP_CMAES is optimizing  "' + objf.__name__ + '"')

    timer_start = time.time()
    s.startTime = time.strftime("%Y-%m-%d-%H-%M-%S")

    for iteration in range(iters):
        Z = np.random.standard_normal((PopSize, dim))
        Y = Z @ state["BD_T"]
        np.multiply(Y, state["sigma"], out=U_clipped)
        U_clipped += state["mean"]
        np.clip(U_clipped, 0.0, 1.0, out=U_clipped)
        np.multiply(U_clipped, span, out=X)
        X += lb
        np.clip(X, lb, ub, out=X)

        for i in range(PopSize):
            fit = float(objf(X[i]))
            fitness[i] = fit
            if np.isfinite(fit) and fit < best_score:
                best_score = fit
                best_pos = X[i].copy()

        if not u_chunks and PopSize >= state["lam"]:
            U_buf = U_clipped
            f_buf = fitness
            used_evals = PopSize
            do_update = True
        else:
            u_chunks.append(U_clipped.copy())
            f_chunks.append(fitness.copy())
            buf_count += PopSize
            if buf_count >= state["lam"]:
                if len(u_chunks) == 1:
                    U_buf = u_chunks[0]
                    f_buf = f_chunks[0]
                else:
                    U_buf = np.vstack(u_chunks)
                    f_buf = np.concatenate(f_chunks)
                used_evals = int(f_buf.size)
                u_chunks = []
                f_chunks = []
                buf_count = 0
                do_update = True
            else:
                do_update = False

        if do_update:
            _update_regime(
                state,
                U_buf,
                f_buf,
                dim,
                sigma_min,
                sigma_max,
                eigen_min,
                eigen_max,
                eye_d,
            )

            if regime == "large":
                budget_large += used_evals
            elif regime == "small":
                budget_small += used_evals

            cond_num = float(np.max(state["D"])) / max(
                float(np.min(state["D"])), 1e-15
            )
            stag_window = max(
                10, 10 + int(30.0 * dim / max(1, state["lam"]))
            )
            hist = state["hist_best"]
            stagnated = False
            if len(hist) > stag_window:
                prev_best = hist[-1 - stag_window]
                curr_best = hist[-1]
                if np.isfinite(prev_best) and np.isfinite(curr_best):
                    stagnated = (prev_best - curr_best) <= stag_tol

            if (
                state["sigma"] < sigma_restart_min
                or state["sigma"] > sigma_restart_max
                or cond_num > cond_restart_max
                or stagnated
            ):
                new_mean = np.random.uniform(0.1, 0.9, dim)
                if budget_large <= budget_small:
                    regime = "large"
                    large_mult = min(max_large_mult, large_mult * 2)
                    k_accum = min(max_large_mult, large_mult)
                    new_sigma = sigma_default
                else:
                    regime = "small"
                    k_accum = 1
                    new_sigma = sigma_default * (
                        10.0 ** (-2.0 * np.random.random())
                    )
                state = _init_regime(
                    dim, k_accum * PopSize, new_sigma, new_mean
                )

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
    s.optimizer = "BIPOP_CMAES"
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
