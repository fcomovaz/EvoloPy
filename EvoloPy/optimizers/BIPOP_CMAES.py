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

    return {
        "mean": np.clip(np.asarray(init_mean, dtype=float).copy(), 0.0, 1.0),
        "sigma": float(sigma_init),
        "p_sigma": np.zeros(dim, dtype=float),
        "p_c": np.zeros(dim, dtype=float),
        "C": np.eye(dim, dtype=float),
        "B": np.eye(dim, dtype=float),
        "D": np.ones(dim, dtype=float),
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
        "gen": 0,
        "hist_best": [],
    }


def _decompose_covariance(C, dim, eigen_min, eigen_max, reject_negative=False):
    """Symmetrize and eigendecompose C with jitter fallback.

    Returns (eigvals, eigvecs) on success, or (None, None) if decomposition
    fails (or if reject_negative is True and min eigenvalue < -1e-6).
    """
    C_sym = 0.5 * (C + C.T)
    if not np.all(np.isfinite(C_sym)):
        return None, None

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
            return None, None
        eigvals = np.clip(vals, eigen_min, eigen_max)
        eigvals = np.maximum(eigvals, float(np.max(eigvals)) * 1e-14)
        return eigvals, vecs

    return None, None


def _update_regime(
    state, U_buf, f_buf, dim, sigma_min, sigma_max, eigen_min, eigen_max
):
    """Perform one Active CMA-ES update using accumulated samples."""
    d = float(dim)
    state["gen"] += 1

    finite_idx = np.where(np.isfinite(f_buf))[0]
    if finite_idx.size == 0:
        prev_best = state["hist_best"][-1] if state["hist_best"] else float("inf")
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

    mean_old = state["mean"].copy()
    mean_new = np.clip(
        np.sum(w_pos[:, np.newaxis] * U_buf[sel_pos], axis=0), 0.0, 1.0
    )
    step_sigma = max(state["sigma"], sigma_min)
    y_w = (mean_new - mean_old) / step_sigma

    B = state["B"]
    D = state["D"]
    C = state["C"]
    invsqrt_y_w = B @ ((B.T @ y_w) / D)

    p_sigma = (
        (1.0 - c_sigma) * state["p_sigma"]
        + math.sqrt(c_sigma * (2.0 - c_sigma) * mu_eff_cur) * invsqrt_y_w
    )
    p_sigma_norm = float(np.linalg.norm(p_sigma))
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
        + h_sigma * math.sqrt(c_c * (2.0 - c_c) * mu_eff_cur) * y_w
    )
    delta_h = (1.0 - h_sigma) * c_c * (2.0 - c_c)

    Y_pos = (U_buf[sel_pos] - mean_old) / step_sigma
    rank_mu_pos = (Y_pos * w_pos[:, np.newaxis]).T @ Y_pos
    rank_1 = np.outer(p_c, p_c)

    C_pos = (
        (1.0 - c_1 - c_mu + c_1 * delta_h) * C
        + c_1 * rank_1
        + c_mu * rank_mu_pos
    )

    eigvals = None
    eigvecs = None

    # Active negative covariance update (Hansen 2016 Eq. 46-47)
    if neg_weights.size > 0 and order.size > mu and c_mu > 0.0:
        n_neg = min(order.size - mu, neg_weights.size)
        sel_neg = order[mu : mu + n_neg]
        w_neg = neg_weights[:n_neg]
        Y_neg = (U_buf[sel_neg] - mean_old) / step_sigma
        proj_neg = (Y_neg @ B) / D
        norm_sq = np.sum(proj_neg ** 2, axis=1)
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
            C_active = (
                (1.0 - c_1 - c_mu * sum_w + c_1 * delta_h) * C
                + c_1 * rank_1
                + c_mu * (rank_mu_pos + rank_mu_neg)
            )
            eigvals, eigvecs = _decompose_covariance(
                C_active, dim, eigen_min, eigen_max, reject_negative=True
            )

    # Fallback cleanly to positive-only CMA-ES update if active update is unsafe
    if eigvals is None:
        eigvals, eigvecs = _decompose_covariance(
            C_pos, dim, eigen_min, eigen_max, reject_negative=False
        )

    exp_arg = float(
        np.clip(
            (c_sigma / d_sigma) * (p_sigma_norm / chi_n - 1.0),
            -1.0,
            1.0,
        )
    )
    sigma_new = float(
        np.clip(state["sigma"] * math.exp(exp_arg), sigma_min, sigma_max)
    )

    state["mean"] = mean_new
    state["sigma"] = sigma_new

    if eigvals is None:
        state["C"] = np.eye(dim, dtype=float)
        state["B"] = np.eye(dim, dtype=float)
        state["D"] = np.ones(dim, dtype=float)
        state["p_sigma"] = np.zeros(dim, dtype=float)
        state["p_c"] = np.zeros(dim, dtype=float)
    else:
        state["D"] = np.sqrt(eigvals)
        state["B"] = eigvecs
        C_raw = (eigvecs * eigvals) @ eigvecs.T
        state["C"] = 0.5 * (C_raw + C_raw.T)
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
        Y = (Z * state["D"]) @ state["B"].T
        U_clipped = np.clip(state["mean"] + state["sigma"] * Y, 0.0, 1.0)
        X = np.clip(lb + U_clipped * span, lb, ub)

        fitness = np.empty(PopSize, dtype=float)
        for i in range(PopSize):
            fit = float(objf(X[i]))
            fitness[i] = fit
            if np.isfinite(fit) and fit < best_score:
                best_score = fit
                best_pos = X[i].copy()

        u_chunks.append(U_clipped)
        f_chunks.append(fitness)
        buf_count += PopSize

        if buf_count >= state["lam"]:
            U_buf = np.vstack(u_chunks)
            f_buf = np.concatenate(f_chunks)
            used_evals = int(f_buf.size)

            _update_regime(
                state,
                U_buf,
                f_buf,
                dim,
                sigma_min,
                sigma_max,
                eigen_min,
                eigen_max,
            )

            if regime == "large":
                budget_large += used_evals
            elif regime == "small":
                budget_small += used_evals

            u_chunks = []
            f_chunks = []
            buf_count = 0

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
