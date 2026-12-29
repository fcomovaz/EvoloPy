"""Dividing Rectangles (DIRECT).

Reference:
    D. R. Jones, C. D. Perttunen & B. E. Stuckman (1993), "Lipschitzian
    Optimization Without the Lipschitz Constant", Journal of Optimization
    Theory and Applications 79(1):157-181.
"""
from collections import deque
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


def _safe_fitness(value):
    return value if math.isfinite(value) else float("inf")


def _grow_buffers(
    centers_buf, hw_buf, f_buf, diam_sq_buf, diam_buf, max_hw_buf, n_rect, needed
):
    cap = f_buf.shape[0]
    if needed <= cap:
        return centers_buf, hw_buf, f_buf, diam_sq_buf, diam_buf, max_hw_buf
    new_cap = cap
    while new_cap < needed:
        new_cap *= 2
    dim = centers_buf.shape[1]
    new_centers = np.empty((new_cap, dim), dtype=float)
    new_centers[:n_rect] = centers_buf[:n_rect]
    new_hw = np.empty((new_cap, dim), dtype=float)
    new_hw[:n_rect] = hw_buf[:n_rect]
    new_f = np.empty(new_cap, dtype=float)
    new_f[:n_rect] = f_buf[:n_rect]
    new_diam_sq = np.empty(new_cap, dtype=float)
    new_diam_sq[:n_rect] = diam_sq_buf[:n_rect]
    new_diam = np.empty(new_cap, dtype=float)
    new_diam[:n_rect] = diam_buf[:n_rect]
    new_max_hw = np.empty(new_cap, dtype=float)
    new_max_hw[:n_rect] = max_hw_buf[:n_rect]
    return new_centers, new_hw, new_f, new_diam_sq, new_diam, new_max_hw


def _potentially_optimal(diam_buf, f_buf, max_hw_buf, n_rect, f_min, eps, min_hw):
    """Select potentially optimal hyperrectangles via 2D lower convex hull."""
    valid_idx = np.flatnonzero(max_hw_buf[:n_rect] > min_hw)
    if valid_idx.size == 0:
        return []

    diam_v = diam_buf[valid_idx]
    f_v = f_buf[valid_idx]
    keys = np.rint(diam_v * 1e12).astype(np.int64)
    order = np.lexsort((valid_idx, f_v, keys))
    s_keys = keys[order]
    is_first = np.empty(s_keys.size, dtype=bool)
    is_first[0] = True
    if s_keys.size > 1:
        is_first[1:] = s_keys[1:] != s_keys[:-1]
    rep_pos = order[is_first]
    rep_idx = valid_idx[rep_pos]
    rep_d = diam_v[rep_pos]
    rep_f = f_v[rep_pos]

    fin_mask = np.isfinite(rep_f)
    # If no rectangle has a finite objective value yet, keep dividing the
    # largest-diameter group so the partition continues cleanly.
    if not np.any(fin_mask):
        return [int(rep_idx[-1])]

    fin_d = rep_d[fin_mask].tolist()
    fin_f = rep_f[fin_mask].tolist()
    fin_i = rep_idx[fin_mask].tolist()

    # Monotone chain for the 2D lower convex hull on (diameter, f_val).
    hull = []
    for d_val, f_val, idx_val in zip(fin_d, fin_f, fin_i):
        while len(hull) >= 2:
            p1 = hull[-2]
            p2 = hull[-1]
            cross = (
                (p2[0] - p1[0]) * (f_val - p2[1])
                - (p2[1] - p1[1]) * (d_val - p2[0])
            )
            if cross <= 0.0:
                hull.pop()
            else:
                break
        hull.append((d_val, f_val, idx_val))

    m = len(hull)
    has_finite_min = math.isfinite(f_min)
    threshold = (
        f_min - eps * max(abs(f_min), 1e-12) if has_finite_min else float("inf")
    )

    selected = []
    for i in range(m):
        d_i, f_i, idx_i = hull[i]
        if i == m - 1:
            selected.append(idx_i)
            continue

        d_r, f_r, _ = hull[i + 1]
        if d_r > d_i:
            k_upper = (f_r - f_i) / (d_r - d_i)
        else:
            k_upper = float("inf")

        if i > 0 and d_i > hull[i - 1][0]:
            k_lower = (f_i - hull[i - 1][1]) / (d_i - hull[i - 1][0])
        else:
            k_lower = float("-inf")

        if (
            k_lower <= k_upper
            and has_finite_min
            and (f_i - k_upper * d_i) <= threshold
        ):
            selected.append(idx_i)

    if not selected:
        best_pt = min(hull, key=lambda p: (p[1], -p[0]))
        selected.append(best_pt[2])

    return selected


def _enqueue_trisection(
    eval_queue, rect_idx, centers_buf, hw_buf, active_dims, max_hw_buf, min_hw,
    lb, ub, span
):
    hw = hw_buf[rect_idx]
    max_hw = float(max_hw_buf[rect_idx])
    if max_hw <= min_hw:
        return

    tol = 1e-12 * max(1.0, max_hw)
    long_dims = active_dims[hw[active_dims] >= max_hw - tol].tolist()
    if not long_dims:
        return

    delta = (2.0 / 3.0) * max_hw
    center = centers_buf[rect_idx]
    x_base = np.clip(lb + center * span, lb, ub)
    f_probes = {}
    probe_vals = {}
    task = [rect_idx, long_dims, f_probes, probe_vals, 2 * len(long_dims), x_base]
    for d in long_dims:
        c_d = float(center[d])
        p_plus = c_d + delta
        if p_plus > 1.0:
            p_plus = 1.0
        p_minus = c_d - delta
        if p_minus < 0.0:
            p_minus = 0.0
        f_probes[d] = [float("inf"), float("inf")]
        probe_vals[d] = (p_plus, p_minus)
        eval_queue.append((task, d, 0, p_plus))
        eval_queue.append((task, d, 1, p_minus))


def _finalize_trisection(
    task,
    centers_buf,
    hw_buf,
    f_buf,
    diam_sq_buf,
    diam_buf,
    max_hw_buf,
    n_rect,
):
    rect_idx, long_dims, f_probes, probe_vals, _, _ = task
    ordered_dims = sorted(
        long_dims,
        key=lambda d: (min(f_probes[d][0], f_probes[d][1]), d),
    )

    n_new = 2 * len(ordered_dims)
    (
        centers_buf,
        hw_buf,
        f_buf,
        diam_sq_buf,
        diam_buf,
        max_hw_buf,
    ) = _grow_buffers(
        centers_buf,
        hw_buf,
        f_buf,
        diam_sq_buf,
        diam_buf,
        max_hw_buf,
        n_rect,
        n_rect + n_new,
    )

    parent_center = centers_buf[rect_idx]
    parent_hw = hw_buf[rect_idx]
    diam_sq = float(diam_sq_buf[rect_idx])
    parent_max_hw = float(max_hw_buf[rect_idx])
    last_step = len(ordered_dims) - 1
    child_diam = float(diam_buf[rect_idx])
    child_max_hw = parent_max_hw

    for step_idx, d in enumerate(ordered_dims):
        h = float(parent_hw[d])
        parent_hw[d] = h / 3.0
        diam_sq -= (8.0 / 9.0) * (h * h)
        if diam_sq < 0.0:
            diam_sq = 0.0
        child_diam = math.sqrt(diam_sq)
        child_max_hw = (
            parent_max_hw / 3.0 if step_idx == last_step else parent_max_hw
        )
        fp0, fp1 = f_probes[d]
        pv0, pv1 = probe_vals[d]

        centers_buf[n_rect] = parent_center
        centers_buf[n_rect, d] = pv0
        hw_buf[n_rect] = parent_hw
        f_buf[n_rect] = fp0
        diam_sq_buf[n_rect] = diam_sq
        diam_buf[n_rect] = child_diam
        max_hw_buf[n_rect] = child_max_hw
        n_rect += 1

        centers_buf[n_rect] = parent_center
        centers_buf[n_rect, d] = pv1
        hw_buf[n_rect] = parent_hw
        f_buf[n_rect] = fp1
        diam_sq_buf[n_rect] = diam_sq
        diam_buf[n_rect] = child_diam
        max_hw_buf[n_rect] = child_max_hw
        n_rect += 1

    diam_sq_buf[rect_idx] = diam_sq
    diam_buf[rect_idx] = child_diam
    max_hw_buf[rect_idx] = child_max_hw
    return centers_buf, hw_buf, f_buf, diam_sq_buf, diam_buf, max_hw_buf, n_rect


def DIRECT(objf, lb, ub, dim, PopSize, iters, verbose=True):
    if dim < 1 or PopSize < 1 or iters < 1:
        raise ValueError("dim, PopSize, and iters must be positive")

    lb = _as_bounds(lb, dim, "lb")
    ub = _as_bounds(ub, dim, "ub")
    if np.any(lb > ub):
        raise ValueError("lb must be less than or equal to ub")

    # Algorithm-specific hyperparameters (Jones, Perttunen & Stuckman 1993)
    eps = 1e-4
    min_hw = 1e-12

    dim_int = int(dim)
    pop_int = int(PopSize)
    iters_int = int(iters)

    s = solution()
    convergence = np.zeros(iters_int, dtype=float)
    best_score = float("inf")

    span = ub - lb
    active_dims = np.flatnonzero(span > 0.0)

    root_center = np.full(dim_int, 0.5, dtype=float)
    # Start from a clipped, in-bounds candidate. This keeps bestIndividual
    # valid even if every objective evaluation returns inf or nan.
    best_pos = np.clip(lb + root_center * span, lb, ub).copy()

    cap = max(256, pop_int * 8)
    centers_buf = np.empty((cap, dim_int), dtype=float)
    hw_buf = np.empty((cap, dim_int), dtype=float)
    f_buf = np.empty(cap, dtype=float)
    diam_sq_buf = np.empty(cap, dtype=float)
    diam_buf = np.empty(cap, dtype=float)
    max_hw_buf = np.empty(cap, dtype=float)
    n_rect = 0

    x_buf = np.empty(dim_int, dtype=float)
    eval_queue = deque()
    root_evaluated = False
    inf = float("inf")
    isfinite = math.isfinite

    if verbose:
        print('DIRECT is optimizing  "' + objf.__name__ + '"')

    timer_start = time.time()
    s.startTime = time.strftime("%Y-%m-%d-%H-%M-%S")

    if active_dims.size == 0:
        fixed_point = lb.copy()
        for iteration in range(iters_int):
            fit = float(objf(fixed_point))
            if isfinite(fit) and fit < best_score:
                best_score = fit
                best_pos = fixed_point.copy()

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
    else:
        for iteration in range(iters_int):
            for _ in range(pop_int):
                if not root_evaluated:
                    hw_buf[0].fill(0.0)
                    hw_buf[0, active_dims] = 0.5
                    centers_buf[0] = root_center
                    np.multiply(root_center, span, out=x_buf)
                    np.add(x_buf, lb, out=x_buf)
                    np.clip(x_buf, lb, ub, out=x_buf)
                    fit = float(objf(x_buf))
                    if isfinite(fit):
                        f_safe = fit
                        if fit < best_score:
                            best_score = fit
                            np.copyto(best_pos, x_buf)
                    else:
                        f_safe = inf

                    root_diam_sq = 0.25 * float(active_dims.size)
                    f_buf[0] = f_safe
                    diam_sq_buf[0] = root_diam_sq
                    diam_buf[0] = math.sqrt(root_diam_sq)
                    max_hw_buf[0] = 0.5
                    n_rect = 1
                    root_evaluated = True
                    continue

                if not eval_queue:
                    pot_opt = _potentially_optimal(
                        diam_buf,
                        f_buf,
                        max_hw_buf,
                        n_rect,
                        best_score,
                        eps,
                        min_hw,
                    )
                    for rect_idx in pot_opt:
                        _enqueue_trisection(
                            eval_queue,
                            rect_idx,
                            centers_buf,
                            hw_buf,
                            active_dims,
                            max_hw_buf,
                            min_hw,
                            lb,
                            ub,
                            span,
                        )
                    if not eval_queue:
                        break

                task, d, side, probe_val = eval_queue.popleft()
                np.copyto(x_buf, task[5])
                xd = lb[d] + probe_val * span[d]
                if xd < lb[d]:
                    xd = lb[d]
                elif xd > ub[d]:
                    xd = ub[d]
                x_buf[d] = xd
                fit = float(objf(x_buf))
                if isfinite(fit):
                    f_safe = fit
                    if fit < best_score:
                        best_score = fit
                        np.copyto(best_pos, x_buf)
                else:
                    f_safe = inf

                task[2][d][side] = f_safe
                task[4] -= 1
                if task[4] == 0:
                    (
                        centers_buf,
                        hw_buf,
                        f_buf,
                        diam_sq_buf,
                        diam_buf,
                        max_hw_buf,
                        n_rect,
                    ) = _finalize_trisection(
                        task,
                        centers_buf,
                        hw_buf,
                        f_buf,
                        diam_sq_buf,
                        diam_buf,
                        max_hw_buf,
                        n_rect,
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
    s.optimizer = "DIRECT"
    s.objfname = objf.__name__
    s.bestIndividual = best_pos.copy()
    s.best_score = float(best_score)
    s.best = s.best_score
    s.lb = lb.copy()
    s.ub = ub.copy()
    s.dim = dim_int
    s.popnum = pop_int
    s.maxiers = iters_int
    return s
