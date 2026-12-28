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


def _potentially_optimal(diameters, f_vals, max_hws, f_min, eps, min_hw):
    """Select potentially optimal hyperrectangles via 2D lower convex hull."""
    best_by_diameter = {}
    for idx in range(len(diameters)):
        if max_hws[idx] <= min_hw:
            continue
        d_val = diameters[idx]
        key = round(d_val, 12)
        f_safe = _safe_fitness(f_vals[idx])
        prev = best_by_diameter.get(key)
        if prev is None or f_safe < prev[1]:
            best_by_diameter[key] = (d_val, f_safe, idx)

    if not best_by_diameter:
        return []

    sorted_keys = sorted(best_by_diameter.keys())
    finite_pts = []
    for key in sorted_keys:
        pt = best_by_diameter[key]
        if math.isfinite(pt[1]):
            finite_pts.append(pt)

    # If no rectangle has a finite objective value yet, keep dividing the
    # largest-diameter group so the partition continues cleanly.
    if not finite_pts:
        return [best_by_diameter[sorted_keys[-1]][2]]

    # Monotone chain for the 2D lower convex hull on (diameter, f_val).
    hull = []
    for pt in finite_pts:
        while len(hull) >= 2:
            p1 = hull[-2]
            p2 = hull[-1]
            cross = (
                (p2[0] - p1[0]) * (pt[1] - p2[1])
                - (p2[1] - p1[1]) * (pt[0] - p2[0])
            )
            if cross <= 0.0:
                hull.pop()
            else:
                break
        hull.append(pt)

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


def _enqueue_trisection(eval_queue, rect_idx, centers, half_widths, active_dims, max_hws, min_hw):
    hw = half_widths[rect_idx]
    active_hw = hw[active_dims]
    max_hw = float(np.max(active_hw))
    max_hws[rect_idx] = max_hw
    if max_hw <= min_hw:
        return

    tol = 1e-12 * max(1.0, max_hw)
    long_dims = [int(d) for d in active_dims if hw[d] >= max_hw - tol]
    if not long_dims:
        return

    delta = (2.0 / 3.0) * max_hw
    center = centers[rect_idx]
    task = {
        "rect_idx": rect_idx,
        "long_dims": long_dims,
        "f_probes": {},
        "u_probes": {},
        "remaining": 2 * len(long_dims),
    }
    for d in long_dims:
        u_plus = center.copy()
        u_plus[d] = min(1.0, u_plus[d] + delta)
        u_minus = center.copy()
        u_minus[d] = max(0.0, u_minus[d] - delta)
        task["f_probes"][d] = [float("inf"), float("inf")]
        task["u_probes"][d] = [u_plus, u_minus]
        eval_queue.append((task, d, 0, u_plus))
        eval_queue.append((task, d, 1, u_minus))


def _finalize_trisection(task, centers, half_widths, f_vals, diameters, max_hws, active_dims):
    rect_idx = task["rect_idx"]
    long_dims = task["long_dims"]
    f_probes = task["f_probes"]
    u_probes = task["u_probes"]

    ordered_dims = sorted(
        long_dims,
        key=lambda d: (min(f_probes[d][0], f_probes[d][1]), d),
    )

    parent_hw = half_widths[rect_idx]
    for d in ordered_dims:
        parent_hw[d] /= 3.0
        child_diam = float(np.linalg.norm(parent_hw[active_dims]))
        child_max_hw = float(np.max(parent_hw[active_dims]))
        for side in (0, 1):
            centers.append(u_probes[d][side])
            half_widths.append(parent_hw.copy())
            f_vals.append(f_probes[d][side])
            diameters.append(child_diam)
            max_hws.append(child_max_hw)

    diameters[rect_idx] = float(np.linalg.norm(parent_hw[active_dims]))
    max_hws[rect_idx] = float(np.max(parent_hw[active_dims]))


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

    s = solution()
    convergence = np.zeros(iters, dtype=float)
    best_score = float("inf")

    span = ub - lb
    active_dims = np.where(span > 0.0)[0]

    root_center = np.full(dim, 0.5, dtype=float)
    # Start from a clipped, in-bounds candidate. This keeps bestIndividual
    # valid even if every objective evaluation returns inf or nan.
    best_pos = np.clip(lb + root_center * span, lb, ub).copy()

    centers = []
    half_widths = []
    f_vals = []
    diameters = []
    max_hws = []
    eval_queue = deque()
    root_evaluated = False

    if verbose:
        print('DIRECT is optimizing  "' + objf.__name__ + '"')

    timer_start = time.time()
    s.startTime = time.strftime("%Y-%m-%d-%H-%M-%S")

    if active_dims.size == 0:
        fixed_point = lb.copy()
        for iteration in range(iters):
            fit = float(objf(fixed_point))
            if math.isfinite(fit) and fit < best_score:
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
        for iteration in range(iters):
            for _ in range(PopSize):
                if not root_evaluated:
                    root_hw = np.zeros(dim, dtype=float)
                    root_hw[active_dims] = 0.5
                    x_root = np.clip(lb + root_center * span, lb, ub)
                    fit = float(objf(x_root))
                    f_safe = _safe_fitness(fit)
                    if math.isfinite(fit) and fit < best_score:
                        best_score = fit
                        best_pos = x_root.copy()

                    centers.append(root_center.copy())
                    half_widths.append(root_hw)
                    f_vals.append(f_safe)
                    diameters.append(float(np.linalg.norm(root_hw[active_dims])))
                    max_hws.append(float(np.max(root_hw[active_dims])))
                    root_evaluated = True
                    continue

                if not eval_queue:
                    pot_opt = _potentially_optimal(
                        diameters, f_vals, max_hws, best_score, eps, min_hw
                    )
                    for rect_idx in pot_opt:
                        _enqueue_trisection(
                            eval_queue,
                            rect_idx,
                            centers,
                            half_widths,
                            active_dims,
                            max_hws,
                            min_hw,
                        )
                    if not eval_queue:
                        break

                task, d, side, u_pt = eval_queue.popleft()
                x_pt = np.clip(lb + u_pt * span, lb, ub)
                fit = float(objf(x_pt))
                f_safe = _safe_fitness(fit)
                if math.isfinite(fit) and fit < best_score:
                    best_score = fit
                    best_pos = x_pt.copy()

                task["f_probes"][d][side] = f_safe
                task["remaining"] -= 1
                if task["remaining"] == 0:
                    _finalize_trisection(
                        task,
                        centers,
                        half_widths,
                        f_vals,
                        diameters,
                        max_hws,
                        active_dims,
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
    s.dim = int(dim)
    s.popnum = int(PopSize)
    s.maxiers = int(iters)
    return s
