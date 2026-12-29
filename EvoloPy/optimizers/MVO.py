# -*- coding: utf-8 -*-
"""Multi-Verse Optimizer (MVO).

Reference:
    S. Mirjalili, S. M. Mirjalili, and A. Hatamlou, "Multi-Verse Optimizer:
    a nature-inspired algorithm for global optimization", Neural Computing
    and Applications, vol. 27, pp. 495-513, 2016.
"""

import math
import time

import numpy as np

from EvoloPy.solution import solution


def _as_bounds(bound, dim, name):
    if np.isscalar(bound):
        values = np.full(dim, float(bound), dtype=float)
    else:
        values = np.asarray(bound, dtype=float).reshape(-1)
        if values.size == 1:
            values = np.full(dim, float(values.item()), dtype=float)
    if values.size != dim:
        raise ValueError(
            "{} must be a scalar or a sequence of length dim".format(name)
        )
    return values


def normr(Mat):
    """L2-normalize a 1-D vector (or flattened array) in pure NumPy."""
    arr = np.asarray(Mat, dtype=float).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm == 0.0 or not np.isfinite(norm):
        return np.zeros_like(arr)
    return arr / norm


def randk(t):
    if (t % 2) == 0:
        return 0.25
    return 0.75


def RouletteWheelSelection(weights):
    """Select an index proportionally to weights using cumulative sums."""
    weights = np.asarray(weights, dtype=float).reshape(-1)
    if weights.size == 0:
        return -1
    accumulation = np.cumsum(weights)
    total = accumulation[-1]
    if not np.isfinite(total) or total == 0.0:
        return -1
    p = np.random.random() * total
    if np.all(weights >= 0.0):
        idx = int(np.searchsorted(accumulation, p, side="right"))
        return idx if idx < weights.size else -1
    hits = np.flatnonzero(accumulation > p)
    return int(hits[0]) if hits.size > 0 else -1


def MVO(objf, lb, ub, dim, PopSize, iters, verbose=True):
    dim = int(dim)
    N = int(PopSize)
    Max_time = int(iters)
    if dim < 1 or N < 1 or Max_time < 1:
        raise ValueError("dim, PopSize, and iters must be positive")

    lb = _as_bounds(lb, dim, "lb")
    ub = _as_bounds(ub, dim, "ub")
    if np.any(lb > ub):
        raise ValueError("lb must be less than or equal to ub")

    WEP_Max = 1.0
    WEP_Min = 0.2
    span = ub - lb
    max_time_pow = math.pow(Max_time, 1.0 / 6.0)

    Universes = np.random.uniform(0.0, 1.0, (N, dim)) * span + lb
    np.clip(Universes, lb, ub, out=Universes)

    Inflation_rates = np.full(N, float("inf"), dtype=float)
    convergence = np.zeros(Max_time, dtype=float)

    Best_universe = Universes[0].copy()
    Best_universe_Inflation_rate = float("inf")

    s = solution()

    if verbose:
        print('MVO is optimizing  "' + objf.__name__ + '"')

    timer_start = time.time()
    s.startTime = time.strftime("%Y-%m-%d-%H-%M-%S")

    for Time in range(1, Max_time + 1):
        # Eq. (3.3) in the paper
        WEP = WEP_Min + Time * ((WEP_Max - WEP_Min) / Max_time)
        TDR = 1.0 - (math.pow(Time, 1.0 / 6.0) / max_time_pow)

        np.clip(Universes, lb, ub, out=Universes)

        for i in range(N):
            rate = float(objf(Universes[i]))
            Inflation_rates[i] = rate
            if rate < Best_universe_Inflation_rate:
                Best_universe_Inflation_rate = rate
                Best_universe = Universes[i].copy()

        sort_key = np.where(np.isnan(Inflation_rates), np.inf, Inflation_rates)
        sorted_indexes = np.argsort(sort_key)
        sorted_Inflation_rates = sort_key[sorted_indexes]
        Sorted_universes = Universes[sorted_indexes]

        normalized_sorted_Inflation_rates = normr(sorted_Inflation_rates)
        Universes[0] = Sorted_universes[0]

        if N > 1:
            tail = Universes[1:]
            tail_shape = (N - 1, dim)

            # White-hole exchange (White_hole_index = 0 matches original MVO).
            r1 = np.random.random(tail_shape)
            wh_mask = r1 < normalized_sorted_Inflation_rates[1:, None]
            np.copyto(
                tail,
                np.broadcast_to(Sorted_universes[0], tail_shape),
                where=wh_mask,
            )

            # Wormhole tunneling around Best_universe.
            r2 = np.random.random(tail_shape)
            worm_mask = r2 < WEP
            r3 = np.random.random(tail_shape)
            r4 = np.random.random(tail_shape)
            sign = np.where(r3 < 0.5, 1.0, -1.0)
            worm_pos = Best_universe + sign * (TDR * (span * r4 + lb))
            np.copyto(tail, worm_pos, where=worm_mask)

        convergence[Time - 1] = Best_universe_Inflation_rate

        if verbose:
            print(
                [
                    "At iteration "
                    + str(Time)
                    + " the best fitness is "
                    + str(Best_universe_Inflation_rate)
                ]
            )

    timer_end = time.time()
    s.endTime = time.strftime("%Y-%m-%d-%H-%M-%S")
    s.executionTime = timer_end - timer_start
    s.convergence = convergence
    s.optimizer = "MVO"
    s.objfname = objf.__name__
    s.bestIndividual = Best_universe.copy()
    s.best_score = float(Best_universe_Inflation_rate)
    s.best = s.best_score
    s.lb = lb.copy()
    s.ub = ub.copy()
    s.dim = dim
    s.popnum = N
    s.maxiers = Max_time

    return s
