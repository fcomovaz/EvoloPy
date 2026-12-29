# -*- coding: utf-8 -*-
"""Moth-Flame Optimization (MFO).

Reference:
    S. Mirjalili, "Moth-flame optimization algorithm: A novel nature-inspired
    heuristic paradigm", Knowledge-Based Systems, vol. 89, pp. 228-249, 2015.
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


def MFO(objf, lb, ub, dim, PopSize, iters, verbose=True):
    dim = int(dim)
    N = int(PopSize)
    Max_iteration = int(iters)
    if dim < 1 or N < 1 or Max_iteration < 1:
        raise ValueError("dim, PopSize, and iters must be positive")

    lb = _as_bounds(lb, dim, "lb")
    ub = _as_bounds(ub, dim, "ub")
    if np.any(lb > ub):
        raise ValueError("lb must be less than or equal to ub")

    Moth_pos = np.random.uniform(0.0, 1.0, (N, dim)) * (ub - lb) + lb
    np.clip(Moth_pos, lb, ub, out=Moth_pos)
    Moth_fitness = np.full(N, float("inf"), dtype=float)

    Convergence_curve = np.zeros(Max_iteration, dtype=float)
    Best_flame_pos = Moth_pos[0].copy()
    Best_flame_score = float("inf")
    best_flames = None
    best_flame_fitness = None
    two_pi = 2.0 * math.pi
    b = 1.0

    s = solution()

    if verbose:
        print('MFO is optimizing  "' + objf.__name__ + '"')

    timer_start = time.time()
    s.startTime = time.strftime("%Y-%m-%d-%H-%M-%S")

    if Max_iteration == 1:
        for i in range(N):
            fitness = float(objf(Moth_pos[i]))
            Moth_fitness[i] = fitness
            if fitness < Best_flame_score:
                Best_flame_score = fitness
                Best_flame_pos = Moth_pos[i].copy()
        Convergence_curve[0] = Best_flame_score

    for Iteration in range(1, Max_iteration):
        # Number of flames Eq. (3.14) in the paper
        Flame_no = round(N - Iteration * ((N - 1) / Max_iteration))
        flame_idx = min(max(int(Flame_no), 0), N - 1)

        np.clip(Moth_pos, lb, ub, out=Moth_pos)

        for i in range(N):
            Moth_fitness[i] = float(objf(Moth_pos[i]))

        sort_key = np.where(np.isnan(Moth_fitness), np.inf, Moth_fitness)
        if Iteration == 1:
            order = np.argsort(sort_key)
            fitness_sorted = sort_key[order]
            sorted_population = Moth_pos[order].copy()
        else:
            # Original MFO aliased previous_population = Moth_pos and mutated
            # Moth_pos in-place, so iteration >= 2 merges current Moth_pos
            # with best_flames.
            double_population = np.concatenate(
                (Moth_pos, best_flames), axis=0
            )
            double_fitness = np.concatenate(
                (sort_key, best_flame_fitness), axis=0
            )
            order = np.argsort(double_fitness)[:N]
            fitness_sorted = double_fitness[order]
            sorted_population = double_population[order]

        best_flames = sorted_population
        best_flame_fitness = fitness_sorted

        if fitness_sorted[0] < Best_flame_score:
            Best_flame_score = float(fitness_sorted[0])
            Best_flame_pos = sorted_population[0].copy()

        # a linearly decreases from -1 to -2 to calculate t in Eq. (3.12)
        a = -1.0 + Iteration * (-1.0 / Max_iteration)
        t = (a - 1.0) * np.random.random((N, dim)) + 1.0

        targets = np.empty_like(sorted_population)
        targets[: flame_idx + 1] = sorted_population[: flame_idx + 1]
        if flame_idx + 1 < N:
            targets[flame_idx + 1 :] = sorted_population[flame_idx]

        # Eqs. (3.12)-(3.13)
        distance_to_flame = np.abs(sorted_population - Moth_pos)
        Moth_pos = (
            distance_to_flame * np.exp(b * t) * np.cos(t * two_pi) + targets
        )

        if Iteration == 1:
            Convergence_curve[0] = Best_flame_score
        Convergence_curve[Iteration] = Best_flame_score

        if verbose:
            print(
                [
                    "At iteration "
                    + str(Iteration)
                    + " the best fitness is "
                    + str(Best_flame_score)
                ]
            )

    timer_end = time.time()
    s.endTime = time.strftime("%Y-%m-%d-%H-%M-%S")
    s.executionTime = timer_end - timer_start
    s.convergence = Convergence_curve
    s.optimizer = "MFO"
    s.objfname = objf.__name__
    s.bestIndividual = Best_flame_pos.copy()
    s.best_score = float(Best_flame_score)
    s.best = s.best_score
    s.lb = lb.copy()
    s.ub = ub.copy()
    s.dim = dim
    s.popnum = N
    s.maxiers = Max_iteration

    return s
