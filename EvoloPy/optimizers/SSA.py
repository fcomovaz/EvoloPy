# -*- coding: utf-8 -*-
"""Salp Swarm Algorithm (SSA).

Reference:
    S. Mirjalili, A. H. Gandomi, S. Z. Mirjalili, S. Saremi, H. Faris,
    and S. M. Mirjalili, "Salp Swarm Algorithm: A bio-inspired optimizer
    for engineering design problems", Advances in Engineering Software,
    vol. 114, pp. 163-191, 2017.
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


def SSA(objf, lb, ub, dim, PopSize, iters, verbose=True):
    dim = int(dim)
    pop_size_arg = int(PopSize)
    Max_iteration = int(iters)
    if dim < 1 or pop_size_arg < 1 or Max_iteration < 1:
        raise ValueError("dim, PopSize, and iters must be positive")

    lb = _as_bounds(lb, dim, "lb")
    ub = _as_bounds(ub, dim, "ub")
    if np.any(lb > ub):
        raise ValueError("lb must be less than or equal to ub")

    # Original SSA hardcoded N = 50, overriding the caller's PopSize argument.
    # Preserve N_agents = 50 internally so evaluation budget (50 * iters) and
    # convergence match the baseline, while recording s.popnum = int(PopSize).
    N_agents = 50
    half = (N_agents + 1) // 2
    span = ub - lb

    Convergence_curve = np.zeros(Max_iteration, dtype=float)

    SalpPositions = np.random.uniform(0.0, 1.0, (N_agents, dim)) * span + lb
    np.clip(SalpPositions, lb, ub, out=SalpPositions)
    SalpFitness = np.full(N_agents, float("inf"), dtype=float)

    FoodPosition = SalpPositions[0].copy()
    FoodFitness = float("inf")

    s = solution()

    if verbose:
        print('SSA is optimizing  "' + objf.__name__ + '"')

    timer_start = time.time()
    s.startTime = time.strftime("%Y-%m-%d-%H-%M-%S")

    for i in range(N_agents):
        fitness = float(objf(SalpPositions[i]))
        SalpFitness[i] = fitness
        if fitness < FoodFitness:
            FoodFitness = fitness
            FoodPosition = SalpPositions[i].copy()

    Convergence_curve[0] = FoodFitness

    for Iteration in range(1, Max_iteration):
        # Eq. (3.2) in the paper
        c1 = 2.0 * math.exp(-((4.0 * Iteration / Max_iteration) ** 2))

        # Leader salps: Eq. (3.1) in the paper
        c2 = np.random.random((half, dim))
        c3 = np.random.random((half, dim))
        sign = np.where(c3 < 0.5, 1.0, -1.0)
        SalpPositions[:half] = FoodPosition + sign * (c1 * (span * c2 + lb))

        # Follower salps: Eq. (3.4) sequential chaining, vectorized across dim
        for i in range(half, N_agents):
            SalpPositions[i] = 0.5 * (SalpPositions[i] + SalpPositions[i - 1])

        np.clip(SalpPositions, lb, ub, out=SalpPositions)

        for i in range(N_agents):
            fitness = float(objf(SalpPositions[i]))
            SalpFitness[i] = fitness
            if fitness < FoodFitness:
                FoodFitness = fitness
                FoodPosition = SalpPositions[i].copy()

        Convergence_curve[Iteration] = FoodFitness

        if verbose:
            print(
                [
                    "At iteration "
                    + str(Iteration)
                    + " the best fitness is "
                    + str(FoodFitness)
                ]
            )

    timer_end = time.time()
    s.endTime = time.strftime("%Y-%m-%d-%H-%M-%S")
    s.executionTime = timer_end - timer_start
    s.convergence = Convergence_curve
    s.optimizer = "SSA"
    s.objfname = objf.__name__
    s.bestIndividual = FoodPosition.copy()
    s.best_score = float(FoodFitness)
    s.best = s.best_score
    s.lb = lb.copy()
    s.ub = ub.copy()
    s.dim = dim
    s.popnum = pop_size_arg
    s.maxiers = Max_iteration

    return s
