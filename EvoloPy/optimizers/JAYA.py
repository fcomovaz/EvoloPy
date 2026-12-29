# -*- coding: utf-8 -*-
"""JAYA Algorithm.

Reference:
    R. V. Rao, "Jaya: A simple and new optimization algorithm for solving
    constrained and unconstrained optimization problems," International Journal
    of Industrial Engineering Computations, vol. 7, pp. 19-34, 2016.
"""
import time

import numpy as np

from EvoloPy.solution import solution


def _as_bounds(bound, dim, name):
    if isinstance(bound, np.ndarray) and bound.dtype == np.float64 and bound.ndim == 1 and bound.size == dim:
        return bound
    if np.isscalar(bound):
        values = np.full(dim, float(bound), dtype=float)
    else:
        values = np.asarray(bound, dtype=float).reshape(-1)
        if values.size == 1:
            values = np.full(dim, values.item(), dtype=float)
    if values.size != dim:
        raise ValueError(
            "{} must be a scalar or a sequence of length dim".format(name)
        )
    return values


def JAYA(objf, lb, ub, dim, SearchAgents_no, Max_iter, verbose=True):
    """JAYA optimizer."""
    if dim < 1 or SearchAgents_no < 1 or Max_iter < 1:
        raise ValueError("dim, PopSize, and iters must be positive")

    lb = _as_bounds(lb, dim, "lb")
    ub = _as_bounds(ub, dim, "ub")
    if np.any(lb > ub):
        raise ValueError("lb must be less than or equal to ub")

    # Initialize positions vectorized within bounds
    Positions = np.random.uniform(0.0, 1.0, (SearchAgents_no, dim)) * (ub - lb) + lb
    np.clip(Positions, lb, ub, out=Positions)

    Best_pos = Positions[0].copy()
    Best_score = float("inf")
    Worst_pos = Positions[0].copy()
    Worst_score = -float("inf")

    fitness_matrix = np.empty(SearchAgents_no, dtype=float)
    Convergence_curve = np.zeros(Max_iter, dtype=float)

    s = solution()

    if verbose:
        print('JAYA is optimizing  "' + objf.__name__ + '"')

    timerStart = time.time()
    s.startTime = time.strftime("%Y-%m-%d-%H-%M-%S")

    # Evaluate initial population
    for i in range(SearchAgents_no):
        fitness = float(objf(Positions[i]))
        fitness_matrix[i] = fitness
        if fitness < Best_score:
            Best_score = fitness
            Best_pos = Positions[i].copy()
        if fitness > Worst_score:
            Worst_score = fitness
            # Keep a live row view to match legacy EvoloPy JAYA behavior:
            # as Positions[worst_idx] improves, Worst_pos tracks it instead of
            # staying frozen at the initial random worst corner.
            Worst_pos = Positions[i]

    for l in range(Max_iter):
        # Vectorized JAYA update
        r1 = np.random.random((SearchAgents_no, dim))
        r2 = np.random.random((SearchAgents_no, dim))
        abs_pos = np.abs(Positions)
        New_Positions = (
            Positions
            + r1 * (Best_pos - abs_pos)
            - r2 * (Worst_pos - abs_pos)
        )
        np.clip(New_Positions, lb, ub, out=New_Positions)

        for i in range(SearchAgents_no):
            new_fitness = float(objf(New_Positions[i]))
            if new_fitness < fitness_matrix[i]:
                Positions[i] = New_Positions[i]
                fitness_matrix[i] = new_fitness

        best_idx = int(np.argmin(fitness_matrix))
        if fitness_matrix[best_idx] < Best_score:
            Best_score = float(fitness_matrix[best_idx])
            Best_pos = Positions[best_idx].copy()

        worst_idx = int(np.argmax(fitness_matrix))
        if fitness_matrix[worst_idx] > Worst_score:
            Worst_score = float(fitness_matrix[worst_idx])
            Worst_pos = Positions[worst_idx]

        Convergence_curve[l] = Best_score

        if verbose:
            print(
                ["At iteration " + str(l) + " the best fitness is " + str(Best_score)]
            )

    timerEnd = time.time()
    s.endTime = time.strftime("%Y-%m-%d-%H-%M-%S")
    s.executionTime = timerEnd - timerStart
    s.convergence = Convergence_curve
    s.optimizer = "JAYA"
    s.objfname = objf.__name__
    s.bestIndividual = Best_pos.copy()
    s.best_score = float(Best_score)
    s.best = s.best_score
    s.lb = lb.copy()
    s.ub = ub.copy()
    s.dim = int(dim)
    s.popnum = int(SearchAgents_no)
    s.maxiers = int(Max_iter)

    return s
