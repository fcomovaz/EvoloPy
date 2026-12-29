# -*- coding: utf-8 -*-
"""Sine Cosine Algorithm (SCA).

Reference:
    S. Mirjalili, "SCA: A Sine Cosine Algorithm for solving optimization
    problems," Knowledge-Based Systems, vol. 96, pp. 120-133, 2016.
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


def SCA(objf, lb, ub, dim, SearchAgents_no, Max_iter, verbose=True):
    """Sine Cosine Algorithm (SCA) optimizer."""
    if dim < 1 or SearchAgents_no < 1 or Max_iter < 1:
        raise ValueError("dim, PopSize, and iters must be positive")

    lb = _as_bounds(lb, dim, "lb")
    ub = _as_bounds(ub, dim, "ub")
    if np.any(lb > ub):
        raise ValueError("lb must be less than or equal to ub")

    # Initialize positions vectorized within bounds
    Positions = np.random.uniform(0.0, 1.0, (SearchAgents_no, dim)) * (ub - lb) + lb
    np.clip(Positions, lb, ub, out=Positions)

    Dest_pos = Positions[0].copy()
    Dest_score = float("inf")
    Convergence_curve = np.zeros(Max_iter, dtype=float)

    s = solution()

    if verbose:
        print('SCA is optimizing  "' + objf.__name__ + '"')

    timerStart = time.time()
    s.startTime = time.strftime("%Y-%m-%d-%H-%M-%S")

    a = 2.0
    two_pi = 2.0 * np.pi
    r1_step = a / Max_iter

    for l in range(Max_iter):
        np.clip(Positions, lb, ub, out=Positions)

        for i in range(SearchAgents_no):
            fitness = float(objf(Positions[i]))
            if fitness < Dest_score:
                Dest_score = fitness
                Dest_pos = Positions[i].copy()

        # Eq. (3.4)
        r1 = a - l * r1_step

        # Vectorized Eq. (3.1)-(3.3)
        r2 = two_pi * np.random.random((SearchAgents_no, dim))
        r3 = 2.0 * np.random.random((SearchAgents_no, dim))
        r4 = np.random.random((SearchAgents_no, dim))
        trig = np.where(r4 < 0.5, np.sin(r2), np.cos(r2))
        Positions += r1 * trig * np.abs(r3 * Dest_pos - Positions)

        Convergence_curve[l] = Dest_score

        if verbose:
            print(
                ["At iteration " + str(l) + " the best fitness is " + str(Dest_score)]
            )

    timerEnd = time.time()
    s.endTime = time.strftime("%Y-%m-%d-%H-%M-%S")
    s.executionTime = timerEnd - timerStart
    s.convergence = Convergence_curve
    s.optimizer = "SCA"
    s.objfname = objf.__name__
    s.bestIndividual = Dest_pos.copy()
    s.best_score = float(Dest_score)
    s.best = s.best_score
    s.lb = lb.copy()
    s.ub = ub.copy()
    s.dim = int(dim)
    s.popnum = int(SearchAgents_no)
    s.maxiers = int(Max_iter)

    return s
