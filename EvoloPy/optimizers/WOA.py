# -*- coding: utf-8 -*-
"""Whale Optimization Algorithm (WOA).

Reference:
    S. Mirjalili and A. Lewis, "The Whale Optimization Algorithm",
    Advances in Engineering Software, vol. 95, pp. 51-67, 2016.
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


def WOA(objf, lb, ub, dim, PopSize, iters, verbose=True):
    dim = int(dim)
    SearchAgents_no = int(PopSize)
    Max_iter = int(iters)
    if dim < 1 or SearchAgents_no < 1 or Max_iter < 1:
        raise ValueError("dim, PopSize, and iters must be positive")

    lb = _as_bounds(lb, dim, "lb")
    ub = _as_bounds(ub, dim, "ub")
    if np.any(lb > ub):
        raise ValueError("lb must be less than or equal to ub")

    Positions = (
        np.random.uniform(0.0, 1.0, (SearchAgents_no, dim)) * (ub - lb) + lb
    )
    np.clip(Positions, lb, ub, out=Positions)

    Leader_pos = Positions[0].copy()
    Leader_score = float("inf")

    convergence_curve = np.zeros(Max_iter, dtype=float)
    b = 1.0
    two_pi = 2.0 * math.pi
    col_idx = np.arange(dim)[None, :]

    s = solution()

    if verbose:
        print('WOA is optimizing  "' + objf.__name__ + '"')

    timer_start = time.time()
    s.startTime = time.strftime("%Y-%m-%d-%H-%M-%S")

    for t in range(Max_iter):
        np.clip(Positions, lb, ub, out=Positions)

        for i in range(SearchAgents_no):
            fitness = float(objf(Positions[i]))
            if fitness < Leader_score:
                Leader_score = fitness
                Leader_pos = Positions[i].copy()

        # a decreases linearly from 2 to 0 in Eq. (2.3)
        a = 2.0 - t * (2.0 / Max_iter)
        # a2 linearly decreases from -1 to -2 to calculate l in Eq. (3.12)
        a2 = -1.0 + t * (-1.0 / Max_iter)

        pos_old = Positions.copy()
        r1 = np.random.random((SearchAgents_no, 1))
        r2 = np.random.random((SearchAgents_no, 1))
        l_param = (a2 - 1.0) * np.random.random((SearchAgents_no, 1)) + 1.0
        p = np.random.random((SearchAgents_no, 1))

        A = 2.0 * a * r1 - a  # Eq. (2.3)
        C = 2.0 * r2  # Eq. (2.4)

        spiral = (p >= 0.5).ravel()
        abs_A = np.abs(A).ravel()
        encircle = (~spiral) & (abs_A < 1.0)
        search = (~spiral) & (abs_A >= 1.0)

        if np.any(spiral):
            l_s = l_param[spiral]
            dist = np.abs(Leader_pos - pos_old[spiral])
            Positions[spiral] = (
                dist * np.exp(b * l_s) * np.cos(l_s * two_pi) + Leader_pos
            )

        if np.any(encircle):
            d_leader = np.abs(C[encircle] * Leader_pos - pos_old[encircle])
            Positions[encircle] = Leader_pos - A[encircle] * d_leader

        if np.any(search):
            n_search = int(np.sum(search))
            rand_idx = np.random.randint(
                0, SearchAgents_no, size=(n_search, dim)
            )
            x_rand = pos_old[rand_idx, col_idx]
            d_rand = np.abs(C[search] * x_rand - pos_old[search])
            Positions[search] = x_rand - A[search] * d_rand

        convergence_curve[t] = Leader_score

        if verbose:
            print(
                [
                    "At iteration "
                    + str(t)
                    + " the best fitness is "
                    + str(Leader_score)
                ]
            )

    timer_end = time.time()
    s.endTime = time.strftime("%Y-%m-%d-%H-%M-%S")
    s.executionTime = timer_end - timer_start
    s.convergence = convergence_curve
    s.optimizer = "WOA"
    s.objfname = objf.__name__
    s.bestIndividual = Leader_pos.copy()
    s.best_score = float(Leader_score)
    s.best = s.best_score
    s.lb = lb.copy()
    s.ub = ub.copy()
    s.dim = dim
    s.popnum = SearchAgents_no
    s.maxiers = Max_iter

    return s
