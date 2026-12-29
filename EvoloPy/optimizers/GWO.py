# -*- coding: utf-8 -*-
"""Grey Wolf Optimizer (GWO).

Reference:
    S. Mirjalili, S. M. Mirjalili, and A. Lewis, "Grey Wolf Optimizer",
    Advances in Engineering Software, vol. 69, pp. 46-61, 2014.
"""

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


def GWO(objf, lb, ub, dim, PopSize, iters, verbose=True):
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

    # Initialize alpha, beta, and delta from a clipped in-bounds candidate.
    Alpha_pos = Positions[0].copy()
    Alpha_score = float("inf")

    Beta_pos = Positions[0].copy()
    Beta_score = float("inf")

    Delta_pos = Positions[0].copy()
    Delta_score = float("inf")

    shape = (SearchAgents_no, dim)
    A = np.empty(shape, dtype=float)
    C = np.empty(shape, dtype=float)
    D = np.empty(shape, dtype=float)
    X_sum = np.empty(shape, dtype=float)

    Convergence_curve = np.zeros(Max_iter, dtype=float)
    s = solution()

    if verbose:
        print('GWO is optimizing  "' + objf.__name__ + '"')

    timer_start = time.time()
    s.startTime = time.strftime("%Y-%m-%d-%H-%M-%S")

    for l in range(Max_iter):
        np.clip(Positions, lb, ub, out=Positions)

        for i in range(SearchAgents_no):
            fitness = float(objf(Positions[i]))

            if fitness < Alpha_score:
                Delta_score = Beta_score
                Delta_pos = Beta_pos.copy()
                Beta_score = Alpha_score
                Beta_pos = Alpha_pos.copy()
                Alpha_score = fitness
                Alpha_pos = Positions[i].copy()
            elif fitness > Alpha_score and fitness < Beta_score:
                Delta_score = Beta_score
                Delta_pos = Beta_pos.copy()
                Beta_score = fitness
                Beta_pos = Positions[i].copy()
            elif (
                fitness > Alpha_score
                and fitness > Beta_score
                and fitness < Delta_score
            ):
                Delta_score = fitness
                Delta_pos = Positions[i].copy()

        # a decreases linearly from 2 to 0
        a = 2.0 - l * (2.0 / Max_iter)
        two_a = 2.0 * a

        # Vectorized Eqs. (3.3)-(3.7) for Alpha, Beta, and Delta contributions
        r1 = np.random.random(shape)
        r2 = np.random.random(shape)
        np.multiply(r1, two_a, out=A)
        A -= a
        np.multiply(r2, 2.0, out=C)
        np.multiply(C, Alpha_pos, out=D)
        D -= Positions
        np.abs(D, out=D)
        np.multiply(A, D, out=D)
        np.subtract(Alpha_pos, D, out=X_sum)

        r1 = np.random.random(shape)
        r2 = np.random.random(shape)
        np.multiply(r1, two_a, out=A)
        A -= a
        np.multiply(r2, 2.0, out=C)
        np.multiply(C, Beta_pos, out=D)
        D -= Positions
        np.abs(D, out=D)
        np.multiply(A, D, out=D)
        np.subtract(Beta_pos, D, out=D)
        X_sum += D

        r1 = np.random.random(shape)
        r2 = np.random.random(shape)
        np.multiply(r1, two_a, out=A)
        A -= a
        np.multiply(r2, 2.0, out=C)
        np.multiply(C, Delta_pos, out=D)
        D -= Positions
        np.abs(D, out=D)
        np.multiply(A, D, out=D)
        np.subtract(Delta_pos, D, out=D)
        X_sum += D

        np.multiply(X_sum, 1.0 / 3.0, out=Positions)

        Convergence_curve[l] = Alpha_score

        if verbose:
            print(
                [
                    "At iteration "
                    + str(l)
                    + " the best fitness is "
                    + str(Alpha_score)
                ]
            )

    timer_end = time.time()
    s.endTime = time.strftime("%Y-%m-%d-%H-%M-%S")
    s.executionTime = timer_end - timer_start
    s.convergence = Convergence_curve
    s.optimizer = "GWO"
    s.objfname = objf.__name__
    s.bestIndividual = Alpha_pos.copy()
    s.best_score = float(Alpha_score)
    s.best = s.best_score
    s.lb = lb.copy()
    s.ub = ub.copy()
    s.dim = dim
    s.popnum = SearchAgents_no
    s.maxiers = Max_iter

    return s
