# -*- coding: utf-8 -*-
"""Cuckoo Search (CS).

Reference:
    X.-S. Yang and S. Deb, "Cuckoo search via Levy flights,"
    World Congress on Nature & Biologically Inspired Computing (NaBIC), 2009.
"""
import math
import time

import numpy as np

from EvoloPy.solution import solution

_LEVY_BETA = 1.5
_LEVY_SIGMA = (
    math.gamma(1.0 + _LEVY_BETA)
    * math.sin(math.pi * _LEVY_BETA / 2.0)
    / (math.gamma((1.0 + _LEVY_BETA) / 2.0) * _LEVY_BETA * 2.0 ** ((_LEVY_BETA - 1.0) / 2.0))
) ** (1.0 / _LEVY_BETA)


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


def get_cuckoos(nest, best, lb, ub, n, dim):
    """Perform vectorized Levy-flight updates across all nests."""
    lb_arr = _as_bounds(lb, dim, "lb")
    ub_arr = _as_bounds(ub, dim, "ub")

    u = np.random.standard_normal((n, dim)) * _LEVY_SIGMA
    v = np.random.standard_normal((n, dim))
    step = u / np.power(np.abs(v), 1.0 / _LEVY_BETA)
    stepsize = 0.01 * (step * (nest - best))
    tempnest = nest + stepsize * np.random.standard_normal((n, dim))
    np.clip(tempnest, lb_arr, ub_arr, out=tempnest)
    return tempnest


def get_best_nest(nest, newnest, fitness, n, dim, objf):
    """Evaluate new nests and keep improvements."""
    tempnest = np.copy(nest)

    for j in range(n):
        fnew = float(objf(newnest[j]))
        if fnew <= fitness[j]:
            fitness[j] = fnew
            tempnest[j] = newnest[j]

    best_idx = int(np.argmin(fitness))
    fmin = float(fitness[best_idx])
    bestlocal = tempnest[best_idx].copy()

    return fmin, bestlocal, tempnest, fitness


def empty_nests(nest, pa, n, dim):
    """Replace discovered nests by constructing new solutions."""
    K = np.random.random((n, dim)) > pa
    stepsize = np.random.random() * (
        nest[np.random.permutation(n)] - nest[np.random.permutation(n)]
    )
    return nest + stepsize * K


def CS(objf, lb, ub, dim, n, N_IterTotal, verbose=True):
    """Cuckoo Search (CS) optimizer."""
    if dim < 1 or n < 1 or N_IterTotal < 1:
        raise ValueError("dim, PopSize, and iters must be positive")

    # Discovery rate of alien eggs/solutions
    pa = 0.25

    lb = _as_bounds(lb, dim, "lb")
    ub = _as_bounds(ub, dim, "ub")
    if np.any(lb > ub):
        raise ValueError("lb must be less than or equal to ub")

    # Initialize nests vectorized within bounds
    nest = np.random.uniform(0.0, 1.0, (n, dim)) * (ub - lb) + lb
    np.clip(nest, lb, ub, out=nest)

    bestnest = nest[0].copy()
    fitness = np.full(n, float("inf"), dtype=float)
    convergence = np.zeros(N_IterTotal, dtype=float)

    s = solution()

    if verbose:
        print('CS is optimizing  "' + objf.__name__ + '"')

    timerStart = time.time()
    s.startTime = time.strftime("%Y-%m-%d-%H-%M-%S")

    fmin, bestnest, nest, fitness = get_best_nest(nest, nest, fitness, n, dim, objf)

    for iter_idx in range(N_IterTotal):
        # Generate new solutions via Levy flights
        new_nest = get_cuckoos(nest, bestnest, lb, ub, n, dim)

        # Evaluate new solutions and find best
        fnew, best, nest, fitness = get_best_nest(nest, new_nest, fitness, n, dim, objf)

        # Discovery and randomization
        new_nest = empty_nests(new_nest, pa, n, dim)
        np.clip(new_nest, lb, ub, out=new_nest)

        # Evaluate new solutions and find best
        fnew, best, nest, fitness = get_best_nest(nest, new_nest, fitness, n, dim, objf)

        if fnew < fmin:
            fmin = fnew
            bestnest = best.copy()

        if verbose:
            print(["At iteration " + str(iter_idx) + " the best fitness is " + str(fmin)])
        convergence[iter_idx] = fmin

    timerEnd = time.time()
    s.endTime = time.strftime("%Y-%m-%d-%H-%M-%S")
    s.executionTime = timerEnd - timerStart
    s.convergence = convergence
    s.optimizer = "CS"
    s.objfname = objf.__name__
    s.bestIndividual = bestnest.copy()
    s.best_score = float(fmin)
    s.best = s.best_score
    s.lb = lb.copy()
    s.ub = ub.copy()
    s.dim = int(dim)
    s.popnum = int(n)
    s.maxiers = int(N_IterTotal)

    return s
