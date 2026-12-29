# -*- coding: utf-8 -*-
"""Particle Swarm Optimization (PSO).

Reference:
    J. Kennedy and R. Eberhart, "Particle swarm optimization,"
    Proceedings of ICNN'95 - International Conference on Neural Networks, 1995.
"""
import time
from typing import Callable, Sequence, Union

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


def PSO(
    objf: Callable,
    lb: Union[float, Sequence[float]],
    ub: Union[float, Sequence[float]],
    dim: int,
    PopSize: int,
    iters: int,
    verbose: bool = True,
) -> solution:
    """
    Particle Swarm Optimization (PSO) algorithm.

    Parameters
    ----------
    objf : callable
        The objective function to be minimized.
    lb : float or sequence of float
        Lower bounds for decision variables.
    ub : float or sequence of float
        Upper bounds for decision variables.
    dim : int
        Problem dimension.
    PopSize : int
        Population size.
    iters : int
        Maximum number of iterations.
    verbose : bool, optional
        If True, print progress banners and per-iteration fitness.

    Returns
    -------
    s : solution
        Solution containing optimization results.
    """
    if dim < 1 or PopSize < 1 or iters < 1:
        raise ValueError("dim, PopSize, and iters must be positive")

    # PSO parameters
    Vmax = 6.0
    wMax = 0.9
    wMin = 0.2
    c1 = 2.0
    c2 = 2.0

    lb = _as_bounds(lb, dim, "lb")
    ub = _as_bounds(ub, dim, "ub")
    if np.any(lb > ub):
        raise ValueError("lb must be less than or equal to ub")

    s = solution()

    # Initialize positions and velocities
    pos = np.random.uniform(0.0, 1.0, (PopSize, dim)) * (ub - lb) + lb
    np.clip(pos, lb, ub, out=pos)
    vel = np.zeros((PopSize, dim), dtype=float)

    # Initialize personal and global best positions and scores
    pBestScore = np.full(PopSize, float("inf"), dtype=float)
    pBest = pos.copy()
    gBestScore = float("inf")
    gBest = pos[0].copy()

    # Pre-allocated scratch buffers
    r1 = np.empty((PopSize, dim), dtype=float)
    r2 = np.empty((PopSize, dim), dtype=float)
    tmp = np.empty((PopSize, dim), dtype=float)

    # Initialize convergence tracking
    convergence_curve = np.zeros(iters, dtype=float)

    if verbose:
        print('PSO is optimizing  "' + objf.__name__ + '"')

    # Start timing
    timerStart = time.time()
    s.startTime = time.strftime("%Y-%m-%d-%H-%M-%S")

    w_step = (wMax - wMin) / iters

    # Main loop
    for l in range(iters):
        w = wMax - l * w_step

        # Clip entire swarm once per iteration
        np.clip(pos, lb, ub, out=pos)

        # Evaluate fitness and update personal/global bests
        for i in range(PopSize):
            fitness = float(objf(pos[i]))

            if fitness < pBestScore[i]:
                pBestScore[i] = fitness
                np.copyto(pBest[i], pos[i])

            if fitness < gBestScore:
                gBestScore = fitness
                np.copyto(gBest, pos[i])

        # Update velocities and positions in-place using pre-allocated buffers
        r1[:] = np.random.random((PopSize, dim))
        r2[:] = np.random.random((PopSize, dim))

        vel *= w
        np.subtract(pBest, pos, out=tmp)
        tmp *= r1
        tmp *= c1
        vel += tmp

        np.subtract(gBest, pos, out=tmp)
        tmp *= r2
        tmp *= c2
        vel += tmp

        np.clip(vel, -Vmax, Vmax, out=vel)
        pos += vel

        # Record best fitness
        convergence_curve[l] = gBestScore

        if verbose:
            print(
                ["At iteration " + str(l + 1) + " the best fitness is " + str(gBestScore)]
            )

    # End timing
    timerEnd = time.time()
    s.endTime = time.strftime("%Y-%m-%d-%H-%M-%S")
    s.executionTime = timerEnd - timerStart

    # Record results
    s.convergence = convergence_curve
    s.optimizer = "PSO"
    s.objfname = objf.__name__
    s.bestIndividual = gBest.copy()
    s.best_score = float(gBestScore)
    s.best = s.best_score
    s.lb = lb.copy()
    s.ub = ub.copy()
    s.dim = int(dim)
    s.popnum = int(PopSize)
    s.maxiers = int(iters)

    return s
