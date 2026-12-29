# -*- coding: utf-8 -*-
"""Bat Algorithm (BAT).

Reference:
    X.-S. Yang, "A New Metaheuristic Bat-Inspired Algorithm,"
    Nature Inspired Cooperative Strategies for Optimization (NICSO), 2010.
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


def BAT(objf, lb, ub, dim, N, Max_iteration, verbose=True):
    """Bat Algorithm (BAT) optimizer."""
    if dim < 1 or N < 1 or Max_iteration < 1:
        raise ValueError("dim, PopSize, and iters must be positive")

    n = N
    d = dim
    N_gen = Max_iteration

    lb = _as_bounds(lb, dim, "lb")
    ub = _as_bounds(ub, dim, "ub")
    if np.any(lb > ub):
        raise ValueError("lb must be less than or equal to ub")

    A = 0.5  # Loudness
    r = 0.5  # Pulse rate
    Qmin = 0.0  # Frequency minimum
    Qmax = 2.0  # Frequency maximum

    # Pre-allocated arrays
    Q = np.empty(n, dtype=float)
    v = np.zeros((n, d), dtype=float)
    S = np.empty((n, d), dtype=float)
    Fitness = np.empty(n, dtype=float)
    tmp_vec = np.empty(d, dtype=float)
    Convergence_curve = np.zeros(N_gen, dtype=float)

    # Initialize population vectorized within bounds
    Sol = np.random.uniform(0.0, 1.0, (n, d)) * (ub - lb) + lb
    np.clip(Sol, lb, ub, out=Sol)

    s = solution()
    if verbose:
        print('BAT is optimizing  "' + objf.__name__ + '"')

    timerStart = time.time()
    s.startTime = time.strftime("%Y-%m-%d-%H-%M-%S")

    # Evaluate initial random solutions
    for i in range(n):
        Fitness[i] = float(objf(Sol[i]))

    best = Sol[0].copy()
    fmin = float("inf")
    I = int(np.argmin(Fitness))
    if Fitness[I] < fmin:
        best = Sol[I].copy()
        fmin = float(Fitness[I])

    # Main loop
    for t in range(N_gen):
        Q = Qmin + (Qmin - Qmax) * np.random.random(n)
        u_pulse = np.random.random(n)
        u_accept = np.random.random(n)
        pulse_mask = u_pulse > r
        n_pulse = int(np.sum(pulse_mask))
        if n_pulse > 0:
            pulse_noise = 0.001 * np.random.standard_normal((n_pulse, d))
            pulse_idx = 0

        for i in range(n):
            np.subtract(Sol[i], best, out=tmp_vec)
            tmp_vec *= Q[i]
            v[i] += tmp_vec
            np.add(Sol[i], v[i], out=S[i])

            np.clip(Sol[i], lb, ub, out=Sol[i])

            if pulse_mask[i]:
                np.add(best, pulse_noise[pulse_idx], out=S[i])
                pulse_idx += 1

            np.clip(S[i], lb, ub, out=S[i])

            Fnew = float(objf(S[i]))

            if (Fnew <= Fitness[i]) and (u_accept[i] < A):
                np.copyto(Sol[i], S[i])
                Fitness[i] = Fnew

            if Fnew <= fmin:
                np.copyto(best, S[i])
                fmin = Fnew

        Convergence_curve[t] = fmin

        if verbose:
            print(["At iteration " + str(t) + " the best fitness is " + str(fmin)])

    timerEnd = time.time()
    s.endTime = time.strftime("%Y-%m-%d-%H-%M-%S")
    s.executionTime = timerEnd - timerStart
    s.convergence = Convergence_curve
    s.optimizer = "BAT"
    s.objfname = objf.__name__
    s.bestIndividual = best.copy()
    s.best_score = float(fmin)
    s.best = s.best_score
    s.lb = lb.copy()
    s.ub = ub.copy()
    s.dim = int(dim)
    s.popnum = int(n)
    s.maxiers = int(N_gen)

    return s
