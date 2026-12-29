# -*- coding: utf-8 -*-
"""Differential Evolution (DE).

Reference:
    R. Storn and K. Price, "Differential Evolution - A Simple and Efficient
    Heuristic for Global Optimization over Continuous Spaces," Journal of
    Global Optimization, vol. 11, pp. 341-359, 1997.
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


def _sample_distinct_triples(pop_size, idx):
    """Uniformly sample 3 distinct indices excluding idx[i] per row."""
    if pop_size >= 4:
        r1 = np.random.randint(0, pop_size - 1, pop_size)
        r1 += r1 >= idx

        lo1 = np.minimum(idx, r1)
        hi1 = np.maximum(idx, r1)
        r2 = np.random.randint(0, pop_size - 2, pop_size)
        r2 += r2 >= lo1
        r2 += r2 >= hi1

        a = np.minimum(lo1, r2)
        c = np.maximum(hi1, r2)
        b = lo1 + hi1 + r2 - a - c
        r3 = np.random.randint(0, pop_size - 3, pop_size)
        r3 += r3 >= a
        r3 += r3 >= b
        r3 += r3 >= c
        return r1, r2, r3

    r1 = np.random.randint(0, pop_size, pop_size)
    r2 = np.random.randint(0, pop_size, pop_size)
    r3 = np.random.randint(0, pop_size, pop_size)
    return r1, r2, r3


def DE(objf, lb, ub, dim, PopSize, iters, verbose=True):
    """Differential Evolution (DE/rand/1/bin) algorithm."""
    if dim < 1 or PopSize < 1 or iters < 1:
        raise ValueError("dim, PopSize, and iters must be positive")

    mutation_factor = 0.5
    crossover_ratio = 0.7
    stopping_func = None

    lb = _as_bounds(lb, dim, "lb")
    ub = _as_bounds(ub, dim, "ub")
    if np.any(lb > ub):
        raise ValueError("lb must be less than or equal to ub")

    s = solution()

    # Initialize population vectorized within bounds
    span = ub - lb
    population = np.random.uniform(0.0, 1.0, (PopSize, dim)) * span + lb
    np.clip(population, lb, ub, out=population)

    population_fitness = np.full(PopSize, float("inf"), dtype=float)
    best_fitness = float("inf")
    best_pos = population[0].copy()

    convergence_curve = np.zeros(iters, dtype=float)

    if verbose:
        print('DE is optimizing  "' + objf.__name__ + '"')

    timerStart = time.time()
    s.startTime = time.strftime("%Y-%m-%d-%H-%M-%S")

    # Evaluate initial population
    for i in range(PopSize):
        fitness = float(objf(population[i]))
        population_fitness[i] = fitness
        if fitness < best_fitness:
            best_fitness = fitness
            best_pos = population[i].copy()

    idx = np.arange(PopSize)

    t = 0
    while t < iters:
        if stopping_func is not None and stopping_func(best_fitness, best_pos, t):
            convergence_curve[t:] = best_fitness
            break

        # 1. Vectorized distinct index selection and mutation
        r1, r2, r3 = _sample_distinct_triples(PopSize, idx)
        mutants = population[r1] + mutation_factor * (population[r2] - population[r3])

        # 2. Vectorized binomial crossover and clipping
        mask = np.random.random((PopSize, dim)) <= crossover_ratio
        trials = np.where(mask, mutants, population)
        np.clip(trials, lb, ub, out=trials)

        # 3. Evaluation and replacement
        for i in range(PopSize):
            mutant_fitness = float(objf(trials[i]))
            if mutant_fitness < population_fitness[i]:
                population[i] = trials[i]
                population_fitness[i] = mutant_fitness

                if mutant_fitness < best_fitness:
                    best_fitness = mutant_fitness
                    best_pos = trials[i].copy()

        convergence_curve[t] = best_fitness
        if verbose:
            print(
                ["At iteration " + str(t + 1) + " the best fitness is " + str(best_fitness)]
            )

        t += 1

    timerEnd = time.time()
    s.endTime = time.strftime("%Y-%m-%d-%H-%M-%S")
    s.executionTime = timerEnd - timerStart
    s.convergence = convergence_curve
    s.optimizer = "DE"
    s.objfname = objf.__name__
    s.leader_solution = best_pos.copy()
    s.bestIndividual = best_pos.copy()
    s.best_score = float(best_fitness)
    s.best = s.best_score
    s.lb = lb.copy()
    s.ub = ub.copy()
    s.dim = int(dim)
    s.popnum = int(PopSize)
    s.maxiers = int(iters)

    return s
