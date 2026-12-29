# -*- coding: utf-8 -*-
"""Genetic Algorithm (GA).

Reference:
    J. H. Holland, "Adaptation in Natural and Artificial Systems,"
    University of Michigan Press, 1975.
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


def _build_cumulative_probs(scores, popSize):
    scores_arr = np.asarray(scores, dtype=float)
    finite_mask = np.isfinite(scores_arr)
    if not np.any(finite_mask):
        return None
    max_score = np.max(scores_arr[finite_mask])
    inverted = np.where(finite_mask, max_score - scores_arr, 0.0)
    if np.all(inverted == inverted[0]):
        return None
    total = float(np.sum(inverted))
    if not np.isfinite(total) or total <= 0.0:
        return None
    cumulative_probs = np.cumsum(inverted / total)
    cumulative_probs[-1] = 1.0
    return cumulative_probs


def _select_parent_pairs(cumulative_probs, popSize, n_pairs):
    if popSize <= 1:
        zeros = np.zeros(n_pairs, dtype=int)
        return zeros, zeros

    if cumulative_probs is None:
        p1 = np.random.randint(0, popSize, n_pairs)
        p2 = np.random.randint(0, popSize - 1, n_pairs)
        p2 += p2 >= p1
        return p1, p2

    p1 = np.searchsorted(cumulative_probs, np.random.random(n_pairs), side="left")
    np.clip(p1, 0, popSize - 1, out=p1)
    p2 = np.searchsorted(cumulative_probs, np.random.random(n_pairs), side="left")
    np.clip(p2, 0, popSize - 1, out=p2)

    collisions = np.flatnonzero(p2 == p1)
    attempts = 0
    while collisions.size > 0 and attempts < 10:
        new_p2 = np.searchsorted(
            cumulative_probs, np.random.random(collisions.size), side="left"
        )
        np.clip(new_p2, 0, popSize - 1, out=new_p2)
        p2[collisions] = new_p2
        collisions = collisions[p2[collisions] == p1[collisions]]
        attempts += 1

    if collisions.size > 0:
        fallback = np.random.randint(0, popSize - 1, collisions.size)
        fallback += fallback >= p1[collisions]
        p2[collisions] = fallback

    return p1, p2


def crossoverPopulaton(population, scores, popSize, crossoverProbability, keep):
    """Perform roulette-wheel selection and single-point crossover across the population."""
    population = np.asarray(population)
    newPopulation = np.empty_like(population)
    keep = min(keep, popSize)
    if keep > 0:
        newPopulation[:keep] = population[:keep]

    remaining = popSize - keep
    if remaining <= 0:
        return newPopulation

    n_pairs = (remaining + 1) // 2
    dim = population.shape[1]

    cumulative_probs = _build_cumulative_probs(scores, popSize)
    p1_ids, p2_ids = _select_parent_pairs(cumulative_probs, popSize, n_pairs)

    parents1 = population[p1_ids]
    parents2 = population[p2_ids]
    do_cross = np.random.random(n_pairs) < crossoverProbability
    cross_points = np.random.randint(0, dim, n_pairs)
    col_idx = np.arange(dim)
    mask = (col_idx < cross_points[:, None]) | (~do_cross[:, None])

    offspring1 = np.where(mask, parents1, parents2)
    offspring2 = np.where(mask, parents2, parents1)

    if remaining % 2 == 0:
        newPopulation[keep::2] = offspring1
        newPopulation[keep + 1 :: 2] = offspring2
    else:
        newPopulation[keep::2] = offspring1
        newPopulation[keep + 1 :: 2] = offspring2[:-1]

    return newPopulation


def mutatePopulaton(population, popSize, mutationProbability, keep, lb, ub):
    """Mutate non-elite individuals in-place according to mutationProbability."""
    if keep >= popSize:
        return

    n_candidates = popSize - keep
    mut_mask = np.random.random(n_candidates) < mutationProbability
    selected = np.flatnonzero(mut_mask) + keep
    n_mut = selected.size
    if n_mut == 0:
        return

    dim = population.shape[1]
    lb_arr = _as_bounds(lb, dim, "lb")
    ub_arr = _as_bounds(ub, dim, "ub")
    cols = np.random.randint(0, dim, n_mut)
    population[selected, cols] = (
        lb_arr[cols] + np.random.random(n_mut) * (ub_arr[cols] - lb_arr[cols])
    )


def pairSelection(population, scores, popSize):
    """Select two distinct parents using roulette-wheel selection."""
    population = np.asarray(population)
    cumulative_probs = _build_cumulative_probs(scores, popSize)
    p1_ids, p2_ids = _select_parent_pairs(cumulative_probs, popSize, 1)
    return population[p1_ids[0]].copy(), population[p2_ids[0]].copy()


def crossover(individualLength, parent1, parent2):
    """Single-point crossover operator for a pair of individuals."""
    crossover_point = int(np.random.randint(0, individualLength))
    offspring1 = np.concatenate([parent1[:crossover_point], parent2[crossover_point:]])
    offspring2 = np.concatenate([parent2[:crossover_point], parent1[crossover_point:]])
    return offspring1, offspring2


def mutation(individual, individualLength, lb, ub):
    """Randomly mutate one gene of an individual within [lb, ub]."""
    mutationIndex = int(np.random.randint(0, individualLength))
    lo = float(lb[mutationIndex])
    hi = float(ub[mutationIndex])
    individual[mutationIndex] = lo + np.random.random() * (hi - lo)


def clearDups(Population, lb, ub):
    """Remove duplicate individuals and replace them with random individuals."""
    newPopulation = np.unique(Population, axis=0)
    oldLen = len(Population)
    newLen = len(newPopulation)

    if newLen < oldLen:
        nDuplicates = oldLen - newLen
        dim = Population.shape[1]
        lb_arr = _as_bounds(lb, dim, "lb")
        ub_arr = _as_bounds(ub, dim, "ub")
        randomIndividuals = (
            np.random.uniform(0.0, 1.0, (nDuplicates, dim)) * (ub_arr - lb_arr)
            + lb_arr
        )
        newPopulation = np.vstack((newPopulation, randomIndividuals))

    return newPopulation


def calculateCost(objf, population, popSize, lb, ub):
    """Clip the population to [lb, ub] and evaluate objective values."""
    scores = np.full(popSize, np.inf, dtype=float)
    dim = population.shape[1]
    lb_arr = _as_bounds(lb, dim, "lb")
    ub_arr = _as_bounds(ub, dim, "ub")
    np.clip(population, lb_arr, ub_arr, out=population)

    for i in range(popSize):
        scores[i] = float(objf(population[i]))

    return scores


def sortPopulation(population, scores):
    """Sort population and scores in ascending fitness order."""
    sortedIndices = np.argsort(scores)
    return population[sortedIndices], scores[sortedIndices]


def GA(objf, lb, ub, dim, popSize, iters, verbose=True):
    """Genetic Algorithm (GA) optimizer."""
    if dim < 1 or popSize < 1 or iters < 1:
        raise ValueError("dim, PopSize, and iters must be positive")

    cp = 1.0  # Crossover probability
    mp = 0.01  # Mutation probability
    keep = 2  # Elitism parameter
    effective_keep = min(keep, popSize)

    lb = _as_bounds(lb, dim, "lb")
    ub = _as_bounds(ub, dim, "ub")
    if np.any(lb > ub):
        raise ValueError("lb must be less than or equal to ub")

    s = solution()

    # Initialize population vectorized within bounds
    ga = np.random.uniform(0.0, 1.0, (popSize, dim)) * (ub - lb) + lb
    np.clip(ga, lb, ub, out=ga)

    bestIndividual = ga[0].copy()
    bestScore = float("inf")

    scores = np.random.uniform(0.0, 1.0, popSize)
    convergence_curve = np.zeros(iters, dtype=float)

    if verbose:
        print('GA is optimizing  "' + objf.__name__ + '"')

    timerStart = time.time()
    s.startTime = time.strftime("%Y-%m-%d-%H-%M-%S")

    for l in range(iters):
        ga = crossoverPopulaton(ga, scores, popSize, cp, effective_keep)
        mutatePopulaton(ga, popSize, mp, effective_keep, lb, ub)
        ga = clearDups(ga, lb, ub)
        scores = calculateCost(objf, ga, popSize, lb, ub)
        ga, scores = sortPopulation(ga, scores)

        if scores[0] < bestScore:
            bestScore = float(scores[0])
            bestIndividual = ga[0].copy()

        convergence_curve[l] = bestScore

        if verbose:
            print("At iteration {} the best fitness is {}".format(l + 1, bestScore))

    timerEnd = time.time()
    s.endTime = time.strftime("%Y-%m-%d-%H-%M-%S")
    s.executionTime = timerEnd - timerStart

    s.convergence = convergence_curve
    s.optimizer = "GA"
    s.objfname = objf.__name__
    s.bestIndividual = bestIndividual.copy()
    s.best_score = float(bestScore)
    s.best = s.best_score
    s.lb = lb.copy()
    s.ub = ub.copy()
    s.dim = int(dim)
    s.popnum = int(popSize)
    s.maxiers = int(iters)

    return s
