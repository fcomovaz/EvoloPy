# -*- coding: utf-8 -*-
"""Harris Hawks Optimization (HHO).

Reference:
    A. A. Heidari, S. Mirjalili, H. Faris, I. Aljarah, M. Mafarja, and H. Chen,
    "Harris hawks optimization: Algorithm and applications," Future Generation
    Computer Systems, vol. 97, pp. 849-872, 2019.
    DOI: https://doi.org/10.1016/j.future.2019.02.028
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


def Levy(dim):
    """Draw a 1-D Levy flight step vector."""
    u = 0.01 * np.random.standard_normal(dim) * _LEVY_SIGMA
    v = np.random.standard_normal(dim)
    return u / np.power(np.abs(v), 1.0 / _LEVY_BETA)


def _levy_batch(k, dim):
    """Draw a batch of k Levy flight step vectors of length dim."""
    u = 0.01 * np.random.standard_normal((k, dim)) * _LEVY_SIGMA
    v = np.random.standard_normal((k, dim))
    return u / np.power(np.abs(v), 1.0 / _LEVY_BETA)


def _apply_rapid_dives(objf, X, fitness_arr, dive_idx, base, lb, ub, dim):
    """Evaluate rapid-dive candidates X1, generating Levy X2 only on failures."""
    X1 = np.clip(base, lb, ub)
    fail_local = []
    for local_k, hi in enumerate(dive_idx):
        if float(objf(X1[local_k])) < fitness_arr[hi]:
            X[hi] = X1[local_k]
        else:
            fail_local.append(local_k)

    if fail_local:
        fk = len(fail_local)
        fail_arr = np.asarray(fail_local, dtype=int)
        fail_hi = dive_idx[fail_arr]
        X2 = base[fail_arr] + np.random.standard_normal((fk, dim)) * _levy_batch(fk, dim)
        np.clip(X2, lb, ub, out=X2)
        for idx2, hi in enumerate(fail_hi):
            if float(objf(X2[idx2])) < fitness_arr[hi]:
                X[hi] = X2[idx2]


def HHO(objf, lb, ub, dim, SearchAgents_no, Max_iter, verbose=True):
    """Harris Hawks Optimization (HHO) optimizer."""
    if dim < 1 or SearchAgents_no < 1 or Max_iter < 1:
        raise ValueError("dim, PopSize, and iters must be positive")

    lb = _as_bounds(lb, dim, "lb")
    ub = _as_bounds(ub, dim, "ub")
    if np.any(lb > ub):
        raise ValueError("lb must be less than or equal to ub")

    span = ub - lb

    # Initialize the locations of Harris' hawks
    X = np.random.uniform(0.0, 1.0, (SearchAgents_no, dim)) * span + lb
    np.clip(X, lb, ub, out=X)

    Rabbit_Location = X[0].copy()
    Rabbit_Energy = float("inf")
    fitness_arr = np.full(SearchAgents_no, float("inf"), dtype=float)
    convergence_curve = np.zeros(Max_iter, dtype=float)

    s = solution()

    if verbose:
        print('HHO is now tackling  "' + objf.__name__ + '"')

    timerStart = time.time()
    s.startTime = time.strftime("%Y-%m-%d-%H-%M-%S")

    for t in range(Max_iter):
        # Clip entire flock once per iteration
        np.clip(X, lb, ub, out=X)

        for i in range(SearchAgents_no):
            fitness = float(objf(X[i]))
            fitness_arr[i] = fitness
            if fitness < Rabbit_Energy:
                Rabbit_Energy = fitness
                Rabbit_Location = X[i].copy()

        E1 = 2.0 * (1.0 - (t / Max_iter))
        X_mean = X.mean(axis=0)

        E0 = 2.0 * np.random.random(SearchAgents_no) - 1.0
        Escaping_Energy = E1 * E0
        abs_E = np.abs(Escaping_Energy)
        q = np.random.random(SearchAgents_no)
        r = np.random.random(SearchAgents_no)
        Jump_strength = 2.0 * (1.0 - np.random.random(SearchAgents_no))
        rand_idx = np.random.randint(0, SearchAgents_no, SearchAgents_no)

        m_exp = abs_E >= 1.0
        m_exp_1 = m_exp & (q < 0.5)
        m_exp_2 = m_exp & (q >= 0.5)

        m_exploit = ~m_exp
        m_hard = m_exploit & (r >= 0.5) & (abs_E < 0.5)
        m_soft = m_exploit & (r >= 0.5) & (abs_E >= 0.5)
        m_soft_dive = m_exploit & (r < 0.5) & (abs_E >= 0.5)
        m_hard_dive = m_exploit & (r < 0.5) & (abs_E < 0.5)

        # Exploration Eq. (1)
        if np.any(m_exp_1):
            k = int(np.sum(m_exp_1))
            X_rand = X[rand_idx[m_exp_1]]
            r_a = np.random.random(k)[:, None]
            r_b = np.random.random(k)[:, None]
            X[m_exp_1] = X_rand - r_a * np.abs(X_rand - 2.0 * r_b * X[m_exp_1])

        if np.any(m_exp_2):
            k = int(np.sum(m_exp_2))
            r_a = np.random.random(k)[:, None]
            r_b = np.random.random(k)[:, None]
            X[m_exp_2] = (Rabbit_Location - X_mean) - r_a * (span * r_b + lb)

        # Hard besiege Eq. (6)
        if np.any(m_hard):
            X[m_hard] = Rabbit_Location - Escaping_Energy[m_hard, None] * np.abs(
                Rabbit_Location - X[m_hard]
            )

        # Soft besiege Eq. (4)
        if np.any(m_soft):
            X[m_soft] = (Rabbit_Location - X[m_soft]) - Escaping_Energy[m_soft, None] * np.abs(
                Jump_strength[m_soft, None] * Rabbit_Location - X[m_soft]
            )

        # Soft besiege with rapid dives Eq. (10)
        soft_dive_idx = np.flatnonzero(m_soft_dive)
        if soft_dive_idx.size > 0:
            base = Rabbit_Location - Escaping_Energy[soft_dive_idx, None] * np.abs(
                Jump_strength[soft_dive_idx, None] * Rabbit_Location - X[soft_dive_idx]
            )
            _apply_rapid_dives(objf, X, fitness_arr, soft_dive_idx, base, lb, ub, dim)

        # Hard besiege with rapid dives Eq. (11)
        hard_dive_idx = np.flatnonzero(m_hard_dive)
        if hard_dive_idx.size > 0:
            base = Rabbit_Location - Escaping_Energy[hard_dive_idx, None] * np.abs(
                Jump_strength[hard_dive_idx, None] * Rabbit_Location - X_mean
            )
            _apply_rapid_dives(objf, X, fitness_arr, hard_dive_idx, base, lb, ub, dim)

        convergence_curve[t] = Rabbit_Energy
        if verbose:
            print(
                [
                    "At iteration "
                    + str(t)
                    + " the best fitness is "
                    + str(Rabbit_Energy)
                ]
            )

    timerEnd = time.time()
    s.endTime = time.strftime("%Y-%m-%d-%H-%M-%S")
    s.executionTime = timerEnd - timerStart
    s.convergence = convergence_curve
    s.optimizer = "HHO"
    s.objfname = objf.__name__
    s.bestIndividual = Rabbit_Location.copy()
    s.best_score = float(Rabbit_Energy)
    s.best = s.best_score
    s.lb = lb.copy()
    s.ub = ub.copy()
    s.dim = int(dim)
    s.popnum = int(SearchAgents_no)
    s.maxiers = int(Max_iter)

    return s
