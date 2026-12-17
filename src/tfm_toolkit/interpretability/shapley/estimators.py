"""Subset plans and marginal contributions. Bit i denotes input column i."""

from math import comb

import numpy as np


def exact(scores: dict[int, np.ndarray], width: int) -> np.ndarray:
    weights = [1 / (width * comb(width - 1, k)) for k in range(width)]
    values = np.zeros((width, len(scores[0])))
    for mask, score in scores.items():
        for i in range(width):
            bit = 1 << i
            if not mask & bit:
                values[i] += weights[mask.bit_count()] * (scores[mask | bit] - score)
    return values


def paths(orders: np.ndarray):
    """Yield (feature, before, after) for each step of each permutation."""
    for order in orders:
        mask = 0
        for i in order:
            after = mask | (1 << int(i))
            yield i, mask, after
            mask = after


def permutation(scores: dict[int, np.ndarray], orders: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    samples = np.empty((*orders.shape, len(scores[0])))
    for step, (i, before, after) in enumerate(paths(orders)):
        samples[step // orders.shape[1], i] = scores[after] - scores[before]
    return samples.mean(axis=0), samples.std(axis=0, ddof=1) / np.sqrt(len(orders))
