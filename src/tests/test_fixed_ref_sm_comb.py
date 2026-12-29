from typing import Iterator

import numpy as np


def softmax_comb(x: np.ndarray, z: np.ndarray) -> float:
    """Linear Combination over a Computationally Stable Softmax"""
    z_max = z.max()
    exps = np.exp(z - z_max)
    return x.dot(exps) / exps.sum()


def fixed_ref_sm_comb(x: Iterator[float], z: Iterator[float], z_ref: float) -> float:
    """Fixed Reference Softmax Combination

    i.e. Linear Combination over a Computationally Stable Softmax with a fixed reference point.

    Allows computing the same result without ever having all x's and z's in memory at the same time.
    """
    lamb = 0  # sum of exponential logits
    comb = 0  # linear combination

    for x, z in zip(x, z):
        exp = np.exp(z - z_ref)  # calculate exponential logit with fixed reference point
        lamb += exp  # add to sum of exponential logits
        comb += x * exp  # add partial sum to linear combination

    corr = 1 / lamb  # use sum of exponential logits to calculate the correction factor
    return corr * comb  # correct the linear combination for the fixed reference point


def test_fixed_ref_sm_comb():
    n = 100
    z_ref = 50
    x = np.random.randn(n) * 100
    z = np.random.randn(n) * 100

    expected = softmax_comb(x, z)
    result = fixed_ref_sm_comb(iter(x), iter(z), z_ref)
    np.testing.assert_allclose(result, expected, rtol=1e-12)
