"""Distribuzione SinhArcsinh in puro NumPy.

Replica la parametrizzazione di tensorflow_probability.distributions.SinhArcsinh
(loc, scale, skewness, tailweight), così i parametri esportati nei file di
predizione possono essere usati senza TensorFlow.

Derivazione: se S ~ N(0,1), allora
    x = loc + scale_corr * sinh(tailweight * (arcsinh(S) + skewness))
con scale_corr = scale * 2 / sinh(arcsinh(2) * tailweight).
"""

import numpy as np


def _scale_corr(scale, tailweight):
    return scale * 2.0 / np.sinh(np.arcsinh(2.0) * tailweight)


def pdf(x, loc, scale, skewness, tailweight):
    """Densità di probabilità (stessa formula del notebook 6/7)."""
    sigma_corr = _scale_corr(scale, tailweight)
    z = (x - loc) / sigma_corr

    S = np.sinh(-skewness + (1.0 / tailweight) * np.arcsinh(z))

    f = np.exp(-0.5 * S * S)
    f /= np.sqrt(2.0 * np.pi)
    f *= 1.0 / (sigma_corr * tailweight)
    f *= np.sqrt(1.0 + S * S)
    f /= np.sqrt(1.0 + z * z)
    return f


def sample(n, loc, scale, skewness, tailweight, rng=None):
    """Campiona n valori dalla distribuzione."""
    if rng is None:
        rng = np.random.default_rng()
    s = rng.standard_normal(n)
    return loc + _scale_corr(scale, tailweight) * np.sinh(
        tailweight * (np.arcsinh(s) + skewness))


def mean(loc, scale, skewness, tailweight, x_min=0.0, x_max=40.0, step=0.002):
    """Media calcolata su griglia (come nel notebook 6)."""
    x = np.arange(x_min, x_max, step)
    px = pdf(x, loc, scale, skewness, tailweight)
    return float(np.average(x, weights=px))
