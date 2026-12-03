"""Throws land at aim + N(0, sigma^2 I) (the circular-Gaussian model of Tibshirani, Price and Taylor, 2011).
The expected score of an aim point is the score map convolved with that Gaussian, so one FFT gives the
expected score of every aim point at once."""
from __future__ import annotations

import numpy as np
from scipy.signal import fftconvolve
from scipy.stats import norm

from .board import grid, score


def gaussian_kernel(sigma: float, step: float = 1.0) -> np.ndarray:
    h = int(np.ceil(4 * sigma / step)); ax = np.arange(-h, h + 1) * step
    g = np.exp(-ax ** 2 / (2 * sigma ** 2)); k = np.outer(g, g)
    return k / k.sum()


def expected_map(sigma: float, half: float = 200.0, step: float = 1.0):
    ax, X, Y, S = grid(half + 4 * sigma, step)
    E = fftconvolve(S, gaussian_kernel(sigma, step), mode="same")
    keep = np.abs(ax) <= half
    return ax[keep], E[np.ix_(keep, keep)]


def best_aim(sigma: float, step: float = 1.0) -> dict:
    ax, E = expected_map(sigma, step=step)
    i, j = np.unravel_index(np.argmax(E), E.shape)
    t20 = E[np.argmin(np.abs(ax - 103)), np.argmin(np.abs(ax - 0))]
    bull = E[np.argmin(np.abs(ax)), np.argmin(np.abs(ax))]
    return {"sigma_mm": sigma, "aim_x": float(ax[j]), "aim_y": float(ax[i]), "best": float(E[i, j]), "t20": float(t20), "bull": float(bull)}


def three_dart_average(sigma: float) -> float:
    """What a player of this accuracy averages per 3 darts if they always aim at treble 20."""
    return 3 * best_aim(sigma)["t20"]


def sigma_for_average(avg: float, lo: float = 1.0, hi: float = 120.0) -> float:
    """Invert three_dart_average by bisection (it falls as sigma grows)."""
    for _ in range(40):
        mid = (lo + hi) / 2
        if three_dart_average(mid) > avg:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def log_likelihood(scores: np.ndarray, sigma: float, aim=(0.0, 103.0), n: int = 40000, seed: int = 0) -> float:
    """log P(observed scores | sigma) when aiming at `aim`: the score distribution is estimated by simulation."""
    rng = np.random.default_rng(seed)
    pts = rng.normal(0, sigma, (n, 2)) + np.array(aim)
    sim = score(pts[:, 0], pts[:, 1])
    vals, counts = np.unique(sim, return_counts=True)
    p = dict(zip(vals.tolist(), ((counts + 0.5) / (n + 0.5 * 63)).tolist()))   # add-a-half smoothing for unseen scores
    return float(sum(np.log(p.get(int(s), 0.5 / (n + 0.5 * 63))) for s in scores))


def posterior_sigma(scores, sigmas=np.arange(4, 81, 2.0), prior=None) -> tuple[np.ndarray, np.ndarray]:
    """Bayes: P(sigma | darts) ∝ P(darts | sigma) P(sigma), on a grid. Default prior: flat."""
    ll = np.array([log_likelihood(np.asarray(scores), s) for s in sigmas])
    lp = ll + (np.log(prior) if prior is not None else 0)
    post = np.exp(lp - lp.max()); return sigmas, post / post.sum()


def fit_sigma_mle(xy: np.ndarray, aim=(0.0, 103.0)) -> float:
    """If you know where the darts landed (e.g. from a photo), the MLE of a circular Gaussian's sigma is
    sqrt(mean squared distance from the aim / 2)."""
    d = np.asarray(xy) - np.array(aim)
    return float(np.sqrt((d ** 2).sum(1).mean() / 2))
