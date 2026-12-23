r"""How far to trust samples: convergence of MCMC, correlation, and the weight of weighted samples.

* `gelman_rubin`: the split $\hat{R}$ of several chains, such as the walkers of emcee;
* `autocorrelation_time`: how many steps apart the samples of a walker are nearly
  independent;
* `effective_sample_size`: how many samples of equal weight weighted samples are worth.
"""

import emcee
import numpy as np
from numpy.typing import ArrayLike


def gelman_rubin(samples: ArrayLike) -> np.ndarray:
    r"""The split $\hat{R}$ of Gelman and Rubin (1992), as in Gelman et al. (2013), for each parameter.

    Each chain is cut in two halves, so that a trend inside one shows as well as a
    difference between them. With $m$ half-chains of $n$ samples, $W$ the mean of their
    variances and $B/n$ the variance of their means,

    $$
    \hat{R} = \sqrt{\frac{\frac{n - 1}{n} W + \frac{B}{n}}{W}},
    $$

    which tends to 1 as the chains converge; below about 1.01 is usual.

    Args:
        samples: The samples of shape ``(steps, chains, p)``, such as the walkers of emcee.

    Returns:
        $\hat{R}$ of each parameter, of shape ``(p,)``.
    """
    samples = np.asarray(samples, dtype=float)
    n = samples.shape[0] // 2
    halves = np.concatenate([samples[:n], samples[n : 2 * n]], axis=1)  # (n, 2 * chains, p)
    within = halves.var(axis=0, ddof=1).mean(axis=0)
    between_over_n = halves.mean(axis=0).var(axis=0, ddof=1)
    return np.sqrt(((n - 1) / n * within + between_over_n) / within)


def autocorrelation_time(samples: ArrayLike) -> np.ndarray:
    """The integrated autocorrelation time of each parameter, in steps, averaged over the chains (emcee).

    Args:
        samples: The samples of shape ``(steps, chains, p)``.

    Returns:
        The time of each parameter, of shape ``(p,)``. Samples of one chain this many
        steps apart are nearly independent.
    """
    return emcee.autocorr.integrated_time(np.asarray(samples, dtype=float), quiet=True)


def effective_sample_size(weights: ArrayLike) -> float:
    r"""$N_\mathrm{eff} = (\sum_i w_i)^2 / \sum_i w_i^2$: how many samples of equal weight these are worth."""
    weights = np.asarray(weights, dtype=float)
    return float(weights.sum() ** 2 / np.sum(weights**2))
