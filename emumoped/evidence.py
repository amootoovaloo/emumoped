r"""The Bayesian evidence from the samples of a posterior (MCEvidence).

The method of Heavens et al. (2017, arXiv:1704.03472). The density of the samples
near sample $j$ is estimated from the distance $D_{j,k}$ to its $k$-th nearest
neighbour, in coordinates whitened by the covariance of the samples: within the ball
of volume $V_{j,k} = \pi^{d/2} D_{j,k}^d / \Gamma(1 + d/2)$ there are about $k$ samples.
Since the posterior is $L\pi/Z$, the evidence follows from the unnormalised posterior
$f_j = L(\boldsymbol{\theta}_j)\pi(\boldsymbol{\theta}_j)$ at each sample; the maximum likelihood
estimate over the $S$ samples (of weights $w_j$) is

$$
\hat{Z}_k = \frac{\sum_j w_j}{S k + 1} \sum_j \frac{V_{j,k}\, f_j}{w_j}\, |\mathbf{C}|^{1/2},
$$

where $|\mathbf{C}|^{1/2}$ carries the volumes back from the whitened coordinates.
With ``split=True``, the neighbours of the samples of one half of the chain are
looked for in the other half, which removes the bias of a point and its nearest
neighbour having each other as nearest neighbours.

This is a short rewrite of the algorithm of MCEvidence by Yabebal Fantaye
(https://github.com/yabebalFantaye/MCEvidence, MIT licence; see LICENSES/MCEvidence.txt),
without reading chains from files, thinning or burn-in, which are left to the caller.
"""

import logging
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.spatial import cKDTree
from scipy.special import gammaln, logsumexp

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Evidence:
    r"""The log-evidence for each number of neighbours $k$.

    Attributes:
        log_z: $\ln \hat{Z}_k$ for $k = 1, \ldots, k_\mathrm{max}$.
        n_samples: Number of samples used.
        split: Whether the neighbours came from the other half of the chain.
    """

    log_z: np.ndarray
    n_samples: int
    split: bool

    @property
    def value(self) -> float:
        """The estimate with the nearest neighbour ($k = 1$), the most accurate (Heavens et al. 2017)."""
        return float(self.log_z[0])


def log_evidence(
    samples: ArrayLike,
    log_target: ArrayLike,
    weights: ArrayLike | None = None,
    k_max: int = 3,
    split: bool = False,
    seed: int | None = 0,
) -> Evidence:
    r"""The evidence from samples of a posterior and their unnormalised log-posterior.

    Identical samples, such as the repeated points of the rejected moves of MCMC, are
    merged into one sample with their total weight.

    Args:
        samples: Samples of the posterior, of shape ``(n, d)``, after burn-in and thinning.
        log_target: $\ln[L(\boldsymbol{\theta})\pi(\boldsymbol{\theta})]$ at each sample, with the
            prior $\pi$ normalised; for a uniform prior of volume $V$, the log-likelihood
            minus $\ln V$.
        weights: Weight of each sample; equal weights by default.
        k_max: Largest number of neighbours.
        split: Look for the neighbours of half of the samples in the other half.
        seed: Seed of the split into two halves.

    Returns:
        The log-evidence for $k = 1, \ldots, k_\mathrm{max}$.

    Example:
        ```python
        result = emumoped.log_evidence(chain.samples, chain.log_prob)   # if log_prob is ln(L pi)
        result.value
        ```
    """
    x = np.atleast_2d(np.asarray(samples, dtype=float))
    logf = np.asarray(log_target, dtype=float)
    w = np.ones(len(x)) if weights is None else np.asarray(weights, dtype=float)
    # identical samples (a rejected move of MCMC repeats the point) are one sample with their total weight;
    # otherwise their distance is zero, and so is the volume around them
    x, first, inverse = np.unique(x, axis=0, return_index=True, return_inverse=True)
    w, logf = np.bincount(inverse.ravel(), weights=w), logf[first]
    n, d = x.shape
    cov = np.atleast_2d(np.cov(x.T, aweights=w))
    eigval, eigvec = np.linalg.eigh(cov)
    if np.any(eigval <= 0):
        raise ValueError("the covariance of the samples is not positive definite")
    u = (x - np.average(x, axis=0, weights=w)) @ eigvec / np.sqrt(eigval)
    log_jacobian = 0.5 * np.sum(np.log(eigval))

    if split:
        order = np.random.default_rng(seed).permutation(n)
        query, ref = order[: n // 2], order[n // 2 :]
        distances, _ = cKDTree(u[ref]).query(u[query], k=k_max)
    else:
        query = np.arange(n)
        distances, _ = cKDTree(u).query(u, k=k_max + 1)
        distances = distances[:, 1:]  # the nearest point is the sample itself
    distances = distances.reshape(len(query), k_max)

    f = logf[query] - logf[query].max()
    log_sum_w = np.log(w[query].sum())
    s = len(query)
    log_z = np.empty(k_max)
    for k in range(1, k_max + 1):
        log_volume = 0.5 * d * np.log(np.pi) + d * np.log(distances[:, k - 1]) - gammaln(1 + 0.5 * d)
        log_dot = logsumexp(log_volume - np.log(w[query]) + f)
        log_z[k - 1] = log_sum_w + log_dot - np.log(s * k + 1.0) + log_jacobian + logf[query].max()
    log.info("log-evidence from %d samples (split %s): %s", s, split, np.round(log_z, 3))
    return Evidence(log_z, s, split)
