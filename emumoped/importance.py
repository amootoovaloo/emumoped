r"""Importance sampling: the samples of a chain, reweighted to another posterior.

The chain is a sample of its own posterior $q$; the weights
$w_i \propto p(\boldsymbol{\theta}_i)/q(\boldsymbol{\theta}_i)$ make it a sample of the target $p$.
This checks an emulator with the exact model run only at (a thinned part of) its chain,
instead of a whole chain of the exact model, which may take days to converge. If the
posteriors agree, the weights are nearly equal and the effective sample size is close to
the number of samples; where the target has mass that the chain missed, it falls.

The mean of $p/q$ over the samples of $q$ is also the ratio of the evidences,
$Z_p/Z_q$, so the evidence of the target follows from that of the chain.
"""

import logging
import time
from collections.abc import Callable

import numpy as np

from emumoped.chain import Chain, WeightedSamples
from emumoped.diagnostics import effective_sample_size
from emumoped.logs import duration

log = logging.getLogger(__name__)


def importance_sample(chain: Chain, log_target: Callable, samples: int | None = None,
                      label: str = "") -> WeightedSamples:  # fmt: skip
    """The samples of a chain, reweighted to another posterior.

    Args:
        chain: A chain of MCMC, such as that of an emulator.
        log_target: Function of points of shape ``(n, p)`` returning the target
            log-posterior, normalised as that of the chain (such as the `Posterior` of
            the exact model); ``-inf`` or NaN (where the model fails) gives a weight of 0.
        samples: How many samples of the chain to reweight, evenly spaced in it; all of
            them by default.
        label: Name of the reweighted samples, for figures.

    Returns:
        The samples, with the target log-posterior and the weights. ``info`` has the
        effective sample size, the largest weight, the log of the ratio of the evidences
        $Z_p/Z_q$, and the log-evidence of the target, that of the chain (MCEvidence, on
        its independent samples) plus that ratio.

    Example:
        ```python
        exact = emumoped.importance_sample(emulated, exact_posterior.log_prob, samples=5000)
        exact.effective_sample_size(), exact.mean(), exact.log_evidence()
        ```
    """
    every = max(len(chain) // samples, 1) if samples else 1
    points, log_q = chain.samples[::every][:samples], chain.log_prob[::every][:samples]
    name = label or "the target"
    log.info("importance sampling %s: %d samples of %s", name, len(points), chain.label or "the chain")
    t0 = time.perf_counter()
    log_p = np.asarray(log_target(points), dtype=float)
    seconds = time.perf_counter() - t0
    weights, log_ratio = importance_weights(log_p, log_q)
    info = {"proposal": chain.label, "samples": len(points), "seconds": seconds,
            "failed": int(np.sum(~np.isfinite(log_p))), "largest_weight": float(weights.max()),
            "effective_sample_size": effective_sample_size(weights), "log_evidence_ratio": log_ratio,
            "log_evidence": chain.log_evidence() + log_ratio}  # fmt: skip
    log.info("%s: effective sample size %.0f of %d, in %s", name, info["effective_sample_size"], len(points),
             duration(seconds))  # fmt: skip
    return WeightedSamples(chain.names, points, log_p, weights, label, info)


def importance_weights(log_p: np.ndarray, log_q: np.ndarray) -> tuple[np.ndarray, float]:
    r"""The weights $w_i \propto p_i/q_i$, summing to 1, and $\ln(Z_p/Z_q)$, the log of the mean of $p_i/q_i$.

    Args:
        log_p: The target log-posterior at each sample; ``-inf`` or NaN gives a weight of 0.
        log_q: The log-posterior of the chain the samples come from.
    """
    log_w = np.where(np.isfinite(log_p), log_p - log_q, -np.inf)
    if not np.isfinite(log_w).any():
        raise RuntimeError("the target is zero (or failed) at every sample")
    top = log_w.max()
    weights = np.exp(log_w - top)
    return weights / weights.sum(), float(top + np.log(np.mean(np.exp(log_w - top))))
