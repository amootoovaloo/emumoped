"""Samples of a posterior with emcee, kept as a `Chain`."""

import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import emcee
import numpy as np
from numpy.typing import ArrayLike

from emumoped.config import SamplerSettings
from emumoped.likelihood import Posterior

log = logging.getLogger(__name__)


@dataclass
class Chain:
    """Samples of a posterior, with their log-posterior.

    Attributes:
        names: Names of the parameters, one per column of ``samples``.
        samples: The samples, of shape ``(n, p)``.
        log_prob: The log-posterior of each sample, up to a constant, of shape ``(n,)``.
        label: Name of the chain, for figures.
        info: How the chain was made: the sampler, its settings and the time taken.
    """

    names: list[str]
    samples: np.ndarray
    log_prob: np.ndarray
    label: str = ""
    info: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.samples)

    def mean(self) -> np.ndarray:
        """Mean of each parameter."""
        return self.samples.mean(axis=0)

    def std(self) -> np.ndarray:
        """Standard deviation of each parameter."""
        return self.samples.std(axis=0)

    def save(self, path: str | Path) -> None:
        """Write the chain to a ``.npz`` file."""
        np.savez_compressed(path, names=np.array(self.names), samples=self.samples, log_prob=self.log_prob,
                            label=np.array(self.label), info=np.array(json.dumps(self.info)))  # fmt: skip

    @classmethod
    def read(cls, path: str | Path) -> "Chain":
        """Read a chain written by `save`."""
        with np.load(path, allow_pickle=False) as f:
            return cls([str(n) for n in f["names"]], f["samples"], f["log_prob"], str(f["label"]),
                       json.loads(str(f["info"])))  # fmt: skip


def sample(
    posterior: Posterior | Callable,
    start: ArrayLike,
    settings: SamplerSettings = SamplerSettings(),
    names: list[str] | None = None,
    scale: ArrayLike | None = None,
    progress: bool = False,
) -> Chain:
    """Sample a posterior with emcee, all walkers at once.

    Args:
        posterior: A `Posterior`, or a function of points of shape ``(n, p)`` returning
            their log-posterior.
        start: The centre of the ball the walkers start in, usually the best fit.
        settings: Steps, walkers, burn-in, spread and seed.
        names: Names of the parameters (taken from the prior of a `Posterior`).
        scale: Scale of each parameter for the starting ball (from the prior of a
            `Posterior`; 1 otherwise).
        progress: Whether to show the progress bar of emcee.

    Returns:
        The samples after burn-in, with their log-posterior.

    Example:
        ```python
        chain = emumoped.sample(posterior, start=best_fit, settings=emumoped.SamplerSettings(steps=3000))
        ```
    """
    start = np.asarray(start, dtype=float)
    if isinstance(posterior, Posterior):
        log_prob, label = posterior.log_prob, posterior.label
        names = names or posterior.prior.names
        scale = posterior.prior.scale() if scale is None else scale
    else:
        log_prob, label = posterior, ""
    names = names or [f"p{i}" for i in range(len(start))]
    scale = np.ones_like(start) if scale is None else np.asarray(scale, dtype=float)
    walkers = settings.walkers or 4 * len(start)
    rng = np.random.default_rng(settings.seed)
    begin = start + settings.spread * scale * rng.standard_normal((walkers, len(start)))
    sampler = emcee.EnsembleSampler(walkers, len(start), log_prob, vectorize=True)
    sampler.random_state = np.random.RandomState(settings.seed).get_state()  # reproducible moves
    log.info("sampling %s with emcee: %d walkers, %d steps", label or "the posterior", walkers, settings.steps)
    t0 = time.perf_counter()
    sampler.run_mcmc(begin, settings.steps, progress=progress)
    seconds = time.perf_counter() - t0
    burn = int(settings.burn_in * settings.steps)
    info = {"sampler": "emcee", "settings": settings.to_dict(), "seconds": seconds,
            "acceptance": float(np.mean(sampler.acceptance_fraction))}  # fmt: skip
    log.info("%.0f s, acceptance %.2f", seconds, info["acceptance"])
    return Chain(names, sampler.get_chain(discard=burn, flat=True), sampler.get_log_prob(discard=burn, flat=True),
                 label, info)  # fmt: skip
