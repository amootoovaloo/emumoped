r"""Samples of a posterior: a `Chain` of MCMC, with its walkers, or `WeightedSamples`.

Both keep the log-posterior of each sample, $\ln[L(\boldsymbol{\theta})\pi(\boldsymbol{\theta})]$
with the likelihood and the prior normalised (as `Posterior` gives it), so that their
evidence needs nothing added. Both are written to and read from ``.npz`` files without
pickle; `read_samples` reads either.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from emumoped.diagnostics import autocorrelation_time, effective_sample_size, gelman_rubin
from emumoped.evidence import log_evidence

FORMAT = 2  # version of the files; 1 kept the samples of a chain flat


@dataclass
class Chain:
    """Samples of a posterior from MCMC, walker by walker, with their log-posterior.

    Attributes:
        names: Names of the parameters.
        walkers: The samples of each walker at each step, of shape ``(steps, walkers, p)``.
        walker_log_prob: The log-posterior of each, of shape ``(steps, walkers)``.
        label: Name of the chain, for figures.
        info: How the chain was made: the sampler, its settings and the time taken.

    Example:
        ```python
        chain = emumoped.sample(posterior, start=best_fit)
        chain.mean(), chain.std(), chain.gelman_rubin(), chain.log_evidence()
        ```
    """

    names: list[str]
    walkers: np.ndarray
    walker_log_prob: np.ndarray
    label: str = ""
    info: dict = field(default_factory=dict)

    @property
    def samples(self) -> np.ndarray:
        """All the samples, of shape ``(steps * walkers, p)``, step by step."""
        return self.walkers.reshape(-1, len(self.names))

    @property
    def log_prob(self) -> np.ndarray:
        """The log-posterior of `samples`, of shape ``(steps * walkers,)``."""
        return self.walker_log_prob.reshape(-1)

    @property
    def weights(self) -> None:
        """``None``: the samples of MCMC have equal weights."""
        return None

    def __len__(self) -> int:
        return self.walkers.shape[0] * self.walkers.shape[1]

    def mean(self) -> np.ndarray:
        """Mean of each parameter."""
        return self.samples.mean(axis=0)

    def std(self) -> np.ndarray:
        """Standard deviation of each parameter."""
        return self.samples.std(axis=0)

    def gelman_rubin(self) -> dict[str, float]:
        r"""The split $\hat{R}$ of each parameter, with the walkers as the chains (see `gelman_rubin`)."""
        return dict(zip(self.names, gelman_rubin(self.walkers).tolist()))

    def autocorrelation_time(self) -> dict[str, float]:
        """The integrated autocorrelation time of each parameter, in steps (see `autocorrelation_time`)."""
        return dict(zip(self.names, autocorrelation_time(self.walkers).tolist()))

    def thin(self, every: int) -> "Chain":
        """The samples of each walker every ``every`` steps."""
        info = {**self.info, "thinned": self.info.get("thinned", 1) * every}
        return Chain(self.names, self.walkers[::every], self.walker_log_prob[::every], self.label, info)

    def independent(self, factor: float = 2.0) -> "Chain":
        """The samples of each walker every ``factor`` autocorrelation times: nearly independent.

        Estimators from the distances between samples, such as MCEvidence, need them:
        samples of one walker a few steps apart lie close to each other, which raises the
        estimated density (and the evidence, by about 0.5 for a two-dimensional Gaussian
        with samples one step apart).
        """
        return self.thin(max(int(np.ceil(factor * max(self.autocorrelation_time().values()))), 1))

    def log_evidence(self, k: int = 1, split: bool = True) -> float:
        """The log-evidence, with MCEvidence on the `independent` samples (see `log_evidence`).

        Args:
            k: Which neighbour the density is estimated from.
            split: Look for the neighbours of half of the samples in the other half.
        """
        independent = self.independent()
        result = log_evidence(independent.samples, independent.log_prob, k_max=k, split=split)
        return float(result.log_z[k - 1])

    def save(self, path: str | Path) -> None:
        """Write the chain to a ``.npz`` file."""
        _save(path, "chain", self.names, self.label, self.info, walkers=self.walkers,
              walker_log_prob=self.walker_log_prob)  # fmt: skip

    @classmethod
    def read(cls, path: str | Path) -> "Chain":
        """Read a chain written by `save`."""
        samples = read_samples(path)
        if not isinstance(samples, Chain):
            raise ValueError(f"{path} holds weighted samples: read them with WeightedSamples.read")
        return samples


@dataclass
class WeightedSamples:
    """Samples of a posterior with a weight each, such as from `importance_sample`.

    Attributes:
        names: Names of the parameters.
        samples: The samples, of shape ``(n, p)``.
        log_prob: The log-posterior of each, of shape ``(n,)``.
        weights: The weight of each, summing to 1.
        label: Name of the samples, for figures.
        info: How they were made; from `importance_sample`, also ``log_evidence``.
    """

    names: list[str]
    samples: np.ndarray
    log_prob: np.ndarray
    weights: np.ndarray
    label: str = ""
    info: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.samples)

    def mean(self) -> np.ndarray:
        """Weighted mean of each parameter."""
        return np.average(self.samples, axis=0, weights=self.weights)

    def std(self) -> np.ndarray:
        """Weighted standard deviation of each parameter."""
        return np.sqrt(np.average((self.samples - self.mean()) ** 2, axis=0, weights=self.weights))

    def effective_sample_size(self) -> float:
        """How many samples of equal weight these are worth (see `effective_sample_size`)."""
        return effective_sample_size(self.weights)

    def log_evidence(self) -> float:
        """The log-evidence: from the importance weights if they made these samples, else MCEvidence."""
        if "log_evidence" in self.info:
            return float(self.info["log_evidence"])
        return float(log_evidence(self.samples, self.log_prob, self.weights, k_max=1, split=True).value)

    def save(self, path: str | Path) -> None:
        """Write the samples to a ``.npz`` file."""
        _save(path, "weighted", self.names, self.label, self.info, samples=self.samples, log_prob=self.log_prob,
              weights=self.weights)  # fmt: skip

    @classmethod
    def read(cls, path: str | Path) -> "WeightedSamples":
        """Read samples written by `save`."""
        samples = read_samples(path)
        if not isinstance(samples, WeightedSamples):
            raise ValueError(f"{path} holds a chain: read it with Chain.read")
        return samples


def read_samples(path: str | Path) -> Chain | WeightedSamples:
    """Read a `Chain` or `WeightedSamples`, whichever the file holds."""
    with np.load(path, allow_pickle=False) as f:
        version = int(f["format"]) if "format" in f.files else 1
        if version != FORMAT:
            raise ValueError(f"{path} is of format {version}; this version of emumoped reads format {FORMAT}")
        names, label, info = [str(n) for n in f["names"]], str(f["label"]), json.loads(str(f["info"]))
        if str(f["kind"]) == "chain":
            return Chain(names, f["walkers"], f["walker_log_prob"], label, info)
        return WeightedSamples(names, f["samples"], f["log_prob"], f["weights"], label, info)


def _save(path: str | Path, kind: str, names: list[str], label: str, info: dict, **arrays: np.ndarray) -> None:
    np.savez_compressed(path, allow_pickle=False, format=np.array(FORMAT), kind=np.array(kind),
                        names=np.array(names), label=np.array(label), info=np.array(json.dumps(info)),
                        **arrays)  # fmt: skip
