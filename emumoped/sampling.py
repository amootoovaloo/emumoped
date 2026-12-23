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
    """Samples of a posterior, with their log-posterior, and their weights if they have some.

    Attributes:
        names: Names of the parameters, one per column of ``samples``.
        samples: The samples, of shape ``(n, p)``.
        log_prob: The log-posterior of each sample, up to a constant, of shape ``(n,)``.
        label: Name of the chain, for figures.
        info: How the chain was made: the sampler, its settings and the time taken.
        weights: The weight of each sample, summing to 1, as from `importance_sample`;
            ``None`` for equal weights, as from MCMC.
    """

    names: list[str]
    samples: np.ndarray
    log_prob: np.ndarray
    label: str = ""
    info: dict = field(default_factory=dict)
    weights: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.samples)

    def mean(self) -> np.ndarray:
        """Mean of each parameter (weighted, if the samples have weights)."""
        return np.average(self.samples, axis=0, weights=self.weights)

    def std(self) -> np.ndarray:
        """Standard deviation of each parameter (weighted, if the samples have weights)."""
        return np.sqrt(np.average((self.samples - self.mean()) ** 2, axis=0, weights=self.weights))

    def effective_sample_size(self) -> float:
        r"""$(\sum_i w_i)^2 / \sum_i w_i^2$: the number of samples of equal weight that are worth as much."""
        if self.weights is None:
            return float(len(self))
        return float(self.weights.sum() ** 2 / np.sum(self.weights**2))

    def gelman_rubin(self) -> dict[str, float]:
        r"""The split $\hat{R}$ of each parameter, with the walkers as the chains (see `gelman_rubin`).

        The samples of a chain made by `sample` are in the order of the steps, all the
        walkers of a step together, so the walkers are recovered from their number.
        """
        return dict(zip(self.names, gelman_rubin(self._by_walker()).tolist()))

    def autocorrelation_time(self) -> dict[str, float]:
        """The integrated autocorrelation time of each parameter, in steps, over the walkers (emcee)."""
        by_walker = self._by_walker()
        return dict(zip(self.names, emcee.autocorr.integrated_time(by_walker, quiet=True).tolist()))

    def independent(self, factor: float = 2.0) -> "Chain":
        """The samples of each walker every ``factor`` autocorrelation times: nearly independent.

        MCEvidence and other estimators from the distances between samples need it:
        samples of one walker a few steps apart are close to each other, which biases the
        estimate of the density, and so the evidence (by about +0.5 for a two-dimensional
        Gaussian with samples one step apart).
        """
        every = max(int(np.ceil(factor * max(self.autocorrelation_time().values()))), 1)
        p = len(self.names)
        samples = self._by_walker()[::every].reshape(-1, p)
        log_prob = self.log_prob.reshape(-1, self._walkers())[::every].reshape(-1)
        return Chain(self.names, samples, log_prob, self.label, {**self.info, "thinned": every})

    def _walkers(self) -> int:
        if "thinned" in self.info:
            raise ValueError("the walkers of a thinned chain are mixed: use the full chain")
        if self.weights is not None:
            raise ValueError("weighted samples have no walkers")
        return self.info["settings"]["walkers"] or 4 * len(self.names)

    def _by_walker(self) -> np.ndarray:
        """The samples as (steps, walkers, p): a chain of `sample` keeps all the walkers of a step together."""
        return self.samples.reshape(-1, self._walkers(), len(self.names))

    def save(self, path: str | Path) -> None:
        """Write the chain to a ``.npz`` file."""
        arrays: dict[str, np.ndarray] = {"names": np.array(self.names), "samples": self.samples,
                                         "log_prob": self.log_prob, "label": np.array(self.label),
                                         "info": np.array(json.dumps(self.info))}  # fmt: skip
        if self.weights is not None:
            arrays["weights"] = self.weights
        np.savez_compressed(path, allow_pickle=False, **arrays)

    @classmethod
    def read(cls, path: str | Path) -> "Chain":
        """Read a chain written by `save`."""
        with np.load(path, allow_pickle=False) as f:
            weights = f["weights"] if "weights" in f.files else None
            return cls([str(n) for n in f["names"]], f["samples"], f["log_prob"], str(f["label"]),
                       json.loads(str(f["info"])), weights)  # fmt: skip


def importance_sample(
    chain: Chain,
    log_target: Callable,
    samples: int | None = None,
    label: str = "",
) -> Chain:
    r"""The samples of a chain, reweighted to another posterior.

    The chain is a sample of its own posterior $q$ (its ``log_prob``); weights
    $w_i \propto p(\boldsymbol{\theta}_i)/q(\boldsymbol{\theta}_i)$ make it a sample of the
    target $p$. This checks an emulator with the exact model run only on (a thinned part
    of) its chain, instead of a whole chain of the exact model. If the two posteriors
    agree, the weights are nearly equal and the effective sample size is close to the
    number of samples; where the target has mass that the chain missed, it falls.

    Args:
        chain: A chain of equal weights, such as that of an emulator.
        log_target: Function of points of shape ``(n, p)`` returning the target
            log-posterior, up to a constant, such as the `Posterior` of the exact model;
            ``-inf`` or NaN (where the model fails) gives a weight of 0.
        samples: How many samples of the chain to reweight, evenly spaced in it; all of
            them by default.
        label: Name of the reweighted chain, for figures.

    Returns:
        The samples, with the target log-posterior and the weights; ``info`` has the
        effective sample size, the largest weight, and ``log_evidence_ratio``, the log of
        the ratio of the evidence of the target to that of the chain, the mean of
        $p/q$ over the chain (when both log-posteriors include the same constants).

    Example:
        ```python
        exact = emumoped.importance_sample(emulated, exact_posterior.log_prob, samples=5000)
        exact.effective_sample_size(), exact.mean(), exact.std()
        ```
    """
    if chain.weights is not None:
        raise ValueError("reweight a chain of equal weights")
    every = max(len(chain) // samples, 1) if samples else 1
    points, log_q = chain.samples[::every][:samples], chain.log_prob[::every][:samples]
    log_label = label or "the target"
    log.info("importance sampling %s: %d samples of %s", log_label, len(points), chain.label or "the chain")
    t0 = time.perf_counter()
    log_p = np.asarray(log_target(points), dtype=float)
    seconds = time.perf_counter() - t0
    log_w = np.where(np.isfinite(log_p), log_p - log_q, -np.inf)
    if not np.isfinite(log_w).any():
        raise RuntimeError("the target is zero (or failed) at every sample")
    weights = np.exp(log_w - log_w.max())
    weights /= weights.sum()
    # Z_target / Z_chain = the mean of exp(log_w) over the chain: the ratio of the evidences
    log_ratio = float(log_w.max() + np.log(np.mean(np.exp(log_w - log_w.max()))))
    info = {"proposal": chain.label, "samples": len(points), "seconds": seconds,
            "failed": int(np.sum(~np.isfinite(log_p))), "largest_weight": float(weights.max()),
            "log_evidence_ratio": log_ratio}  # fmt: skip
    result = Chain(chain.names, points, log_p, label, info, weights)
    info["effective_sample_size"] = result.effective_sample_size()
    log.info("%s: effective sample size %.0f of %d, in %s", log_label, result.info["effective_sample_size"],
             len(points), _duration(seconds))  # fmt: skip
    return result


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


def sample(
    posterior: Posterior | Callable,
    start: ArrayLike,
    settings: SamplerSettings = SamplerSettings(),
    names: list[str] | None = None,
    scale: ArrayLike | None = None,
    progress: bool = False,
    checkpoint: str | Path | None = None,
) -> Chain:
    """Sample a posterior with emcee, all walkers at once.

    The progress (step, acceptance, time left) is logged ``settings.progress_lines``
    times. With a ``checkpoint`` file and ``settings.save_every`` steps, the chain so
    far is written there as it runs; if the file exists, from a run with the same
    walkers, start, seed and moves, the run resumes from it, and gives the same chain as a
    run that never stopped. The file is removed at the end.

    Args:
        posterior: A `Posterior`, or a function of points of shape ``(n, p)`` returning
            their log-posterior.
        start: The centre of the ball the walkers start in, usually the best fit.
        settings: Steps, walkers, burn-in, spread, seed, progress, checkpoints and moves.
        names: Names of the parameters (taken from the prior of a `Posterior`).
        scale: Scale of each parameter for the starting ball (from the prior of a
            `Posterior`; 1 otherwise).
        progress: Whether to show the progress bar of emcee.
        checkpoint: A ``.npz`` file for the checkpoints.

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
    sampler = emcee.EnsembleSampler(walkers, len(start), log_prob, vectorize=True, moves=_moves(settings.moves))
    sampler.random_state = np.random.RandomState(settings.seed).get_state()  # reproducible moves
    state: emcee.State | np.ndarray = begin
    path = Path(checkpoint) if checkpoint is not None else None
    run = f"seed {settings.seed}, {settings.moves} moves"  # a checkpoint resumes only the same run
    done = _Done.read(path, begin, run) if path and path.exists() else _Done.empty(walkers, len(start))
    if done.steps:
        state = emcee.State(done.chain[-1], log_prob=done.log_prob[-1], random_state=done.random_state)
        log.info("resuming %s from step %d of %d (%s)", label or "the posterior", done.steps, settings.steps, path)
    remaining = settings.steps - done.steps
    log.info("sampling %s with emcee: %d walkers, %d steps", label or "the posterior", walkers, settings.steps)
    every = max(settings.steps // settings.progress_lines, 1) if settings.progress_lines else 0
    t0 = time.perf_counter()
    for i, _ in enumerate(sampler.sample(state, iterations=remaining, progress=progress), start=done.steps + 1):
        if path is not None and settings.save_every and i % settings.save_every == 0 and i < settings.steps:
            done.then(sampler, time.perf_counter() - t0).save(path, begin, run)
        if every and i % every == 0:
            elapsed = time.perf_counter() - t0
            left = elapsed / (i - done.steps) * (settings.steps - i) if i > done.steps else 0.0
            accepted = (done.accepted + sampler.backend.accepted) / i
            log.info("step %d of %d, acceptance %.2f, %s so far, about %s left", i, settings.steps,
                     float(np.mean(accepted)), _duration(done.seconds + elapsed), _duration(left))  # fmt: skip
    total = done.then(sampler, time.perf_counter() - t0)
    burn = int(settings.burn_in * settings.steps)
    r_hat: dict[str, float] = dict(zip(names, gelman_rubin(total.chain[burn:]).tolist()))
    acceptance = float(np.mean(total.accepted / settings.steps))
    info = {"sampler": "emcee", "settings": settings.to_dict(), "seconds": total.seconds, "acceptance": acceptance,
            "gelman_rubin": r_hat}  # fmt: skip
    worst = max(r_hat, key=lambda name: r_hat[name])
    log.info("%s, acceptance %.2f, largest split R-hat %.4f (%s)", _duration(total.seconds), acceptance,
             r_hat[worst], worst)  # fmt: skip
    if path is not None:
        path.unlink(missing_ok=True)
    samples = total.chain[burn:].reshape(-1, len(start))
    return Chain(names, samples, total.log_prob[burn:].reshape(-1), label, info)


@dataclass
class _Done:
    """Steps already made: the chain, its log-posterior, the accepted moves, the time and the random state."""

    chain: np.ndarray  # (steps, walkers, p)
    log_prob: np.ndarray  # (steps, walkers)
    accepted: np.ndarray  # (walkers,)
    seconds: float
    random_state: tuple | None = None

    @property
    def steps(self) -> int:
        return len(self.chain)

    @classmethod
    def empty(cls, walkers: int, p: int) -> "_Done":
        return cls(np.empty((0, walkers, p)), np.empty((0, walkers)), np.zeros(walkers), 0.0)

    def then(self, sampler: emcee.EnsembleSampler, seconds: float) -> "_Done":
        """These steps followed by those of ``sampler``, which started from the last of them."""
        chain = np.concatenate([self.chain, sampler.get_chain()])
        log_prob = np.concatenate([self.log_prob, sampler.get_log_prob()])
        accepted = self.accepted + sampler.backend.accepted
        return _Done(chain, log_prob, accepted, self.seconds + seconds, sampler.random_state)

    def save(self, path: Path, begin: np.ndarray, run: str) -> None:
        """Write the steps, with the start and the run (seed and moves) they came from."""
        assert self.random_state is not None, "a checkpoint is written after some steps"
        _, keys, position, has_gauss, gauss = self.random_state
        partial = path.with_name(path.stem + ".partial.npz")
        np.savez(partial, chain=self.chain, log_prob=self.log_prob, accepted=self.accepted, seconds=self.seconds,
                 begin=begin, run=run, keys=keys, position=position, has_gauss=has_gauss, gauss=gauss)  # fmt: skip
        partial.replace(path)  # a run stopped while writing keeps the previous checkpoint
        log.info("checkpoint at step %d: %s", self.steps, path)

    @classmethod
    def read(cls, path: Path, begin: np.ndarray, run: str) -> "_Done":
        """The steps in ``path``, if from a run with the same start, walkers, seed and moves; none otherwise."""
        with np.load(path) as f:
            same = f["begin"].shape == begin.shape and np.array_equal(f["begin"], begin) and str(f["run"]) == run
            if not same:
                log.warning("%s is from another run (start, walkers, seed or moves differ): starting again", path)
                return cls.empty(*begin.shape)
            state = ("MT19937", f["keys"], int(f["position"]), int(f["has_gauss"]), float(f["gauss"]))
            return cls(f["chain"], f["log_prob"], f["accepted"], float(f["seconds"]), state)


def _moves(name: str) -> list | None:
    """The moves of emcee for a name of `SamplerSettings.moves`; ``None`` is its stretch move."""
    if name == "de":
        return [(emcee.moves.DEMove(), 0.8), (emcee.moves.DESnookerMove(), 0.2)]
    return None


def _duration(seconds: float) -> str:
    """A duration such as ``42 s``, ``12 min`` or ``2.5 h``."""
    if seconds < 90:
        return f"{seconds:.0f} s"
    if seconds < 5400:
        return f"{seconds / 60:.0f} min"
    return f"{seconds / 3600:.1f} h"
