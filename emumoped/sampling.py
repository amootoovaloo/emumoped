"""Samples of a posterior with emcee, walker by walker, as a `Chain`: progress, checkpoints and moves."""

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import emcee
import numpy as np
from numpy.typing import ArrayLike

from emumoped.chain import Chain
from emumoped.config import SamplerSettings
from emumoped.diagnostics import gelman_rubin
from emumoped.likelihood import Posterior
from emumoped.logs import duration

log = logging.getLogger(__name__)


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
        The samples of each walker after burn-in, with their log-posterior.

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
                     float(np.mean(accepted)), duration(done.seconds + elapsed), duration(left))  # fmt: skip
    total = done.then(sampler, time.perf_counter() - t0)
    burn = int(settings.burn_in * settings.steps)
    r_hat: dict[str, float] = dict(zip(names, gelman_rubin(total.chain[burn:]).tolist()))
    acceptance = float(np.mean(total.accepted / settings.steps))
    info = {"sampler": "emcee", "settings": settings.to_dict(), "seconds": total.seconds, "acceptance": acceptance,
            "gelman_rubin": r_hat}  # fmt: skip
    worst = max(r_hat, key=lambda name: r_hat[name])
    log.info("%s, acceptance %.2f, largest split R-hat %.4f (%s)", duration(total.seconds), acceptance,
             r_hat[worst], worst)  # fmt: skip
    if path is not None:
        path.unlink(missing_ok=True)
    return Chain(names, total.chain[burn:], total.log_prob[burn:], label, info)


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
