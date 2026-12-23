"""Sample the posterior of KiDS-450 with the emulator: its mean, and with its uncertainty marginalised.

    uv run --extra kids python -m examples.kids450.emulate      # first: the emulator
    uv run --extra kids python -m examples.kids450.compress     # then: the compression
    uv run --extra kids python -m examples.kids450.sample
    uv run --extra kids python -m examples.kids450.importance   # then: the check with CLASS

The compressed likelihood is the same in the two; the EE band powers come from the
emulator of their three terms, and the intrinsic alignments, the noise and the B modes are
exact. A chain of CLASS at every step would need days to converge (the autocorrelation
time is about 300 steps); examples.kids450.importance checks the emulator instead, with
CLASS on a thinned part of the marginalised chain. Each chain is written when it finishes,
and saved every ``config.kids.sampler.save_every`` steps as it runs, so a run that stops
resumes where it was. Writes the chains to examples/kids450/runs/.
"""

import logging
import sys

import numpy as np

from emumoped import Chain, Compression, Emulator, Posterior, Prior, sample
from emumoped.logs import console, enable_logging, table
from examples.config import config
from examples.kids450.emulate import emulated_band_powers
from examples.kids450.model import KiDSModel
from examples.parallel import ParallelModel

log = logging.getLogger(__name__)

emulator_chains = ("emulator_mean", "emulator_marginal")
chain_names = ("exact_importance", *emulator_chains)  # the exact model first: the reference


def cheap_parts(model: KiDSModel, compression: Compression) -> tuple[np.ndarray, np.ndarray]:
    """The compressed noise, of shape (p, 3), and the compressed B modes, of shape (p,)."""
    return compression.compress(model.noise.T).T, compression.compress(model.b_modes)


def emulator_posteriors(model: KiDSModel, compression: Compression, emulator: Emulator,
                        prior: Prior) -> dict[str, Posterior]:  # fmt: skip
    """The two posteriors of the emulator: its mean, and its mean and covariance."""
    b_ee = compression.vectors[:, : model.n_ee]
    noise, b_modes = cheap_parts(model, compression)
    n_physics = config.kids.emulated + 1  # with A_IA

    def emulated(theta, with_uncertainty: bool):
        band_powers, variance = emulated_band_powers(emulator, theta[:, :n_physics], with_uncertainty)
        mean = band_powers @ b_ee.T + theta[:, n_physics:] @ noise.T + b_modes
        if not with_uncertainty:
            return mean, None
        return mean, np.einsum("ab,nb,cb->nac", b_ee, variance, b_ee)  # B diag(var) B^T, (n, p, p)

    return {
        "emulator_mean": Posterior(prior, compression.data, lambda t: emulated(t, False), "emulator, mean"),
        "emulator_marginal": Posterior(
            prior, compression.data, lambda t: emulated(t, True), "emulator, marginalised"
        ),  # fmt: skip
    }


def exact_posterior(compression: Compression, prior: Prior, parallel: ParallelModel) -> Posterior:
    """The posterior with CLASS for the 48 band powers, in parallel, compressed in the same way."""
    return Posterior(prior, compression.data, lambda theta: (compression.compress(parallel(theta)), None),
                     "exact model (CLASS)")  # fmt: skip


def read_chains() -> dict[str, Chain]:
    """The chains written so far: the emulator chains, and the exact model by importance sampling."""
    runs = config.paths.kids_runs
    return {n: Chain.read(runs / f"{n}.npz") for n in chain_names if (runs / f"{n}.npz").exists()}


def main() -> int:
    """Run the two chains of the emulator and print their means and standard deviations."""
    enable_logging(everything=True, file=config.paths.log_file("kids450.sample"))
    s, runs = config.kids, config.paths.kids_runs
    model = KiDSModel.read(config.paths.kids_data, config.kids.theory)
    compression = Compression.read(runs / "compression.npz")
    emulator = Emulator.read(runs / "emulator.npz")
    chains = {}
    for name, posterior in emulator_posteriors(model, compression, emulator, Prior(s.prior)).items():
        start = compression.fiducial  # the median of the posterior of the band powers
        chain = sample(posterior, start=start, settings=s.sampler, checkpoint=runs / f"{name}.checkpoint.npz")
        chain.save(runs / f"{name}.npz")
        chains[name] = chain
        log.info("wrote %s; examples.kids450.plot draws the chains written so far", runs / f"{name}.npz")

    mean, marginal = chains["emulator_mean"], chains["emulator_marginal"]
    rows = []
    for i, p in enumerate(s.names):
        shift = (mean.mean()[i] - marginal.mean()[i]) / marginal.std()[i]
        rows.append([p, f"{marginal.mean()[i]:.4f} ± {marginal.std()[i]:.4f}",
                     f"{mean.mean()[i]:.4f} ± {mean.std()[i]:.4f}  ({shift:+.2f}σ)",
                     f"{marginal.info['gelman_rubin'][p]:.4f}"])  # fmt: skip
    console.print(table("Mean ± standard deviation",
                        ["parameter", "emulator, marginalised", "emulator, mean (shift)", "R-hat"], rows))  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
