"""Sample the posterior of KiDS-450 three ways: CLASS at every step, the emulator's mean, and with its uncertainty.

    uv run --extra kids python -m examples.kids450.emulate     # first: the emulator
    uv run --extra kids python -m examples.kids450.compress    # then: the compression
    uv run --extra kids python -m examples.kids450.sample

The compressed likelihood is the same in the three; only the model of the EE band powers
changes (CLASS, or the emulator of their three terms). The intrinsic alignments, the noise
and the B modes are applied exactly in all of them. With
the exact model, CLASS runs for all the walkers at once, in ``config.kids.processes``
processes. The two emulator chains run first (minutes), then the exact model (hours); each
is written when it finishes, so examples.kids450.plot can draw them before the exact model is
done. Writes the chains to examples/kids450/runs/. Each chain is saved as it runs, every
``config.kids.sampler.save_every`` steps, so a run that stops resumes where it was.
"""

import logging
import sys
from dataclasses import replace

import numpy as np

from emumoped import Chain, Compression, Emulator, Posterior, Prior, sample
from emumoped.logs import console, enable_logging, table
from examples.config import config
from examples.kids450.emulate import emulated_band_powers
from examples.kids450.model import KiDSModel
from examples.parallel import ParallelModel

log = logging.getLogger(__name__)

chain_names = ("simulator", "emulator_mean", "emulator_marginal")
run_order = ("emulator_mean", "emulator_marginal", "simulator")  # the emulator first: minutes, then hours


def posteriors(model: KiDSModel, compression: Compression, emulator: Emulator, prior: Prior,
               parallel: ParallelModel) -> dict[str, Posterior]:  # fmt: skip
    """The three posteriors: exact model, emulator mean, emulator mean and covariance."""
    b_ee = compression.vectors[:, : model.n_ee]
    cheap_noise = compression.compress(model.noise.T).T  # (p, 3)
    cheap_b_modes = compression.compress(model.b_modes)
    n_physics = config.kids.emulated + 1  # with A_IA

    def exact(theta):
        return compression.compress(parallel(theta)), None

    def emulated(theta, with_uncertainty: bool):
        band_powers, variance = emulated_band_powers(emulator, theta[:, :n_physics], with_uncertainty)
        mean = band_powers @ b_ee.T + theta[:, n_physics:] @ cheap_noise.T + cheap_b_modes
        if not with_uncertainty:
            return mean, None
        return mean, np.einsum("ab,nb,cb->nac", b_ee, variance, b_ee)  # B diag(var) B^T, (n, p, p)

    return {
        "simulator": Posterior(prior, compression.data, exact, "exact model (CLASS)"),
        "emulator_mean": Posterior(prior, compression.data, lambda t: emulated(t, False), "emulator, mean"),
        "emulator_marginal": Posterior(
            prior, compression.data, lambda t: emulated(t, True), "emulator, marginalised"
        ),  # fmt: skip
    }


def read_chains() -> dict[str, Chain]:
    """The three chains written by `main`."""
    return {n: Chain.read(config.paths.kids_runs / f"{n}.npz") for n in chain_names}


def main() -> int:
    """Run the three chains and print their means and standard deviations."""
    enable_logging(everything=True, file=config.paths.log_file("kids450.sample"))
    s, runs = config.kids, config.paths.kids_runs
    model = KiDSModel.read(config.paths.kids_data, config.kids.theory)
    compression = Compression.read(runs / "compression.npz")
    emulator = Emulator.read(runs / "emulator.npz")
    start = compression.fiducial  # the median of the posterior of the band powers
    parallel = ParallelModel("examples.kids450.emulate", "build_model", s.processes, s.threads)
    chains = {}
    try:
        three = posteriors(model, compression, emulator, Prior(s.prior), parallel)
        for name in run_order:
            posterior = three[name]
            settings = replace(s.sampler, steps=s.simulator_steps) if name == "simulator" else s.sampler
            chain = sample(posterior, start=start, settings=settings, checkpoint=runs / f"{name}.checkpoint.npz")
            chain.save(runs / f"{name}.npz")
            chains[name] = chain
            log.info("wrote %s; examples.kids450.plot draws the chains written so far", runs / f"{name}.npz")
    finally:
        parallel.close()

    exact = chains["simulator"]
    rows = []
    for i, p in enumerate(s.names):
        row = [p, f"{exact.mean()[i]:.4f} ± {exact.std()[i]:.4f}"]
        for name in chain_names[1:]:
            c = chains[name]
            shift = (c.mean()[i] - exact.mean()[i]) / exact.std()[i]
            row.append(f"{c.mean()[i]:.4f} ± {c.std()[i]:.4f}  ({shift:+.2f}σ)")
        rows.append(row)
    console.print(table("Mean ± standard deviation (shift from the exact model)",
                        ["parameter", "exact model", "emulator, mean", "emulator, marginalised"], rows))  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
