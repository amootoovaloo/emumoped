"""Sample the posterior of KiDS-450 three ways: CLASS at every step, the emulator's mean, and with its uncertainty.

    uv run --extra kids python -m examples.kids450.emulate    # first: the compression and the emulator
    uv run --extra kids python -m examples.kids450.sample

The compressed likelihood is the same in the three; only the model of the 11 MOPED
coefficients changes. The noise and B modes are compressed exactly in all of them. With
the exact model, CLASS runs for all the walkers at once, in ``config.kids.processes``
processes. Writes the chains to examples/kids450/runs/.
"""

import logging
import sys
from dataclasses import replace

import numpy as np

from emumoped import Chain, Compression, Emulator, Posterior, Prior, sample
from emumoped.logs import console, enable_logging, table
from examples.config import config
from examples.kids450.model import KiDSModel
from examples.parallel import ParallelModel

log = logging.getLogger(__name__)

chain_names = ("simulator", "emulator_mean", "emulator_marginal")


def posteriors(model: KiDSModel, compression: Compression, emulator: Emulator, prior: Prior,
               parallel: ParallelModel) -> dict[str, Posterior]:  # fmt: skip
    """The three posteriors: exact model, emulator mean, emulator mean and variance."""
    k = config.kids.emulated
    noise = compression.compress(model.noise.T).T  # (p, 3)
    b_modes = compression.compress(model.b_modes)

    def exact(theta):
        return compression.compress(parallel(theta)), None

    def emulated_mean(theta):
        mean, _ = emulator.predict(theta[:, :k])
        return mean + theta[:, k:] @ noise.T + b_modes, None

    def emulated_marginal(theta):
        mean, var = emulator.predict(theta[:, :k])
        return mean + theta[:, k:] @ noise.T + b_modes, var

    return {
        "simulator": Posterior(prior, compression.data, exact, "exact model (CLASS)"),
        "emulator_mean": Posterior(prior, compression.data, emulated_mean, "emulator, mean"),
        "emulator_marginal": Posterior(prior, compression.data, emulated_marginal, "emulator, marginalised"),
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
    with np.load(runs / "best_fit.npz") as f:
        start = f["best_fit"]
    parallel = ParallelModel("examples.kids450.emulate", "build_model", s.processes)
    chains = {}
    try:
        for name, posterior in posteriors(model, compression, emulator, Prior(s.prior), parallel).items():
            settings = replace(s.sampler, steps=s.simulator_steps) if name == "simulator" else s.sampler
            chain = sample(posterior, start=start, settings=settings)
            chain.save(runs / f"{name}.npz")
            chains[name] = chain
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
