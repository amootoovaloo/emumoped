"""Sample the posterior of JLA three ways: the exact model, the emulator's mean, and with its uncertainty.

    uv run python -m examples.jla.emulate        # first: the compression and the emulator
    uv run python -m examples.jla.sample

The compressed likelihood is the same in the three; only the model of the six MOPED
coefficients changes. The light-curve terms are compressed exactly in all of them.
Writes the chains to examples/jla/runs/: simulator.npz, emulator_mean.npz, emulator_marginal.npz.
"""

import logging
import sys
from dataclasses import replace

import numpy as np

from emumoped import Chain, Compression, Emulator, Posterior, Prior, sample
from emumoped.logs import console, enable_logging, table
from examples.config import config
from examples.jla.model import JLAModel

log = logging.getLogger(__name__)


def posteriors(model: JLAModel, compression: Compression, emulator: Emulator, prior: Prior) -> dict[str, Posterior]:
    """The three posteriors: exact model, emulator mean, emulator mean and variance."""
    k = config.jla.emulated
    cheap = compression.compress(model.design.T).T  # MOPED vectors times the light-curve terms, (p, 4)

    def exact(theta):
        return compression.compress(np.array([model(t) for t in theta])), None

    def emulated_mean(theta):
        mean, _ = emulator.predict(theta[:, :k], variance=False)
        return mean + theta[:, k:] @ cheap.T, None

    def emulated_marginal(theta):
        mean, var = emulator.predict(theta[:, :k])
        return mean + theta[:, k:] @ cheap.T, var

    return {
        "simulator": Posterior(prior, compression.data, exact, "exact model"),
        "emulator_mean": Posterior(prior, compression.data, emulated_mean, "emulator, mean"),
        "emulator_marginal": Posterior(prior, compression.data, emulated_marginal, "emulator, marginalised"),
    }


def main() -> int:
    """Run the three chains and print their means and standard deviations."""
    enable_logging(everything=True, file=config.paths.log_file("jla.sample"))
    s, runs = config.jla, config.paths.jla_runs
    model = JLAModel.read(config.paths.jla_data, config.jla.hubble)
    compression = Compression.read(runs / "compression.npz")
    emulator = Emulator.read(runs / "emulator.npz")
    prior = Prior(s.prior)
    with np.load(runs / "best_fit.npz") as f:
        start = f["best_fit"]
    chains = {}
    for name, posterior in posteriors(model, compression, emulator, prior).items():
        settings = replace(s.sampler, steps=s.simulator_steps) if name == "simulator" else s.sampler
        chain = sample(posterior, start=start, settings=settings, checkpoint=runs / f"{name}.checkpoint.npz")
        chain.save(runs / f"{name}.npz")
        chains[name] = chain

    exact = chains["simulator"]
    rows = []
    for i, p in enumerate(s.names):
        row = [p, f"{exact.mean()[i]:.4f} ± {exact.std()[i]:.4f}"]
        for name in ("emulator_mean", "emulator_marginal"):
            c = chains[name]
            shift = (c.mean()[i] - exact.mean()[i]) / exact.std()[i]
            row.append(f"{c.mean()[i]:.4f} ± {c.std()[i]:.4f}  ({shift:+.2f}σ)")
        rows.append(row)
    console.print(table("Mean ± standard deviation (shift from the exact model)",
                        ["parameter", "exact model", "emulator, mean", "emulator, marginalised"], rows))  # fmt: skip
    per_sample = {n: c.info["seconds"] / (c.info["settings"]["steps"] * (c.info["settings"]["walkers"] or 24))
                  for n, c in chains.items()}  # fmt: skip
    console.print(table("Time per evaluation of the posterior", ["chain", "ms"],
                        [[n, f"{1e3 * t:.3f}"] for n, t in per_sample.items()]))  # fmt: skip
    return 0


def read_chains() -> dict[str, Chain]:
    """The three chains written by `main`."""
    names = ("simulator", "emulator_mean", "emulator_marginal")
    return {n: Chain.read(config.paths.jla_runs / f"{n}.npz") for n in names}


if __name__ == "__main__":
    sys.exit(main())
