"""Sample the posterior of JLA three ways: the exact model, the emulator's mean, and with its uncertainty.

    uv run python -m examples.jla.emulate        # first: the compression and the emulator
    uv run python -m examples.jla.sample

The compressed likelihood is the same in the three; only the model of the six MOPED
coefficients changes. The light-curve terms are compressed exactly in all of them.
Writes the chains to examples/jla/runs/: exact.npz, emulator_mean.npz and emulator_marginal.npz.
"""

import logging
import sys
from dataclasses import replace

import numpy as np

from emumoped import Compression, Emulator, Posterior, Prior, sample
from emumoped.logs import enable_logging
from examples.common import print_comparison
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
        "exact": Posterior(prior, compression.data, exact, "exact model"),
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
        settings = replace(s.sampler, steps=s.exact_steps) if name == "exact" else s.sampler
        chain = sample(posterior, start=start, settings=settings, checkpoint=runs / f"{name}.checkpoint.npz")
        chain.save(runs / f"{name}.npz")
        chains[name] = chain

    print_comparison(chains)
    return 0


if __name__ == "__main__":
    sys.exit(main())
