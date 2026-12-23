r"""The MOPED compression of KiDS-450, at the median of the posterior of the 48 band powers.

    uv run --extra kids python -m examples.kids450.emulate     # first: the emulator
    uv run --extra kids python -m examples.kids450.compress

The best fit of KiDS-450 is at the edge of the prior for some parameters (the data hardly
constrain $A_s$, $h$ and $A_\mathrm{bary}$ alone): a point far from most of the posterior,
where the finite differences of MOPED reach the edge. The median of the posterior is
inside, and typical of it:

1. emcee samples the posterior of the 48 band powers, uncompressed, with the mean of the
   emulator for the EE band powers (it models the band powers themselves, so it needs no
   compression), starting from the best fit;
2. the MOPED vectors are taken at the median of that chain, with CLASS.

Writes to examples/kids450/runs/: fiducial_chain.npz and compression.npz.
"""

import logging
import sys

import numpy as np

from emumoped import Compression, Emulator, Posterior, Prior, sample
from emumoped.logs import console, enable_logging, table
from examples.config import config
from examples.kids450.emulate import build_model, emulated_band_powers
from examples.kids450.model import KiDSModel

log = logging.getLogger(__name__)


def band_power_posterior(model: KiDSModel, emulator: Emulator, prior: Prior) -> Posterior:
    """The posterior of the 48 band powers, with the emulator's mean, whitened by their covariance."""
    whiten = np.linalg.inv(np.linalg.cholesky(model.covariance))  # L^{-1}, so that L^{-1} C L^{-T} = I
    n_physics = config.kids.emulated + 1  # with A_IA

    def whitened_model(theta):
        ee, _ = emulated_band_powers(emulator, theta[:, :n_physics], variance=False)
        band_powers = np.pad(ee, ((0, 0), (0, len(model.data) - model.n_ee))) + theta[:, n_physics:] @ model.noise.T
        return (band_powers + model.b_modes) @ whiten.T, None

    return Posterior(prior, whiten @ model.data, whitened_model, "emulator, 48 band powers")


def main() -> int:
    """Sample the band powers with the emulator, and compress at the median."""
    enable_logging(everything=True, file=config.paths.log_file("kids450.compress"))
    s, runs = config.kids, config.paths.kids_runs
    model, prior = build_model(), Prior(s.prior)
    emulator = Emulator.read(runs / "emulator.npz")
    with np.load(runs / "best_fit.npz") as f:
        best = f["best_fit"]
    chain = sample(band_power_posterior(model, emulator, prior), start=best, settings=s.fiducial_sampler)
    chain.save(runs / "fiducial_chain.npz")
    median = np.median(chain.samples, axis=0)
    console.print(table("Fiducial point of MOPED", ["parameter", "best fit", "median", "std"],
                        [[n, f"{b:.4f}", f"{m:.4f}", f"{d:.4f}"]
                         for n, b, m, d in zip(s.names, best, median, chain.std())]))  # fmt: skip
    compression = Compression.build(model, model.data, model.covariance, median, list(s.names),
                                    s.step * prior.scale())  # fmt: skip
    compression.info = {"data": "KiDS-450 band powers (Köhlinger et al. 2017), 24 EE and 24 BB",
                        "fiducial": "median of the posterior of the 48 band powers, with the emulator"}  # fmt: skip
    compression.save(runs / "compression.npz")
    return 0


if __name__ == "__main__":
    sys.exit(main())
