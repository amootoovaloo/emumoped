r"""$S_8$ and the Bayesian evidence of KiDS-450, from the emulator's chain and the exact model.

    uv run --extra kids python -m examples.kids450.importance   # first: the chains
    uv run --extra kids python -m examples.kids450.evidence

$S_8 = \sigma_8\sqrt{\Omega_m/0.3}$ needs $\sigma_8$, which the emulator does not give: CLASS
computes it at ``config.kids.s8_samples`` samples of each chain, evenly spaced, in parallel,
once (it is kept in runs/, and a later run reuses it). The importance samples are evenly
spaced samples of the emulator's chain, so the two share them when the numbers match.

The evidence of an emulator chain is that of MCEvidence on its independent samples; that of
the exact model follows from the importance weights (`WeightedSamples.log_evidence`).
"""

import sys

import numpy as np

from emumoped.logs import console, enable_logging, table
from examples.common import Samples, read_chains, titles
from examples.config import config
from examples.kids450.model import KiDSModel
from examples.parallel import ParallelModel


def build_sigma8():
    """sigma8 and Omega_m from CLASS, for the processes."""
    return KiDSModel.read(config.paths.kids_data, config.kids.theory).sigma8_omega_m


def s8_points(chain: Samples) -> np.ndarray:
    """About ``config.kids.s8_samples`` samples of a chain, evenly spaced."""
    return chain.samples[:: max(len(chain) // config.kids.s8_samples, 1)]


def s8_table(points: np.ndarray, parallel: ParallelModel) -> np.ndarray:
    r"""$\sigma_8$, $\Omega_m$ and $S_8$ at the points, of shape (n, 3)."""
    sigma8_omega_m = parallel(points)
    s8 = sigma8_omega_m[:, 0] * np.sqrt(sigma8_omega_m[:, 1] / 0.3)  # the definition of S8
    return np.column_stack([sigma8_omega_m, s8])


def main() -> int:
    """Print S8 and the log-evidence of each chain."""
    enable_logging(everything=True, file=config.paths.log_file("kids450.evidence"))
    chains, runs = read_chains(config.paths.kids_runs), config.paths.kids_runs
    missing = [n for n in chains if not (runs / f"{n}_s8.npy").exists()]
    if missing:
        parallel = ParallelModel("examples.kids450.evidence", "build_sigma8", config.kids.processes,
                                 config.kids.threads)  # fmt: skip
        try:
            for name in missing:
                np.save(runs / f"{name}_s8.npy", s8_table(s8_points(chains[name]), parallel))
        finally:
            parallel.close()

    rows = []
    for name, chain in chains.items():
        s8 = np.load(runs / f"{name}_s8.npy")[:, 2]
        weights = chain.weights
        mean = np.average(s8, weights=weights)
        std = np.sqrt(np.average((s8 - mean) ** 2, weights=weights))
        rows.append([titles[name], f"{mean:.3f} ± {std:.3f}", f"{chain.log_evidence():.3f}"])
    console.print(table("S8 and log-evidence", ["chain", "S8", "ln Z"], rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
