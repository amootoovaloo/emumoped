r"""$S_8$ and the Bayesian evidence of KiDS-450 from each chain.

    uv run --extra kids python -m examples.kids450.importance   # first: the chains
    uv run --extra kids python -m examples.kids450.evidence

$S_8 = \sigma_8\sqrt{\Omega_m/0.3}$ needs $\sigma_8$, which the emulator does not give: CLASS
computes it at ``config.kids.s8_samples`` samples of each chain, evenly spaced, in parallel.
The evidence uses MCEvidence on ``config.kids.evidence_samples`` samples of each chain, with
the log-posterior of the chain plus the constant of the likelihood, $-\frac{p}{2}\ln 2\pi$, and
the weights of the exact model's importance sampling.
"""

import logging
import sys

import numpy as np

from emumoped import Chain, log_evidence
from emumoped.logs import console, enable_logging, table
from examples.config import config
from examples.kids450.model import KiDSModel
from examples.kids450.sample import read_chains
from examples.parallel import ParallelModel

log = logging.getLogger(__name__)


def build_sigma8():
    """sigma8 and Omega_m from CLASS, for the processes."""
    return KiDSModel.read(config.paths.kids_data, config.kids.theory).sigma8_omega_m


def evenly(chain: Chain, n: int) -> slice:
    """About ``n`` samples of a chain, evenly spaced."""
    return slice(None, None, max(len(chain) // n, 1))


def s8(chain: Chain, parallel: ParallelModel) -> tuple[np.ndarray, np.ndarray | None]:
    r"""$\sigma_8$, $\Omega_m$ and $S_8$ at evenly spaced samples, and their weights."""
    every = evenly(chain, config.kids.s8_samples)
    sigma8_omega_m = parallel(chain.samples[every])
    values = sigma8_omega_m[:, 0] * np.sqrt(sigma8_omega_m[:, 1] / 0.3)  # the definition of S8
    weights = None if chain.weights is None else chain.weights[every] / chain.weights[every].sum()
    return np.column_stack([sigma8_omega_m, values]), weights


def main() -> int:
    """Print S8 and the log-evidence of each chain."""
    enable_logging(everything=True, file=config.paths.log_file("kids450.evidence"))
    chains, runs = read_chains(), config.paths.kids_runs
    p = len(config.kids.names)
    parallel = ParallelModel("examples.kids450.evidence", "build_sigma8", config.kids.processes, config.kids.threads)
    rows = []
    try:
        for name, chain in chains.items():
            table_s8, weights = s8(chain, parallel)
            np.save(runs / f"{name}_s8.npy", table_s8)
            values = table_s8[:, 2]
            mean = np.average(values, weights=weights)
            std = np.sqrt(np.average((values - mean) ** 2, weights=weights))
            every = evenly(chain, config.kids.evidence_samples)
            log_target = chain.log_prob[every] - 0.5 * p * np.log(2 * np.pi)
            z = log_evidence(chain.samples[every], log_target, None if chain.weights is None else chain.weights[every],
                             split=True)  # fmt: skip
            rows.append([chain.label or name, f"{mean:.3f} ± {std:.3f}", f"{z.value:.3f}"])
    finally:
        parallel.close()
    console.print(table("S8 and log-evidence (k = 1, split chains)", ["chain", "S8", "ln Z"], rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
