r"""$S_8$ and the Bayesian evidence of KiDS-450 from each of the three chains.

    uv run --extra kids python -m examples.kids450.sample     # first: the chains
    uv run --extra kids python -m examples.kids450.evidence

$S_8 = \sigma_8\sqrt{\Omega_m/0.3}$ needs $\sigma_8$, which the emulator does not give: CLASS
computes it for every ``config.kids.evidence_thin``-th sample, in parallel. The evidence uses MCEvidence on
the same samples, with the log-posterior of the chains plus the constant of the
likelihood, $-\frac{p}{2}\ln 2\pi$.
"""

import logging
import sys

import numpy as np

from emumoped import log_evidence
from emumoped.logs import console, enable_logging, table
from examples.config import config
from examples.kids450.model import KiDSModel
from examples.kids450.sample import read_chains
from examples.parallel import ParallelModel

log = logging.getLogger(__name__)


def build_sigma8():
    """sigma8 and Omega_m from CLASS, for the processes."""
    return KiDSModel.read(config.paths.kids_data, config.kids.theory).sigma8_omega_m


def main() -> int:
    """Print S8 and the log-evidence of each chain."""
    enable_logging(everything=True, file=config.paths.log_file("kids450.evidence"))
    chains = read_chains()
    p = len(config.kids.names)
    parallel = ParallelModel("examples.kids450.evidence", "build_sigma8", config.kids.processes, config.kids.threads)
    rows = []
    try:
        for name, chain in chains.items():
            thin = config.kids.evidence_thin
            samples, log_target = chain.samples[::thin], chain.log_prob[::thin] - 0.5 * p * np.log(2 * np.pi)
            s8_om = parallel(samples)
            s8 = s8_om[:, 0] * np.sqrt(s8_om[:, 1] / 0.3)  # the definition of S8
            np.save(config.paths.kids_runs / f"{name}_s8.npy", np.column_stack([s8_om, s8]))
            z = log_evidence(samples, log_target, split=True)
            rows.append([name, f"{np.mean(s8):.3f} ± {np.std(s8):.3f}", f"{z.value:.3f}", str(len(samples))])
    finally:
        parallel.close()
    exact = float(rows[0][2])
    for row in rows:
        row.insert(3, f"{float(row[2]) - exact:+.3f}")
    console.print(table("S8 and log-evidence (k = 1, split chains)", ["chain", "S8", "ln Z", "difference", "samples"],
                        rows))  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
