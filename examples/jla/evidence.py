r"""The Bayesian evidence of JLA from each of the three chains, with MCEvidence.

    uv run python -m examples.jla.sample          # first: the chains
    uv run python -m examples.jla.evidence

The log-posterior of the chains is the log-likelihood of the compressed data plus the
log of the normalised prior, up to the constant of the likelihood, $-\frac{p}{2}\ln 2\pi$,
added here. MCEvidence uses the samples of each walker two autocorrelation times apart:
closer samples bias the evidence upwards.
"""

import logging
import sys

import numpy as np

from emumoped import log_evidence
from emumoped.logs import console, enable_logging, table
from examples.config import config
from examples.jla.sample import read_chains

log = logging.getLogger(__name__)


def main() -> int:
    """Print the log-evidence of each chain, and its difference from the exact model."""
    enable_logging(everything=True, file=config.paths.log_file("jla.evidence"))
    chains = read_chains()
    p = len(config.jla.names)
    results = {}
    for name, chain in chains.items():
        independent = chain.independent()
        log_target = independent.log_prob - 0.5 * p * np.log(2 * np.pi)
        results[name] = log_evidence(independent.samples, log_target, k_max=3, split=True)
    exact = results["simulator"].value
    rows = [[name, f"{r.value:.3f}", f"{r.value - exact:+.3f}", str(r.n_samples)] for name, r in results.items()]
    console.print(table("Log-evidence (k = 1, split chains)", ["chain", "ln Z", "difference", "samples"], rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
