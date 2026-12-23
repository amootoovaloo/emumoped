"""The Bayesian evidence of JLA from each of the three chains, with MCEvidence.

    uv run python -m examples.jla.sample          # first: the chains
    uv run python -m examples.jla.evidence

The log-posterior of the chains is normalised, so MCEvidence needs nothing added. It uses
the samples of each walker two autocorrelation times apart (`Chain.log_evidence`): closer
samples bias the evidence upwards.
"""

import sys

from emumoped.logs import console, enable_logging, table
from examples.common import read_chains, titles
from examples.config import config


def main() -> int:
    """Print the log-evidence of each chain, and its difference from the exact model."""
    enable_logging(everything=True, file=config.paths.log_file("jla.evidence"))
    evidence = {name: chain.log_evidence() for name, chain in read_chains(config.paths.jla_runs).items()}
    rows = [[titles[n], f"{z:.3f}", f"{z - evidence['exact']:+.3f}"] for n, z in evidence.items()]
    console.print(table("Log-evidence (MCEvidence, k = 1, split)", ["chain", "ln Z", "difference"], rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
