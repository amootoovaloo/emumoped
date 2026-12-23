r"""Check the emulator of KiDS-450 with CLASS: importance sampling of its chain.

    uv run --extra kids python -m examples.kids450.sample       # first: the emulator chains
    uv run --extra kids python -m examples.kids450.importance

CLASS runs at ``config.kids.importance_samples`` samples of ``config.kids.importance_chain``
(the emulator's mean), evenly spaced in it, in ``config.kids.processes`` processes. Each
sample is weighted by the ratio of the exact posterior to the emulator's; the weighted
samples are a sample of the exact posterior. If the emulator is right, the weights are
nearly equal and the effective sample size is close to the number of samples. Writes
examples/kids450/runs/exact.npz.
"""

import logging
import sys

from emumoped import Chain, Compression, Prior, importance_sample
from emumoped.logs import enable_logging
from examples.common import print_comparison
from examples.config import config
from examples.kids450.sample import exact_posterior
from examples.parallel import ParallelModel

log = logging.getLogger(__name__)


def main() -> int:
    """Reweight the emulator's chain with CLASS, and print the shift of each parameter."""
    enable_logging(everything=True, file=config.paths.log_file("kids450.importance"))
    s, runs = config.kids, config.paths.kids_runs
    compression = Compression.read(runs / "compression.npz")
    emulated = Chain.read(runs / f"{s.importance_chain}.npz")
    parallel = ParallelModel("examples.kids450.emulate", "build_model", s.processes, s.threads)
    try:
        posterior = exact_posterior(compression, Prior(s.prior), parallel)
        exact = importance_sample(emulated, posterior.log_prob, s.importance_samples, "exact model (CLASS)")
    finally:
        parallel.close()
    exact.save(runs / "exact.npz")

    print_comparison({"exact": exact, s.importance_chain: emulated})
    log.info("effective sample size %.0f of %d", exact.effective_sample_size(), len(exact))
    return 0


if __name__ == "__main__":
    sys.exit(main())
