r"""Check the emulator of KiDS-450 with CLASS: importance sampling of its chain.

    uv run --extra kids python -m examples.kids450.sample       # first: the emulator chains
    uv run --extra kids python -m examples.kids450.importance

CLASS runs at ``config.kids.importance_samples`` samples of ``config.kids.importance_chain``
(the emulator's mean), evenly spaced in it, in ``config.kids.processes`` processes. Each
sample is weighted by the ratio of the exact posterior to the emulator's; the weighted
samples are a sample of the exact posterior. If the emulator is right, the weights are
nearly equal and the effective sample size is close to the number of samples. Writes
examples/kids450/runs/exact_importance.npz.
"""

import logging
import sys

from emumoped import Chain, Compression, Prior, importance_sample
from emumoped.logs import console, enable_logging, table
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
    exact.save(runs / "exact_importance.npz")

    rows = []
    for i, p in enumerate(s.names):
        shift = (emulated.mean()[i] - exact.mean()[i]) / exact.std()[i]
        rows.append([p, f"{exact.mean()[i]:.4f} ± {exact.std()[i]:.4f}",
                     f"{emulated.mean()[i]:.4f} ± {emulated.std()[i]:.4f}", f"{shift:+.2f}σ"])  # fmt: skip
    console.print(table(f"Exact model by importance sampling: effective sample size "
                        f"{exact.effective_sample_size():.0f} of {len(exact)}",
                        ["parameter", "exact model", emulated.label, "shift"], rows))  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
