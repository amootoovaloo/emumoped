"""Copy the results of KiDS-450 for the documentation: the chains, S8, and a summary.

    uv run --extra kids python -m examples.kids450.evidence      # first: the chains and S8
    uv run --extra kids python -m examples.kids450.docs_data

Writes docs/data/kids450/: the chains (about 50 000 samples of the emulator's, all the
importance samples of the exact model), S8 at the samples where CLASS gave it, and
summary.json with the log-evidence, the time per evaluation, R-hat or the effective sample
size of each chain, the errors of the emulator on its test points and the best fit.
"""

import shutil
import sys

import numpy as np

from emumoped import Compression, Emulator
from emumoped.logs import enable_logging
from examples.common import copy_to_docs, read_chains
from examples.config import config
from examples.kids450.emulate import emulator_errors


def main() -> int:
    """Copy the chains, S8 and the summary."""
    enable_logging(everything=True, file=config.paths.log_file("kids450.docs_data"))
    runs, out = config.paths.kids_runs, config.paths.root / "docs" / "data" / "kids450"
    emulator, compression = Emulator.read(runs / "emulator.npz"), Compression.read(runs / "compression.npz")
    with np.load(runs / "training.npz") as f:
        extra = {"training_points": int(len(f["x_train"])), "test_points": int(len(f["x_test"])),
                 "mean": emulator.info.get("mean"),
                 "errors": emulator_errors(emulator, compression, f["x_test"], f["terms_test"])}  # fmt: skip
    with np.load(runs / "best_fit.npz") as f:
        extra["best_fit"] = dict(zip([str(n) for n in f["names"]], f["best_fit"].tolist()))
    chains = read_chains(runs)
    copy_to_docs(chains, out, extra)
    for name in chains:
        if (runs / f"{name}_s8.npy").exists():
            shutil.copy(runs / f"{name}_s8.npy", out / f"{name}_s8.npy")
    return 0


if __name__ == "__main__":
    sys.exit(main())
