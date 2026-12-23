"""Copy the results of JLA for the documentation: the chains, thinned, and a summary.

    uv run python -m examples.jla.sample          # first: the chains
    uv run python -m examples.jla.docs_data

Writes docs/data/jla/: the three chains (about 50 000 samples each), and summary.json with
the log-evidence, the time per evaluation and R-hat of each chain, and the training and test
errors of the emulator. The documentation then builds without running the example.
"""

import sys

import numpy as np

from emumoped import Emulator
from emumoped.logs import enable_logging
from examples.common import copy_to_docs, read_chains
from examples.config import config


def main() -> int:
    """Copy the chains and the summary."""
    enable_logging(everything=True, file=config.paths.log_file("jla.docs_data"))
    runs = config.paths.jla_runs
    emulator = Emulator.read(runs / "emulator.npz")
    with np.load(runs / "training.npz") as f:
        training = {"training_points": int(len(f["x_train"])), "test_points": int(len(f["x_test"])),
                    "mean": emulator.info.get("mean"),
                    "largest_test_error": emulator.info.get("largest_test_error")}  # fmt: skip
    copy_to_docs(read_chains(runs), config.paths.root / "docs" / "data" / "jla", training)
    return 0


if __name__ == "__main__":
    sys.exit(main())
