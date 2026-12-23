"""Copy what the documentation shows from the runs of the examples.

    uv run python -m examples.jla.sample        # first: the chains
    uv run python -m tools.make_docs_data

Writes docs/data/jla/ (the three chains, thinned, and the emulator's training and test
errors). The documentation then builds without running the examples again.
"""

import json
import logging
import sys

import numpy as np

from emumoped import Chain, Emulator
from emumoped.logs import enable_logging
from examples.config import config

log = logging.getLogger(__name__)

thin = 5
chain_names = ("simulator", "emulator_mean", "emulator_marginal")


def copy_jla() -> dict[str, Chain]:
    """The three JLA chains, thinned, and the summary of the emulator."""
    runs, out = config.paths.jla_runs, config.paths.root / "docs" / "data" / "jla"
    out.mkdir(parents=True, exist_ok=True)
    chains = {}
    for name in chain_names:
        chain = Chain.read(runs / f"{name}.npz")
        thinned = Chain(chain.names, chain.samples[::thin], chain.log_prob[::thin], chain.label,
                        {**chain.info, "thinned": thin})  # fmt: skip
        thinned.save(out / f"{name}.npz")
        chains[name] = thinned
    emulator = Emulator.read(runs / "emulator.npz")
    with np.load(runs / "training.npz") as f:
        summary = {"training_points": int(len(f["x_train"])), "test_points": int(len(f["x_test"])),
                   "model_seconds": float(f["model_seconds"]), "mean": emulator.info.get("mean"),
                   "largest_test_error": emulator.info.get("largest_test_error")}  # fmt: skip
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    log.info("wrote the JLA data of the documentation to %s", out)
    return chains


def main() -> int:
    """Copy the data of the documentation."""
    enable_logging(everything=True, file=config.paths.log_file("tools.make_docs_data"))
    copy_jla()
    return 0


if __name__ == "__main__":
    sys.exit(main())
