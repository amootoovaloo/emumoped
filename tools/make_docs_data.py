"""Copy what the documentation shows from the runs of the examples.

    uv run python -m examples.jla.sample                       # first: the chains
    uv run --extra kids python -m tools.make_docs_data         # CLASS, for the KiDS-450 model

Writes docs/data/jla/ and docs/data/kids450/: the three chains of each, thinned, and the
emulator's training and test errors (for KiDS-450 also the best fit, and S8 once
examples.kids450.evidence has run). The KiDS-450 chains are copied once they exist, so
the page shows the emulator before them. The documentation then builds without running
the examples again.
"""

import json
import logging
import sys

import numpy as np

from emumoped import Chain, Compression, Emulator, log_evidence
from emumoped.logs import enable_logging
from examples.config import config
from examples.kids450.emulate import emulator_errors
from examples.kids450.evidence import log_evidence_ratio
from examples.kids450.sample import chain_names as kids_chains

log = logging.getLogger(__name__)

docs_samples = 50000  # per chain: smooth figures, small files
chain_names = ("simulator", "emulator_mean", "emulator_marginal")


def thinned(chain: Chain) -> Chain:
    """About ``docs_samples`` samples of a chain, evenly spaced."""
    thin = max(len(chain) // docs_samples, 1)
    weights = None if chain.weights is None else chain.weights[::thin] / chain.weights[::thin].sum()
    return Chain(chain.names, chain.samples[::thin], chain.log_prob[::thin], chain.label,
                 {**chain.info, "thinned": thin}, weights)  # fmt: skip


def evidence(chain: Chain) -> float:
    """MCEvidence of a chain of `emumoped.sample`, from its independent samples, with the constant of L."""
    independent = chain.independent()
    constant = 0.5 * len(chain.names) * np.log(2 * np.pi)
    return log_evidence(independent.samples, independent.log_prob - constant, split=True).value


def copy_jla() -> dict[str, Chain]:
    """The three JLA chains, thinned, and the summary of the emulator."""
    runs, out = config.paths.jla_runs, config.paths.root / "docs" / "data" / "jla"
    out.mkdir(parents=True, exist_ok=True)
    chains, r_hat, z = {}, {}, {}
    for name in chain_names:
        full = Chain.read(runs / f"{name}.npz")
        r_hat[name], z[name] = full.gelman_rubin(), evidence(full)
        chains[name] = thinned(full)
        chains[name].save(out / f"{name}.npz")
    emulator = Emulator.read(runs / "emulator.npz")
    with np.load(runs / "training.npz") as f:
        summary = {"training_points": int(len(f["x_train"])), "test_points": int(len(f["x_test"])),
                   "model_seconds": float(f["model_seconds"]), "mean": emulator.info.get("mean"),
                   "largest_test_error": emulator.info.get("largest_test_error"), "gelman_rubin": r_hat,
                   "log_evidence": z}  # fmt: skip
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    log.info("wrote the JLA data of the documentation to %s", out)
    return chains


def copy_kids() -> None:
    """The summary of the KiDS-450 emulator and best fit, and the chains and S8 when they exist."""
    runs, out = config.paths.kids_runs, config.paths.root / "docs" / "data" / "kids450"
    out.mkdir(parents=True, exist_ok=True)
    emulator = Emulator.read(runs / "emulator.npz")
    compression = Compression.read(runs / "compression.npz")
    with np.load(runs / "training.npz") as f:
        errors = emulator_errors(emulator, compression, f["x_test"], f["terms_test"])
        summary = {"training_points": int(len(f["x_train"])), "test_points": int(len(f["x_test"])),
                   "mean": emulator.info.get("mean"), "errors": errors}  # fmt: skip
    with np.load(runs / "best_fit.npz") as f:
        summary["best_fit"] = dict(zip([str(n) for n in f["names"]], f["best_fit"].tolist()))
    summary["gelman_rubin"], summary["effective_sample_size"], summary["log_evidence"] = {}, {}, {}
    full_chains = {n: Chain.read(runs / f"{n}.npz") for n in kids_chains if (runs / f"{n}.npz").exists()}
    for name, full in full_chains.items():
        if full.weights is None:
            summary["gelman_rubin"][name] = full.gelman_rubin()
            summary["log_evidence"][name] = evidence(full)
            thinned(full).save(out / f"{name}.npz")
        else:  # the importance samples: a few thousand already
            summary["effective_sample_size"][name] = full.effective_sample_size()
            full.save(out / f"{name}.npz")
    proposal = config.kids.importance_chain
    if "exact_importance" in full_chains and proposal in full_chains:
        ratio = log_evidence_ratio(full_chains["exact_importance"], full_chains[proposal])
        summary["log_evidence"]["exact_importance"] = summary["log_evidence"][proposal] + ratio
        if (runs / f"{name}_s8.npy").exists():
            np.save(out / f"{name}_s8.npy", np.load(runs / f"{name}_s8.npy"))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    log.info("wrote the KiDS-450 data of the documentation to %s", out)


def main() -> int:
    """Copy the data of the documentation."""
    enable_logging(everything=True, file=config.paths.log_file("tools.make_docs_data"))
    copy_jla()
    copy_kids()
    return 0


if __name__ == "__main__":
    sys.exit(main())
