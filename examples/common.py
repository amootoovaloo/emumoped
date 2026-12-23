"""What the examples share: their chains, the comparison with the exact model, and the copy for the docs.

Each example has a chain (or weighted samples) of the exact model, ``exact``, and chains
of the emulator, ``emulator_mean`` and, as an option, ``emulator_marginal``. The docs read
the copy that `copy_to_docs` writes, so that they build without running the examples.
"""

import json
import logging
from pathlib import Path

import numpy as np

from emumoped import Chain, WeightedSamples, read_samples
from emumoped.logs import console, table
from emumoped.plotting import plot_settings

log = logging.getLogger(__name__)

titles = {"exact": "Exact model", "emulator_mean": "Emulator, mean", "emulator_marginal": "Emulator, marginalised"}
docs_samples = 50000  # per chain in the docs: smooth figures, small files

Samples = Chain | WeightedSamples


def read_chains(folder: Path) -> dict[str, Samples]:
    """The chains of an example that exist in ``folder``, the exact model first."""
    return {name: read_samples(folder / f"{name}.npz") for name in titles if (folder / f"{name}.npz").exists()}


def seconds_per_evaluation(chain: Samples) -> float:
    """The time of one evaluation of the posterior: that of the chain over all its steps (burn-in too) and walkers."""
    if isinstance(chain, Chain):
        return chain.info["seconds"] / (chain.info["settings"]["steps"] * chain.walkers.shape[1])
    return chain.info["seconds"] / chain.info["samples"]


def comparison(chains: dict[str, Samples]) -> tuple[list[str], list[list[str]]]:
    """The mean and standard deviation of each parameter in each chain, and the shift from the exact model."""
    exact = chains["exact"]
    columns = ["parameter"] + [titles[name] for name in chains]
    rows = []
    for i, p in enumerate(exact.names):
        row = [p, f"{exact.mean()[i]:.3f} ± {exact.std()[i]:.3f}"]
        for name, chain in chains.items():
            if name != "exact":
                shift = (chain.mean()[i] - exact.mean()[i]) / exact.std()[i]
                row.append(f"{chain.mean()[i]:.3f} ± {chain.std()[i]:.3f} ({shift:+.3f}σ)")
        rows.append(row)
    return columns, rows


def print_comparison(chains: dict[str, Samples]) -> None:
    """Print `comparison`, and the time per evaluation and log-evidence of each chain."""
    columns, rows = comparison(chains)
    console.print(table("Mean ± standard deviation (shift from the exact model)", columns, rows))
    console.print(table("Time per evaluation and log-evidence", ["chain", "ms", "ln Z"],
                        [[titles[n], f"{1e3 * seconds_per_evaluation(c):.3f}", f"{c.log_evidence():.3f}"]
                         for n, c in chains.items()]))  # fmt: skip


def markdown_comparison(chains: dict[str, Samples]) -> str:
    """`comparison` as a table of markdown, with the symbols of the parameters, for the docs."""
    columns, rows = comparison(chains)
    lines = ["| | " + " | ".join(columns[1:]) + " |", "|---|" + "--:|" * (len(columns) - 1)]
    for row in rows:
        symbol = plot_settings.labels.get(row[0], row[0])
        lines.append(f"| ${symbol}$ | " + " | ".join(row[1:]) + " |")
    return "\n".join(lines)


def copy_to_docs(chains: dict[str, Samples], folder: Path, extra: dict | None = None) -> dict:
    """Write about `docs_samples` samples of each chain to ``folder``, and a summary, ``summary.json``.

    The summary has, for each chain, its log-evidence and time per evaluation, and R-hat
    (chains of MCMC) or the effective sample size (weighted samples), computed from the
    whole chain; and ``extra``, such as the training of the emulator.
    """
    folder.mkdir(parents=True, exist_ok=True)
    summary: dict = {"chains": {}, **(extra or {})}
    for name, chain in chains.items():
        entry = {"log_evidence": chain.log_evidence(), "seconds_per_evaluation": seconds_per_evaluation(chain)}
        if isinstance(chain, Chain):
            entry["gelman_rubin"] = chain.gelman_rubin()
            chain.thin(max(len(chain) // docs_samples, 1)).save(folder / f"{name}.npz")
        else:  # weighted samples: a few thousand already
            entry["effective_sample_size"] = chain.effective_sample_size()
            chain.save(folder / f"{name}.npz")
        summary["chains"][name] = entry
    (folder / "summary.json").write_text(json.dumps(summary, indent=2))
    log.info("wrote the data of the documentation to %s", folder)
    return summary


def read_docs(folder: Path) -> tuple[dict[str, Samples], dict]:
    """The chains and the summary written by `copy_to_docs`."""
    return read_chains(folder), json.loads((folder / "summary.json").read_text())


def largest(values: dict[str, float]) -> float:
    """The largest of the values of each parameter, such as R-hat."""
    return float(np.max(list(values.values())))
