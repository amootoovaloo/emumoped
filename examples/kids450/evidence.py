r"""$S_8$ and the Bayesian evidence of KiDS-450, from the emulator's chain and the exact model.

    uv run --extra kids python -m examples.kids450.importance   # first: the chains
    uv run --extra kids python -m examples.kids450.evidence

$S_8 = \sigma_8\sqrt{\Omega_m/0.3}$ needs $\sigma_8$, which the emulator does not give: CLASS
computes it at ``config.kids.s8_samples`` samples of each chain, evenly spaced, in parallel,
once (it is kept in runs/, and a later run reuses it).

The evidence of an emulator chain is that of MCEvidence, on samples of each walker two
autocorrelation times apart (closer samples bias it), with the log-posterior of the chain
plus the constant of the likelihood, $-\frac{p}{2}\ln 2\pi$. That of the exact model follows from
the importance sampling: $Z_\mathrm{exact} / Z_\mathrm{emulator}$ is the mean of
$L_\mathrm{exact} / L_\mathrm{emulator}$ over the emulator's samples.
"""

import logging
import sys

import numpy as np

from emumoped import Chain, log_evidence
from emumoped.logs import console, enable_logging, table
from examples.config import config
from examples.kids450.model import KiDSModel
from examples.kids450.sample import read_chains
from examples.parallel import ParallelModel

log = logging.getLogger(__name__)


def build_sigma8():
    """sigma8 and Omega_m from CLASS, for the processes."""
    return KiDSModel.read(config.paths.kids_data, config.kids.theory).sigma8_omega_m


def evenly(chain: Chain, n: int) -> slice:
    """About ``n`` samples of a chain, evenly spaced."""
    return slice(None, None, max(len(chain) // n, 1))


def s8_table(chain: Chain, parallel: ParallelModel) -> np.ndarray:
    r"""$\sigma_8$, $\Omega_m$ and $S_8$ at evenly spaced samples of a chain, of shape (n, 3)."""
    sigma8_omega_m = parallel(chain.samples[evenly(chain, config.kids.s8_samples)])
    s8 = sigma8_omega_m[:, 0] * np.sqrt(sigma8_omega_m[:, 1] / 0.3)  # the definition of S8
    return np.column_stack([sigma8_omega_m, s8])


def log_evidence_ratio(exact: Chain, proposal: Chain) -> float:
    r"""$\ln(Z_\mathrm{exact}/Z_\mathrm{proposal})$, the log of the mean of $p/q$ over the samples of the proposal."""
    every = evenly(proposal, len(exact))
    points, log_q = proposal.samples[every][: len(exact)], proposal.log_prob[every][: len(exact)]
    if not np.array_equal(points, exact.samples):
        raise ValueError("the exact samples are not those of the proposal chain")
    log_w = np.where(np.isfinite(exact.log_prob), exact.log_prob - log_q, -np.inf)
    return float(log_w.max() + np.log(np.mean(np.exp(log_w - log_w.max()))))


def main() -> int:
    """Print S8 and the log-evidence of each chain."""
    enable_logging(everything=True, file=config.paths.log_file("kids450.evidence"))
    chains, runs, p = read_chains(), config.paths.kids_runs, len(config.kids.names)
    missing = [n for n in chains if not (runs / f"{n}_s8.npy").exists()]
    if missing:
        parallel = ParallelModel("examples.kids450.evidence", "build_sigma8", config.kids.processes,
                                 config.kids.threads)  # fmt: skip
        try:
            for name in missing:
                np.save(runs / f"{name}_s8.npy", s8_table(chains[name], parallel))
        finally:
            parallel.close()

    evidence = {}
    for name, chain in chains.items():
        if chain.weights is None:
            independent = chain.independent()
            log_target = independent.log_prob - 0.5 * p * np.log(2 * np.pi)
            evidence[name] = log_evidence(independent.samples, log_target, split=True).value
            log.info("%s: %d independent samples (every %d steps)", name, len(independent), independent.info["thinned"])
    proposal = config.kids.importance_chain
    if "exact_importance" in chains and proposal in evidence:
        ratio = log_evidence_ratio(chains["exact_importance"], chains[proposal])
        evidence["exact_importance"] = evidence[proposal] + ratio

    rows = []
    for name, chain in chains.items():
        s8 = np.load(runs / f"{name}_s8.npy")[:, 2]
        weights = None if chain.weights is None else chain.weights[evenly(chain, config.kids.s8_samples)]
        mean = np.average(s8, weights=weights)
        std = np.sqrt(np.average((s8 - mean) ** 2, weights=weights))
        rows.append([chain.label or name, f"{mean:.3f} ± {std:.3f}", f"{evidence.get(name, np.nan):.3f}"])
    console.print(table("S8 and log-evidence", ["chain", "S8", "ln Z"], rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
