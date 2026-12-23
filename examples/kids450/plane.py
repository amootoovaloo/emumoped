r"""The plane of $\Omega_m$ and $S_8$ of each chain, from CLASS at its evenly spaced samples.

examples.kids450.evidence computes $\sigma_8$, $\Omega_m$ and $S_8$ at about
``config.kids.s8_samples`` samples of each chain; the importance samples of the exact model
are among them, so they keep their weights. Neither CLASS nor matplotlib is imported, so
that the docs can use it.
"""

from pathlib import Path

import numpy as np

from emumoped import WeightedSamples
from examples.common import read_chains

labels = {"exact": "exact model", "emulator_mean": "emulator", "emulator_marginal": "emulator, marginalised"}


def s8_plane(folder: Path) -> dict[str, WeightedSamples]:
    r"""$\Omega_m$ and $S_8$ at the samples where CLASS gave them, with the weights of the chain (equal for MCMC)."""
    plane = {}
    for name, chain in read_chains(folder).items():
        if not (folder / f"{name}_s8.npy").exists():
            continue
        _, omega_m, s8 = np.load(folder / f"{name}_s8.npy").T
        weights = np.full(len(s8), 1 / len(s8)) if chain.weights is None else chain.weights
        plane[name] = WeightedSamples(["omega_m", "S8"], np.column_stack([omega_m, s8]), np.zeros(len(s8)), weights,
                                      labels[name])  # fmt: skip
    return plane
