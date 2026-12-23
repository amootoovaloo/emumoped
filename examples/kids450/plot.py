r"""The plane of $S_8$ and $\Omega_m$ of KiDS-450: the exact model against the emulator.

    uv run --extra kids python -m examples.kids450.evidence     # first: S8 of the chains
    uv run --extra kids python -m examples.kids450.plot

Weak lensing measures $S_8 = \sigma_8\sqrt{\Omega_m/0.3}$ well and little else, so this plane shows
what the data say better than the triangle of the 11 parameters, most of which fill their
prior. $S_8$ and $\Omega_m$ come from CLASS at the evenly spaced samples of each chain where
examples.kids450.evidence computed them: the emulator's chain is filled, and the exact model
(the same samples, weighted by importance sampling) is dashed. Writes
examples/kids450/figures/s8_omega_m.png (and a dark version, s8_omega_m-dark.png).
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # figures are only written to files

import numpy as np  # noqa: E402

from emumoped import Chain  # noqa: E402
from emumoped.plotting import triangle, use_style  # noqa: E402
from examples.config import config  # noqa: E402

labels = {"exact_importance": "exact model", "emulator_mean": "emulator"}


def s8_chains(folder: Path) -> dict[str, Chain]:
    r"""$\Omega_m$ and $S_8$ of each chain whose $S_8$ is in ``folder``, with the weights of the chain."""
    chains = {}
    for name, label in labels.items():
        if not (folder / f"{name}_s8.npy").exists():
            continue
        sigma8, omega_m, s8 = np.load(folder / f"{name}_s8.npy").T
        weights = Chain.read(folder / f"{name}.npz").weights  # the importance samples are those of S8
        chains[name] = Chain(["omega_m", "S8"], np.column_stack([omega_m, s8]), np.zeros(len(s8)), label, {},
                             None if weights is None else weights / weights.sum())  # fmt: skip
    return chains


def main() -> int:
    """Draw the plane of S8 and Omega_m, light and dark."""
    chains = s8_chains(config.paths.kids_runs)
    if "emulator_mean" not in chains:
        print("no S8 in examples/kids450/runs: run examples.kids450.evidence first")
        return 1
    folder = config.paths.root / "examples" / "kids450" / "figures"
    folder.mkdir(exist_ok=True)
    for dark, name in ((False, "s8_omega_m.png"), (True, "s8_omega_m-dark.png")):
        use_style(dark=dark)
        triangle(chains.get("exact_importance"), [chains["emulator_mean"]], width=5.0).export(
            str(folder / name), dpi=150
        )
    print(f"wrote {folder / 's8_omega_m.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
