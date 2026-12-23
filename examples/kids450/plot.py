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

import matplotlib

matplotlib.use("Agg")  # figures are only written to files

from emumoped.plotting import triangle, use_style  # noqa: E402
from examples.config import config  # noqa: E402
from examples.kids450.plane import s8_plane  # noqa: E402


def main() -> int:
    """Draw the plane of S8 and Omega_m, light and dark."""
    chains = s8_plane(config.paths.kids_runs)
    if "emulator_mean" not in chains:
        print("no S8 in examples/kids450/runs: run examples.kids450.evidence first")
        return 1
    folder = config.paths.root / "examples" / "kids450" / "figures"
    folder.mkdir(exist_ok=True)
    for dark, name in ((False, "s8_omega_m.png"), (True, "s8_omega_m-dark.png")):
        use_style(dark=dark)
        triangle(chains.get("exact"), [chains["emulator_mean"]], width=5.0).export(str(folder / name), dpi=150)
    print(f"wrote {folder / 's8_omega_m.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
