"""The triangle plot of JLA: the exact model against the emulator.

    uv run python -m examples.jla.sample          # first: the chains
    uv run python -m examples.jla.plot

Writes examples/jla/figures/triangle.png (and a dark version, triangle-dark.png).
"""

import sys

import matplotlib

matplotlib.use("Agg")  # figures are only written to files

from emumoped import Prior  # noqa: E402
from emumoped.plotting import triangle, use_style  # noqa: E402
from examples.common import read_chains  # noqa: E402
from examples.config import config  # noqa: E402


def main() -> int:
    """Draw the exact model (dashed) and the marginalised emulator (filled), light and dark."""
    chains = read_chains(config.paths.jla_runs)
    exact, emulated = chains["exact"], chains["emulator_marginal"]
    exact.label, emulated.label = "exact model", "emulator"
    folder = config.paths.root / "examples" / "jla" / "figures"
    folder.mkdir(exist_ok=True)
    for dark, name in ((False, "triangle.png"), (True, "triangle-dark.png")):
        use_style(dark=dark)
        triangle(exact, [emulated], width=8.0, ranges=Prior(config.jla.prior).ranges()).export(
            str(folder / name), dpi=150
        )
    print(f"wrote {folder / 'triangle.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
