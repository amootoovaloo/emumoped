"""The triangle plot of KiDS-450: the chains written so far.

    uv run --extra kids python -m examples.kids450.sample     # first: the chains
    uv run --extra kids python -m examples.kids450.plot

The emulator chains are filled (marginalised in teal, mean in amber) and, once
examples.kids450.importance has run, the exact model (the importance-sampled chain) is
dashed. The parameters are ``config.kids.triangle``. Writes
examples/kids450/figures/triangle.png (and a dark version, triangle-dark.png).
"""

import sys

import matplotlib

matplotlib.use("Agg")  # figures are only written to files

from emumoped import Chain, Prior  # noqa: E402
from emumoped.plotting import triangle, use_style  # noqa: E402
from examples.config import config  # noqa: E402
from examples.kids450.sample import chain_names  # noqa: E402

labels = {
    "exact_importance": "exact model",
    "emulator_mean": "emulator, mean",
    "emulator_marginal": "emulator, marginalised",
}


def main() -> int:
    """Draw the chains that exist, light and dark."""
    runs = config.paths.kids_runs
    chains = {n: Chain.read(runs / f"{n}.npz") for n in chain_names if (runs / f"{n}.npz").exists()}
    if not chains:
        print(f"no chains in {runs}: run examples.kids450.sample first")
        return 1
    for name, chain in chains.items():
        chain.label = labels[name]
    exact = chains.get("exact_importance")
    emulated = [chains[n] for n in ("emulator_marginal", "emulator_mean") if n in chains]
    ranges = {n: r for n, r in Prior(config.kids.prior).ranges().items() if n in config.kids.triangle}
    folder = config.paths.root / "examples" / "kids450" / "figures"
    folder.mkdir(exist_ok=True)
    for dark, name in ((False, "triangle.png"), (True, "triangle-dark.png")):
        use_style(dark=dark)
        triangle(exact, emulated, names=list(config.kids.triangle), width=8.0, ranges=ranges).export(
            str(folder / name), dpi=150
        )
    print(f"wrote {folder / 'triangle.png'}: {', '.join(labels[n] for n in chains)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
