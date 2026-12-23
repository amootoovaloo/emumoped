"""Copy what the documentation shows from the runs of the examples, and draw the figure of its cover.

    uv run python -m examples.jla.sample        # first: the chains
    uv run python -m tools.make_docs_data

Writes docs/data/jla/ (the three chains, thinned, and the emulator's training and test
errors) and docs/assets/cover.png. The documentation then builds without running the
examples again.
"""

import json
import logging
import sys

import matplotlib

matplotlib.use("Agg")  # figures are only written to files

import numpy as np  # noqa: E402
from getdist import MCSamples, plots  # noqa: E402

from emumoped import Chain, Emulator, Prior  # noqa: E402
from emumoped.logs import enable_logging  # noqa: E402
from emumoped import plotting  # noqa: E402
from examples.config import config  # noqa: E402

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


def cover(chains: dict[str, Chain]) -> None:
    """The omega_m - w0 contours of the exact model (dashed) and the emulator (teal), for the dark cover."""
    plotting.use_style(dark=True)
    colours, labels = plotting.plot_settings.colors, plotting.plot_settings.labels
    ranges = Prior(config.jla.prior).ranges()
    names = ["omega_m", "w0"]

    def samples(chain: Chain, label: str) -> MCSamples:
        idx = [chain.names.index(n) for n in names]
        return MCSamples(samples=chain.samples[:, idx], names=names,
                         labels=[labels[n] for n in names], label=label,
                         ranges={n: ranges[n] for n in names}, settings={"smooth_scale_2D": 0.4})  # fmt: skip

    g = plots.get_single_plotter(width_inch=6.0, ratio=0.82)
    g.settings.axes_fontsize = 13
    g.settings.axes_labelsize = 18
    g.settings.legend_fontsize = 13
    g.settings.figure_legend_frame = False
    g.settings.legend_frame = False
    g.settings.alpha_filled_add = 0.6
    g.settings.solid_contour_palefactor = 0.2
    colors = [colours["first"], colours["reference"]]
    g.plot_2d([samples(chains["emulator_marginal"], "emulator"), samples(chains["simulator"], "exact model")],
              names, filled=[True, False], colors=colors, ls=["-", "--"], lws=[1.4, 1.6])  # fmt: skip
    g.add_legend(["emulator", "exact model"], legend_loc="upper right")
    path = config.paths.root / "docs" / "assets" / "cover.png"
    g.export(str(path), dpi=180)
    log.info("drew %s", path)


def main() -> int:
    """Copy the data of the documentation and draw its cover."""
    enable_logging(everything=True, file=config.paths.log_file("tools.make_docs_data"))
    cover(copy_jla())
    return 0


if __name__ == "__main__":
    sys.exit(main())
