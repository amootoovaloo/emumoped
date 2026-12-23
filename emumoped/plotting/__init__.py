"""emumoped figure style and helpers, in the family of emupk and emuflow (requires matplotlib and getdist).

    from emumoped.plotting import triangle, use_style

    use_style()             # white background, as in a paper
    use_style(dark=True)    # transparent background and light text, for dark pages

The exact model is the reference: thin dashed near-black lines, as CLASS is in emupk
and the published chain in emuflow. What the emulators give is solid and coloured:
teal, then amber and rose for further sets of samples. Colours and labels are in
`PlotSettings`; ``plot_settings`` holds the default ones.
"""

import contextlib
import io
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from getdist import MCSamples, plots

from emumoped.chain import Chain, WeightedSamples

style_file = Path(__file__).with_name("emumoped.mplstyle")


@dataclass(frozen=True)
class PlotSettings:
    """Colours and labels of the figures.

    Attributes:
        colors: Colour of the exact model (the reference), of an emulator (teal), of a
            second and a third set of samples (amber, rose), and of secondary text.
        labels: LaTeX label of each parameter, without dollars.
        legend_size: Font size of the legends of triangle plots.
    """

    colors: dict = field(
        default_factory=lambda: {
            "reference": "#191919",
            "first": "#0f9d8a",
            "second": "#f2a541",
            "third": "#d1495b",
            "annotation": "#666666",
        }
    )
    labels: dict = field(
        default_factory=lambda: {
            "omega_m": r"\Omega_m",
            "w0": "w_0",
            "M": "M",
            "delta_M": r"\Delta_M",
            "alpha": r"\alpha",
            "beta": r"\beta",
            "omega_cdm": r"\omega_\mathrm{cdm}",
            "omega_b": r"\omega_b",
            "ln_As": r"\ln(10^{10}A_s)",
            "n_s": "n_s",
            "h": "h",
            "A_bary": r"A_\mathrm{bary}",
            "m_nu": r"\sum m_\nu",
            "A_IA": r"A_\mathrm{IA}",
            "A_n1": "A_{n,1}",
            "A_n2": "A_{n,2}",
            "A_n3": "A_{n,3}",
            "S8": "S_8",
            "sigma8": r"\sigma_8",
        }  # fmt: skip
    )
    legend_size: float = 11.0

    @classmethod
    def dark(cls) -> "PlotSettings":
        """The same, for a dark background: the reference is near-white, the colours lighter."""
        colors = {"reference": "#e7eaf4", "first": "#3fd5c4", "second": "#ffc46b", "third": "#ff7a8a",
                  "annotation": "#a3acc6"}  # fmt: skip
        return cls(colors=colors)


plot_settings = PlotSettings()

_dark: dict[Any, Any] = {
    "figure.facecolor": "none", "axes.facecolor": "none", "savefig.facecolor": "none",
    "text.color": "#e7eaf4", "axes.labelcolor": "#e7eaf4", "axes.titlecolor": "#e7eaf4",
    "axes.edgecolor": "#7d86a8", "xtick.color": "#7d86a8", "ytick.color": "#7d86a8",
    "xtick.labelcolor": "#c9cee0", "ytick.labelcolor": "#c9cee0", "legend.labelcolor": "#e7eaf4",
}  # fmt: skip


def use_style(dark: bool = False) -> None:
    """Use the emumoped style for the figures that follow.

    Args:
        dark: Whether the figures go on a dark page: transparent background, light text,
            and the colours of ``PlotSettings.dark()``.
    """
    global plot_settings
    plt.rcdefaults()  # forget the settings of an earlier dark style
    plt.style.use(style_file)
    if dark:
        plt.rcParams.update(_dark)
    plot_settings = PlotSettings.dark() if dark else PlotSettings()


def light_and_dark(draw) -> None:
    """Draw a figure twice, for a light and then a dark page, and show both.

    For pages that switch between a light and a dark theme, such as the documentation.

    Args:
        draw: A function without arguments that makes the figure in the current style.
    """
    for dark in (False, True):
        use_style(dark=dark)
        plt.rcParams.update({"figure.facecolor": "none", "axes.facecolor": "none", "savefig.facecolor": "none"})
        draw()
        plt.show()
    use_style()


@contextlib.contextmanager
def _quiet_getdist():
    """No warnings of getdist (such as "outlier fraction") while a figure is drawn: it logs them to the root logger."""
    previous = logging.root.manager.disable
    logging.disable(logging.WARNING)
    try:
        yield
    finally:
        logging.disable(previous)


def triangle(
    reference: Chain | WeightedSamples | None,
    others: list[Chain | WeightedSamples],
    names: list[str] | None = None,
    width: float = 7.0,
    ranges: dict[str, tuple[float, float]] | None = None,
) -> plots.GetDistPlotter:
    """Triangle plot of the exact model (dashed lines) and of emulators (filled, coloured).

    Args:
        reference: The chain of the exact model, drawn as dashed near-black contours.
            ``None`` for none.
        others: Further chains, for example of the emulator, filled in teal, amber and rose.
        names: Parameters to show. All those of the first chain by default.
        width: Width of the figure, in inches.
        ranges: Hard edges of parameters, such as those of uniform priors
            (``prior.ranges()``), so that the smoothing does not spill past them.

    Returns:
        The getdist plotter, whose figure is ``plotter.fig``.

    Example:
        ```python
        from emumoped.plotting import triangle, use_style

        use_style()
        triangle(exact, [emulated], ranges=prior.ranges()).export("triangle.png")
        ```
    """
    sets = ([reference] if reference is not None else []) + list(others)
    names = names or sets[0].names

    def samples(c: Chain | WeightedSamples) -> MCSamples:
        idx = [c.names.index(n) for n in names]
        with contextlib.redirect_stdout(io.StringIO()):  # getdist prints "Removed no burn in"
            return MCSamples(
                samples=c.samples[:, idx],
                weights=c.weights,
                names=names,
                labels=[plot_settings.labels.get(n, n) for n in names],
                label=c.label,
                ranges={n: r for n, r in (ranges or {}).items() if n in names},
                settings={"smooth_scale_2D": 0.4, "smooth_scale_1D": 0.4},
            )

    # the reference is drawn last, so that its dashed lines lie on top
    ordered = list(others) + ([reference] if reference is not None else [])
    palette = [plot_settings.colors[k] for k in ("first", "second", "third")]
    colors = palette[: len(others)] + ([plot_settings.colors["reference"]] if reference is not None else [])
    filled = [True] * len(others) + ([False] if reference is not None else [])
    styles = ["-"] * len(others) + (["--"] if reference is not None else [])
    dark = plot_settings.colors["reference"] != PlotSettings().colors["reference"]
    g = plots.get_subplot_plotter(width_inch=width)
    g.settings.axes_fontsize = 11
    g.settings.axes_labelsize = 15
    g.settings.legend_fontsize = plot_settings.legend_size
    g.settings.figure_legend_frame = False
    g.settings.alpha_filled_add = 0.6 if dark else 0.75
    g.settings.solid_contour_palefactor = 0.2 if dark else 0.55
    g.settings.linewidth_contour = 1.1
    g.settings.linewidth = 1.4
    with contextlib.redirect_stdout(io.StringIO()), _quiet_getdist():  # getdist prints and warns as it smooths
        g.triangle_plot(
            [samples(c) for c in ordered],
            filled=filled,
            contour_colors=colors,
            contour_ls=styles,
            contour_lws=[1.2] * len(ordered),
            line_args=[
                {"color": c, "ls": s, "lw": 1.4, "zorder": 3 + i} for i, (c, s) in enumerate(zip(colors, styles))
            ],
            legend_labels=[c.label for c in sets],
            legend_loc="upper right",
        )
    if reference is not None and g.legend is not None:  # legend in the order given: reference first
        handles = g.legend.legend_handles
        g.legend.remove()
        g.fig.legend(handles[-1:] + handles[:-1], [c.label for c in sets], loc="upper right", frameon=False,
                     fontsize=plot_settings.legend_size, bbox_to_anchor=(0.98, 0.98))  # fmt: skip
    for ax in np.ravel(g.subplots):
        if ax is not None:
            ax.tick_params(direction="in", top=True, right=True)
    return g
