"""Copy what the documentation shows from the runs of the examples, and compute its interactive figure.

    uv run python -m examples.jla.sample        # first: the chains
    uv run python -m tools.make_docs_data

Writes docs/data/jla/ (the three chains, thinned, and the emulator's training and test
errors) and docs/assets/demo.json (the interactive figure of the landing page). The
documentation then builds without running the
examples again.
"""

import json
import logging
import sys

import matplotlib

matplotlib.use("Agg")  # figures are only written to files

import numpy as np  # noqa: E402

from emumoped import (  # noqa: E402
    Chain,
    Compression,
    Emulator,
    GPSettings,
    fit_gp,
    latin_hypercube,  # noqa: E402
)
from emumoped.logs import enable_logging  # noqa: E402
from examples.config import config  # noqa: E402
from examples.jla.model import JLAModel  # noqa: E402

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


def emulator_demo() -> None:
    """The interactive figure of the landing page: a GP learning one MOPED coefficient of JLA.

    The coefficient with the widest range, as a function of omega_m at the best fit of the other
    parameters, from the exact model on a grid; and, for each number of training runs, the
    mean and standard deviation of a GP trained on that many runs (Latin hypercube in omega_m).
    """
    runs = config.paths.jla_runs
    model = JLAModel.read(config.paths.jla_data, config.jla.hubble)
    compression = Compression.read(runs / "compression.npz")
    with np.load(runs / "best_fit.npz") as f:
        w0 = float(f["best_fit"][1])
    low, high = config.jla.bounds[0]

    def coefficients(omega_m: np.ndarray) -> np.ndarray:
        return np.array([compression.compress(model.distance_moduli(np.array([om, w0]))) for om in omega_m])

    grid = np.linspace(low, high, 161)
    exact_all = coefficients(grid)
    index = int(np.argmax(np.ptp(exact_all, axis=0)))
    exact = exact_all[:, index]
    frames = []
    for n in (3, 4, 5, 6, 8, 10, 12, 15, 20, 25):
        x = latin_hypercube(n, [(low, high)], seed=3)
        y = coefficients(x[:, 0])[:, index]
        gp = fit_gp(x, y, GPSettings(restarts=4, seed=1))
        mean, var = gp.predict(grid[:, None])
        frames.append({"n": n, "x": np.round(x[:, 0], 5).tolist(), "y": np.round(y, 4).tolist(),
                       "mean": np.round(mean, 4).tolist(), "sd": np.round(np.sqrt(var), 4).tolist(),
                       "error": float(np.max(np.abs(mean - exact)))})  # fmt: skip
    demo = {"parameter": "omega_m", "w0": w0, "coefficient": index, "grid": np.round(grid, 5).tolist(),
            "exact": np.round(exact, 4).tolist(), "frames": frames}  # fmt: skip
    path = config.paths.root / "docs" / "assets" / "demo.json"
    path.write_text(json.dumps(demo, separators=(",", ":")))
    log.info("wrote %s: errors %s (noise = 1)", path, [round(f["error"], 4) for f in frames])


def main() -> int:
    """Copy the data of the documentation and compute its interactive figure."""
    enable_logging(everything=True, file=config.paths.log_file("tools.make_docs_data"))
    copy_jla()
    emulator_demo()
    return 0


if __name__ == "__main__":
    sys.exit(main())
