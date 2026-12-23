r"""Compress JLA with MOPED, run the expensive model on a Latin hypercube, and train the emulator.

    uv run python -m examples.jla.emulate

1. The best fit of the six parameters, with the full likelihood of the 740 magnitudes, and
   the MOPED vectors there: six numbers instead of 740 magnitudes.
2. The compressed distance moduli at ``training_points`` points of $(\Omega_m, w_0)$, and at
   ``test_points`` other points to check the emulator.
3. One GP per MOPED coefficient, for each mean function of ``config.jla.means``; the one
   with the smallest error on the test points, in units of the noise of the compressed
   data (1), is kept.

Writes to examples/jla/runs/: best_fit.npz, compression.npz, training.npz and emulator.npz.
"""

import logging
import sys
import time
from dataclasses import replace

import numpy as np
from scipy.optimize import minimize

from emumoped import Compression, Emulator, Prior, latin_hypercube
from emumoped.logs import console, enable_logging, table
from examples.config import config
from examples.jla.model import JLAModel

log = logging.getLogger(__name__)


def run_model(model: JLAModel, compression: Compression, points: np.ndarray) -> np.ndarray:
    """The compressed distance moduli at each point of (omega_m, w0)."""
    return np.array([compression.compress(model.distance_moduli(p)) for p in points])


def best_fit(model: JLAModel, prior: Prior) -> np.ndarray:
    """The maximum of the posterior of the 740 magnitudes, from the best fit of JLApp."""
    s = config.jla
    c_inv = np.linalg.inv(model.covariance)

    def minus_log_posterior(theta):
        log_prior = prior.log_prob(theta)
        if not np.isfinite(log_prior):
            return np.inf
        residual = model.data - model(theta)
        return 0.5 * residual @ c_inv @ residual - log_prior

    options = {"xatol": s.best_fit_tolerance, "fatol": s.best_fit_tolerance, "maxfev": s.best_fit_evaluations}
    result = minimize(minus_log_posterior, model.start, method="Nelder-Mead", options=options)
    log.info("best fit after %d evaluations: -ln posterior %.4f (%.4f at the start)", result.nfev, result.fun,
             minus_log_posterior(model.start))  # fmt: skip
    return result.x


def main() -> int:
    """Compress, run the model, train and choose the emulator."""
    enable_logging(everything=True, file=config.paths.log_file("jla.emulate"))
    s, runs = config.jla, config.paths.jla_runs
    runs.mkdir(parents=True, exist_ok=True)
    model = JLAModel.read(config.paths.jla_data, config.jla.hubble)

    fiducial = best_fit(model, Prior(s.prior))
    np.savez(runs / "best_fit.npz", best_fit=fiducial, names=np.array(s.names))
    compression = Compression.build(model, model.data, model.covariance, fiducial, list(s.names), s.step)
    compression.info = {"data": "JLA (Betoule et al. 2014), 740 supernovae",
                        "fiducial": "best fit of the 740 magnitudes"}  # fmt: skip
    compression.save(runs / "compression.npz")

    start = time.perf_counter()
    x_train = latin_hypercube(s.training_points, s.bounds, seed=0)
    x_test = latin_hypercube(s.test_points, s.bounds, seed=1)
    y_train, y_test = run_model(model, compression, x_train), run_model(model, compression, x_test)
    seconds = time.perf_counter() - start
    log.info("ran the model %d times in %.0f s", len(x_train) + len(x_test), seconds)
    np.savez_compressed(runs / "training.npz", x_train=x_train, y_train=y_train, x_test=x_test, y_test=y_test,
                        model_seconds=seconds)  # fmt: skip

    rows, best = [], None
    for mean in s.means:
        emulator = Emulator.fit(x_train, y_train, list(s.names[: s.emulated]), replace(s.gp, mean=mean))
        error = np.abs(emulator.predict(x_test, variance=False)[0] - y_test)  # in units of the noise of y
        rows.append([mean, *[f"{e:.4f}" for e in error.max(axis=0)], f"{np.sqrt(np.mean(error**2)):.5f}"])
        if best is None or error.max() < best[1]:
            best = (emulator, error.max(), mean)
    console.print(table("Largest error on the test points, per MOPED coefficient (noise = 1)",
                        ["mean", *[f"y{i}" for i in range(compression.vectors.shape[0])], "rms"], rows))  # fmt: skip
    emulator, worst, mean = best
    emulator.info.update({"mean": mean, "largest_test_error": float(worst), "training_points": len(x_train),
                          "test_points": len(x_test)})  # fmt: skip
    emulator.save(runs / "emulator.npz")
    log.info("kept the %s mean: largest error %.4f; saved %s", mean, worst, runs / "emulator.npz")
    return 0


if __name__ == "__main__":
    sys.exit(main())
