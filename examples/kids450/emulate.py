"""Compress KiDS-450 with MOPED, run CLASS on a Latin hypercube, and train the emulator.

    uv run --extra kids python -m examples.kids450.emulate

1. The best fit of the 11 parameters, with the full likelihood of the 48 band powers.
2. The MOPED vectors there: 11 numbers instead of 48 band powers.
3. The compressed EE band powers, from CLASS, at ``training_points`` points of the eight
   parameters that they depend on, and at ``test_points`` other points.
4. One GP per MOPED coefficient, for each mean function of ``config.kids.means``; the one
   with the smallest error on the test points, in units of the noise (1), is kept.

CLASS runs in ``config.kids.processes`` processes. Writes to examples/kids450/runs/:
best_fit.npz, compression.npz, training.npz and emulator.npz.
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
from examples.kids450.model import KiDSModel
from examples.parallel import ParallelModel

log = logging.getLogger(__name__)


def build_model() -> KiDSModel:
    """The model of the 48 band powers, for the processes."""
    return KiDSModel.read(config.paths.kids_data, config.kids.theory)


def build_ee():
    """The expensive EE band powers, for the processes."""
    return build_model().band_powers_ee


def best_fit(model: KiDSModel, prior: Prior, parallel: ParallelModel) -> np.ndarray:
    """The maximum of the posterior of the 48 band powers, with central differences in parallel."""
    s = config.kids
    low = np.array([v[1] for v in s.prior.values()])
    width = np.array([v[2] - v[1] for v in s.prior.values()])
    c_inv = np.linalg.inv(model.covariance)
    h = s.best_fit_step

    def cost_and_grad(u):  # in units of the prior box
        theta = low + width * u
        points = np.vstack([theta, theta + h * width * np.eye(len(u)), theta - h * width * np.eye(len(u))])
        r = model.data - parallel(points)
        chi2 = np.einsum("ni,ij,nj->n", r, c_inv, r)
        n = len(u)
        return 0.5 * chi2[0], (0.5 * chi2[1 : n + 1] - 0.5 * chi2[n + 1 :]) / (2 * h)

    u0 = (np.array(s.start) - low) / width
    result = minimize(cost_and_grad, u0, jac=True, method="L-BFGS-B", bounds=[(1e-3, 1 - 1e-3)] * len(u0))
    theta = low + width * result.x
    log.info("best fit: chi2 = %.2f for %d band powers, after %d iterations", 2 * result.fun, len(model.data),
             result.nit)  # fmt: skip
    return theta


def main() -> int:
    """Find the best fit, compress, run CLASS, train and choose the emulator."""
    enable_logging(everything=True, file=config.paths.log_file("kids450.emulate"))
    s, runs = config.kids, config.paths.kids_runs
    runs.mkdir(parents=True, exist_ok=True)
    model, prior = build_model(), Prior(s.prior)
    full = ParallelModel("examples.kids450.emulate", "build_model", s.processes)
    try:
        fiducial = best_fit(model, prior, full)
    finally:
        full.close()
    np.savez(runs / "best_fit.npz", best_fit=fiducial, names=np.array(s.names))

    widths = prior.scale()
    compression = Compression.build(model, model.data, model.covariance, fiducial, list(s.names), s.step * widths)
    compression.info = {"data": "KiDS-450 band powers (Köhlinger et al. 2017), 24 EE and 24 BB",
                        "fiducial": "best fit of the 48 band powers"}  # fmt: skip
    compression.save(runs / "compression.npz")

    bounds = [(v[1], v[2]) for v in list(s.prior.values())[: s.emulated]]
    x_train = latin_hypercube(s.training_points, bounds, seed=0)
    x_test = latin_hypercube(s.test_points, bounds, seed=1)
    ee = ParallelModel("examples.kids450.emulate", "build_ee", s.processes)
    start = time.perf_counter()
    try:
        b_ee = compression.vectors[:, : model.n_ee]
        y_train, y_test = ee(x_train) @ b_ee.T, ee(x_test) @ b_ee.T
    finally:
        ee.close()
    seconds = time.perf_counter() - start
    for label, x, y in (("training", x_train, y_train), ("test", x_test, y_test)):
        failed = np.isnan(y).any(axis=1)
        if failed.any():
            log.warning("CLASS failed at %d %s points, which are left out", failed.sum(), label)
    keep_train, keep_test = ~np.isnan(y_train).any(axis=1), ~np.isnan(y_test).any(axis=1)
    x_train, y_train, x_test, y_test = x_train[keep_train], y_train[keep_train], x_test[keep_test], y_test[keep_test]
    log.info("ran CLASS %d times in %.0f s on %d processes", len(x_train) + len(x_test), seconds, s.processes)
    np.savez_compressed(runs / "training.npz", x_train=x_train, y_train=y_train, x_test=x_test, y_test=y_test,
                        model_seconds=seconds)  # fmt: skip

    rows, best = [], None
    for mean in s.means:
        emulator = Emulator.fit(x_train, y_train, list(s.names[: s.emulated]), replace(s.gp, mean=mean))
        error = np.abs(emulator.predict(x_test)[0] - y_test)  # in units of the noise of y
        rows.append([mean, *[f"{e:.3f}" for e in error.max(axis=0)], f"{np.sqrt(np.mean(error**2)):.4f}"])
        if best is None or error.max() < best[1]:
            best = (emulator, error.max(), mean)
    console.print(table("Largest error on the test points, per MOPED coefficient (noise = 1)",
                        ["mean", *[f"y{i}" for i in range(len(s.names))], "rms"], rows))  # fmt: skip
    emulator, worst, mean = best
    emulator.info.update({"mean": mean, "largest_test_error": float(worst), "training_points": len(x_train),
                          "test_points": len(x_test)})  # fmt: skip
    emulator.save(runs / "emulator.npz")
    log.info("kept the %s mean: largest error %.4f; saved %s", mean, worst, runs / "emulator.npz")
    return 0


if __name__ == "__main__":
    sys.exit(main())
