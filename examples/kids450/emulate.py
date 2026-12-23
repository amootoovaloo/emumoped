r"""Compress KiDS-450 with MOPED, run CLASS on a Latin hypercube, and train the emulator.

    uv run --extra kids python -m examples.kids450.emulate

1. The best fit of the 11 parameters, with the full likelihood of the 48 band powers.
2. The MOPED vectors there: 11 numbers instead of 48 band powers.
3. The three terms of the EE band powers (shear-shear, shear-alignment and
   alignment-alignment, at $A_\mathrm{IA} = 1$) from CLASS, at ``training_points`` points of
   the seven parameters they depend on. Each has one sign, so the emulator models the log
   of its 24 band powers (72 GPs); $A_\mathrm{IA}$ then enters exactly.
4. The error of the emulator on ``test_points`` other points of the eight parameters, on
   the compressed coefficients, in units of their noise (1), among the test points closest
   to the data; the mean function of ``config.kids.means`` with the smallest error is kept.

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


def build_terms():
    """The three terms of the EE band powers, flattened, for the processes."""
    model = build_model()
    return lambda physics: model.band_power_terms(physics).ravel()


def positive_terms(terms: np.ndarray) -> np.ndarray:
    """The terms (n, 3, 24) as 72 positive outputs: shear-shear, minus shear-alignment, alignment-alignment."""
    return np.concatenate([terms[:, 0], -terms[:, 1], terms[:, 2]], axis=1)


def emulated_band_powers(emulator: Emulator, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r"""The EE band powers and their variance, from the emulator, at points of the first eight parameters.

    The three terms are combined as $GG - A_\mathrm{IA}|GI| + A_\mathrm{IA}^2 II$; their GPs are
    independent, so the variances add with the weights $1$, $A_\mathrm{IA}^2$ and $A_\mathrm{IA}^4$.
    """
    k = config.kids.emulated
    mean, var = emulator.predict(theta[:, :k])
    n = mean.shape[1] // 3
    weights = np.stack([np.ones(len(theta)), -theta[:, k], theta[:, k] ** 2], axis=1)  # (n, 3)
    mean, var = mean.reshape(-1, 3, n), var.reshape(-1, 3, n)
    return np.einsum("nt,ntb->nb", weights, mean), np.einsum("nt,ntb->nb", weights**2, var)


def best_fit(model: KiDSModel, parallel: ParallelModel) -> np.ndarray:
    """The maximum of the posterior of the 48 band powers, with central differences in parallel."""
    s = config.kids
    low = np.array([v[1] for v in s.prior.values()])
    width = np.array([v[2] - v[1] for v in s.prior.values()])
    c_inv = np.linalg.inv(model.covariance)
    h = s.best_fit_step

    def cost_and_grad(u):  # in units of the prior box
        theta = low + width * u
        points = np.vstack([theta, theta + h * width * np.eye(len(u)), theta - h * width * np.eye(len(u))])
        residual = model.data - parallel(points)
        chi2 = np.einsum("ni,ij,nj->n", residual, c_inv, residual)
        n = len(u)
        return 0.5 * chi2[0], (0.5 * chi2[1 : n + 1] - 0.5 * chi2[n + 1 :]) / (2 * h)

    u0 = (np.array(s.start) - low) / width
    result = minimize(cost_and_grad, u0, jac=True, method="L-BFGS-B", bounds=[(1e-3, 1 - 1e-3)] * len(u0))
    log.info("best fit: chi2 = %.2f for %d band powers, after %d iterations", 2 * result.fun, len(model.data),
             result.nit)  # fmt: skip
    return low + width * result.x


def without_failures(x: np.ndarray, y: np.ndarray, label: str) -> tuple[np.ndarray, np.ndarray]:
    """The points where CLASS did not fail."""
    failed = np.isnan(y).any(axis=1)
    if failed.any():
        log.warning("CLASS failed at %d %s points, which are left out", failed.sum(), label)
    return x[~failed], y[~failed]


def main() -> int:
    """Find the best fit, compress, run CLASS, train and choose the emulator."""
    enable_logging(everything=True, file=config.paths.log_file("kids450.emulate"))
    s, runs = config.kids, config.paths.kids_runs
    runs.mkdir(parents=True, exist_ok=True)
    model, prior = build_model(), Prior(s.prior)
    full = ParallelModel("examples.kids450.emulate", "build_model", s.processes, s.threads)
    try:
        fiducial = best_fit(model, full)
    finally:
        full.close()
    np.savez(runs / "best_fit.npz", best_fit=fiducial, names=np.array(s.names))
    compression = Compression.build(model, model.data, model.covariance, fiducial, list(s.names),
                                    s.step * prior.scale())  # fmt: skip
    compression.info = {"data": "KiDS-450 band powers (Köhlinger et al. 2017), 24 EE and 24 BB",
                        "fiducial": "best fit of the 48 band powers"}  # fmt: skip
    compression.save(runs / "compression.npz")

    bounds = [(v[1], v[2]) for v in s.prior.values()]
    x_train = latin_hypercube(s.training_points, bounds[: s.emulated], seed=0)
    x_test = latin_hypercube(s.test_points, bounds[: s.emulated + 1], seed=1)  # with A_IA
    terms = ParallelModel("examples.kids450.emulate", "build_terms", s.processes, s.threads)
    start = time.perf_counter()
    try:
        y_train, y_test = terms(x_train), terms(x_test[:, : s.emulated])
    finally:
        terms.close()
    log.info("ran CLASS %d times in %.0f s on %d processes", len(x_train) + len(x_test), time.perf_counter() - start,
             s.processes)  # fmt: skip
    x_train, y_train = without_failures(x_train, y_train, "training")
    x_test, y_test = without_failures(x_test, y_test, "test")
    n = model.n_ee
    y_train, y_test = positive_terms(y_train.reshape(-1, 3, n)), y_test.reshape(-1, 3, n)
    positive = (y_train > 0).all(axis=1)  # the log needs it; a band window can dip below zero at an extreme point
    if not positive.all():
        log.warning("%d training points have a band-power term of the wrong sign, and are left out", (~positive).sum())
    x_train, y_train = x_train[positive], y_train[positive]
    np.savez_compressed(runs / "training.npz", x_train=x_train, y_train=y_train, x_test=x_test, terms_test=y_test)

    # the exact compressed coefficients of the test points, and the ones closest to the data
    alignment = x_test[:, s.emulated, None]
    exact_ee = y_test[:, 0] + alignment * y_test[:, 1] + alignment**2 * y_test[:, 2]
    b_ee = compression.vectors[:, :n]
    exact = exact_ee @ b_ee.T
    near = np.argsort(np.sum((exact - compression.data) ** 2, axis=1))[: int(s.near_fraction * len(exact))]

    rows, best = [], None
    for mean in s.means:
        emulator = Emulator.fit(x_train, y_train, list(s.names[: s.emulated]), replace(s.gp, mean=mean))
        band_powers, _ = emulated_band_powers(emulator, x_test)
        relative = np.abs(band_powers / exact_ee - 1)
        error = np.abs(band_powers @ b_ee.T - exact)  # in units of the noise of the coefficients
        rows.append([mean, f"{100 * np.median(error[near]):.2f}%", f"{100 * error[near].max():.1f}%",
                     f"{100 * error.max():.0f}%", f"{100 * np.median(relative):.3f}%"])  # fmt: skip
        if best is None or error[near].max() < best[1]:
            best = (emulator, error[near].max(), mean)
    console.print(table("Error of the emulator on the test points, as a percentage of the noise of the coefficients",
                        ["mean", "near the data: median", "near: largest", "everywhere: largest",
                         "band powers: median relative"], rows))  # fmt: skip
    emulator, worst, mean = best
    emulator.info.update({"mean": mean, "largest_error_near_data": float(worst), "training_points": len(x_train),
                          "test_points": len(x_test), "outputs": "gg, -gi, ii of the 24 EE band powers"})  # fmt: skip
    emulator.save(runs / "emulator.npz")
    log.info("kept the %s mean: largest error near the data %.1f%% of the noise", mean, 100 * worst)
    return 0


if __name__ == "__main__":
    sys.exit(main())
