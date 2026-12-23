r"""Find the best fit of KiDS-450, run CLASS on a Latin hypercube, and train the emulator.

    uv run --extra kids python -m examples.kids450.emulate

1. The best fit of the 11 parameters, with the full likelihood of the 48 band powers.
2. The MOPED vectors there, only to measure the error of the emulator in units of the
   noise of the compressed data (examples.kids450.compress then compresses at the
   median of the posterior).
3. The three terms of the EE band powers (shear-shear, shear-alignment and
   alignment-alignment, at $A_\mathrm{IA} = 1$) from CLASS, at ``training_points`` points of
   the seven parameters they depend on. Each has one sign, so the emulator models the log
   of its 24 band powers (72 GPs); $A_\mathrm{IA}$ then enters exactly.
4. The error of the emulator on ``test_points`` other points of the eight parameters, on
   the compressed coefficients, in units of their noise (1), among the test points closest
   to the data; the mean function of ``config.kids.means`` with the smallest error is kept.

CLASS runs in ``config.kids.processes`` processes. Writes to examples/kids450/runs/:
best_fit.npz, training.npz and emulator.npz.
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


def emulated_band_powers(emulator: Emulator, theta: np.ndarray, variance: bool = True
                         ) -> tuple[np.ndarray, np.ndarray | None]:  # fmt: skip
    r"""The EE band powers and their variance, from the emulator, at points of the first eight parameters.

    The three terms are combined as $GG - A_\mathrm{IA}|GI| + A_\mathrm{IA}^2 II$; their GPs are
    independent, so the variances add with the weights $1$, $A_\mathrm{IA}^2$ and $A_\mathrm{IA}^4$.
    Without the ``variance`` (``None``), the band powers are several times faster.
    """
    k = config.kids.emulated
    mean, var = emulator.predict(theta[:, :k], variance)
    n = mean.shape[1] // 3
    weights = np.stack([np.ones(len(theta)), -theta[:, k], theta[:, k] ** 2], axis=1)  # (n, 3)
    band_powers = np.einsum("nt,ntb->nb", weights, mean.reshape(-1, 3, n))
    if var is None:
        return band_powers, None
    return band_powers, np.einsum("nt,ntb->nb", weights**2, var.reshape(-1, 3, n))


def emulator_errors(emulator: Emulator, compression: Compression, x_test: np.ndarray, terms_test: np.ndarray) -> dict:
    r"""The errors of the emulator on the test points, as fractions.

    Args:
        emulator: The emulator of the three terms.
        compression: The MOPED compression.
        x_test: The test points, of the first eight parameters (with $A_\mathrm{IA}$).
        terms_test: The three terms of the EE band powers from CLASS there, of shape ``(n, 3, 24)``.

    Returns:
        The median and largest error of the compressed coefficients, in units of their
        noise, among the ``config.kids.near_fraction`` of the test points closest to the
        data; the largest everywhere; and the median relative error of the band powers.
    """
    alignment = x_test[:, config.kids.emulated, None]
    exact_ee = terms_test[:, 0] + alignment * terms_test[:, 1] + alignment**2 * terms_test[:, 2]
    b_ee = compression.vectors[:, : terms_test.shape[2]]
    exact = exact_ee @ b_ee.T
    near = np.argsort(np.sum((exact - compression.data) ** 2, axis=1))[: int(config.kids.near_fraction * len(exact))]
    band_powers, _ = emulated_band_powers(emulator, x_test, variance=False)
    error = np.abs(band_powers @ b_ee.T - exact)  # in units of the noise of the coefficients
    relative = np.abs(band_powers / exact_ee - 1)
    return {"median_near_data": float(np.median(error[near])), "largest_near_data": float(error[near].max()),
            "largest": float(error.max()), "median_band_powers": float(np.median(relative))}  # fmt: skip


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
    """Find the best fit, run CLASS, train and choose the emulator."""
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

    rows, best = [], None
    for mean in s.means:
        emulator = Emulator.fit(x_train, y_train, list(s.names[: s.emulated]), replace(s.gp, mean=mean))
        errors = emulator_errors(emulator, compression, x_test, y_test)
        rows.append([mean, f"{100 * errors['median_near_data']:.2f}%", f"{100 * errors['largest_near_data']:.1f}%",
                     f"{100 * errors['largest']:.0f}%", f"{100 * errors['median_band_powers']:.3f}%"])  # fmt: skip
        if best is None or errors["largest_near_data"] < best[1]["largest_near_data"]:
            best = (emulator, errors, mean)
    console.print(table("Error of the emulator on the test points, as a percentage of the noise of the coefficients",
                        ["mean", "near the data: median", "near: largest", "everywhere: largest",
                         "band powers: median relative"], rows))  # fmt: skip
    emulator, errors, mean = best
    emulator.info.update({"mean": mean, "largest_error_near_data": errors["largest_near_data"], "errors": errors,
                          "training_points": len(x_train), "test_points": len(x_test),
                          "outputs": "gg, -gi, ii of the 24 EE band powers"})  # fmt: skip
    emulator.save(runs / "emulator.npz")
    worst = 100 * errors["largest_near_data"]
    log.info("kept the %s mean: largest error near the data %.1f%% of the noise", mean, worst)
    return 0


if __name__ == "__main__":
    sys.exit(main())
