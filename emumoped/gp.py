r"""A Gaussian Process for one output, written in JAX and usable from NumPy.

The inputs $\mathbf{x}$ are first whitened with the mean and covariance of the
training points, $\mathbf{u} = \mathbf{W}(\mathbf{x} - \bar{\mathbf{x}})$, so that
one length scale per direction is enough. The output is transformed,

* ``"none"``: $t = y$, for quantities of either sign, such as MOPED coefficients;
* ``"log"``: $t = \ln y$, for positive quantities over orders of magnitude, such as band powers;
* ``"arcsinh"``: $t = \operatorname{arcsinh}(y/s)$, a logarithm that keeps the sign;

and a mean function, a polynomial in $\mathbf{u}$ of degree 0, 1 or 2, is fitted to $t$
by least squares. The GP models what is left, standardised to $z$, with the kernel

$$k(\mathbf{u}, \mathbf{u}') = \sigma_f^2 \exp\Big[-\frac{1}{2}\sum_i \frac{(u_i - u'_i)^2}{\ell_i^2}\Big];$$

$\ln \sigma_f$ and $\ln \ell_i$ maximise the log marginal likelihood

$$\ln p(\mathbf{z}) = -\tfrac{1}{2}\mathbf{z}^\top(\mathbf{K} + \sigma_n^2\mathbf{I})^{-1}\mathbf{z}
- \tfrac{1}{2}\ln|\mathbf{K} + \sigma_n^2\mathbf{I}| - \tfrac{n}{2}\ln 2\pi,$$

with its exact gradient from JAX. At a new point the mean is $\mathbf{k}_*^\top\boldsymbol{\alpha}$,
with $\boldsymbol{\alpha} = (\mathbf{K} + \sigma_n^2\mathbf{I})^{-1}\mathbf{z}$, and the variance
$\sigma_f^2 - \mathbf{k}_*^\top(\mathbf{K} + \sigma_n^2\mathbf{I})^{-1}\mathbf{k}_*$; both are carried
back to the units of $y$, through the transform to first order. The small noise
$\sigma_n$ only keeps the matrix well conditioned and is not in the predictions.
"""

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cached_property

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import ArrayLike
from scipy.linalg import cho_solve, cholesky, solve_triangular
from scipy.optimize import minimize

from emumoped.config import GPSettings

log = logging.getLogger(__name__)

degrees = {"constant": 0, "linear": 1, "quadratic": 2}


def _kernel(u1, u2, log_amplitude, log_scales):
    d = (u1[:, None, :] - u2[None, :, :]) / jnp.exp(log_scales)
    return jnp.exp(2 * log_amplitude) * jnp.exp(-0.5 * jnp.sum(d**2, axis=-1))


def basis(u, degree: int):
    """The polynomial terms of the mean function at whitened inputs ``u``, of shape ``(n, d)``."""
    xp = jnp if isinstance(u, jax.Array) else np
    terms = [xp.ones(u.shape[0])]
    if degree >= 1:
        terms += [u[:, i] for i in range(u.shape[1])]
    if degree >= 2:
        terms += [u[:, i] * u[:, j] for i in range(u.shape[1]) for j in range(i, u.shape[1])]
    return xp.stack(terms, axis=1)


def negative_log_marginal(params, u, z, log_noise):
    """Negative log marginal likelihood of standardised outputs ``z`` at whitened inputs ``u``.

    ``params`` is ``[ln sigma_f, ln l_1, ..., ln l_d]``.
    """
    k = _kernel(u, u, params[0], params[1:]) + jnp.exp(2 * log_noise) * jnp.eye(len(z))
    chol = jnp.linalg.cholesky(k)
    alpha = jax.scipy.linalg.cho_solve((chol, True), z)
    return 0.5 * z @ alpha + jnp.sum(jnp.log(jnp.diag(chol))) + 0.5 * len(z) * jnp.log(2 * jnp.pi)


def forward(y, transform: str, scale: float):
    """The output as the GP models it, before the mean function: $t(y)$."""
    xp = jnp if isinstance(y, jax.Array) else np
    if transform == "log":
        return xp.log(y)
    if transform == "arcsinh":
        return xp.arcsinh(y / scale)
    return y


def backward(t, var_t, transform: str, scale: float):
    """The output and its variance in the units of $y$, from $t$ and its variance (to first order)."""
    xp = jnp if isinstance(t, jax.Array) else np
    if transform == "log":
        y = xp.exp(t)
        return y, y**2 * var_t
    if transform == "arcsinh":
        return scale * xp.sinh(t), (scale * xp.cosh(t)) ** 2 * var_t
    return t, var_t


@dataclass
class GP:
    r"""A trained Gaussian Process for one output. Train one with `fit_gp`.

    Attributes:
        x: Training inputs, of shape ``(n, d)``.
        y: Training outputs, of shape ``(n,)``.
        log_amplitude: $\ln \sigma_f$.
        log_scales: $\ln \ell_i$, of shape ``(d,)``.
        log_noise: $\ln \sigma_n$.
        shift: Mean of the training inputs.
        whitening: The matrix $\mathbf{W}$ that whitens the inputs.
        transform: ``"none"``, ``"log"`` or ``"arcsinh"``.
        scale: The scale $s$ of ``"arcsinh"`` (1 otherwise).
        mean: Degree of the polynomial mean function: ``"constant"``, ``"linear"`` or ``"quadratic"``.
        coefficients: The coefficients of the mean function.
        residual_std: Standard deviation of $t$ minus the mean function, which standardises it.
        info: The settings and the result of the training.
    """

    x: np.ndarray
    y: np.ndarray
    log_amplitude: float
    log_scales: np.ndarray
    log_noise: float
    shift: np.ndarray
    whitening: np.ndarray
    transform: str = "none"
    scale: float = 1.0
    mean: str = "constant"
    coefficients: np.ndarray = field(default_factory=lambda: np.zeros(1))
    residual_std: float = 1.0
    info: dict = field(default_factory=dict)

    @property
    def n_dim(self) -> int:
        """Number of inputs."""
        return self.x.shape[1]

    def whiten(self, x):
        """Whitened inputs; NumPy or JAX arrays of shape ``(n, d)``."""
        return (x - self.shift) @ self.whitening.T

    def residuals(self) -> np.ndarray:
        """The standardised training outputs $z$ that the GP models."""
        u = self.whiten(self.x)
        return (forward(self.y, self.transform, self.scale) - basis(u, degrees[self.mean]) @ self.coefficients) / (
            self.residual_std
        )

    def prediction_arrays(self) -> dict[str, np.ndarray]:
        """What a prediction needs, as arrays: the whitening, the hyperparameters, alpha and the inverse of L.

        NumPy and SciPy, so that they can be built while JAX traces a prediction. `predict_from`
        takes them, and `Emulator` stacks those of its GPs to predict all their outputs at once.
        """
        u = self.whiten(self.x)
        d = (u[:, None, :] - u[None, :, :]) / np.exp(self.log_scales)
        k = np.exp(2 * self.log_amplitude) * np.exp(-0.5 * np.sum(d**2, axis=-1))
        chol = cholesky(k + np.exp(2 * self.log_noise) * np.eye(len(self.y)), lower=True)
        # L^{-1} once, so that the variance of each new point is a product of matrices, not a solve
        chol_inv = solve_triangular(chol, np.eye(len(self.y)), lower=True)
        return {"shift": self.shift, "whitening": self.whitening, "u": u, "log_amplitude": np.array(self.log_amplitude),
                "log_scales": self.log_scales, "alpha": cho_solve((chol, True), self.residuals()),
                "chol_inv": chol_inv, "coefficients": self.coefficients, "residual_std": np.array(self.residual_std),
                "scale": np.array(self.scale)}  # fmt: skip

    @cached_property
    def _state(self) -> dict[str, np.ndarray]:
        return self.prediction_arrays()

    def _predict_rows(self, x, variance: bool = True):
        return predict_from(self._state, x, variance, self.transform, degrees[self.mean])

    @property
    def jax_predict(self) -> Callable:
        """Mean and variance as a pure JAX function of the inputs.

        The function takes one point of shape ``(d,)``, or points of shape ``(n, d)``,
        and returns the mean and the variance in the units of ``y`` (scalars, or arrays
        of shape ``(n,)``). It can be jitted, vmapped and differentiated.
        """
        self._state  # built now, outside any trace

        def predict(x):
            x = jnp.asarray(x)
            mean, var = self._predict_rows(jnp.atleast_2d(x))
            return (mean[0], var[0]) if x.ndim == 1 else (mean, var)

        return predict

    @cached_property
    def _compiled(self) -> Callable:
        self._state
        return jax.jit(self._predict_rows, static_argnums=1)

    def predict(self, x: ArrayLike, variance: bool = True) -> tuple[np.ndarray | float, np.ndarray | float | None]:
        """Mean and variance of the output, in double precision.

        Args:
            x: One point of shape ``(d,)``, or points of shape ``(n, d)``.
            variance: Whether to compute the variance; without it, the mean is several
                times faster.

        Returns:
            The mean and the variance (``None`` without it): floats for one point,
            otherwise arrays of shape ``(n,)``.
        """
        x = np.asarray(x, dtype=float)
        single = x.ndim == 1
        x = np.atleast_2d(x)
        if x.shape[1] != self.n_dim:
            raise ValueError(f"expected {self.n_dim} inputs, got {x.shape[1]}")
        with jax.enable_x64(True):
            mean, var = self._compiled(x, variance)
        mean, var = np.asarray(mean), None if var is None else np.asarray(var)
        if single:
            return float(mean[0]), None if var is None else float(var[0])
        return mean, var


def predict_from(arrays: dict, x, variance: bool, transform: str, degree: int):
    """The mean and variance (``None`` without it) of a GP at points ``x`` of shape ``(n, d)``, from its arrays.

    A pure JAX function of the arrays of `GP.prediction_arrays`, so that it can be
    vmapped over the stacked arrays of several GPs.
    """
    u = (x - arrays["shift"]) @ arrays["whitening"].T
    k_s = _kernel(u, arrays["u"], arrays["log_amplitude"], arrays["log_scales"])
    t = basis(u, degree) @ arrays["coefficients"] + arrays["residual_std"] * (k_s @ arrays["alpha"])
    if not variance:
        return backward(t, 0.0, transform, arrays["scale"])[0], None
    v = k_s @ arrays["chol_inv"].T  # (L^{-1} k_*)^T
    var_z = jnp.maximum(jnp.exp(2 * arrays["log_amplitude"]) - jnp.sum(v**2, axis=1), 0.0)
    return backward(t, arrays["residual_std"] ** 2 * var_z, transform, arrays["scale"])


def fit_gp(x: ArrayLike, y: ArrayLike, settings: GPSettings = GPSettings()) -> GP:
    """Train a Gaussian Process on one output.

    Args:
        x: Training inputs, of shape ``(n, d)``.
        y: Training outputs, of shape ``(n,)``.
        settings: Transform, mean function, restarts, bounds and noise.

    Returns:
        The trained GP, with the best of the restarts.

    Raises:
        ValueError: If ``transform="log"`` and an output is not positive.

    Example:
        ```python
        gp = emumoped.fit_gp(points, values, emumoped.GPSettings(mean="linear", restarts=10))
        mean, variance = gp.predict([0.3, -1.0])
        ```
    """
    x, y = np.atleast_2d(np.asarray(x, dtype=float)), np.asarray(y, dtype=float)
    if len(x) != len(y):
        raise ValueError(f"{len(x)} inputs for {len(y)} outputs")
    if settings.transform == "log" and np.any(y <= 0):
        raise ValueError("transform='log' needs positive outputs; use 'none' or 'arcsinh' for outputs of either sign")
    shift = x.mean(axis=0)
    eigval, eigvec = np.linalg.eigh(np.atleast_2d(np.cov(x.T)))
    whitening = (eigvec / np.sqrt(eigval)).T
    scale = (float(np.median(np.abs(y))) or 1.0) if settings.transform == "arcsinh" else 1.0
    u = (x - shift) @ whitening.T
    t = forward(y, settings.transform, scale)
    h = basis(u, degrees[settings.mean])
    coefficients = np.linalg.lstsq(h, t, rcond=None)[0]
    residual_std = float(np.std(t - h @ coefficients)) or 1.0
    gp = GP(x, y, 0.0, np.zeros(x.shape[1]), settings.log_noise, shift, whitening, settings.transform, scale,
            settings.mean, coefficients, residual_std)  # fmt: skip

    start = time.perf_counter()
    with jax.enable_x64(True):
        uj, zj = jnp.asarray(u), jnp.asarray(gp.residuals())
        cost = jax.jit(jax.value_and_grad(lambda p: negative_log_marginal(p, uj, zj, settings.log_noise)))

        def fun(p):
            value, grad = cost(jnp.asarray(p))
            return float(value), np.asarray(grad, dtype=float)

        rng = np.random.default_rng(settings.seed)
        bounds = [settings.bounds] * (1 + x.shape[1])
        best = None
        for _ in range(settings.restarts):
            guess = rng.uniform(*settings.bounds, size=1 + x.shape[1])
            result = minimize(fun, guess, jac=True, method="L-BFGS-B", bounds=bounds,
                              options={"maxiter": settings.max_iterations})  # fmt: skip
            if np.isfinite(result.fun) and (best is None or result.fun < best.fun):
                best = result
    if best is None:
        raise RuntimeError("every restart of the GP training failed")
    gp.log_amplitude, gp.log_scales = float(best.x[0]), np.asarray(best.x[1:])
    gp.info = {"settings": settings.to_dict(), "cost": float(best.fun), "seconds": time.perf_counter() - start}
    log.debug("GP on %d points: cost %.3f, ln sigma_f %.2f, ln l %s", len(y), best.fun, gp.log_amplitude,
              np.round(gp.log_scales, 2))  # fmt: skip
    return gp
