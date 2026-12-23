r"""The likelihood of MOPED-compressed data, with or without the uncertainty of the emulator.

The compressed data $y_\alpha$ have unit variance. If the model of $y_\alpha$ is an
emulator with mean $\mu_\alpha(\boldsymbol{\theta})$ and variance $\sigma_\alpha^2(\boldsymbol{\theta})$,
marginalising over the emulator gives, exactly,

$$
\ln L(\boldsymbol{\theta}) = -\frac{1}{2}\sum_\alpha \left[\frac{(y_\alpha - \mu_\alpha)^2}{1 + \sigma_\alpha^2}
+ \ln(1 + \sigma_\alpha^2)\right] - \frac{p}{2}\ln 2\pi,
$$

which becomes the usual $-\tfrac{1}{2}\sum_\alpha (y_\alpha - \mu_\alpha)^2$ with the mean alone
($\sigma_\alpha = 0$), or with the exact model. When the emulator predicts something that is
compressed afterwards (such as band powers), the uncertainty of the compressed numbers is a
full covariance $\boldsymbol{\Sigma}$, and

$$
\ln L = -\frac{1}{2}\left[\mathbf{r}^\top(\mathbf{I} + \boldsymbol{\Sigma})^{-1}\mathbf{r}
+ \ln|\mathbf{I} + \boldsymbol{\Sigma}|\right] - \frac{p}{2}\ln 2\pi,
\qquad \mathbf{r} = \mathbf{y} - \boldsymbol{\mu}.
$$

Both are normalised, with the constant $-\frac{p}{2}\ln 2\pi$ of $p$ compressed numbers, so that
the log-posterior of a chain, with the normalised prior, is $\ln[L(\boldsymbol{\theta})\pi(\boldsymbol{\theta})]$,
and its evidence needs nothing added.
"""

from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import ArrayLike

from emumoped.priors import Prior


def log_likelihood(data, mean, variance=None):
    """Log-likelihood of compressed data, normalised; NumPy or JAX arrays.

    Args:
        data: The compressed data, of shape ``(p,)``.
        mean: The model of them, of shape ``(p,)`` or ``(n, p)``.
        variance: The variance of the model (of an emulator), of the same shape as
            ``mean``; or its covariance, of shape ``(p, p)`` or ``(n, p, p)``; or ``None``
            for an exact model or the mean of an emulator alone.

    Returns:
        A scalar, or an array of shape ``(n,)``.
    """
    xp = jnp if any(isinstance(a, jax.Array) for a in (data, mean, variance)) else np  # NumPy stays in double
    residual = data - mean
    constant = 0.5 * residual.shape[-1] * np.log(2 * np.pi)
    if variance is None:
        return -0.5 * xp.sum(residual**2, axis=-1) - constant
    if variance.ndim == xp.ndim(mean):  # one variance per compressed number
        return -0.5 * xp.sum(residual**2 / (1.0 + variance) + xp.log1p(variance), axis=-1) - constant
    total = variance + xp.eye(variance.shape[-1])  # a covariance: I + Sigma
    solved = xp.linalg.solve(total, residual[..., None])[..., 0]
    return -0.5 * (xp.sum(residual * solved, axis=-1) + xp.linalg.slogdet(total)[1]) - constant


@dataclass
class Posterior:
    """The posterior of compressed data: a prior times their likelihood.

    Attributes:
        prior: The prior of the parameters.
        data: The compressed data, of shape ``(p,)``.
        model: Function of points of shape ``(n, p)`` returning the model of the compressed
            data, of shape ``(n, p)``, and its variance (or ``None``).
        label: Name of the posterior, for figures and logs.

    Example:
        ```python
        def model(theta):                      # emulated part + exact cheap part
            mean, var = emulator.predict(theta[:, :2])
            return mean + theta[:, 2:] @ cheap_vectors.T, var

        posterior = emumoped.Posterior(prior, compression.data, model, "emulator")
        chain = emumoped.sample(posterior, start=best_fit)
        ```
    """

    prior: Prior
    data: np.ndarray
    model: Callable
    label: str = ""

    def log_prob(self, theta: ArrayLike) -> np.ndarray:
        r"""Log-posterior $\ln[L\pi]$, normalised, of points of shape ``(n, p)``; ``-inf`` outside the prior."""
        theta = np.atleast_2d(np.asarray(theta, dtype=float))
        lp = np.asarray(self.prior.log_prob(theta))
        inside = np.isfinite(lp)
        out = np.full(len(theta), -np.inf)
        if inside.any():
            mean, var = self.model(theta[inside])
            out[inside] = lp[inside] + np.asarray(log_likelihood(self.data, mean, var))
        out[np.isnan(out)] = -np.inf  # where the model failed
        return out
