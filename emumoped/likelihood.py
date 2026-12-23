r"""The likelihood of MOPED-compressed data, with or without the uncertainty of the emulator.

The compressed data $y_\alpha$ have unit variance. If the model of $y_\alpha$ is an
emulator with mean $\mu_\alpha(\boldsymbol{\theta})$ and variance $\sigma_\alpha^2(\boldsymbol{\theta})$,
marginalising over the emulator gives, exactly,

$$
\ln L(\boldsymbol{\theta}) = -\frac{1}{2}\sum_\alpha \left[\frac{(y_\alpha - \mu_\alpha)^2}{1 + \sigma_\alpha^2}
+ \ln(1 + \sigma_\alpha^2)\right] + \text{const},
$$

which becomes the usual $-\tfrac{1}{2}\sum_\alpha (y_\alpha - \mu_\alpha)^2$ with the mean alone
($\sigma_\alpha = 0$), or with the exact model.
"""

from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import ArrayLike

from emumoped.priors import Prior


def log_likelihood(data, mean, variance=None):
    """Log-likelihood of compressed data, up to a constant; NumPy or JAX arrays.

    Args:
        data: The compressed data, of shape ``(p,)``.
        mean: The model of them, of shape ``(p,)`` or ``(n, p)``.
        variance: The variance of the model (of an emulator), of the same shape, or
            ``None`` for an exact model or the mean of an emulator alone.

    Returns:
        A scalar, or an array of shape ``(n,)``.
    """
    xp = jnp if any(isinstance(a, jax.Array) for a in (data, mean, variance)) else np  # NumPy stays in double
    r2 = (data - mean) ** 2
    if variance is None:
        return -0.5 * xp.sum(r2, axis=-1)
    return -0.5 * xp.sum(r2 / (1.0 + variance) + xp.log1p(variance), axis=-1)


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
        """Log-posterior, up to a constant, of points of shape ``(n, p)``; ``-inf`` outside the prior."""
        theta = np.atleast_2d(np.asarray(theta, dtype=float))
        lp = np.asarray(self.prior.log_prob(theta))
        inside = np.isfinite(lp)
        out = np.full(len(theta), -np.inf)
        if inside.any():
            mean, var = self.model(theta[inside])
            out[inside] = lp[inside] + np.asarray(log_likelihood(self.data, mean, var))
        out[np.isnan(out)] = -np.inf  # where the model failed
        return out
