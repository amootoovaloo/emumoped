r"""MOPED: compress the data into one number per parameter, without losing information.

For data $\mathbf{x}$ with covariance $\mathbf{C}$ and a model $\boldsymbol{\mu}(\boldsymbol{\theta})$
of $p$ parameters, MOPED (Heavens, Jimenez and Lahav 2000) builds $p$ vectors
$\mathbf{b}_\alpha$ from the gradients $\mathbf{g}_\alpha = \partial\boldsymbol{\mu}/\partial\theta_\alpha$
at a fiducial point, one after the other,

$$
\mathbf{b}_\alpha = \frac{\mathbf{C}^{-1}\mathbf{g}_\alpha
- \sum_{\beta<\alpha}(\mathbf{g}_\alpha^\top\mathbf{b}_\beta)\,\mathbf{b}_\beta}
{\sqrt{\mathbf{g}_\alpha^\top\mathbf{C}^{-1}\mathbf{g}_\alpha
- \sum_{\beta<\alpha}(\mathbf{g}_\alpha^\top\mathbf{b}_\beta)^2}},
$$

so that $\mathbf{b}_\alpha^\top \mathbf{C}\, \mathbf{b}_\beta = \delta_{\alpha\beta}$. The compressed
data $y_\alpha = \mathbf{b}_\alpha^\top \mathbf{x}$ are then independent with unit variance,
with likelihood $\ln L = -\tfrac{1}{2}\sum_\alpha [y_\alpha - \mathbf{b}_\alpha^\top\boldsymbol{\mu}]^2$.
The Fisher matrix at the fiducial point is unchanged: nothing is lost when the model is
linear in the parameters and the covariance does not depend on them.
"""

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike

log = logging.getLogger(__name__)


def moped_vectors(gradients: ArrayLike, covariance: ArrayLike) -> np.ndarray:
    r"""The MOPED vectors from the gradients of the model.

    Args:
        gradients: $\boldsymbol{\mu}_{,\alpha}$, of shape ``(p, n_data)``, one row per parameter.
        covariance: The covariance of the data, of shape ``(n_data, n_data)``.

    Returns:
        The vectors $\mathbf{b}_\alpha$, of shape ``(p, n_data)``.

    Raises:
        ValueError: If a gradient is (numerically) a combination of the ones before,
            so that its parameter cannot be compressed separately.
    """
    grad = np.atleast_2d(np.asarray(gradients, dtype=float))
    c_inv_grad = np.linalg.solve(np.asarray(covariance, dtype=float), grad.T).T
    vectors = np.zeros_like(grad)
    for a in range(len(grad)):
        projections = vectors[:a] @ grad[a]
        norm2 = grad[a] @ c_inv_grad[a] - np.sum(projections**2)
        if norm2 <= 1e-12 * (grad[a] @ c_inv_grad[a]):
            raise ValueError(f"the gradient of parameter {a} is a combination of the gradients before it")
        vectors[a] = (c_inv_grad[a] - projections @ vectors[:a]) / np.sqrt(norm2)
    return vectors


def gradients(model: Callable, theta: ArrayLike, step: ArrayLike = 1e-4) -> np.ndarray:
    """Central finite differences of a model, one row per parameter.

    Args:
        model: Function of the parameters, returning the model of the data.
        theta: The point, of shape ``(p,)``.
        step: Step of each parameter (a number for all, or one per parameter).

    Returns:
        The gradients, of shape ``(p, n_data)``.
    """
    theta = np.asarray(theta, dtype=float)
    steps = np.broadcast_to(np.asarray(step, dtype=float), theta.shape)
    rows = []
    for a, h in enumerate(steps):
        e = np.zeros_like(theta)
        e[a] = h
        rows.append((np.asarray(model(theta + e)) - np.asarray(model(theta - e))) / (2 * h))
    return np.array(rows)


@dataclass
class Compression:
    r"""The MOPED vectors and the compressed data.

    Attributes:
        names: Names of the parameters, one per vector.
        vectors: The MOPED vectors, of shape ``(p, n_data)``.
        data: The compressed data $y_\alpha$, of shape ``(p,)``.
        fiducial: The point where the gradients were taken.
        info: Anything else worth keeping, such as where the data come from.
    """

    names: list[str]
    vectors: np.ndarray
    data: np.ndarray
    fiducial: np.ndarray
    info: dict = field(default_factory=dict)

    @classmethod
    def build(
        cls,
        model: Callable,
        data: ArrayLike,
        covariance: ArrayLike,
        fiducial: ArrayLike,
        names: list[str],
        step: ArrayLike = 1e-4,
    ) -> "Compression":
        """Compress data with the gradients of a model at a fiducial point.

        Args:
            model: Function of the parameters, returning the model of the data.
            data: The data, of shape ``(n_data,)``.
            covariance: Their covariance, of shape ``(n_data, n_data)``.
            fiducial: The point where the gradients are taken, usually the maximum
                likelihood, of shape ``(p,)``.
            names: Names of the parameters.
            step: Step of the finite differences (a number, or one per parameter).

        Returns:
            The compression.

        Example:
            ```python
            compression = emumoped.Compression.build(model, data, covariance, best_fit, names)
            compression.compress(model(theta))   # the compressed model at theta
            ```
        """
        b = moped_vectors(gradients(model, fiducial, step), covariance)
        check = b @ np.asarray(covariance) @ b.T
        log.info("MOPED: %d vectors for %d data; largest |b C b^T - I| = %.1e", len(b), b.shape[1],
                 np.abs(check - np.eye(len(b))).max())  # fmt: skip
        return cls(list(names), b, b @ np.asarray(data, dtype=float), np.asarray(fiducial, dtype=float))

    def compress(self, values: ArrayLike) -> np.ndarray:
        r"""$\mathbf{b}_\alpha^\top \mathbf{v}$ for a vector, or for each row of a matrix."""
        return np.asarray(values) @ self.vectors.T

    def save(self, path: str | Path) -> None:
        """Write the compression to a ``.npz`` file."""
        np.savez_compressed(path, names=np.array(self.names), vectors=self.vectors, data=self.data,
                            fiducial=self.fiducial, info=np.array(json.dumps(self.info)))  # fmt: skip

    @classmethod
    def read(cls, path: str | Path) -> "Compression":
        """Read a compression written by `save`."""
        with np.load(path, allow_pickle=False) as f:
            return cls([str(n) for n in f["names"]], f["vectors"], f["data"], f["fiducial"], json.loads(str(f["info"])))
