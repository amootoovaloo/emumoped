"""Priors that are a product of one distribution per parameter, uniform or normal."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats


@dataclass
class Prior:
    """A product of one distribution per parameter.

    Each parameter maps to ``("uniform", low, high)`` or ``("normal", mean, std)``, in
    the order of the columns of ``theta``.

    Attributes:
        parameters: The distribution of each parameter.

    Example:
        ```python
        prior = emumoped.Prior({"omega_m": ("uniform", 0.0, 0.6), "M": ("normal", -19.0, 1.0)})
        prior.log_prob([[0.3, -19.1]])
        ```
    """

    parameters: dict[str, tuple[str, float, float]]

    def __post_init__(self):
        for name, (kind, a, b) in self.parameters.items():
            if kind == "uniform" and not a < b:
                raise ValueError(f"{name}: a uniform prior needs low < high, got ({a}, {b})")
            if kind == "normal" and not b > 0:
                raise ValueError(f"{name}: a normal prior needs a positive standard deviation, got {b}")
            if kind not in ("uniform", "normal"):
                raise ValueError(f"{name}: unknown prior {kind!r}, use 'uniform' or 'normal'")

    @property
    def names(self) -> list[str]:
        """Names of the parameters, in order."""
        return list(self.parameters)

    @property
    def n_dim(self) -> int:
        """Number of parameters."""
        return len(self.parameters)

    def _dists(self):
        return [
            stats.uniform(a, b - a) if kind == "uniform" else stats.norm(a, b)
            for kind, a, b in self.parameters.values()
        ]

    def log_prob(self, theta: ArrayLike) -> np.ndarray | float:
        """Log of the prior density, normalised; ``-inf`` outside the support.

        Args:
            theta: One point of shape ``(n_dim,)``, or points of shape ``(n, n_dim)``.

        Returns:
            A float for one point, otherwise an array of shape ``(n,)``.
        """
        theta = np.asarray(theta, dtype=float)
        single = theta.ndim == 1
        theta = np.atleast_2d(theta)
        total = np.sum([d.logpdf(theta[:, i]) for i, d in enumerate(self._dists())], axis=0)
        return float(total[0]) if single else total

    def sample(self, n: int, seed: int | None = None) -> np.ndarray:
        """Draw ``n`` points, of shape ``(n, n_dim)``."""
        rng = np.random.default_rng(seed)
        return np.column_stack([d.rvs(n, random_state=rng) for d in self._dists()])

    def ranges(self) -> dict[str, tuple[float, float]]:
        """The low and high edges of the uniform parameters, for example to bound the smoothing of figures."""
        return {name: (a, b) for name, (kind, a, b) in self.parameters.items() if kind == "uniform"}

    def scale(self) -> np.ndarray:
        """A typical scale of each parameter: the width of a uniform, the std of a normal."""
        return np.array([b - a if kind == "uniform" else b for kind, a, b in self.parameters.values()])
