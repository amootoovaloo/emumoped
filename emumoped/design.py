"""Where to run the expensive model: a Latin hypercube over a box of parameters."""

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import qmc


def latin_hypercube(n: int, bounds: ArrayLike, seed: int | None = 0) -> np.ndarray:
    """Points of a Latin hypercube, spread to fill the box.

    Each parameter's range is cut into ``n`` equal slices with one point in each, and the
    points are then rearranged to lower their centred discrepancy, so that they also
    fill the space between the axes.

    Args:
        n: Number of points.
        bounds: Lowest and highest value of each parameter, of shape ``(n_dim, 2)``.
        seed: Seed of the random numbers.

    Returns:
        The points, of shape ``(n, n_dim)``.

    Example:
        ```python
        points = emumoped.latin_hypercube(300, [[0.0, 0.6], [-1.5, 0.0]])
        ```
    """
    bounds = np.asarray(bounds, dtype=float)
    unit = qmc.LatinHypercube(d=len(bounds), optimization="random-cd", seed=seed).random(n)
    return qmc.scale(unit, bounds[:, 0], bounds[:, 1])
