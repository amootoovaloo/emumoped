"""An emulator of several outputs, such as the MOPED coefficients: one GP per output.

The emulator is saved as a ``.npz`` file: the training points and outputs, the
hyperparameters and the transformations, readable without pickle. The matrices of
the GPs are rebuilt when it is read.
"""

import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import ArrayLike

from emumoped.config import GPSettings
from emumoped.gp import GP, degrees, fit_gp, predict_from

log = logging.getLogger(__name__)

file_format = 1  # version of the .npz files written by Emulator.save


@dataclass
class Emulator:
    """One Gaussian Process per output, on the same inputs.

    Attributes:
        inputs: Names of the inputs.
        gps: One trained GP per output.
        info: Where the training set comes from, and the settings.
    """

    inputs: list[str]
    gps: list[GP]
    info: dict = field(default_factory=dict)

    @property
    def n_outputs(self) -> int:
        """Number of outputs."""
        return len(self.gps)

    def __repr__(self) -> str:
        return f"Emulator(inputs={self.inputs}, outputs={self.n_outputs}, training points={len(self.gps[0].y)})"

    @classmethod
    def fit(
        cls, x: ArrayLike, outputs: ArrayLike, inputs: list[str], settings: GPSettings = GPSettings()
    ) -> "Emulator":
        """Train one GP per column of ``outputs``.

        Args:
            x: Training inputs, of shape ``(n, d)``, for example from `emumoped.latin_hypercube`.
            outputs: The outputs of the expensive model at those points, of shape ``(n, p)``.
            inputs: Names of the inputs.
            settings: How each GP is trained.

        Returns:
            The emulator.

        Example:
            ```python
            points = emumoped.latin_hypercube(300, bounds)
            coefficients = np.array([compression.compress(model(p)) for p in points])
            emulator = emumoped.Emulator.fit(points, coefficients, ["omega_m", "w0"])
            ```
        """
        x, outputs = np.atleast_2d(np.asarray(x, dtype=float)), np.asarray(outputs, dtype=float)
        outputs = outputs.reshape(len(outputs), -1)
        log.info("training %d Gaussian Processes on %d points in %d dimensions", outputs.shape[1], len(x),
                 x.shape[1])  # fmt: skip
        start = time.perf_counter()
        gps = [fit_gp(x, outputs[:, j], settings) for j in range(outputs.shape[1])]
        log.info("trained in %.0f s", time.perf_counter() - start)
        return cls(list(inputs), gps, {"settings": settings.to_dict()})

    @cached_property
    def _batches(self) -> list[tuple[np.ndarray, dict[str, np.ndarray], str, int]]:
        """The GPs in batches of the same transform and mean function: their outputs, their stacked arrays."""
        groups: dict[tuple, list[int]] = {}
        for j, gp in enumerate(self.gps):
            groups.setdefault((gp.transform, gp.mean, gp.x.shape, gp.coefficients.shape), []).append(j)
        batches = []
        for (transform, mean, _, _), outputs in groups.items():
            arrays = [self.gps[j].prediction_arrays() for j in outputs]
            stacked = {key: np.stack([a[key] for a in arrays]) for key in arrays[0]}
            batches.append((np.array(outputs), stacked, transform, degrees[mean]))
        return batches

    def _predict_rows(self, x, variance: bool = True):
        # all the GPs of a batch at once: vmap over their stacked arrays
        mean = jnp.zeros((x.shape[0], self.n_outputs))
        var = jnp.zeros((x.shape[0], self.n_outputs))
        for outputs, arrays, transform, degree in self._batches:
            m, v = jax.vmap(lambda a: predict_from(a, x, variance, transform, degree))(arrays)  # (gps, n)
            mean = mean.at[:, outputs].set(m.T)
            if variance:
                var = var.at[:, outputs].set(v.T)
        return mean, var if variance else None

    @property
    def jax_predict(self) -> Callable:
        """Means and variances of all outputs, as a pure JAX function of the inputs.

        The function takes one point of shape ``(d,)`` or points of shape ``(n, d)``,
        and returns two arrays of shape ``(p,)`` or ``(n, p)``.
        """
        self._batches  # built now, outside any trace

        def predict(x):
            x = jnp.asarray(x)
            mean, var = self._predict_rows(jnp.atleast_2d(x))
            return (mean[0], var[0]) if x.ndim == 1 else (mean, var)

        return predict

    @cached_property
    def _compiled(self) -> Callable:
        return jax.jit(self._predict_rows, static_argnums=1)

    def predict(self, x: ArrayLike, variance: bool = True) -> tuple[np.ndarray, np.ndarray | None]:
        """Means and variances of all outputs, in double precision.

        Args:
            x: One point of shape ``(d,)``, or points of shape ``(n, d)``.
            variance: Whether to compute the variances; without them, the means are
                several times faster.

        Returns:
            The means and the variances (``None`` without them), of shape ``(p,)`` for one
            point or ``(n, p)``.
        """
        x = np.asarray(x, dtype=float)
        single = x.ndim == 1
        x = np.atleast_2d(x)
        if x.shape[1] != len(self.inputs):
            raise ValueError(f"expected {len(self.inputs)} inputs {self.inputs}, got {x.shape[1]}")
        with jax.enable_x64(True):
            mean, var = self._compiled(x, variance)
        mean, var = np.asarray(mean), None if var is None else np.asarray(var)
        if single:
            return mean[0], None if var is None else var[0]
        return mean, var

    def save(self, path: str | Path) -> None:
        """Write the emulator to a ``.npz`` file, readable without pickle."""
        first = self.gps[0]
        arrays: dict[str, Any] = {
            "format": np.array(file_format),
            "inputs": np.array(self.inputs),
            "info": np.array(json.dumps(self.info)),
            "x": first.x,
            "shift": first.shift,
            "whitening": first.whitening,
            "y": np.column_stack([gp.y for gp in self.gps]),
            "log_amplitude": np.array([gp.log_amplitude for gp in self.gps]),
            "log_scales": np.array([gp.log_scales for gp in self.gps]),
            "log_noise": np.array([gp.log_noise for gp in self.gps]),
            "transform": np.array([gp.transform for gp in self.gps]),
            "scale": np.array([gp.scale for gp in self.gps]),
            "mean": np.array([gp.mean for gp in self.gps]),
            "residual_std": np.array([gp.residual_std for gp in self.gps]),
            **{f"coefficients_{j}": gp.coefficients for j, gp in enumerate(self.gps)},
            "gp_info": np.array(json.dumps([gp.info for gp in self.gps])),
        }
        np.savez_compressed(path, **arrays)
        log.debug("saved the emulator to %s", path)

    @classmethod
    def read(cls, path: str | Path) -> "Emulator":
        """Read an emulator written by `save`.

        Raises:
            ValueError: If the file was written by a newer version of emumoped.
        """
        with np.load(path, allow_pickle=False) as f:
            version = int(f["format"])
            if version > file_format:
                raise ValueError(f"{path} is in format {version}, written by a newer emumoped: upgrade emumoped")
            infos = json.loads(str(f["gp_info"]))
            gps = [
                GP(
                    f["x"],
                    f["y"][:, j],
                    float(f["log_amplitude"][j]),
                    f["log_scales"][j],
                    float(f["log_noise"][j]),
                    f["shift"],
                    f["whitening"],
                    str(f["transform"][j]),
                    float(f["scale"][j]),
                    str(f["mean"][j]),
                    f[f"coefficients_{j}"],
                    float(f["residual_std"][j]),
                    infos[j],
                )  # fmt: skip
                for j in range(f["y"].shape[1])
            ]
            return cls([str(n) for n in f["inputs"]], gps, json.loads(str(f["info"])))
