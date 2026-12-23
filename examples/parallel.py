"""Run an expensive model on many points, in parallel processes.

Each process builds the model once (from a function given by its module and name, so
that it can be imported in a fresh process) and then evaluates its share of the points.
"""

import importlib
import multiprocessing
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor

import numpy as np

_model: Callable | None = None


def _build(module: str, name: str) -> None:
    global _model
    _model = getattr(importlib.import_module(module), name)()


def _run(point: np.ndarray) -> np.ndarray:
    assert _model is not None
    return np.asarray(_model(point))


class ParallelModel:
    """A model evaluated on many points at once by a pool of processes.

    Args:
        module: The module of the function that builds the model, e.g. ``examples.kids450.emulate``.
        name: The name of that function; the model it returns maps one point to an array.
        processes: Number of processes.
    """

    def __init__(self, module: str, name: str, processes: int):
        context = multiprocessing.get_context("spawn")
        self.pool = ProcessPoolExecutor(processes, mp_context=context, initializer=_build, initargs=(module, name))

    def __call__(self, points: np.ndarray) -> np.ndarray:
        """The model at each row of ``points``, stacked."""
        return np.array(list(self.pool.map(_run, np.atleast_2d(points), chunksize=1)))

    def close(self) -> None:
        """Stop the processes."""
        self.pool.shutdown()
