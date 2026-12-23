"""Run an expensive model on many points, in parallel processes.

Each process builds the model once (from a function given by its module and name, so
that it can be imported in a fresh process) and then evaluates its share of the points.
A point where the model fails (for example CLASS, at an extreme corner of the prior)
gives a row of NaN, and the failure is logged, rather than stopping the run.

Each process uses ``threads`` threads (OpenMP, as in CLASS, and the linear algebra), set
before the model is imported. With many processes, one thread each is fastest: more
threads than cores only makes them wait for each other.
"""

import importlib
import logging
import multiprocessing
import os
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor

import numpy as np

log = logging.getLogger(__name__)

_model: Callable | None = None


_thread_variables = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


def _build(module: str, name: str, threads: int) -> None:
    global _model
    for variable in _thread_variables:
        os.environ[variable] = str(threads)
    _model = getattr(importlib.import_module(module), name)()


def _run(point: np.ndarray) -> tuple[np.ndarray | None, str]:
    assert _model is not None
    try:
        return np.asarray(_model(point)), ""
    except Exception as error:  # the model failed at this point; the caller decides what to do
        return None, f"{type(error).__name__}: {str(error).strip().splitlines()[-1]}"


class ParallelModel:
    """A model evaluated on many points at once by a pool of processes.

    Args:
        module: The module of the function that builds the model, e.g. ``examples.kids450.emulate``.
        name: The name of that function; the model it returns maps one point to an array.
        processes: Number of processes.
        threads: Number of threads of each process.
    """

    def __init__(self, module: str, name: str, processes: int, threads: int = 1):
        context = multiprocessing.get_context("spawn")
        self.pool = ProcessPoolExecutor(processes, mp_context=context, initializer=_build,
                                        initargs=(module, name, threads))  # fmt: skip

    def __call__(self, points: np.ndarray) -> np.ndarray:
        """The model at each row of ``points``, stacked; rows of NaN where it failed."""
        points = np.atleast_2d(points)
        results = list(self.pool.map(_run, points, chunksize=1))
        good = [value for value, _ in results if value is not None]
        if not good:
            raise RuntimeError(f"the model failed at every point: {results[0][1]}")
        for point, (value, message) in zip(points, results):
            if value is None:
                log.warning("the model failed at %s: %s", np.round(point, 4).tolist(), message)
        return np.array([value if value is not None else np.full_like(good[0], np.nan) for value, _ in results])

    def close(self) -> None:
        """Stop the processes."""
        self.pool.shutdown()
