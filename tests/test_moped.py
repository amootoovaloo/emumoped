import numpy as np
import pytest

from emumoped import Compression, moped_vectors


def linear_problem(seed=0, n=40, p=3):
    rng = np.random.default_rng(seed)
    design = rng.standard_normal((n, p))
    a = rng.standard_normal((n, n))
    cov = a @ a.T / n + np.eye(n)
    return design, cov


def test_vectors_are_orthonormal_with_respect_to_the_covariance():
    design, cov = linear_problem()
    b = moped_vectors(design.T, cov)
    assert np.allclose(b @ cov @ b.T, np.eye(3), atol=1e-10)


def test_compression_keeps_the_fisher_matrix():
    design, cov = linear_problem(seed=1)
    theta0 = np.array([0.3, -1.0, 2.0])
    c = Compression.build(lambda t: design @ t, design @ theta0, cov, theta0, ["a", "b", "c"])
    full = design.T @ np.linalg.solve(cov, design)
    compressed = (c.vectors @ design).T @ (c.vectors @ design)
    assert np.allclose(full, compressed, rtol=1e-6)


def test_degenerate_gradients_are_refused():
    design, cov = linear_problem(seed=2)
    design[:, 2] = 2 * design[:, 0] - design[:, 1]
    with pytest.raises(ValueError, match="combination"):
        moped_vectors(design.T, cov)


def test_save_and_read(tmp_path):
    design, cov = linear_problem(seed=3)
    theta0 = np.array([0.1, 0.2, 0.3])
    c = Compression.build(lambda t: design @ t, design @ theta0, cov, theta0, ["a", "b", "c"])
    c.info = {"data": "test"}
    c.save(tmp_path / "c.npz")
    again = Compression.read(tmp_path / "c.npz")
    assert np.array_equal(again.vectors, c.vectors) and again.names == c.names and again.info == c.info
