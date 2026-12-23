import jax
import numpy as np
import pytest
from scipy.linalg import cholesky, solve_triangular

from emumoped import GPSettings, fit_gp, latin_hypercube


def smooth(x):
    return np.sin(3 * x[:, 0]) + 0.5 * np.cos(2 * x[:, 1]) + x[:, 0] * x[:, 1]


@pytest.fixture(scope="module")
def gp():
    x = latin_hypercube(150, [[-1, 1], [-1, 1]], seed=1)
    return fit_gp(x, smooth(x), GPSettings(restarts=3, seed=2))


def test_predictions_are_accurate_inside_the_box(gp):
    test = np.random.default_rng(3).uniform(-0.9, 0.9, (200, 2))
    mean, var = gp.predict(test)
    assert np.max(np.abs(mean - smooth(test))) < 2e-3
    assert np.all(var >= 0)


def test_variance_grows_away_from_the_training_points(gp):
    _, inside = gp.predict([0.1, 0.2])
    _, outside = gp.predict([3.0, 3.0])
    assert outside > 100 * inside


def test_one_point_and_many_points_agree(gp):
    x = np.array([[0.1, -0.3], [0.5, 0.4]])
    mean, var = gp.predict(x)
    m1, v1 = gp.predict(x[1])
    assert np.isclose(mean[1], m1) and np.isclose(var[1], v1)
    with pytest.raises(ValueError, match="expected 2 inputs"):
        gp.predict([0.1, 0.2, 0.3])


def test_jax_function_is_the_same_and_has_a_gradient(gp):
    x = np.array([0.2, -0.4])
    with jax.enable_x64(True):
        mean, var = jax.jit(gp.jax_predict)(x)
        grad = jax.grad(lambda v: gp.jax_predict(v)[0])(x)
    assert np.isclose(mean, gp.predict(x)[0], rtol=1e-12)
    exact = np.array([3 * np.cos(3 * x[0]) + x[1], -np.sin(2 * x[1]) + x[0]])
    assert np.allclose(grad, exact, atol=2e-2)


def test_log_transform_for_positive_values_over_orders_of_magnitude():
    x = latin_hypercube(80, [[0, 1]], seed=4)
    y = 10 ** (4 * x[:, 0])
    gp = fit_gp(x, y, GPSettings(restarts=2, transform="log"))
    test = np.linspace(0.05, 0.95, 50)[:, None]
    mean, _ = gp.predict(test)
    assert np.max(np.abs(mean / 10 ** (4 * test[:, 0]) - 1)) < 1e-3
    with pytest.raises(ValueError, match="positive"):
        fit_gp(x, y - 5, GPSettings(transform="log"))


def test_arcsinh_transform_keeps_the_sign():
    x = latin_hypercube(80, [[-1, 1]], seed=5)
    y = np.sinh(5 * x[:, 0]) * 100
    gp = fit_gp(x, y, GPSettings(restarts=2, transform="arcsinh"))
    test = np.linspace(-0.9, 0.9, 41)[:, None]
    mean, var = gp.predict(test)
    exact = np.sinh(5 * test[:, 0]) * 100
    assert np.max(np.abs(mean - exact)) < 1e-2 * np.max(np.abs(exact)) and np.all(var >= 0)


def test_linear_mean_extrapolates_a_trend():
    x = latin_hypercube(60, [[0, 1], [0, 1]], seed=6)
    y = 3 * x[:, 0] - 2 * x[:, 1] + 0.05 * np.sin(6 * x[:, 0])
    flat = fit_gp(x, y, GPSettings(restarts=2))
    linear = fit_gp(x, y, GPSettings(restarts=2, mean="linear"))
    outside = np.array([1.5, -0.5])
    exact = 3 * 1.5 + 1.0 + 0.05 * np.sin(9.0)
    assert abs(linear.predict(outside)[0] - exact) < abs(flat.predict(outside)[0] - exact)
    assert abs(linear.predict(outside)[0] - exact) < 0.1


def test_the_mean_alone_is_the_same_mean(gp):
    test = np.random.default_rng(5).uniform(-1, 1, (40, 2))
    mean, var = gp.predict(test)
    alone, none = gp.predict(test, variance=False)
    assert none is None
    np.testing.assert_array_equal(alone, mean)


def test_variance_is_that_of_the_cholesky_solve(gp):
    test = np.random.default_rng(6).uniform(-1, 1, (40, 2))
    _, var = gp.predict(test)

    def kernel(a, b):
        d = (a[:, None, :] - b[None, :, :]) / np.exp(gp.log_scales)
        return np.exp(2 * gp.log_amplitude) * np.exp(-0.5 * np.sum(d**2, axis=-1))

    u, train = gp.whiten(test), gp.whiten(gp.x)
    chol = cholesky(kernel(train, train) + np.exp(2 * gp.log_noise) * np.eye(len(train)), lower=True)
    v = solve_triangular(chol, kernel(u, train).T, lower=True)
    expected = gp.residual_std**2 * np.maximum(np.exp(2 * gp.log_amplitude) - np.sum(v**2, axis=0), 0)
    prior_variance = gp.residual_std**2 * np.exp(2 * gp.log_amplitude)
    # both subtract nearly equal numbers: they agree to round-off, relative to the prior variance
    np.testing.assert_allclose(var, expected, rtol=1e-3, atol=1e-10 * prior_variance)
