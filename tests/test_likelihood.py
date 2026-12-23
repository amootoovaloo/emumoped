import numpy as np
from scipy import stats

from emumoped import Posterior, Prior, SamplerSettings, log_likelihood, sample


def test_marginal_likelihood_is_the_gaussian_with_the_emulator_variance():
    y, m, v = np.array([0.3, -1.2, 2.0]), np.array([0.1, -1.0, 2.5]), np.array([0.2, 0.0, 1.5])
    exact = stats.multivariate_normal(m, np.diag(1 + v)).logpdf(y) + 1.5 * np.log(2 * np.pi)
    assert np.isclose(log_likelihood(y, m, v), exact)
    assert np.isclose(log_likelihood(y, m), -0.5 * np.sum((y - m) ** 2))


def test_marginal_likelihood_with_a_full_covariance():
    rng = np.random.default_rng(0)
    y, m = rng.standard_normal(4), rng.standard_normal((3, 4))
    a = rng.standard_normal((3, 4, 4))
    cov = 0.3 * a @ np.transpose(a, (0, 2, 1))
    exact = [stats.multivariate_normal(m[i], np.eye(4) + cov[i]).logpdf(y) + 2 * np.log(2 * np.pi) for i in range(3)]
    assert np.allclose(log_likelihood(y, m, cov), exact)
    diagonal = np.stack([np.diag(np.diag(c)) for c in cov])
    assert np.allclose(log_likelihood(y, m, diagonal), log_likelihood(y, m, np.diagonal(cov, axis1=1, axis2=2)))


def test_prior_and_sampling_recover_a_gaussian_posterior():
    prior = Prior({"a": ("uniform", -5.0, 5.0), "b": ("normal", 0.0, 10.0)})
    data = np.array([1.0, -2.0])
    posterior = Posterior(prior, data, lambda theta: (theta, None), "test")
    chain = sample(posterior, start=data, settings=SamplerSettings(steps=3000, walkers=16, spread=1e-2))
    assert np.allclose(chain.mean(), data, atol=0.05)
    assert np.allclose(chain.std(), 1.0, atol=0.05)
    assert np.all(np.isneginf(posterior.log_prob([[6.0, 0.0]])))
