import numpy as np

from emumoped import log_evidence


def gaussian_problem(n=20000, seed=0):
    """A Gaussian likelihood in a uniform box much wider than it: Z = L_max (2 pi)^{d/2} |S|^{1/2} / V."""
    rng = np.random.default_rng(seed)
    mean, cov = np.array([0.5, -0.2, 1.0]), np.array([[0.04, 0.01, 0.0], [0.01, 0.09, 0.02], [0.0, 0.02, 0.16]])
    samples = rng.multivariate_normal(mean, cov, n)
    diff = samples - mean
    log_like = 3.0 - 0.5 * np.einsum("ni,ij,nj->n", diff, np.linalg.inv(cov), diff)
    log_volume = np.log(10.0**3)
    exact = 3.0 + 1.5 * np.log(2 * np.pi) + 0.5 * np.log(np.linalg.det(cov)) - log_volume
    return samples, log_like - log_volume, exact


def test_evidence_of_a_gaussian():
    samples, log_target, exact = gaussian_problem()
    result = log_evidence(samples, log_target, k_max=2)
    assert abs(result.value - exact) < 0.05


def test_split_chains_agree():
    samples, log_target, exact = gaussian_problem(seed=1)
    assert abs(log_evidence(samples, log_target, split=True).value - exact) < 0.05


def test_equal_weights_of_any_size_change_nothing():
    samples, log_target, _ = gaussian_problem(n=6000, seed=2)
    plain = log_evidence(samples, log_target)
    weighted = log_evidence(samples, log_target, weights=np.full(len(samples), 7.0))
    assert np.allclose(plain.log_z, weighted.log_z)


def test_repeated_samples_are_merged_into_weights():
    samples, log_target, exact = gaussian_problem(n=8000, seed=3)
    repeated = np.repeat(samples, 3, axis=0)  # as the rejected moves of MCMC
    result = log_evidence(repeated, np.repeat(log_target, 3))
    assert np.isfinite(result.log_z).all()
    assert np.allclose(result.log_z, log_evidence(samples, log_target, weights=np.full(len(samples), 3.0)).log_z)
    assert abs(result.value - exact) < 0.08
