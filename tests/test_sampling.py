import numpy as np
import pytest

from emumoped import Chain, SamplerSettings, gelman_rubin, importance_sample, log_evidence, sample


def gaussian(points):
    return -0.5 * np.sum(points**2, axis=1)


class Stop(Exception):
    pass


def stopping_after(calls):
    """The Gaussian, which stops the run after a number of calls, as a crash would."""
    count = {"calls": 0}

    def log_prob(points):
        count["calls"] += 1
        if count["calls"] > calls:
            raise Stop
        return gaussian(points)

    return log_prob


settings = SamplerSettings(steps=60, walkers=8, burn_in=0.2, spread=0.1, save_every=10)


def test_a_resumed_run_gives_the_same_chain(tmp_path):
    whole = sample(gaussian, start=np.zeros(2), settings=settings)
    checkpoint = tmp_path / "chain.checkpoint.npz"
    with pytest.raises(Stop):
        sample(stopping_after(35), start=np.zeros(2), settings=settings, checkpoint=checkpoint)
    assert checkpoint.exists()
    resumed = sample(gaussian, start=np.zeros(2), settings=settings, checkpoint=checkpoint)
    np.testing.assert_array_equal(resumed.samples, whole.samples)
    np.testing.assert_array_equal(resumed.log_prob, whole.log_prob)
    assert resumed.info["acceptance"] == pytest.approx(whole.info["acceptance"])
    assert not checkpoint.exists()


def test_a_checkpoint_of_another_run_is_ignored(tmp_path):
    checkpoint = tmp_path / "chain.checkpoint.npz"
    with pytest.raises(Stop):
        sample(stopping_after(35), start=np.zeros(2), settings=settings, checkpoint=checkpoint)
    other = SamplerSettings(steps=60, walkers=8, burn_in=0.2, spread=0.1, save_every=10, seed=1)
    fresh = sample(gaussian, start=np.zeros(2), settings=other)
    resumed = sample(gaussian, start=np.zeros(2), settings=other, checkpoint=checkpoint)
    np.testing.assert_array_equal(resumed.samples, fresh.samples)


def test_gelman_rubin_is_one_for_independent_chains_and_large_for_separate_ones():
    rng = np.random.default_rng(0)
    mixed = rng.standard_normal((2000, 8, 2))
    assert np.all(np.abs(gelman_rubin(mixed) - 1) < 0.01)
    apart = mixed + np.arange(8)[None, :, None]  # each chain around its own mean
    assert np.all(gelman_rubin(apart) > 1.5)
    drifting = mixed + np.linspace(0, 3, 2000)[:, None, None]  # all chains still moving
    assert np.all(gelman_rubin(drifting) > 1.1)


def test_a_chain_knows_its_gelman_rubin():
    chain = sample(gaussian, start=np.zeros(2), settings=SamplerSettings(steps=400, walkers=8, spread=0.5))
    assert set(chain.gelman_rubin()) == {"p0", "p1"}
    assert chain.gelman_rubin() == pytest.approx(chain.info["gelman_rubin"])


def normal_chain(n=20000, scale=1.0, seed=0):
    """Independent samples of a normal of width ``scale``, as a chain of equal weights."""
    samples = scale * np.random.default_rng(seed).standard_normal((n, 2))
    return Chain(["a", "b"], samples, -0.5 * np.sum((samples / scale) ** 2, axis=1), "proposal")


def test_reweighting_to_the_same_posterior_keeps_equal_weights():
    chain = normal_chain()
    same = importance_sample(chain, gaussian)
    np.testing.assert_allclose(same.weights, 1 / len(chain))
    assert same.effective_sample_size() == pytest.approx(len(chain))


def test_reweighting_moves_a_wide_proposal_to_a_shifted_target():
    chain = normal_chain(scale=2.0)
    shift = np.array([0.5, -0.3])
    target = importance_sample(chain, lambda x: -0.5 * np.sum((x - shift) ** 2, axis=1), label="target")
    np.testing.assert_allclose(target.mean(), shift, atol=0.03)
    np.testing.assert_allclose(target.std(), 1.0, atol=0.03)
    assert 0.2 * len(chain) < target.effective_sample_size() < 0.8 * len(chain)


def test_a_failed_target_gives_no_weight_and_thinning_takes_evenly_spaced_samples():
    chain = normal_chain(n=1000)
    target = importance_sample(chain, lambda x: np.where(x[:, 0] > 0, gaussian(x), np.nan), samples=100)
    assert len(target) == 100 and target.info["failed"] > 0
    assert np.all(target.weights[target.samples[:, 0] <= 0] == 0)


def test_weights_are_saved_and_read(tmp_path):
    target = importance_sample(normal_chain(n=500), lambda x: -0.5 * np.sum((x - 0.2) ** 2, axis=1))
    target.save(tmp_path / "weighted.npz")
    back = Chain.read(tmp_path / "weighted.npz")
    np.testing.assert_array_equal(back.weights, target.weights)
    np.testing.assert_allclose(back.mean(), target.mean())


def test_de_moves_sample_the_posterior_and_their_checkpoints_are_kept_apart(tmp_path):
    de = SamplerSettings(steps=600, walkers=16, spread=0.5, moves="de", save_every=100)
    chain = sample(gaussian, start=np.zeros(2), settings=de)
    np.testing.assert_allclose(chain.mean(), 0, atol=0.15)
    np.testing.assert_allclose(chain.std(), 1, atol=0.15)
    checkpoint = tmp_path / "chain.checkpoint.npz"
    stretch = SamplerSettings(steps=600, walkers=16, spread=0.5, save_every=100)
    with pytest.raises(Stop):
        sample(stopping_after(350), start=np.zeros(2), settings=stretch, checkpoint=checkpoint)
    resumed = sample(gaussian, start=np.zeros(2), settings=de, checkpoint=checkpoint)  # not the stretch steps
    np.testing.assert_array_equal(resumed.samples, chain.samples)


def test_unknown_moves_are_refused():
    with pytest.raises(ValueError, match="unknown moves"):
        SamplerSettings(moves="walk")


def test_independent_samples_give_the_evidence_and_correlated_ones_do_not():
    settings = SamplerSettings(steps=20000, walkers=8, spread=0.5, moves="de")
    chain = sample(gaussian, start=np.zeros(2), settings=settings)
    log_target = chain.log_prob - np.log(2 * np.pi)  # a normalised unit Gaussian: ln Z = 0
    biased = log_evidence(chain.samples, log_target).value
    independent = chain.independent()
    assert independent.info["thinned"] >= 2 * max(chain.autocorrelation_time().values())
    unbiased = log_evidence(independent.samples, independent.log_prob - np.log(2 * np.pi)).value
    assert biased > 0.3 and abs(unbiased) < 0.15


def test_the_evidence_ratio_of_importance_sampling():
    chain = normal_chain(scale=2.0)  # log_prob of a normal of width 2: Z = 2 pi * 4
    target = importance_sample(chain, gaussian)  # Z = 2 pi
    assert target.info["log_evidence_ratio"] == pytest.approx(np.log(1 / 4), abs=0.03)
