import numpy as np
import pytest

from emumoped import SamplerSettings, gelman_rubin, sample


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
