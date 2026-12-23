import numpy as np
import pytest

from emumoped import SamplerSettings, sample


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
