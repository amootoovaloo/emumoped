import numpy as np
import pytest

from emumoped import Emulator, GPSettings, latin_hypercube


@pytest.fixture(scope="module")
def emulator():
    x = latin_hypercube(60, [[0, 1], [0, 1]], seed=5)
    outputs = np.column_stack([x[:, 0] ** 2 + x[:, 1], np.exp(x[:, 0] - x[:, 1])])
    return Emulator.fit(x, outputs, ["a", "b"], GPSettings(restarts=2))


def test_shapes(emulator):
    mean, var = emulator.predict([0.3, 0.6])
    assert mean.shape == var.shape == (2,)
    mean, var = emulator.predict(np.full((7, 2), 0.5))
    assert mean.shape == var.shape == (7, 2)
    assert np.allclose(mean[0], [0.75, 1.0], atol=1e-3)


def test_save_and_read_give_the_same_predictions(tmp_path, emulator):
    emulator.save(tmp_path / "e.npz")
    again = Emulator.read(tmp_path / "e.npz")
    x = np.random.default_rng(6).uniform(0, 1, (20, 2))
    assert np.allclose(again.predict(x)[0], emulator.predict(x)[0], rtol=1e-12)
    assert again.inputs == emulator.inputs


def test_files_of_a_newer_format_are_refused(tmp_path, emulator):
    emulator.save(tmp_path / "e.npz")
    with np.load(tmp_path / "e.npz") as f:
        arrays = dict(f)
    arrays["format"] = np.array(99)
    np.savez(tmp_path / "newer.npz", **arrays)
    with pytest.raises(ValueError, match="newer emumoped"):
        Emulator.read(tmp_path / "newer.npz")
