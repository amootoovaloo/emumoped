"""The examples still run: JLA's pipeline at a tiny size, the shared helpers, and KiDS-450's scripts import."""

import importlib
import json

import numpy as np
import pytest

from emumoped import Compression, Emulator, Prior, SamplerSettings, importance_sample, latin_hypercube, sample
from examples.common import copy_to_docs, markdown_comparison, read_docs
from examples.config import config
from examples.jla.emulate import run_model
from examples.jla.model import JLAModel
from examples.jla.sample import posteriors


@pytest.fixture(scope="module")
def jla():
    """JLA compressed at the start of the search for the best fit, and an emulator of 40 runs."""
    s = config.jla
    model = JLAModel.read(config.paths.jla_data, s.hubble)
    compression = Compression.build(model, model.data, model.covariance, model.start, list(s.names), s.step)
    points = latin_hypercube(40, s.bounds, seed=0)
    emulator = Emulator.fit(points, run_model(model, compression, points), list(s.names[: s.emulated]), s.gp)
    return model, compression, emulator


def test_the_pipeline_of_jla_gives_the_same_posterior_with_the_emulator(jla, tmp_path):
    model, compression, emulator = jla
    settings = SamplerSettings(steps=60, walkers=16)
    three = posteriors(model, compression, emulator, Prior(config.jla.prior))
    chains = {name: sample(posterior, start=model.start, settings=settings) for name, posterior in three.items()}
    assert list(chains) == ["exact", "emulator_mean", "emulator_marginal"]
    for chain in chains.values():
        assert np.isfinite(chain.log_prob).all()
    np.testing.assert_allclose(chains["emulator_mean"].mean(), chains["exact"].mean(), rtol=0.05, atol=0.01)

    summary = copy_to_docs(chains, tmp_path, {"training_points": 40})
    back, written = read_docs(tmp_path)
    assert set(back) == set(chains) and written == json.loads(json.dumps(summary))
    assert markdown_comparison(back).count("\n") == len(config.jla.names) + 1


def test_importance_sampling_of_the_jla_emulator_with_the_exact_model(jla):
    model, compression, emulator = jla
    three = posteriors(model, compression, emulator, Prior(config.jla.prior))
    chain = sample(three["emulator_mean"], start=model.start, settings=SamplerSettings(steps=60, walkers=16))
    exact = importance_sample(chain, three["exact"].log_prob, samples=100)
    assert exact.effective_sample_size() > 90  # the emulator of 40 runs is already close


@pytest.mark.parametrize("name", ["emulate", "compress", "sample", "importance", "evidence", "plane", "plot",
                                  "docs_data"])  # fmt: skip
def test_the_scripts_of_kids450_import(name):
    pytest.importorskip("classy")  # CLASS, of the kids extra
    module = importlib.import_module(f"examples.kids450.{name}")
    assert hasattr(module, "main") or name == "plane"
