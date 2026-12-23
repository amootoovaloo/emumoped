"""Emulators of MOPED-compressed data with Gaussian Processes, for fast parameter inference.

>>> import emumoped
>>> compression = emumoped.Compression.build(model, data, covariance, best_fit, names)
>>> points = emumoped.latin_hypercube(300, bounds)
>>> emulator = emumoped.Emulator.fit(points, compression.compress(model_at(points)), inputs)
>>> chain = emumoped.sample(emumoped.Posterior(prior, compression.data, my_model), best_fit)
>>> emumoped.log_evidence(chain.samples, chain.log_prob).value
"""

from emumoped.config import GPSettings, SamplerSettings
from emumoped.design import latin_hypercube
from emumoped.emulator import Emulator
from emumoped.evidence import Evidence, log_evidence
from emumoped.gp import GP, fit_gp
from emumoped.likelihood import Posterior, log_likelihood
from emumoped.logs import enable_logging
from emumoped.moped import Compression, moped_vectors
from emumoped.priors import Prior
from emumoped.sampling import Chain, gelman_rubin, importance_sample, sample

__version__ = "1.0.0"
__all__ = [
    "Chain",
    "Compression",
    "Emulator",
    "Evidence",
    "GP",
    "GPSettings",
    "Posterior",
    "Prior",
    "SamplerSettings",
    "enable_logging",
    "fit_gp",
    "gelman_rubin",
    "importance_sample",
    "latin_hypercube",
    "log_evidence",
    "log_likelihood",
    "moped_vectors",
    "sample",
]
