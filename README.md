<p align="center"><img src="docs/assets/emumoped-banner.png" alt="emumoped"></p>

<p align="center"><b>Gaussian Process emulators of MOPED-compressed data, for fast parameter inference</b></p>

[![arXiv](https://img.shields.io/badge/arXiv-2005.06551-red)](https://arxiv.org/abs/2005.06551)
[![License](https://img.shields.io/github/license/amootoovaloo/emumoped)](LICENSE)

`emumoped` speeds up inference with an expensive model, as in
[Mootoovaloo et al. (2020)](https://arxiv.org/abs/2005.06551):

1. **Compress** the data with MOPED into one number per parameter, with no loss of
   information at the fiducial point. The compressed data have unit variance.
2. **Emulate** each compressed number with a Gaussian Process, trained on a few hundred
   runs of the expensive model on a Latin hypercube.
3. **Sample** the posterior with emcee, with the emulator's mean or marginalising over
   its uncertainty, and compute the **evidence** from the chains (MCEvidence).

```python
import emumoped

compression = emumoped.Compression.build(model, data, covariance, best_fit, names)
points = emumoped.latin_hypercube(300, bounds)
emulator = emumoped.Emulator.fit(points, compression.compress(expensive_part(points)), inputs)
chain = emumoped.sample(emumoped.Posterior(prior, compression.data, emulated_model), best_fit)
emumoped.log_evidence(chain.samples, chain.log_prob).value
```

The Gaussian Process is written in JAX, so the emulator also works inside JAX samplers
such as NUTS (`emulator.jax_predict`), and is used from NumPy otherwise.

## Install

```bash
pip install git+https://github.com/amootoovaloo/emumoped
```

## Examples

Two complete examples, each runnable from the data to the chains and the evidence:

| | Data | Expensive part | Result |
|---|---|---|---|
| [`examples/jla`](examples/jla) | 740 supernovae (JLA) | distances, one integral per supernova | posterior within 0.05σ of the exact model, 40 times faster |
| [`examples/kids450`](examples/kids450) | KiDS-450 band powers | CLASS (needs `emumoped[kids]`) | see the example |

## Citation

Please cite [Mootoovaloo et al. (2020)](https://arxiv.org/abs/2005.06551) for the method,
and [Heavens et al. (2017)](https://arxiv.org/abs/1704.03472) for MCEvidence, whose
algorithm `emumoped.log_evidence` rewrites (MIT licence, see [`LICENSES/`](LICENSES)).
