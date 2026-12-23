<p align="center"><img src="docs/assets/emumoped-banner.png" alt="emumoped"></p>

<p align="center"><b>Gaussian Process emulators of MOPED-compressed data</b></p>

<p align="center">
  <a href="https://amootoovaloo.github.io/emumoped/"><img src="https://img.shields.io/badge/docs-emumoped-0f9d8a" alt="Documentation"></a>
  <a href="https://arxiv.org/abs/2005.06551"><img src="https://img.shields.io/badge/arXiv-2005.06551-b31b1b" alt="arXiv"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/licence-MIT-blue" alt="MIT licence"></a>
</p>

`emumoped` compresses the data with MOPED, emulates the compressed data with Gaussian
Processes, samples the posterior with emcee and computes the Bayesian evidence from the
chains, as in [Mootoovaloo et al. (2020)](https://arxiv.org/abs/2005.06551).

## Install

```bash
pip install git+https://github.com/amootoovaloo/emumoped
```

## Documentation

The guide, the method, the examples (JLA and KiDS-450) and the API are at
**[amootoovaloo.github.io/emumoped](https://amootoovaloo.github.io/emumoped/)**.

## Citation

Please cite [Mootoovaloo et al. (2020)](https://arxiv.org/abs/2005.06551) for the method,
and [Heavens et al. (2017)](https://arxiv.org/abs/1704.03472) for MCEvidence.

## Licence

MIT, see [`LICENSE`](LICENSE). `emumoped.log_evidence` rewrites MCEvidence, also under the
MIT licence ([`LICENSES/MCEvidence.txt`](LICENSES/MCEvidence.txt)).
