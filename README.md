<p align="center"><img src="docs/assets/emumoped-banner.png" alt="emumoped"></p>

<p align="center"><b>Gaussian Process emulators of MOPED-compressed data</b></p>

<p align="center">
  <a href="https://amootoovaloo.github.io/emumoped/"><img src="https://img.shields.io/badge/docs-emumoped-0f9d8a" alt="Documentation"></a>
  <a href="https://arxiv.org/abs/2005.06551"><img src="https://img.shields.io/badge/arXiv-2005.06551-b31b1b" alt="arXiv"></a>
  <a href="https://doi.org/10.1093/mnras/staa2102"><img src="https://img.shields.io/badge/MNRAS-497%2C%202213-1f4e8c" alt="MNRAS"></a>
  <img src="https://img.shields.io/badge/python-3.11%2B-3776ab" alt="Python 3.11+">
  <a href="LICENSE"><img src="https://img.shields.io/badge/licence-MIT-555555" alt="MIT licence"></a>
</p>

<p align="center">
  <a href="https://amootoovaloo.github.io/emumoped/get-started.html">Get started</a> ·
  <a href="https://amootoovaloo.github.io/emumoped/how-it-works.html">How it works</a> ·
  <a href="https://amootoovaloo.github.io/emumoped/examples/jla.html">Examples</a> ·
  <a href="https://amootoovaloo.github.io/emumoped/api/">API</a>
</p>

---

Parameter inference with an expensive model, made fast, in four steps:

| Step | What it does |
|---|---|
| **1. Compress** | MOPED compresses the data to one number per parameter, each with unit variance. |
| **2. Emulate** | A few hundred runs of the expensive model train one Gaussian Process per number. |
| **3. Sample** | emcee samples the posterior, with the emulator's uncertainty marginalised exactly. |
| **4. Evidence** | MCEvidence computes the Bayesian evidence directly from the posterior samples. |

The Gaussian Processes are written in JAX. Two complete examples, JLA supernovae and KiDS-450 weak lensing, run from the data to the chains and the evidence.

## Install

```bash
pip install git+https://github.com/amootoovaloo/emumoped                    # core
pip install "emumoped[plots] @ git+https://github.com/amootoovaloo/emumoped"   # + figures
pip install "emumoped[kids] @ git+https://github.com/amootoovaloo/emumoped"    # + CLASS, for KiDS-450
```

## Citation

If emumoped helps your work, please cite [Mootoovaloo et al. (2020)](https://arxiv.org/abs/2005.06551):

```bibtex
@article{mootoovaloo2020moped,
  title   = {Parameter inference for weak lensing using Gaussian Processes and MOPED},
  author  = {Mootoovaloo, Arrykrishna and Heavens, Alan F. and Jaffe, Andrew H. and Leclercq, Florent},
  journal = {Monthly Notices of the Royal Astronomical Society},
  volume  = {497},
  number  = {2},
  pages   = {2213--2226},
  year    = {2020},
  doi     = {10.1093/mnras/staa2102},
  eprint  = {2005.06551},
  archivePrefix = {arXiv},
}
```

For the evidence, please also cite [Heavens et al. (2017)](https://arxiv.org/abs/1704.03472).

## Licence

emumoped is released under the [MIT licence](LICENSE). Its evidence estimator is a rewrite of MCEvidence, also MIT-licensed ([licence](LICENSES/MCEvidence.txt)).
