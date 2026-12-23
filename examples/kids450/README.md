# KiDS-450 weak lensing

Cosmology from the band powers of cosmic shear of KiDS-450 ([Köhlinger et al. 2017](https://arxiv.org/abs/1706.02892)) in three redshift bins: 24 EE band powers and 24 BB band powers. The model has 11 parameters:

- seven that need CLASS for the matter power spectrum: $\omega_\mathrm{cdm}$, $\omega_b$, $\ln(10^{10}A_s)$, $n_s$, $h$, $A_\mathrm{bary}$ and $\sum m_\nu$;
- the amplitude of the intrinsic alignments, $A_\mathrm{IA}$;
- the noise of each bin, $A_{n,1..3}$.

The EE band powers are $C^{GG} + A_\mathrm{IA} C^{GI} + A_\mathrm{IA}^2 C^{II}$. The emulator models the log of the 72 band powers of the three terms, over the seven parameters of CLASS, and $A_\mathrm{IA}$ enters exactly. The noise and the B modes are cheap and exact.

## Run it

This example needs CLASS, from the `kids` extra. From the root of the repository:

```bash
uv run --extra kids python -m examples.kids450.emulate       # best fit, CLASS runs, the emulator   (about 30 min)
uv run --extra kids python -m examples.kids450.compress      # MOPED at the posterior median        (minutes)
uv run --extra kids python -m examples.kids450.sample        # the emulator chain                   (about 10 min)
uv run --extra kids python -m examples.kids450.importance    # the exact model, with CLASS          (about 15 min)
uv run --extra kids python -m examples.kids450.plot          # the plane of S8 and Omega_m
uv run --extra kids python -m examples.kids450.evidence      # S8 and the evidence
uv run --extra kids python -m examples.kids450.docs_data     # the copy for the documentation
```

- **`emulate`** finds the best fit of the 48 band powers, runs CLASS on a Latin hypercube, and trains the emulator.
- **`compress`** samples the 48 band powers with the emulator and takes the MOPED vectors at the median of that posterior. The best fit sits at the edge of the prior for some parameters, so it is a poor place to compress.
- **`sample`** runs the chain of the emulator's mean. `sample emulator_marginal` also marginalises its uncertainty (about 80 min more), which changes little here: the emulator's error is a few percent of the noise. Each chain is saved as it runs, so a run that stops resumes where it was.
- **`importance`** checks the emulator with the exact model. A chain of CLASS at every step would need days to converge, so CLASS runs at a few thousand samples of the emulator's chain instead. Each sample is weighted by the ratio of the exact posterior to the emulator's, which gives a sample of the exact posterior. Nearly equal weights, and so an effective sample size close to the number of samples, mean that the emulator is right.
- **`evidence`** runs CLASS for $\sigma_8$ at evenly spaced samples of each chain, and MCEvidence for the evidence.

CLASS runs in `config.kids.processes` processes, with `config.kids.threads` threads each. Set them for your machine.

## Files

| Folder | Contents |
|---|---|
| `data/` | the band powers, covariances, band windows, redshift distributions and B-mode model of KiDS-450 |
| `runs/` | written by the scripts: best fit, training set, emulator, compression and chains |
| `figures/` | the plane of $S_8$ and $\Omega_m$, light and dark |

The settings are in [`examples/config.py`](../config.py) (`config.kids` and `config.kids.theory`). The [documentation](https://amootoovaloo.github.io/emumoped/examples/kids450.html) shows the results.
