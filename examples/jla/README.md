# JLA supernovae

Cosmology from the 740 type Ia supernovae of JLA ([Betoule et al. 2014](https://arxiv.org/abs/1401.4064)), with six parameters: $\Omega_m$ and $w_0$, which set the distances, and the four parameters of the light curves, $M$, $\Delta_M$, $\alpha$ and $\beta$.

The distances need one integral per supernova, so they are the slow part. The light-curve terms are linear in their parameters and are compressed exactly. The emulator models the six MOPED coefficients of the distances, as functions of $(\Omega_m, w_0)$.

## Run it

From the root of the repository:

```bash
uv run python -m examples.jla.emulate     # best fit, MOPED, the emulator    (about 1 min)
uv run python -m examples.jla.sample      # the three chains                 (about 75 min)
uv run python -m examples.jla.evidence    # their evidence                   (seconds)
uv run python -m examples.jla.plot        # the triangle plot                (seconds)
uv run python -m examples.jla.docs_data   # the copy for the documentation   (seconds)
```

`sample` runs three chains with the same compressed likelihood: the exact model, the mean of the emulator, and the emulator with its uncertainty marginalised. Almost all of its time goes to the exact model. Each chain is saved as it runs, so a run that stops resumes where it was.

## Files

| Folder | Contents |
|---|---|
| `data/` | the light-curve parameters and the covariance of JLA |
| `runs/` | written by the scripts: best fit, compression, training set, emulator and chains |
| `figures/` | the triangle plot, light and dark |

The settings are in [`examples/config.py`](../config.py) (`config.jla`). The [documentation](https://amootoovaloo.github.io/emumoped/examples/jla.html) shows the results.
