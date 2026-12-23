r"""The model of the JLA supernovae: the expensive distances and the cheap light-curve terms.

The data are the apparent magnitudes $m_{B,i}$ of 740 type Ia supernovae (Betoule et al.
2014), with the covariance of JLApp. The model is

$$
m_{B,i} = 5\log_{10}\frac{d_L(z_i)}{10\,\mathrm{pc}} + M + \Delta_M\, h_i - \alpha\, x_{1,i} + \beta\, c_i,
\qquad
d_L(z) = (1 + z)\frac{c}{H_0}\int_0^z
\frac{\mathrm{d}z'}{\sqrt{\Omega_m (1 + z')^3 + (1 - \Omega_m)(1 + z')^{3(1 + w_0)}}},
$$

with $H_0 = 70$ km/s/Mpc (its value is absorbed by $M$), $h_i = 1$ for host galaxies of
stellar mass above $10^{10} M_\odot$, and $x_1$, $c$ the stretch and colour of the light curve.
One integral per supernova makes the distances the slow part.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.integrate import quad

from examples.constants import speed_of_light


@dataclass
class JLAModel:
    """The data and the model of JLA.

    Attributes:
        redshift: Redshift of each supernova (CMB frame).
        data: Apparent magnitude of each supernova.
        covariance: Covariance of the magnitudes.
        design: The terms of the light curve, ``[1, h, -x1, c]`` for each supernova,
            so that the cheap part is ``design @ [M, delta_M, alpha, beta]``.
        start: Where the search for the best fit starts: the maximum-likelihood point of JLApp.
        hubble: $H_0$ in km/s/Mpc; its value is absorbed by $M$.
    """

    redshift: np.ndarray
    data: np.ndarray
    covariance: np.ndarray
    design: np.ndarray
    start: np.ndarray
    hubble: float = 70.0

    @classmethod
    def read(cls, folder: str | Path, hubble: float = 70.0) -> "JLAModel":
        """Read the data of a folder: light curves, covariance and best fit."""
        folder = Path(folder)
        with open(folder / "jla_lcparams.txt") as fh:
            columns = fh.readline().lstrip("#").split()
        table = np.loadtxt(folder / "jla_lcparams.txt", comments="#", usecols=range(1, len(columns)))
        col = {name: table[:, i - 1] for i, name in enumerate(columns) if i > 0}
        host = (col["3rdvar"] >= 10.0).astype(float)
        design = np.column_stack([np.ones_like(host), host, -col["x1"], col["color"]])
        with np.load(folder / "jla_covariance.npz") as f:
            covariance = f["covariance"]
        with np.load(folder / "jla_best_fit.npz") as f:
            start = f["best_fit"]
        return cls(col["zcmb"], col["mb"], covariance, design, start, hubble)

    def distance_moduli(self, cosmology: np.ndarray) -> np.ndarray:
        r"""$5\log_{10}[d_L/10\,\mathrm{pc}]$ of every supernova, for $(\Omega_m, w_0)$: the slow part."""
        omega_m, w0 = cosmology

        def integrand(z):
            return 1.0 / np.sqrt(omega_m * (1 + z) ** 3 + (1 - omega_m) * (1 + z) ** (3 * (1 + w0)))

        comoving = np.array([quad(integrand, 0.0, z)[0] for z in self.redshift])
        d_l = (1 + self.redshift) * speed_of_light / self.hubble * comoving  # Mpc
        return 5 * np.log10(d_l * 1e5)  # 1e5: Mpc in units of 10 pc

    def light_curve(self, nuisance: np.ndarray) -> np.ndarray:
        r"""$M + \Delta_M h - \alpha x_1 + \beta c$ of every supernova: the cheap, linear part."""
        return self.design @ np.asarray(nuisance)

    def __call__(self, theta: np.ndarray) -> np.ndarray:
        """The apparent magnitudes for the six parameters."""
        theta = np.asarray(theta, dtype=float)
        return self.distance_moduli(theta[:2]) + self.light_curve(theta[2:])
