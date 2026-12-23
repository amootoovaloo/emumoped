r"""The model of the KiDS-450 band powers (quadratic estimator), as in Mootoovaloo et al. (2020).

The data are the E- and B-mode band powers of KiDS-450 in three redshift bins
(Köhlinger et al. 2017): 24 EE and 24 BB band powers. The model, a port of the
likelihood of that paper, has 11 parameters:

* the expensive part, the EE band powers of cosmic shear and intrinsic alignments, from
  CLASS (halofit) with the baryon feedback of Harnois-Déraps et al. (2015, AGN):
  $\omega_\mathrm{cdm}$, $\omega_b$, $\ln(10^{10}A_s)$, $n_s$, $h$, $A_\mathrm{bary}$,
  $\sum m_\nu$ and $A_\mathrm{IA}$;
* the cheap part, linear in its parameters: the noise of each bin, $A_{n,1..3}$, in EE and BB,
  and the B modes of the PSF resetting bias, $A x^{\gamma}$, at the mean of their fit
  (the old code drew $A$ and $\gamma$ at random at each evaluation).

The data and covariance are corrected for the multiplicative shear bias, and only the
bands that the paper uses are kept. The settings are in ``config.kids.theory``.

For each pair of bins $(i, j)$, the angular spectra are integrals along the line of sight
of the matter power spectrum at $k = (\ell + 1/2)/r$,

$$
C^{GG}_{ij} = \frac{9}{16}\Omega_m^2\Big(\frac{H_0}{c}\Big)^4\!\int\!\mathrm{d}r\,\frac{g_i g_j}{r^2}P,
\qquad
C^{GI}_{ij} = \frac{3}{4}\Omega_m\Big(\frac{H_0}{c}\Big)^2\!\int\!\mathrm{d}r\,\frac{g_i n_j + g_j n_i}{r^2}F P,
\qquad
C^{II}_{ij} = \int\!\mathrm{d}r\,\frac{n_i n_j}{r^2}F^2 P,
$$

with $n_i(r)$ the redshift distribution of bin $i$, $g_i(r)$ its lensing efficiency, and
$F(z)$ the amplitude of the intrinsic alignments. The band powers average
$\ell(\ell + 1)C(\ell)/2\pi$ over the band windows of the estimator.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from classy import Class
from scipy import interpolate

from examples import constants
from examples.config import KiDSTheory


def bin_pairs(n_bins: int) -> list[tuple[int, int]]:
    """The pairs of redshift bins, in the order of the data: (1,1), (2,1), (2,2), (3,1), ..."""
    return [(i, j) for i in range(n_bins) for j in range(i + 1)]


def baryon_feedback(k: np.ndarray, z: float, amplitude: float, coefficients: dict) -> np.ndarray:
    """The ratio of the power spectrum with and without baryons, at ``k`` in h/Mpc."""
    a, x = 1.0 / (1.0 + z), np.log10(k)
    c = {name: v[0] + v[1] * a + v[2] * a * a for name, v in coefficients.items()}
    return 1.0 - amplitude * (c["A"] * np.exp((c["B"] * x - c["C"]) ** 3) - c["D"] * x * np.exp(c["E"] * x))


def critical_density(h: float) -> float:
    """The critical density today, in solar masses per cubic Mpc."""
    gravity = constants.solar_mass * constants.gravitational_constant / constants.megaparsec**3
    hubble = 100.0 * h / (constants.megaparsec * 1e-5)  # 1/s
    return 3.0 * hubble**2 / (8.0 * np.pi * gravity)


def integrate_along_r(integrand: np.ndarray, distance: np.ndarray) -> np.ndarray:
    """The trapezoidal integral over the comoving distance, along the last axis."""
    return np.sum(0.5 * (integrand[..., 1:] + integrand[..., :-1]) * np.diff(distance), axis=-1)


def lensing_efficiency(n_of_r: np.ndarray, distance: np.ndarray, redshifts: np.ndarray) -> np.ndarray:
    r"""$g_i(r) = 2r(1 + z)\int_r \mathrm{d}r'\, n_i(r')(r' - r)/r'$ of each bin (columns)."""
    efficiency = np.zeros_like(n_of_r)
    for index in range(1, len(distance) - 1):
        r, beyond = distance[index], distance[index:]
        integrand = (n_of_r[index:] * ((beyond - r) / beyond)[:, None]).T
        efficiency[index] = 2.0 * r * (1.0 + redshifts[index]) * integrate_along_r(integrand, beyond)
    return efficiency


def read_band_powers(folder: Path, kind: str, pairs: list) -> np.ndarray:
    """The band powers of one kind, ``"EE"`` or ``"BB"``, one row per pair of bins."""
    return np.array([np.loadtxt(folder / f"3zbins/band_powers_{kind}_z{i + 1}xz{j + 1}.dat") for i, j in pairs])


def shear_bias(folder: Path, pairs: list, n_ee: int, n_bb: int) -> np.ndarray:
    """The factor $(1 + m_i)(1 + m_j)$ of each band power, EE then BB."""
    m = np.loadtxt(folder / "3zbins/m_correction_avg.txt", usecols=[1])
    per_pair = np.array([(1 + m[i]) * (1 + m[j]) for i, j in pairs])
    return np.concatenate([np.repeat(per_pair, n_ee), np.repeat(per_pair, n_bb)])


def band_windows(folder: Path, pairs: list, n_ee: int, n_bb: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The band windows of each pair, EE and BB, splined once on every integer multipole.

    Returns:
        The multipoles, the EE windows (pairs, bands, multipoles) and the BB windows.
    """
    matrix = np.loadtxt(folder / "3zbins/band_window_matrix_nell100.dat")
    nodes = np.loadtxt(folder / "3zbins/multipole_nodes_for_band_window_functions_nell100.dat")
    multipoles = np.arange(nodes[0], nodes[-1] + 1)
    n_pairs, n_nodes = len(pairs), len(nodes)

    def windows(first_row: int, first_column: int, n_bands: int) -> np.ndarray:
        out = np.empty((n_pairs, n_bands, len(multipoles)))
        for pair in range(n_pairs):
            columns = slice(first_column + pair * n_nodes, first_column + (pair + 1) * n_nodes)
            for band in range(n_bands):
                row = matrix[first_row + pair * n_bands + band, columns]
                out[pair, band] = interpolate.splev(multipoles, interpolate.splrep(nodes, row))
        return out

    return multipoles, windows(0, 0, n_ee), windows(n_pairs * n_ee, n_pairs * n_nodes, n_bb)


def redshift_distributions(folder: Path, theory: KiDSTheory) -> tuple[np.ndarray, np.ndarray]:
    """The redshifts of the integrals, and the normalised n(z) of each bin on them (columns)."""
    centres, histograms = [], []
    for low, high in theory.redshift_bins:
        left, counts = np.loadtxt(folder / f"Nz_DIR/n_z_avg_{low:.2f}z{high:.2f}.hist", usecols=[0, 1], unpack=True)
        centres.append(np.concatenate([[0.0], left + np.diff(left)[0] / 2.0]))
        histograms.append(np.concatenate([[0.0], counts]))
    centres, histograms = np.array(centres), np.array(histograms)
    if theory.n_redshifts == centres.shape[1] - 1:
        redshifts = centres[0]
    else:
        redshifts = np.linspace(centres.min(), centres.max(), theory.n_redshifts + 1)
    n_of_z = np.zeros((len(redshifts), len(theory.redshift_bins)))
    for b in range(n_of_z.shape[1]):
        inside = (redshifts >= centres[b].min()) & (redshifts <= centres[b].max())
        n_of_z[inside, b] = interpolate.splev(redshifts[inside], interpolate.splrep(centres[b], histograms[b]))
        n_of_z[:, b] /= np.trapezoid(n_of_z[:, b], redshifts)
    return redshifts, n_of_z


@dataclass
class KiDSModel:
    """The data and the model of KiDS-450.

    Attributes:
        theory: How the band powers are computed.
        data: The band powers used, corrected for the shear bias (48).
        covariance: Their covariance (48 x 48).
        redshifts: The redshifts of the integrals.
        n_of_z: The normalised redshift distribution of each bin on ``redshifts`` (columns).
        multipoles: The multipoles where the spectra are computed (logarithmic).
        all_multipoles: Every integer multipole of the band windows.
        windows_ee: The EE band windows of each pair of bins on ``all_multipoles``.
        noise: The noise band powers per unit of each amplitude, for the bands used (48 x 3).
        b_modes: The band powers of the resetting bias, for the bands used (48).
        used: Which of the band powers, EE then BB, are used.
    """

    theory: KiDSTheory
    data: np.ndarray
    covariance: np.ndarray
    redshifts: np.ndarray
    n_of_z: np.ndarray
    multipoles: np.ndarray
    all_multipoles: np.ndarray
    windows_ee: np.ndarray
    noise: np.ndarray
    b_modes: np.ndarray
    used: np.ndarray

    @classmethod
    def read(cls, folder: str | Path, theory: KiDSTheory = KiDSTheory()) -> "KiDSModel":
        """Read the data of a folder: band powers, covariance, windows, n(z), shear bias, B modes."""
        folder = Path(folder)
        n_bins = len(theory.redshift_bins)
        pairs = bin_pairs(n_bins)
        ee, bb = read_band_powers(folder, "EE", pairs), read_band_powers(folder, "BB", pairs)
        n_ee, n_bb = ee.shape[1], bb.shape[1]
        used = np.concatenate([np.tile(theory.bands_ee, len(pairs)), np.tile(theory.bands_bb, len(pairs))]) == 1
        bias = shear_bias(folder, pairs, n_ee, n_bb)
        data = (np.concatenate([ee.ravel(), bb.ravel()]) / bias)[used]
        covariance = np.loadtxt(folder / "3zbins/covariance_all_z_EE_BB.dat") / np.outer(bias, bias)
        covariance = covariance[np.ix_(used, used)]
        all_multipoles, windows_ee, windows_bb = band_windows(folder, pairs, n_ee, n_bb)
        redshifts, n_of_z = redshift_distributions(folder, theory)

        # noise per unit amplitude, and B modes of the resetting bias at the mean of their fit
        survey = np.loadtxt(folder / "3zbins/sigma_int_n_eff_3zbins.dat")
        sigma_e = np.sqrt((survey[:, 2] ** 2 + survey[:, 3] ** 2) / 2.0)
        n_eff = survey[:, 4] / np.deg2rad(1.0 / 60.0) ** 2  # per steradian
        ell_factor = all_multipoles * (all_multipoles + 1) / (2.0 * np.pi)
        amplitude, slope = np.loadtxt(folder / "Resetting_bias/parameters_B_mode_model.dat")[:2]
        noise_ee, noise_bb = np.zeros((len(pairs), n_ee, n_bins)), np.zeros((len(pairs), n_bb, n_bins))
        b_modes_bb = np.zeros((len(pairs), n_bb))
        for p, (i, j) in enumerate(pairs):
            if i == j:
                shape_noise = ell_factor * sigma_e[i] ** 2 / n_eff[i]
                noise_ee[p, :, i], noise_bb[p, :, i] = windows_ee[p] @ shape_noise, windows_bb[p] @ shape_noise
            x = ell_factor * sigma_e[i] * sigma_e[j] / np.sqrt(n_eff[i] * n_eff[j])
            b_modes_bb[p] = windows_bb[p] @ (amplitude * x**slope)
        noise = np.concatenate([noise_ee.reshape(-1, n_bins), noise_bb.reshape(-1, n_bins)])[used]
        b_modes = np.concatenate([np.zeros(len(pairs) * n_ee), b_modes_bb.ravel()])[used]

        multipoles = np.logspace(np.log10(all_multipoles[0]), np.log10(all_multipoles[-1]), theory.n_multipoles)
        return cls(theory, data, covariance, redshifts, n_of_z, multipoles, all_multipoles, windows_ee, noise,
                   b_modes, used)  # fmt: skip

    @property
    def n_ee(self) -> int:
        """Number of EE band powers used."""
        return int(np.sum(self.used[: self.windows_ee.shape[0] * self.windows_ee.shape[1]]))

    def _run_class(self, physics: np.ndarray, power_spectrum: bool = True) -> Class:
        """CLASS, computed for the cosmological parameters among ``physics``."""
        omega_cdm, omega_b, ln_as, n_s, h, _, m_nu = (float(v) for v in physics[:7])
        t = self.theory
        settings = {"omega_cdm": omega_cdm, "omega_b": omega_b, "ln10^{10}A_s": ln_as, "n_s": n_s, "h": h,
                    **t.neutrinos, "m_ncdm": m_nu / t.neutrinos["deg_ncdm"]}  # fmt: skip
        if power_spectrum:
            settings |= {**t.class_settings, "z_max_pk": float(self.redshifts.max()), "P_k_max_h/Mpc": t.k_max}
        else:
            settings["output"] = "mPk"
        cosmo = Class()
        cosmo.set(settings)
        cosmo.compute()
        return cosmo

    def _matter_power(self, cosmo: Class, distance: np.ndarray, baryons: float) -> np.ndarray:
        """P(k, z) at k = (l + 1/2)/r for each multipole (rows) and redshift (columns), with baryons."""
        h = cosmo.h()
        k = (self.multipoles[:, None] + 0.5) / np.where(distance > 0, distance, np.inf)[None, :]  # 1/Mpc
        computed = (k <= self.theory.k_max * h) & (distance[None, :] > 0)
        power = np.zeros_like(k)
        for column, z in enumerate(self.redshifts):
            ks = k[computed[:, column], column]
            if len(ks):
                feedback = baryon_feedback(ks / h, z, baryons, self.theory.baryon_feedback)
                power[computed[:, column], column] = cosmo.get_pk_all(ks, z, nonlinear=True) * feedback
        return power

    def band_powers_ee(self, physics: np.ndarray) -> np.ndarray:
        r"""The EE band powers used (24), from CLASS: the expensive part.

        Args:
            physics: $\omega_\mathrm{cdm}$, $\omega_b$, $\ln(10^{10}A_s)$, $n_s$, $h$,
                $A_\mathrm{bary}$, $\sum m_\nu$ (eV) and $A_\mathrm{IA}$.
        """
        baryons, alignment = float(physics[5]), float(physics[7])
        cosmo = self._run_class(physics)
        try:
            omega_m, h = cosmo.Omega_m(), cosmo.h()
            growth = np.array([cosmo.scale_independent_growth_factor(z) for z in self.redshifts])
            growth /= cosmo.scale_independent_growth_factor(0.0)
            distance, dz_dr = cosmo.z_of_r(self.redshifts)
            power = self._matter_power(cosmo, distance, baryons)
        finally:
            cosmo.struct_cleanup()
            cosmo.empty()

        t = self.theory
        n_of_r = self.n_of_z * dz_dr[:, None]
        efficiency = lensing_efficiency(n_of_r, distance, self.redshifts)
        tilt = ((1.0 + self.redshifts) / (1.0 + t.ia_pivot)) ** t.ia_exponent
        alignments = -alignment * t.ia_constant / h**2 * critical_density(h) * omega_m / growth * tilt
        inverse_r2 = np.zeros_like(distance)
        inverse_r2[1:] = 1.0 / distance[1:] ** 2
        lensing = (h / constants.c_over_h100) ** 2
        ell_factor = self.all_multipoles * (self.all_multipoles + 1) / (2.0 * np.pi)

        band_powers = []
        for pair, (i, j) in enumerate(bin_pairs(len(t.redshift_bins))):
            shear_shear = 9.0 / 16.0 * omega_m**2 * lensing**2 * efficiency[:, i] * efficiency[:, j]
            shear_alignment = 3.0 / 4.0 * omega_m * lensing * alignments
            shear_alignment *= efficiency[:, i] * n_of_r[:, j] + efficiency[:, j] * n_of_r[:, i]
            alignment_alignment = n_of_r[:, i] * n_of_r[:, j] * alignments**2
            spectrum = sum(
                integrate_along_r(kernel * inverse_r2 * power, distance)
                for kernel in (shear_shear, shear_alignment, alignment_alignment)
            )
            d_ell = ell_factor * interpolate.splev(self.all_multipoles, interpolate.splrep(self.multipoles, spectrum))
            band_powers.append(self.windows_ee[pair] @ d_ell)
        ee = np.ravel(band_powers)
        return ee[self.used[: len(ee)]]

    def sigma8_omega_m(self, physics: np.ndarray) -> np.ndarray:
        r"""$\sigma_8$ and $\Omega_m$ from CLASS, for the first seven parameters (to get $S_8$)."""
        cosmo = self._run_class(physics, power_spectrum=False)
        try:
            return np.array([cosmo.sigma8(), cosmo.Omega_m()])
        finally:
            cosmo.struct_cleanup()
            cosmo.empty()

    def cheap(self, noise_amplitudes: np.ndarray) -> np.ndarray:
        """The noise and B-mode band powers used (48), linear in the three noise amplitudes."""
        return self.noise @ np.asarray(noise_amplitudes) + self.b_modes

    def __call__(self, theta: np.ndarray) -> np.ndarray:
        r"""The band powers used (48), for the 11 parameters.

        The order is $\omega_\mathrm{cdm}$, $\omega_b$, $\ln(10^{10}A_s)$, $n_s$, $h$,
        $A_\mathrm{bary}$, $\sum m_\nu$, $A_\mathrm{IA}$, $A_{n,1}$, $A_{n,2}$, $A_{n,3}$.
        """
        theta = np.asarray(theta, dtype=float)
        expensive = np.concatenate([self.band_powers_ee(theta[:8]), np.zeros(len(self.data) - self.n_ee)])
        return expensive + self.cheap(theta[8:])
