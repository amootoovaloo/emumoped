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

For each pair of bins $(i, j)$, the angular spectrum is an integral along the line of
sight of the matter power spectrum at $k = (\ell + 1/2)/r$,

$$
C_{ij}(\ell) = \int\!\mathrm{d}r\,\frac{P(k, z)}{r^2}\Big[A^2 g_i g_j + A F (g_i n_j + g_j n_i) + F^2 n_i n_j\Big],
\qquad A = \frac{3}{4}\Omega_m\Big(\frac{H_0}{c}\Big)^2,
$$

for shear-shear, shear-alignment and alignment-alignment, with $n_i(r)$ the redshift
distribution of bin $i$, $g_i(r) = 2r(1 + z)\int_r \mathrm{d}r'\, n_i(r')(r' - r)/r'$ its
lensing efficiency, and $F(z) = -A_\mathrm{IA} C_1 \rho_\mathrm{crit}\Omega_m / D(z)$ the
amplitude of the intrinsic alignments. The band powers average $\ell(\ell + 1)C(\ell)/2\pi$
over the band windows of the estimator.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from classy import Class
from scipy import interpolate

from examples import constants
from examples.config import KiDSTheory


@dataclass
class Cosmology:
    r"""What the band powers need from CLASS, on the redshifts of the integrals.

    Attributes:
        omega_m: $\Omega_m$.
        h: $H_0$ / (100 km/s/Mpc).
        growth: The linear growth factor, 1 today.
        distance: The comoving distance, in Mpc.
        dz_dr: The derivative of the redshift along the distance.
        power: The matter power spectrum with baryons at $k = (\ell + 1/2)/r$, one row per multipole.
    """

    omega_m: float
    h: float
    growth: np.ndarray
    distance: np.ndarray
    dz_dr: np.ndarray
    power: np.ndarray

    @property
    def lensing_amplitude(self) -> float:
        r"""$\frac{3}{4}\Omega_m (H_0/c)^2$, in 1/Mpc$^2$; $g_i$ holds the other factor 2."""
        return 3.0 / 4.0 * self.omega_m * (self.h / constants.c_over_h100) ** 2


def bin_pairs(n_bins: int) -> list[tuple[int, int]]:
    """The pairs of redshift bins, in the order of the data: (1,1), (2,1), (2,2), (3,1), ..."""
    return [(i, j) for i in range(n_bins) for j in range(i + 1)]


def ell_factor(multipoles: np.ndarray) -> np.ndarray:
    r"""$\ell(\ell + 1)/2\pi$, which turns $C_\ell$ into the band-power units $D_\ell$."""
    return multipoles * (multipoles + 1) / (2.0 * np.pi)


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


def alignment_amplitude(amplitude: float, cosmology: Cosmology, redshifts: np.ndarray, theory: KiDSTheory):
    r"""$F(z) = -A_\mathrm{IA} C_1 \rho_\mathrm{crit}\Omega_m/D(z)\,[(1 + z)/(1 + z_\mathrm{pivot})]^\eta$."""
    c1 = theory.ia_constant / cosmology.h**2  # Mpc^3 / M_sun
    tilt = ((1.0 + redshifts) / (1.0 + theory.ia_pivot)) ** theory.ia_exponent
    return -amplitude * c1 * critical_density(cosmology.h) * cosmology.omega_m / cosmology.growth * tilt


def angular_spectra(i: int, j: int, efficiency, n_of_r, alignments, cosmology: Cosmology) -> np.ndarray:
    r"""The three terms of $C_{ij}(\ell)$, at the multipoles of ``cosmology.power``.

    Returns:
        Shear-shear, shear-alignment and alignment-alignment, one row each. With
        ``alignments`` at $A_\mathrm{IA} = 1$, the spectrum at any $A_\mathrm{IA}$ is
        ``gg + A_IA * gi + A_IA**2 * ii``.
    """
    a = cosmology.lensing_amplitude
    kernels = np.array([
        a**2 * efficiency[:, i] * efficiency[:, j],
        a * alignments * (efficiency[:, i] * n_of_r[:, j] + efficiency[:, j] * n_of_r[:, i]),
        alignments**2 * n_of_r[:, i] * n_of_r[:, j],
    ])  # fmt: skip
    r = cosmology.distance
    inverse_r2 = np.divide(1.0, r**2, out=np.zeros_like(r), where=r > 0)
    return integrate_along_r(kernels[:, None, :] * inverse_r2 * cosmology.power[None], r)


def read_table(path: Path) -> dict[str, np.ndarray]:
    """A text table whose first line names its columns, as a dictionary of columns."""
    with open(path) as fh:
        names = fh.readline().lstrip("#").split()
    return dict(zip(names, np.loadtxt(path, ndmin=2).T))


def read_band_powers(folder: Path, kind: str, pairs: list) -> np.ndarray:
    """The band powers of one kind, ``"EE"`` or ``"BB"``, one row per pair of bins."""
    return np.array([np.loadtxt(folder / f"3zbins/band_powers_{kind}_z{i + 1}xz{j + 1}.dat") for i, j in pairs])


def shear_bias(folder: Path, pairs: list) -> np.ndarray:
    """The factor $(1 + m_i)(1 + m_j)$ of each pair of bins, from the mean shear bias of each bin."""
    m = np.loadtxt(folder / "3zbins/m_correction_avg.txt", usecols=[1])
    return np.array([(1 + m[i]) * (1 + m[j]) for i, j in pairs])


def bands_used(theory: KiDSTheory, n_pairs: int) -> np.ndarray:
    """Which band powers, EE then BB, pair by pair, the analysis uses."""
    return np.concatenate([np.tile(theory.bands_ee, n_pairs), np.tile(theory.bands_bb, n_pairs)]) == 1


def select_bands(ee: np.ndarray, bb: np.ndarray, used: np.ndarray) -> np.ndarray:
    """EE then BB, each flattened pair by pair (leading axes: pairs, bands), keeping the bands used."""
    return np.concatenate([ee.reshape(-1, *ee.shape[2:]), bb.reshape(-1, *bb.shape[2:])])[used]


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


def noise_and_b_modes(folder: Path, pairs: list, multipoles, windows_ee, windows_bb) -> tuple[np.ndarray, ...]:
    r"""The noise band powers per unit amplitude, and the B modes of the resetting bias.

    The noise of bin $i$ is $A_{n,i}\,\sigma_{e,i}^2/n_{\mathrm{eff},i}$, in EE and BB of the
    same bin; the B modes are $A x^\gamma$ with $x = D_\ell$ of the shape noise of the pair, at
    the mean of the fit of $A$ and $\gamma$.

    Returns:
        The EE noise (pairs, bands, bins), the BB noise, and the BB of the resetting bias (pairs, bands).
    """
    survey = read_table(folder / "3zbins/sigma_int_n_eff_3zbins.dat")
    sigma_e = np.sqrt((survey["sigma_e1"] ** 2 + survey["sigma_e2"] ** 2) / 2.0)
    n_eff = survey["neff"] / constants.arcminute**2  # per steradian
    amplitude, slope = np.loadtxt(folder / "Resetting_bias/parameters_B_mode_model.dat")[:2]
    n_pairs, n_bins = len(pairs), len(sigma_e)
    noise_ee = np.zeros((n_pairs, windows_ee.shape[1], n_bins))
    noise_bb = np.zeros((n_pairs, windows_bb.shape[1], n_bins))
    b_modes = np.zeros((n_pairs, windows_bb.shape[1]))
    for p, (i, j) in enumerate(pairs):
        x = ell_factor(multipoles) * sigma_e[i] * sigma_e[j] / np.sqrt(n_eff[i] * n_eff[j])
        if i == j:
            noise_ee[p, :, i], noise_bb[p, :, i] = windows_ee[p] @ x, windows_bb[p] @ x
        b_modes[p] = windows_bb[p] @ (amplitude * x**slope)
    return noise_ee, noise_bb, b_modes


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
        pairs = bin_pairs(len(theory.redshift_bins))
        used = bands_used(theory, len(pairs))
        ee, bb = read_band_powers(folder, "EE", pairs), read_band_powers(folder, "BB", pairs)
        per_pair = shear_bias(folder, pairs)[:, None]
        bias = select_bands(np.broadcast_to(per_pair, ee.shape), np.broadcast_to(per_pair, bb.shape), used)
        covariance = np.loadtxt(folder / "3zbins/covariance_all_z_EE_BB.dat")[np.ix_(used, used)]
        all_multipoles, windows_ee, windows_bb = band_windows(folder, pairs, ee.shape[1], bb.shape[1])
        noise_ee, noise_bb, b_modes_bb = noise_and_b_modes(folder, pairs, all_multipoles, windows_ee, windows_bb)
        redshifts, n_of_z = redshift_distributions(folder, theory)
        multipoles = np.geomspace(all_multipoles[0], all_multipoles[-1], theory.n_multipoles)
        return cls(
            theory=theory,
            data=select_bands(ee, bb, used) / bias,
            covariance=covariance / np.outer(bias, bias),
            redshifts=redshifts,
            n_of_z=n_of_z,
            multipoles=multipoles,
            all_multipoles=all_multipoles,
            windows_ee=windows_ee,
            noise=select_bands(noise_ee, noise_bb, used),
            b_modes=select_bands(np.zeros_like(ee), b_modes_bb, used),
            used=used,
        )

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

    def cosmology(self, physics: np.ndarray) -> Cosmology:
        """Run CLASS, and keep what the band powers need: background and P(k, z) with baryons."""
        cosmo = self._run_class(physics)
        try:
            h = cosmo.h()
            growth = np.array([cosmo.scale_independent_growth_factor(z) for z in self.redshifts])
            distance, dz_dr = cosmo.z_of_r(self.redshifts)
            k = (self.multipoles[:, None] + 0.5) / np.where(distance > 0, distance, np.inf)  # 1/Mpc
            computed = (k <= self.theory.k_max * h) & (distance > 0)
            power = np.zeros_like(k)
            for column, z in enumerate(self.redshifts):
                ks = k[computed[:, column], column]
                if len(ks):
                    feedback = baryon_feedback(ks / h, z, float(physics[5]), self.theory.baryon_feedback)
                    power[computed[:, column], column] = cosmo.get_pk_all(ks, z, nonlinear=True) * feedback
            return Cosmology(cosmo.Omega_m(), h, growth / cosmo.scale_independent_growth_factor(0.0), distance,
                             dz_dr, power)  # fmt: skip
        finally:
            cosmo.struct_cleanup()
            cosmo.empty()

    def band_power_terms(self, physics: np.ndarray) -> np.ndarray:
        r"""The three terms of the EE band powers used, at $A_\mathrm{IA} = 1$: the expensive part.

        The intrinsic alignments scale exactly as $A_\mathrm{IA}$ and $A_\mathrm{IA}^2$, so the
        band powers at any $A_\mathrm{IA}$ are ``gg + A_IA * gi + A_IA**2 * ii``.

        Args:
            physics: $\omega_\mathrm{cdm}$, $\omega_b$, $\ln(10^{10}A_s)$, $n_s$, $h$,
                $A_\mathrm{bary}$ and $\sum m_\nu$ (eV).

        Returns:
            Shear-shear (positive), shear-alignment (negative) and alignment-alignment
            (positive), of shape (3, 24).
        """
        cosmology = self.cosmology(physics)
        n_of_r = self.n_of_z * cosmology.dz_dr[:, None]
        efficiency = lensing_efficiency(n_of_r, cosmology.distance, self.redshifts)
        alignments = alignment_amplitude(1.0, cosmology, self.redshifts, self.theory)
        terms = []
        for pair, (i, j) in enumerate(bin_pairs(len(self.theory.redshift_bins))):
            spectra = angular_spectra(i, j, efficiency, n_of_r, alignments, cosmology)
            d_ell = ell_factor(self.all_multipoles) * np.array(
                [interpolate.splev(self.all_multipoles, interpolate.splrep(self.multipoles, c)) for c in spectra]
            )
            terms.append(d_ell @ self.windows_ee[pair].T)  # (3, bands)
        terms = np.concatenate(terms, axis=1)
        return terms[:, self.used[: terms.shape[1]]]

    def band_powers_ee(self, physics: np.ndarray) -> np.ndarray:
        r"""The EE band powers used (24), for the first eight parameters (with $A_\mathrm{IA}$)."""
        gg, gi, ii = self.band_power_terms(physics)
        alignment = float(physics[7])
        return gg + alignment * gi + alignment**2 * ii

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
