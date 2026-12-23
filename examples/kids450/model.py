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
bands that the paper uses are kept.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from classy import Class
from scipy import interpolate

zbin_edges = ((0.10, 0.30), (0.30, 0.60), (0.60, 0.90))
bands_ee = (0, 1, 1, 1, 1, 0, 0)  # the bands of each pair of bins that are used
bands_bb = (1, 1, 1, 1, 0, 0)
nz_max = 72  # redshifts of the integrals
n_ells = 39  # multipoles where the spectra are computed, then splined
k_max = 50.0  # h/Mpc
baryon_agn = {
    "A": (0.15000, 0.30800, -0.11900),
    "B": (1.2200, -0.6600, 0.1300),
    "C": (1.3800, -0.7600, 0.6000),
    "D": (0.001300, -0.002950, 0.002110),
    "E": (3.5700, 1.8400, -2.0600),
}  # Harnois-Deraps et al. (2015), table 2: constant, a and a^2 terms
neutrinos = {"N_ncdm": 1, "deg_ncdm": 3.0, "T_ncdm": 0.71611, "N_ur": 0.00641}


def baryon_feedback(k_h: np.ndarray, z: float, amplitude: float) -> np.ndarray:
    """The ratio of the power spectrum with and without baryons, at k in h/Mpc."""
    a, x = 1.0 / (1.0 + z), np.log10(k_h)
    c = {name: v[0] + v[1] * a + v[2] * a * a for name, v in baryon_agn.items()}
    return 1.0 - amplitude * (c["A"] * np.exp((c["B"] * x - c["C"]) ** 3) - c["D"] * x * np.exp(c["E"] * x))


def critical_density(h: float) -> float:
    """The critical density today, in solar masses per cubic Mpc."""
    mpc_cm, msun_g = 3.08568025e24, 1.98892e33
    g = msun_g * 6.673e-8 / mpc_cm**3
    h100 = 100.0 / (mpc_cm * 1.0e-5)
    return 3.0 * (h * h100) ** 2 / (8.0 * np.pi * g)


@dataclass
class KiDSModel:
    """The data and the model of KiDS-450.

    Attributes:
        data: The band powers used, corrected for the shear bias (48).
        covariance: Their covariance (48 x 48).
        redshifts: The redshifts of the integrals.
        pz: The redshift distribution of each bin on ``redshifts``, normalised.
        ells: The multipoles where the spectra are computed.
        ells_sum: Every integer multipole of the band windows.
        windows_ee: For each pair of bins, the EE band windows on ``ells_sum`` (7 x n).
        windows_bb: The same for BB (6 x n).
        noise: The noise band powers per unit of each amplitude, for the bands used (48 x 3).
        b_modes: The band powers of the resetting bias, for the bands used (48).
        used: Which of the 6 x (7 + 6) band powers are used.
    """

    data: np.ndarray
    covariance: np.ndarray
    redshifts: np.ndarray
    pz: np.ndarray
    ells: np.ndarray
    ells_sum: np.ndarray
    windows_ee: np.ndarray
    windows_bb: np.ndarray
    noise: np.ndarray
    b_modes: np.ndarray
    used: np.ndarray

    @classmethod
    def read(cls, folder: str | Path) -> "KiDSModel":
        """Read the data of a folder: band powers, covariance, windows, n(z), shear bias, B modes."""
        folder = Path(folder)
        nbins = len(zbin_edges)
        pairs = [(i, j) for i in range(nbins) for j in range(i + 1)]
        bp_ee = [np.loadtxt(folder / f"3zbins/band_powers_EE_z{i + 1}xz{j + 1}.dat") for i, j in pairs]
        bp_bb = [np.loadtxt(folder / f"3zbins/band_powers_BB_z{i + 1}xz{j + 1}.dat") for i, j in pairs]
        n_ee, n_bb = len(bp_ee[0]), len(bp_bb[0])
        band_powers = np.concatenate([np.ravel(bp_ee), np.ravel(bp_bb)])
        covariance = np.loadtxt(folder / "3zbins/covariance_all_z_EE_BB.dat")
        used = np.concatenate([np.tile(bands_ee, len(pairs)), np.tile(bands_bb, len(pairs))]) == 1

        # shear bias: band powers / (1 + m_i)(1 + m_j), covariance / its square
        m = np.loadtxt(folder / "3zbins/m_correction_avg.txt", usecols=[1])
        pref = np.array([(1 + m[i]) * (1 + m[j]) for i, j in pairs])
        m_vec = np.concatenate([np.repeat(pref, n_ee), np.repeat(pref, n_bb)])
        data = (band_powers / m_vec)[used]
        covariance = (covariance / np.outer(m_vec, m_vec))[np.ix_(used, used)]

        # band windows, splined once on every integer multipole
        bwm = np.loadtxt(folder / "3zbins/band_window_matrix_nell100.dat")
        ells_intp = np.loadtxt(folder / "3zbins/multipole_nodes_for_band_window_functions_nell100.dat")
        ells_sum = np.arange(ells_intp[0], ells_intp[-1] + 1)
        n_l, n_c = len(ells_intp), len(pairs)

        def windows(rows, cols, offset, corr):
            sliced = bwm[rows[0] : rows[1], cols[0] : cols[1]]
            out = []
            for alpha in range(corr * offset, (corr + 1) * offset):
                spline = interpolate.splrep(ells_intp, sliced[alpha, corr * n_l : (corr + 1) * n_l])
                out.append(interpolate.splev(ells_sum, spline))
            return np.array(out)

        ee_rows, ee_cols = (0, n_c * n_ee), (0, n_c * n_l)
        bb_rows, bb_cols = (n_c * n_ee, n_c * (n_ee + n_bb)), (n_c * n_l, 2 * n_c * n_l)
        windows_ee = np.array([windows(ee_rows, ee_cols, n_ee, c) for c in range(n_c)])
        windows_bb = np.array([windows(bb_rows, bb_cols, n_bb, c) for c in range(n_c)])

        # redshift distributions, as in the paper: histograms splined on the integration grid
        z_samples, hist_samples = [], []
        for lo, hi in zbin_edges:
            z, h = np.loadtxt(folder / f"Nz_DIR/n_z_avg_{lo:.2f}z{hi:.2f}.hist", usecols=[0, 1], unpack=True)
            shift = np.diff(z)[0] / 2.0
            z_samples.append(np.concatenate([[0.0], z + shift]))
            hist_samples.append(np.concatenate([[0.0], h]))
        z_samples, hist_samples = np.array(z_samples), np.array(hist_samples)
        n_hist = z_samples.shape[1] - 1
        if nz_max == n_hist:
            redshifts = z_samples[0]
        else:
            redshifts = np.linspace(z_samples.min(), z_samples.max(), nz_max + 1)
        pz = np.zeros((len(redshifts), nbins))
        for b in range(nbins):
            spline = interpolate.splrep(z_samples[b], hist_samples[b])
            mask = (redshifts >= z_samples[b].min()) & (redshifts <= z_samples[b].max())
            pz[mask, b] = interpolate.splev(redshifts[mask], spline)
            pz[:, b] /= np.trapezoid(pz[:, b], redshifts)

        # noise per unit amplitude, and B modes of the resetting bias at the mean of their fit
        sig = np.loadtxt(folder / "3zbins/sigma_int_n_eff_3zbins.dat")
        sigma_e = np.sqrt((sig[:, 2] ** 2 + sig[:, 3] ** 2) / 2.0)
        n_eff = sig[:, 4] / np.deg2rad(1.0 / 60.0) ** 2
        ell_norm = ells_sum * (ells_sum + 1) / (2.0 * np.pi)
        amp, gamma = np.loadtxt(folder / "Resetting_bias/parameters_B_mode_model.dat")[:2]
        noise_ee, noise_bb = np.zeros((n_c, n_ee, nbins)), np.zeros((n_c, n_bb, nbins))
        b_bb = np.zeros((n_c, n_bb))
        for c, (i, j) in enumerate(pairs):
            if i == j:
                d_noise = ell_norm * sigma_e[i] ** 2 / n_eff[i]
                noise_ee[c, :, i] = windows_ee[c] @ d_noise
                noise_bb[c, :, i] = windows_bb[c] @ d_noise
            x = ell_norm * sigma_e[i] * sigma_e[j] / np.sqrt(n_eff[i] * n_eff[j])
            b_bb[c] = windows_bb[c] @ (amp * x**gamma)
        noise = np.concatenate([noise_ee.reshape(-1, nbins), noise_bb.reshape(-1, nbins)])[used]
        b_modes = np.concatenate([np.zeros(n_c * n_ee), b_bb.ravel()])[used]

        ells = np.logspace(np.log10(ells_sum[0]), np.log10(ells_sum[-1]), n_ells)
        return cls(data, covariance, redshifts, pz, ells, ells_sum, windows_ee, windows_bb, noise, b_modes, used)

    @property
    def n_ee(self) -> int:
        """Number of EE band powers used."""
        return int(np.sum(self.used[: self.windows_ee.shape[0] * self.windows_ee.shape[1]]))

    def band_powers_ee(self, physics: np.ndarray) -> np.ndarray:
        r"""The EE band powers used (24), from CLASS: the expensive part.

        Args:
            physics: $\omega_\mathrm{cdm}$, $\omega_b$, $\ln(10^{10}A_s)$, $n_s$, $h$,
                $A_\mathrm{bary}$, $\sum m_\nu$ (eV) and $A_\mathrm{IA}$.
        """
        omega_cdm, omega_b, ln_as, n_s, h, a_bary, m_nu, a_ia = (float(v) for v in physics)
        cosmo = Class()
        cosmo.set({"omega_cdm": omega_cdm, "omega_b": omega_b, "ln10^{10}A_s": ln_as, "n_s": n_s, "h": h,
                   "z_max_pk": float(self.redshifts.max()), "output": "mPk", "non_linear": "halofit",
                   "P_k_max_h/Mpc": k_max, **neutrinos, "m_ncdm": m_nu / neutrinos["deg_ncdm"]})  # fmt: skip
        try:
            cosmo.compute()
            z = self.redshifts
            omega_m, small_h = cosmo.Omega_m(), cosmo.h()
            growth = np.array([cosmo.scale_independent_growth_factor(zi) for zi in z])
            growth /= cosmo.scale_independent_growth_factor(0.0)
            r, dzdr = cosmo.z_of_r(z)
            k = (self.ells[:, None] + 0.5) / np.where(r > 0, r, np.inf)[None, :]  # 1/Mpc, (ells, z)
            inside = (k <= k_max * small_h) & (r[None, :] > 0)
            pk = np.zeros_like(k)
            for iz in range(1, len(z)):
                ks = k[inside[:, iz], iz]
                if len(ks):
                    pk[inside[:, iz], iz] = cosmo.get_pk_all(ks, z[iz], nonlinear=True) * baryon_feedback(
                        ks / small_h, z[iz], a_bary
                    )
        finally:
            cosmo.struct_cleanup()
            cosmo.empty()

        pr = self.pz * dzdr[:, None]  # n(r), normalised in z
        nz = len(z)
        g = np.zeros_like(pr)  # lensing efficiency
        for nr in range(1, nz - 1):
            fun = pr[nr:] * ((r[nr:] - r[nr]) / r[nr:])[:, None]
            g[nr] = np.sum(0.5 * (fun[1:] + fun[:-1]) * np.diff(r[nr:])[:, None], axis=0)
            g[nr] *= 2.0 * r[nr] * (1.0 + z[nr])
        factor_ia = -a_ia * 5e-14 / small_h**2 * critical_density(small_h) * omega_m / growth  # NLA, (1+z)^0

        dr = np.diff(r)
        pairs = [(i, j) for i in range(len(zbin_edges)) for j in range(i + 1)]
        ell_norm = self.ells_sum * (self.ells_sum + 1) / (2.0 * np.pi)
        out = []
        for c, (i, j) in enumerate(pairs):
            inv_r2 = np.zeros_like(r)
            inv_r2[1:] = 1.0 / r[1:] ** 2
            gg = g[:, i] * g[:, j] * inv_r2
            ii = pr[:, i] * pr[:, j] * factor_ia**2 * inv_r2
            gi = (g[:, i] * pr[:, j] + g[:, j] * pr[:, i]) * factor_ia * inv_r2
            total = np.zeros(len(self.windows_ee[c]))
            for kernel, scale in ((gg, 9.0 / 16.0 * omega_m**2 * (small_h / 2997.9) ** 4),
                                  (gi, 3.0 / 4.0 * omega_m * (small_h / 2997.9) ** 2), (ii, 1.0)):  # fmt: skip
                integrand = kernel[None, :] * pk  # zero at r = 0
                cl = scale * np.sum(0.5 * (integrand[:, 1:] + integrand[:, :-1]) * dr[None, :], axis=1)
                d_l = ell_norm * interpolate.splev(self.ells_sum, interpolate.splrep(self.ells, cl))
                total += self.windows_ee[c] @ d_l
            out.append(total)
        ee = np.ravel(out)
        return ee[self.used[: len(ee)]]

    def sigma8_omega_m(self, physics: np.ndarray) -> np.ndarray:
        r"""$\sigma_8$ and $\Omega_m$ from CLASS, for the first seven parameters (to get $S_8$)."""
        omega_cdm, omega_b, ln_as, n_s, h, _, m_nu = (float(v) for v in physics[:7])
        cosmo = Class()
        cosmo.set({"omega_cdm": omega_cdm, "omega_b": omega_b, "ln10^{10}A_s": ln_as, "n_s": n_s, "h": h,
                   "output": "mPk", **neutrinos, "m_ncdm": m_nu / neutrinos["deg_ncdm"]})  # fmt: skip
        try:
            cosmo.compute()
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
