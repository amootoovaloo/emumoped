"""All the settings of the examples, in one place.

Each group is a frozen dataclass, and ``config`` holds one of each:

    from examples.config import config

    config.paths.jla_data          the JLA data, in git
    config.jla.training_points     how many times the expensive model is run
    config.jla.gp                  how the Gaussian Processes are trained

A run changes a setting by making a new object, for example
``dataclasses.replace(config.jla.sampler, steps=2000)``. The settings of the package
itself (GPSettings, SamplerSettings) are in emumoped/config.py.
"""

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from emumoped.config import GPSettings, SamplerSettings

_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Paths:
    """Where the data and the outputs are.

    Attributes:
        root: The repository.
    """

    root: Path = _ROOT

    @property
    def jla_data(self) -> Path:
        """The JLA light curves, covariance and best fit (in git)."""
        return self.root / "examples" / "jla" / "data"

    @property
    def jla_runs(self) -> Path:
        """The compression, training set, emulator and chains of JLA (not in git)."""
        return self.root / "examples" / "jla" / "runs"

    @property
    def kids_data(self) -> Path:
        """The KiDS-450 band powers, covariance, windows and n(z) (in git)."""
        return self.root / "examples" / "kids450" / "data"

    @property
    def kids_runs(self) -> Path:
        """The compression, training set, emulator and chains of KiDS-450 (not in git)."""
        return self.root / "examples" / "kids450" / "runs"

    @property
    def logs(self) -> Path:
        """The log files of the scripts (not in git)."""
        return self.root / "logs"

    def log_file(self, script: str) -> Path:
        """A new log file for a run of a script, such as ``logs/jla.emulate_20261223-091500.log``."""
        return self.logs / f"{script}_{datetime.now():%Y%m%d-%H%M%S}.log"


@dataclass(frozen=True)
class JLA:
    r"""The JLA supernovae, as in Mootoovaloo et al. (2020) and JLApp.

    The apparent magnitude of supernova $i$ is
    $m_i = 5\log_{10}[d_L(z_i; \Omega_m, w_0)/10\,\mathrm{pc}] + M + \Delta_M\,[M_* \geq 10^{10} M_\odot]
    - \alpha x_{1,i} + \beta c_i$. The distance, an integral per supernova, is the expensive
    part and is emulated; the light-curve terms are linear in their parameters and
    compressed exactly.

    Attributes:
        names: The parameters, in order.
        prior: The prior of each parameter.
        emulated: How many of the first parameters the emulator takes (the cosmology).
        bounds: The box of the training points of the emulator.
        training_points: Number of runs of the expensive model to train on.
        test_points: Number of other runs to check the emulator on.
        gp: How each Gaussian Process is trained; the mean function is chosen among
            ``means`` by the error on the test points.
        means: The mean functions to try.
        sampler: Settings of emcee for the emulator.
        simulator_steps: Steps of emcee with the exact model, which is much slower.
        step: Step of the finite differences of MOPED, for each parameter.
        best_fit_evaluations: Largest number of evaluations of the search for the best fit.
        best_fit_tolerance: Tolerance of that search, on the parameters and on the log-posterior.
        hubble: $H_0$ in km/s/Mpc; its value is absorbed by $M$.
        evidence_thin: Every how many samples MCEvidence uses.
    """

    names: tuple[str, ...] = ("omega_m", "w0", "M", "delta_M", "alpha", "beta")
    prior: dict = field(
        default_factory=lambda: {
            "omega_m": ("uniform", 0.001, 0.6),
            "w0": ("uniform", -1.5, 0.0),
            "M": ("normal", -19.0, 1.0),
            "delta_M": ("normal", 0.0, 1.0),
            "alpha": ("normal", 0.1, 1.0),
            "beta": ("normal", 2.5, 1.0),
        }
    )
    emulated: int = 2
    bounds: tuple[tuple[float, float], ...] = ((0.001, 0.6), (-1.5, 0.0))
    training_points: int = 300
    test_points: int = 100
    gp: GPSettings = GPSettings(restarts=5)
    means: tuple[str, ...] = ("constant", "linear", "quadratic")
    # the autocorrelation time is about 110 steps: 32000 steps with 10% burn-in give R-hat below 1.01
    sampler: SamplerSettings = SamplerSettings(steps=32000, walkers=24, burn_in=0.1, save_every=1000)
    simulator_steps: int = 32000
    step: float = 1e-5
    best_fit_evaluations: int = 4000
    best_fit_tolerance: float = 1e-8
    hubble: float = 70.0
    evidence_thin: int = 10


@dataclass(frozen=True)
class KiDSTheory:
    r"""How the KiDS-450 band powers are computed, as in the likelihood of the paper.

    Attributes:
        redshift_bins: Edges of the three tomographic bins.
        bands_ee: Which of the 7 EE bands of each pair of bins are used.
        bands_bb: Which of the 6 BB bands of each pair of bins are used.
        n_redshifts: Number of redshifts of the line-of-sight integrals.
        n_multipoles: Number of multipoles where the spectra are computed, then splined.
        k_max: Largest wavenumber of the power spectrum, in h/Mpc.
        class_settings: Settings of CLASS besides the parameters: halofit, and a larger
            ``nonlinear_min_k_max`` (20 by default), without which CLASS cannot compute the
            non-linear correction at a few extreme points of the prior (low
            $\omega_\mathrm{cdm}$, heavy neutrinos); it changes the band powers elsewhere by
            less than $2\times10^{-4}$ of their error bars.
        neutrinos: Three degenerate massive neutrinos, as in the paper.
        baryon_feedback: The coefficients of the AGN model of Harnois-Déraps et al.
            (2015, table 2), each a constant, a term in $a$ and a term in $a^2$.
        ia_constant: $C_1$ of the intrinsic alignments, in $h^{-2} M_\odot^{-1}\,\mathrm{Mpc}^3$.
        ia_pivot: The pivot redshift of the intrinsic alignments.
        ia_exponent: Their power of $(1 + z)/(1 + z_\mathrm{pivot})$.
    """

    redshift_bins: tuple[tuple[float, float], ...] = ((0.10, 0.30), (0.30, 0.60), (0.60, 0.90))
    bands_ee: tuple[int, ...] = (0, 1, 1, 1, 1, 0, 0)
    bands_bb: tuple[int, ...] = (1, 1, 1, 1, 0, 0)
    n_redshifts: int = 72
    n_multipoles: int = 39
    k_max: float = 50.0
    class_settings: dict = field(
        default_factory=lambda: {"output": "mPk", "non_linear": "halofit", "nonlinear_min_k_max": 100.0}
    )
    neutrinos: dict = field(default_factory=lambda: {"N_ncdm": 1, "deg_ncdm": 3.0, "T_ncdm": 0.71611, "N_ur": 0.00641})
    baryon_feedback: dict = field(
        default_factory=lambda: {
            "A": (0.15000, 0.30800, -0.11900),
            "B": (1.2200, -0.6600, 0.1300),
            "C": (1.3800, -0.7600, 0.6000),
            "D": (0.001300, -0.002950, 0.002110),
            "E": (3.5700, 1.8400, -2.0600),
        }
    )
    ia_constant: float = 5e-14
    ia_pivot: float = 0.3
    ia_exponent: float = 0.0


@dataclass(frozen=True)
class KiDS:
    r"""The KiDS-450 band powers, as in Mootoovaloo et al. (2020).

    Seven parameters set the EE band powers through CLASS: the expensive part, emulated.
    The intrinsic alignments scale exactly as $A_\mathrm{IA}$ and $A_\mathrm{IA}^2$, so the
    emulator gives the three terms of the band powers (shear-shear, shear-alignment and
    alignment-alignment, in log, as each has one sign), and $A_\mathrm{IA}$ and the three noise
    amplitudes are applied exactly. The priors are those of the paper.

    Attributes:
        names: The parameters, in order.
        prior: The prior of each parameter.
        emulated: How many of the first parameters the emulator takes (the next one is $A_\mathrm{IA}$).
        start: Where the search for the best fit starts, the fiducial point of MOPED.
        training_points: Number of runs of CLASS to train on, over the emulated parameters.
        test_points: Number of other runs to check the emulator on, over these and $A_\mathrm{IA}$.
        near_fraction: The fraction of the test points closest to the data, where the error
            of the emulator is judged.
        gp: How each Gaussian Process is trained; the mean function is chosen among
            ``means`` by the error on the test points.
        means: The mean functions to try.
        sampler: Settings of emcee for the emulator.
        chains: The chains of the emulator that examples.kids450.sample runs by default:
            its mean; add ``"emulator_marginal"`` to marginalise its uncertainty as well
            (about 80 min more; its error is a few percent of the noise here).
        importance_chain: The chain that CLASS reweights to check the emulator.
        importance_samples: How many samples of that chain CLASS reweights
            (examples.kids450.importance).
        fiducial_sampler: Settings of emcee for the posterior of the 48 band powers with
            the emulator, whose median is the fiducial point of MOPED.
        processes: Number of processes that run CLASS in parallel. emcee moves half of the
            walkers at a time, so half of the walkers (22) runs CLASS once in each process;
            with fewer processes, the last points of each half-step wait for a second round.
        threads: Number of threads of each of these processes; processes × threads should
            not exceed the number of cores.
        step: Step of the finite differences of MOPED, relative to each prior width.
        best_fit_step: Step of the finite differences of the search for the best fit,
            relative to each prior width.
        s8_samples: How many samples of each chain, evenly spaced, CLASS gives $\sigma_8$ for.
        evidence_samples: How many samples of each chain, evenly spaced, MCEvidence uses.
        triangle: The parameters of the triangle plot.
        theory: How the band powers are computed.
    """

    names: tuple[str, ...] = ("omega_cdm", "omega_b", "ln_As", "n_s", "h", "A_bary", "m_nu", "A_IA",
                              "A_n1", "A_n2", "A_n3")  # fmt: skip
    prior: dict = field(
        default_factory=lambda: {
            "omega_cdm": ("uniform", 0.010, 0.400),
            "omega_b": ("uniform", 0.019, 0.026),
            "ln_As": ("uniform", 1.700, 5.000),
            "n_s": ("uniform", 0.700, 1.300),
            "h": ("uniform", 0.640, 0.820),
            "A_bary": ("uniform", 0.0, 2.0),
            "m_nu": ("uniform", 0.06, 1.00),
            "A_IA": ("uniform", -6.0, 6.0),
            "A_n1": ("uniform", -0.10, 0.10),
            "A_n2": ("uniform", -0.10, 0.10),
            "A_n3": ("uniform", -0.10, 0.10),
        }
    )
    emulated: int = 7
    start: tuple[float, ...] = (0.12, 0.0223, 3.0, 0.965, 0.70, 1.0, 0.10, 1.0, 0.0, 0.0, 0.0)
    training_points: int = 1000
    test_points: int = 200
    near_fraction: float = 0.2
    gp: GPSettings = GPSettings(restarts=2, transform="log")
    means: tuple[str, ...] = ("linear", "quadratic")
    # with the moves of differential evolution, the autocorrelation time is about 260 steps (about 940
    # with the stretch move, along the banana of omega_cdm and A_s): 70000 steps give R-hat near 1.008
    sampler: SamplerSettings = SamplerSettings(steps=70000, walkers=44, burn_in=0.1, save_every=1000, moves="de")
    chains: tuple[str, ...] = ("emulator_mean",)
    importance_chain: str = "emulator_mean"
    importance_samples: int = 5000
    fiducial_sampler: SamplerSettings = SamplerSettings(steps=70000, walkers=44, burn_in=0.1, moves="de")
    processes: int = 22
    threads: int = 1
    step: float = 1e-3
    best_fit_step: float = 1e-4
    s8_samples: int = 5000
    evidence_samples: int = 20000
    triangle: tuple[str, ...] = ("omega_cdm", "ln_As", "h", "A_bary", "A_IA")
    theory: KiDSTheory = KiDSTheory()


@dataclass(frozen=True)
class Config:
    """The settings of the examples."""

    paths: Paths = Paths()
    jla: JLA = JLA()
    kids: KiDS = KiDS()


config = Config()
