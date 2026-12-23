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
    sampler: SamplerSettings = SamplerSettings(steps=5000, walkers=24)
    simulator_steps: int = 3000
    step: float = 1e-5


@dataclass(frozen=True)
class KiDS:
    r"""The KiDS-450 band powers, as in Mootoovaloo et al. (2020).

    Eight parameters set the EE band powers through CLASS, the expensive part that is
    emulated; the three noise amplitudes enter linearly and are compressed exactly. The
    priors are those of the paper.

    Attributes:
        names: The parameters, in order.
        prior: The prior of each parameter.
        emulated: How many of the first parameters the emulator takes.
        start: Where the search for the best fit starts, the fiducial point of MOPED.
        training_points: Number of runs of CLASS to train on.
        test_points: Number of other runs to check the emulator on.
        gp: How each Gaussian Process is trained; the mean function is chosen among
            ``means`` by the error on the test points.
        means: The mean functions to try.
        sampler: Settings of emcee for the emulator.
        simulator_steps: Steps of emcee with the exact model (CLASS at every step).
        processes: Number of processes that run CLASS in parallel.
        step: Step of the finite differences of MOPED, relative to each prior width.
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
    emulated: int = 8
    start: tuple[float, ...] = (0.12, 0.0223, 3.0, 0.965, 0.70, 1.0, 0.10, 1.0, 0.0, 0.0, 0.0)
    training_points: int = 1000
    test_points: int = 200
    gp: GPSettings = GPSettings(restarts=3)
    means: tuple[str, ...] = ("constant", "linear", "quadratic")
    sampler: SamplerSettings = SamplerSettings(steps=10000, walkers=44)
    simulator_steps: int = 3000
    processes: int = 20
    step: float = 1e-3


@dataclass(frozen=True)
class Config:
    """The settings of the examples."""

    paths: Paths = Paths()
    jla: JLA = JLA()
    kids: KiDS = KiDS()


config = Config()
