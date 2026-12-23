"""Settings of the Gaussian Processes, of the sampler and of the evidence.

Each group is a frozen dataclass, so a setting is changed by making a new object,
for example ``GPSettings(restarts=10)``. ``from_dict`` builds one from a dictionary,
such as a section of a YAML file, and refuses names it does not know.
"""

from dataclasses import asdict, dataclass, fields


@dataclass(frozen=True)
class GPSettings:
    r"""How a Gaussian Process is trained.

    The kernel is a squared exponential with one length scale per input,
    $k(\mathbf{x}, \mathbf{x}') = \sigma_f^2 \exp[-\tfrac{1}{2} \sum_i (x_i - x'_i)^2 / \ell_i^2]$,
    on inputs whitened with the covariance of the training points. The output is
    transformed, a polynomial mean function is fitted to it, and the GP models the
    rest, standardised. The hyperparameters $\ln \sigma_f$ and $\ln \ell_i$ maximise
    the marginal likelihood, from ``restarts`` random starts inside ``bounds``.

    Attributes:
        transform: ``"none"`` for outputs of either sign, such as MOPED coefficients;
            ``"log"`` for positive outputs over orders of magnitude, such as band powers;
            ``"arcsinh"`` for a logarithm that keeps the sign.
        mean: The mean function, a polynomial in the whitened inputs: ``"constant"``,
            ``"linear"`` or ``"quadratic"``. The GP models what it leaves, which is
            smaller and smoother, and extrapolates along it.
        restarts: Number of random starting points of the optimiser.
        bounds: Smallest and largest value of each log-hyperparameter.
        log_noise: Logarithm of the standard deviation of the noise, a jitter on the
            standardised outputs that keeps the matrix well conditioned; not in the
            predictions. It also smooths: keep it small for a deterministic model, whose
            emulator must be accurate to much less than the noise of the data.
        max_iterations: Largest number of iterations of each optimisation.
        seed: Seed of the starting points.
    """

    restarts: int = 5
    bounds: tuple[float, float] = (-3.0, 5.0)
    log_noise: float = -10.0
    transform: str = "none"
    mean: str = "constant"
    max_iterations: int = 1000
    seed: int = 0

    def __post_init__(self):
        if self.transform not in ("none", "log", "arcsinh"):
            raise ValueError(f"unknown transform {self.transform!r}: use 'none', 'log' or 'arcsinh'")
        if self.mean not in ("constant", "linear", "quadratic"):
            raise ValueError(f"unknown mean {self.mean!r}: use 'constant', 'linear' or 'quadratic'")

    def to_dict(self) -> dict:
        """Settings as a dictionary of plain values."""
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict) -> "GPSettings":
        """Settings from a dictionary, with defaults for the names left out."""
        return _from_dict(cls, values, tuples=("bounds",))


@dataclass(frozen=True)
class SamplerSettings:
    """Settings of emcee.

    Attributes:
        steps: Number of steps of each walker.
        walkers: Number of walkers. ``None`` means four per parameter.
        burn_in: Fraction of the steps dropped at the start of each walker.
        spread: Size of the ball the walkers start in, relative to each parameter's
            scale (its standard deviation for a normal prior, its width for a uniform one).
        seed: Seed of the starting points and of emcee.
        progress_lines: How many times to log the progress (step, acceptance, time
            left) during a run; 0 for none.
        save_every: Number of steps between checkpoints, when `sample` is given a
            checkpoint file; 0 for none. A run that stops can then be resumed.
        moves: The moves of emcee: ``"stretch"``, its default (Goodman and Weare 2010), or
            ``"de"``, differential evolution (80%) with its snooker update (20%; ter Braak
            and Vrugt 2008), which mixes several times faster along curved degeneracies.
    """

    steps: int = 5000
    walkers: int | None = None
    burn_in: float = 0.3
    spread: float = 1e-3
    seed: int = 0
    progress_lines: int = 10
    save_every: int = 0
    moves: str = "stretch"

    def __post_init__(self):
        if self.moves not in ("stretch", "de"):
            raise ValueError(f"unknown moves {self.moves!r}: use 'stretch' or 'de'")

    def to_dict(self) -> dict:
        """Settings as a dictionary of plain values."""
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict) -> "SamplerSettings":
        """Settings from a dictionary, with defaults for the names left out."""
        return _from_dict(cls, values)


def _from_dict(cls, values: dict, tuples: tuple[str, ...] = ()):
    known = {f.name for f in fields(cls)}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"unknown settings for {cls.__name__}: {sorted(unknown)}")
    values = {k: tuple(v) if k in tuples else v for k, v in values.items()}
    return cls(**values)
