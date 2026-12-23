"""Logging of emumoped, and the rich console and tables of its scripts.

Every module logs through ``logging.getLogger(__name__)``, under the logger "emumoped".
Nothing is shown until you ask for it, as for any library:

    import emumoped
    emumoped.enable_logging()                    # the messages of emumoped, formatted by rich
    emumoped.enable_logging("DEBUG")             # also which files are read and written
    emumoped.enable_logging(everything=True)     # the messages of every library (scripts)
    emumoped.enable_logging(file="logs/run.log") # and a copy in a file, tables included

``console`` and ``table`` print summaries in the same style.
"""

import logging
import warnings
from pathlib import Path

from rich.console import Console
from rich.logging import RichHandler
from rich.table import Table
from rich.text import Text


class _Console(Console):
    """A rich console that also prints, without colours, to the log file if there is one."""

    copy: Console | None = None

    def print(self, *objects, **kwargs) -> None:
        super().print(*objects, **kwargs)
        if self.copy is not None:
            self.copy.print(*objects, **kwargs)


class _PlainFormatter(logging.Formatter):
    """Time, level, logger and message, with the rich markup of the message removed."""

    def format(self, record: logging.LogRecord) -> str:
        record = logging.makeLogRecord(record.__dict__)
        record.msg = Text.from_markup(record.getMessage()).plain
        record.args = None
        return super().format(record)


logger = logging.getLogger("emumoped")
logger.addHandler(logging.NullHandler())
console = _Console()


def _handler() -> RichHandler:
    handler = RichHandler(console=Console(), markup=True, rich_tracebacks=True, show_path=False, log_time_format="[%X]")
    handler.setFormatter(logging.Formatter("%(message)s"))
    return handler


def enable_logging(
    level: int | str = logging.INFO, everything: bool = False, file: str | Path | None = None
) -> logging.Logger:
    """Show log messages, formatted by rich. Calling it again only changes the level.

    Args:
        level: Lowest level shown, such as ``"INFO"`` or ``"DEBUG"``.
        everything: Show the messages of every library (on the root logger), as the
            scripts of examples/ do, rather than those of emumoped only. JAX then only shows
            warnings, not the backends it does not find.
        file: Also write the messages, and what ``console`` prints, to this file (its folder
            is made if needed). The scripts write to ``logs/``.

    Returns:
        The logger of emumoped.

    Example:
        ```python
        emumoped.enable_logging()
        emumoped.Emulator.fit(points, coefficients)
        # INFO  training 6 Gaussian Processes on 300 points in 2 dimensions
        ```
    """
    target = logging.getLogger() if everything else logger
    if not any(isinstance(h, RichHandler) for h in target.handlers):
        target.addHandler(_handler())
    if file is not None:
        path = Path(file)
        path.parent.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(path, encoding="utf-8")
        handler.setFormatter(_PlainFormatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s", "%Y-%m-%d %H:%M:%S"))
        target.addHandler(handler)
        console.copy = Console(file=handler.stream, width=120, no_color=True, highlight=False)
    target.setLevel(level)
    logger.setLevel(level)
    logger.propagate = everything  # shown once
    if everything:
        for noisy in ("jax", "jax._src.xla_bridge", "absl"):
            logging.getLogger(noisy).setLevel(logging.WARNING)
        warnings.filterwarnings("ignore", category=SyntaxWarning, module="jax_cosmo")
        warnings.filterwarnings("ignore", message="pkg_resources is deprecated")
    return logger


def table(title: str, columns: list[str], rows: list[list]) -> Table:
    """A rich table: the first column left-aligned, the others right-aligned.

    Args:
        title: Title above the table.
        columns: Headers.
        rows: The rows; values are converted to text, and may hold rich markup.

    Returns:
        The table, to give to ``console.print``.
    """
    t = Table(title=title, title_justify="left", header_style="bold", box=None, pad_edge=False)
    for i, c in enumerate(columns):
        t.add_column(c, justify="left" if i == 0 else "right", no_wrap=True)
    for row in rows:
        t.add_row(*[str(v) for v in row])
    return t


def duration(seconds: float) -> str:
    """A duration such as ``42 s``, ``12 min`` or ``2.5 h``."""
    if seconds < 90:
        return f"{seconds:.0f} s"
    if seconds < 5400:
        return f"{seconds / 60:.0f} min"
    return f"{seconds / 3600:.1f} h"
