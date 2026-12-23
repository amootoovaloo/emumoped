"""Write the API pages of the documentation (docs/api/) from the docstrings.

    uv run python -m tools.make_api

The docstrings (Google style, with LaTeX between dollars) are read with griffe, the
parser of mkdocstrings and quartodoc, and written as Quarto pages: a signature card,
the description, Note and Example sections as callouts, and one heading per attribute
and method, with a badge (class, func, attr, prop, meth) that the table of contents
on the right shows too. Parameters are a list, not a table.
"""

import logging
import re
import shutil
import sys
from dataclasses import dataclass

import griffe

from emumoped.logs import enable_logging
from examples.config import config

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Section:
    """A group of the API, with the objects it documents (paths relative to emumoped)."""

    title: str
    description: str
    objects: tuple[str, ...]


sections = (
    Section("Compression", "MOPED: one number per parameter, with no loss of information at the fiducial point.",
            ("Compression", "moped_vectors")),
    Section("Emulators", "Gaussian Processes in JAX, one per output, trained on a Latin hypercube.",
            ("latin_hypercube", "fit_gp", "GP", "Emulator")),
    Section("Inference", "The likelihood of compressed data, with or without the uncertainty of the emulator, "
            "and sampling it.",
            ("Prior", "Posterior", "log_likelihood", "sample", "Chain")),
    Section("Checks", "Whether the chains have converged, and the emulator against the exact model.",
            ("gelman_rubin", "autocorrelation_time", "importance_sample", "WeightedSamples", "effective_sample_size",
             "read_samples")),
    Section("Evidence", "The Bayesian evidence from the samples of a posterior (MCEvidence).",
            ("log_evidence", "Evidence")),
    Section("Settings", "How the Gaussian Processes are trained and the posterior sampled.",
            ("GPSettings", "SamplerSettings")),
)  # fmt: skip

callouts = {
    "note": ("callout-note", "Note"),
    "example": ("callout-tip", "Example"),
    "examples": ("callout-tip", "Example"),
    "warning": ("callout-warning", "Warning"),
    "tip": ("callout-tip", "Tip"),
}


@dataclass(frozen=True)
class Raised:
    """An exception of a Raises section, shown like a parameter without a name."""

    annotation: object
    description: str
    name: str = ""


def slug(path: str) -> str:
    """File name of the page of an object."""
    return path.replace(".", "-")


def text(s: str) -> str:
    """Docstring text as Markdown: ``code`` becomes `code`, outside fenced code blocks."""
    parts = re.split(r"(```.*?```)", s or "", flags=re.S)
    return "".join(p if p.startswith("```") else re.sub(r"``([^`]+)``", r"`\1`", p) for p in parts).strip()


def annotation(a) -> str:
    """An annotation as text, without the module prefixes of numpy."""
    return "" if a is None else str(a).replace("numpy.typing.", "").replace("numpy.", "np.")


def kind_of(obj) -> str:
    """Badge of an object."""
    if "property" in getattr(obj, "labels", set()):
        return "prop"
    if obj.is_class:
        return "class"
    if obj.is_function:
        if "property" in obj.labels:
            return "prop"
        if "classmethod" in obj.labels or "staticmethod" in obj.labels:
            return "meth"
        return "meth" if obj.parent is not None and obj.parent.is_class else "func"
    return "attr"


def badge(kind: str) -> str:
    """HTML of a badge."""
    return f'<span class="em-kind em-{kind}">{kind}</span>'


def signature(obj, name: str) -> str:
    """A signature in a Python code block, one parameter per line when long."""
    params = []
    for p in obj.parameters:
        if p.name in ("self", "cls"):
            continue
        s = p.name
        if p.annotation is not None:
            s += f": {annotation(p.annotation)}"
        if p.default is not None:
            s += f" = {p.default}"
        params.append(s)
    ret = f" -> {annotation(obj.returns)}" if obj.is_function and obj.returns is not None else ""
    one = f"{name}({', '.join(params)}){ret}"
    body = one if len(one) <= 88 else f"{name}(\n" + "".join(f"    {p},\n" for p in params) + f"){ret}"
    return f"```python\n{body}\n```\n"


def params_block(items, title: str, defaults: dict | None = None) -> str:
    """A list of parameters, attributes or returned values, without a table."""
    out = [f"\n::: {{.em-params}}\n[{title}]{{.em-params-title}}\n"]
    for item in items:
        name = getattr(item, "name", "") or ""
        typ = annotation(getattr(item, "annotation", None))
        default = (defaults or {}).get(name)
        head = []
        if name:
            head.append(f"[`{name}`]{{.em-pname}}")
        if typ:
            head.append(f"[`{typ}`]{{.em-ptype}}")
        if default not in (None, ""):
            head.append(f"[`= {default}`]{{.em-pdefault}}")
        out.append("::: {.em-param}\n" + " ".join(head) + "\n\n" + text(item.description) + "\n:::\n")
    out.append(":::\n")
    return "\n".join(out)


def docstring(obj, skip_attributes: bool = False) -> str:
    """The sections of a docstring, in order."""
    if obj.docstring is None:
        return ""
    defaults = {p.name: p.default for p in getattr(obj, "parameters", []) if p.default is not None}
    out = []
    for s in obj.docstring.parse("google"):
        kind = s.kind.value
        if kind == "text":
            out.append(text(s.value) + "\n")
        elif kind == "parameters":
            out.append(params_block(s.value, "Parameters", defaults))
        elif kind == "returns":
            out.append(params_block(s.value, "Returns"))
        elif kind == "raises":
            raised = [Raised(r.annotation, r.description) for r in s.value]
            out.append(params_block(raised, "Raises"))
        elif kind == "attributes" and not skip_attributes:
            out.append(params_block(s.value, "Attributes"))
        elif kind == "admonition":
            cls, title = callouts.get(s.value.annotation.lower(), ("callout-note", s.value.annotation.title()))
            out.append(f'\n::: {{.{cls} title="{title}"}}\n{text(s.value.description)}\n:::\n')
        elif kind == "examples":
            body = "\n".join(text(v) if k.value == "text" else f"```python\n{v}\n```" for k, v in s.value)
            out.append(f'\n::: {{.callout-tip title="Example"}}\n{body}\n:::\n')
    return "\n".join(out)


def member_section(member, owner: str) -> str:
    """One attribute, property or method of a class, under its own heading."""
    kind = kind_of(member)
    out = [f"\n### {badge(kind)} {member.name} {{#{member.name}}}\n"]
    if kind in ("meth", "func"):
        out.append(signature(member, member.name))
    out.append(docstring(member))
    return "\n".join(out)


def page(obj, path: str) -> str:
    """The page of one object."""
    kind = kind_of(obj)
    title = obj.name
    out = [f'---\ntitle: "{title}"\npagetitle: "{title} · emumoped"\ntoc-title: "On this page"\n---\n',
           f'[{badge(kind)}]{{.em-title-kind}} [`emumoped.{path}`]{{.em-path}}\n']  # fmt: skip
    if obj.is_class:
        out.append(signature(obj, obj.name))
        out.append(docstring(obj, skip_attributes=True))
        attributes = [
            s.value for s in (obj.docstring.parse("google") if obj.docstring else []) if s.kind.value == "attributes"
        ]
        for attrs in attributes:
            for a in attrs:
                out.append(f"\n### {badge('attr')} {a.name} {{#{a.name}}}\n")
                typ = annotation(a.annotation)
                if typ:
                    out.append(f"[`{typ}`]{{.em-ptype}}\n")
                out.append(text(a.description) + "\n")
        for name, member in obj.members.items():
            if name.startswith("_") or member.is_alias or member.docstring is None:
                continue
            if member.is_function or "property" in getattr(member, "labels", set()):
                out.append(member_section(member, obj.name))
    else:
        out.append(signature(obj, obj.name))
        out.append(docstring(obj))
    return "\n".join(out)


def index() -> str:
    """The landing page of the API: a filter, then one line per object, grouped in sections."""
    out = ['---\ntitle: "API"\ntoc: false\n---\n',
           "Everything a user calls, grouped by what it is for. Each page is made from the docstrings.\n",
           '```{=html}\n<label class="em-filter"><input type="search" '
           'placeholder="Filter: a name or a word, e.g. sample, gradient, prior" aria-label="Filter the API">'
           '<span class="em-count"></span></label>\n```\n']  # fmt: skip
    for section in sections:
        out.append(f"::: {{.em-api-group}}\n## {section.title}\n\n{section.description}\n\n::: {{.em-api-list}}\n")
        for path in section.objects:
            obj = package[path]
            summary = text(obj.docstring.value.split("\n\n")[0]) if obj.docstring else ""
            kind = kind_of(obj.final_target if obj.is_alias else obj)
            out.append(f"[[{kind}]{{.em-kind .em-{kind}}}[{obj.name}]{{.em-card-name}}[{summary}]{{.em-card-text}}]"
                       f"({slug(path)}.qmd)\n")  # fmt: skip
        out.append(":::\n:::\n")
    return "\n".join(out)


def main() -> int:
    """Write every page and the landing page."""
    enable_logging(everything=True, file=config.paths.log_file("tools.make_api"))
    global package
    package = griffe.load("emumoped", docstring_parser="google")
    folder = config.paths.root / "docs" / "api"
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    (folder / "_metadata.yml").write_text("body-classes: em-api\n")
    count = 0
    for section in sections:
        for path in section.objects:
            obj = package[path]
            if obj.is_alias:
                obj = obj.final_target
            (folder / f"{slug(path)}.qmd").write_text(page(obj, path))
            count += 1
    (folder / "index.qmd").write_text(index())
    sidebar = [
        "website:",
        "  sidebar:",
        "    - id: api",
        "      title: API",
        "      contents:",
    ]
    for section in sections:
        sidebar += [f"        - section: {section.title}", "          contents:"]
        sidebar += [
            f"            - text: {package[p].name}\n              href: api/{slug(p)}.qmd" for p in section.objects
        ]
    (folder / "_sidebar.yml").write_text("\n".join(sidebar) + "\n")
    log.info("wrote %d pages to %s", count, folder)
    return 0


package = None

if __name__ == "__main__":
    sys.exit(main())
