"""Cluster script template helpers.

A SLURM profile's job script comes from one of three places, in this order:
template text stored in the profile, a template file it names, or a built-in.
Stored text uses ``{{name}}`` variables from :data:`TEMPLATE_VARIABLES` and is
rendered by :func:`render_template_text`. Files and built-ins use ``$name``
(:class:`string.Template`) and get the chosen partition and memory request
spliced in as ``#SBATCH`` lines; stored text never does, so a text template
says where they go with ``{{queue}}`` and ``{{mem_per_cpu}}``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
from math import ceil, isfinite
from pathlib import Path
import posixpath
import re
import shlex
from string import Template
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mufinder.domain.cluster import ClusterConfig


# Any leading-block ``#SBATCH`` line, any ``#SBATCH`` line that already
# carries a memory request (``--mem``, ``--mem-per-cpu``, ``--mem-per-gpu``),
# and any that already names a partition (``-p``, ``--partition``).
_SBATCH_LINE_RE = re.compile(r"^\s*#SBATCH\b")
_SBATCH_MEMORY_LINE_RE = re.compile(r"^\s*#SBATCH\b.*--mem", re.IGNORECASE)
_SBATCH_PARTITION_LINE_RE = re.compile(r"^\s*#SBATCH\b.*\s(?:-p|--partition\b)")

#: What a profile's template is called when it holds template text.
CUSTOM_TEMPLATE_LABEL = "Custom template"

_BUILTIN_TEMPLATE_TOKEN_SLURM = "builtin:slurm-basic"
_BUILTIN_TEMPLATE_TOKEN_SCARF = "builtin:scarf-slurm"
_BUILTIN_TEMPLATE_LABELS = {
    _BUILTIN_TEMPLATE_TOKEN_SLURM: "Built-in SLURM template",
    _BUILTIN_TEMPLATE_TOKEN_SCARF: "Built-in SCARF template",
}

_BUILTIN_TEMPLATES: dict[str, str] = {
    _BUILTIN_TEMPLATE_TOKEN_SLURM: """#!/bin/bash

#SBATCH -J $job_name
#SBATCH -n $num_processes
#SBATCH -N $num_nodes
#SBATCH --ntasks-per-node=$cores_per_node
#SBATCH -t $walltime

cd $working_directory

$castep_command
""",
    _BUILTIN_TEMPLATE_TOKEN_SCARF: """#!/bin/bash

#SBATCH -J $job_name
#SBATCH -n $num_processes
#SBATCH -p scarf
#SBATCH -t $walltime

module load CASTEP
cd $working_directory

srun -n $num_processes castep.mpi $seed_name
""",
}

#: The built-in templates written as template text, with the partition and
#: memory lines that are spliced into the ``$name`` built-ins placed where the
#: splice puts them. Each renders the script its built-in does.
_BUILTIN_TEMPLATE_TEXTS: dict[str, str] = {
    _BUILTIN_TEMPLATE_TOKEN_SLURM: """#!/bin/bash

#SBATCH -J {{job_name}}
#SBATCH -n {{num_processes}}
#SBATCH -N {{num_nodes}}
#SBATCH --ntasks-per-node={{cores_per_node}}
#SBATCH -t {{walltime}}
#SBATCH -p {{queue}}
#SBATCH --mem-per-cpu={{mem_per_cpu}}

cd {{working_directory}}

{{castep_command}}
""",
    _BUILTIN_TEMPLATE_TOKEN_SCARF: """#!/bin/bash

#SBATCH -J {{job_name}}
#SBATCH -n {{num_processes}}
#SBATCH -p scarf
#SBATCH -t {{walltime}}
#SBATCH --mem-per-cpu={{mem_per_cpu}}

module load CASTEP
cd {{working_directory}}

srun -n {{num_processes}} castep.mpi {{seed_name}}
""",
}


@dataclass(frozen=True, slots=True)
class TemplateVariable:
    """One ``{{name}}`` variable a job script template text can use.

    An ``optional`` variable may have no value for a submission; a line that
    uses it is then left out of the script.
    """

    name: str
    label: str
    description: str
    example: str
    optional: bool = False


#: Every variable a template text can use, in the order the user guide lists them.
TEMPLATE_VARIABLES: tuple[TemplateVariable, ...] = (
    TemplateVariable("job_name", "Job name", "The job's CASTEP seed name.", "Si_relax"),
    TemplateVariable("seed_name", "Seed name", "The CASTEP seed name.", "Si_relax"),
    TemplateVariable(
        "num_processes", "Processes", "The number of MPI processes for the job.", "64"
    ),
    TemplateVariable(
        "num_nodes",
        "Nodes",
        "The number of nodes, from the processes and the cores per node.",
        "2",
    ),
    TemplateVariable("cores_per_node", "Cores per node", "The queue's cores per node.", "32"),
    TemplateVariable("walltime", "Walltime", "The requested walltime.", "24:00:00"),
    TemplateVariable(
        "working_directory",
        "Working directory",
        "The job's directory on the cluster.",
        "/work/user/Si_relax",
    ),
    TemplateVariable(
        "castep_executable", "CASTEP executable", "The queue's CASTEP executable.", "castep.mpi"
    ),
    TemplateVariable(
        "castep_command",
        "CASTEP command",
        "The command that runs CASTEP on the job's processes.",
        "srun -n 64 castep.mpi Si_relax",
    ),
    TemplateVariable(
        "queue",
        "Queue",
        "The chosen partition. A line using it is left out when no queue is chosen.",
        "compute",
        optional=True,
    ),
    TemplateVariable(
        "mem_per_cpu",
        "Memory per CPU",
        "The memory request per CPU as SLURM writes it. A line using it is left out "
        "when no memory is requested.",
        "4G",
        optional=True,
    ),
)

_TEMPLATE_VARIABLES_BY_NAME = {variable.name: variable for variable in TEMPLATE_VARIABLES}
TEMPLATE_VARIABLE_NAMES = tuple(variable.name for variable in TEMPLATE_VARIABLES)

#: ``{{ name }}`` with optional spaces inside the braces. Anything between the
#: braces is captured, so an unknown or empty name can be reported.
_TEXT_VARIABLE_RE = re.compile(r"\{\{\s*([^{}\n]*?)\s*\}\}")
_RUNS_CASTEP_NAMES = frozenset({"castep_command", "seed_name"})
#: The variables ``$name`` file and built-in templates are filled with.
DOLLAR_TEMPLATE_VARIABLES = (
    "job_name",
    "num_processes",
    "num_nodes",
    "cores_per_node",
    "walltime",
    "working_directory",
    "seed_name",
    "castep_command",
)


def template_variable(name: str) -> TemplateVariable | None:
    """Return the catalogue entry called ``name``, or ``None``."""

    return _TEMPLATE_VARIABLES_BY_NAME.get(name)


@dataclass(frozen=True, slots=True)
class TemplateVariableUse:
    """One ``{{…}}`` in a template text.

    ``line`` counts from 1; ``start`` and ``end`` are the columns of the
    opening and just past the closing braces on that line. ``name`` is what
    the braces hold, which may not be a catalogue name.
    """

    name: str
    line: int
    start: int
    end: int

    @property
    def known(self) -> bool:
        return self.name in _TEMPLATE_VARIABLES_BY_NAME


@dataclass(frozen=True, slots=True)
class TemplateEdit:
    """A change to template text: replace columns ``start`` to ``end`` of ``line``.

    ``line`` counts from 1. ``start == end`` inserts ``text``; ``text`` may
    hold ``\\n`` to add lines.
    """

    line: int
    start: int
    end: int
    text: str


@dataclass(frozen=True, slots=True)
class TemplateProblem:
    """Something that stops a template text being used.

    ``line`` counts from 1; ``0`` means the template as a whole. ``fix`` is
    the edit the error's button makes, labelled ``fix_label``.
    """

    line: int
    message: str
    fix_label: str = ""
    fix: TemplateEdit | None = None

    def __str__(self) -> str:
        return f"Line {self.line}: {self.message}" if self.line else self.message


class TemplateTextError(ValueError):
    """A template text that cannot be rendered, with every problem it has."""

    def __init__(self, problems: list[TemplateProblem]) -> None:
        self.problems = tuple(problems)
        super().__init__(
            "The job script template cannot be used: "
            + " ".join(str(problem) for problem in problems)
        )


def template_text_lines(text: str, *, keepends: bool = False) -> list[str]:
    """Split template text into lines at ``\\n`` only, as the editor shows them.

    Validation, rendering, the preview and the editor's advice all count
    lines this way, so a form feed or other separator ``str.splitlines``
    breaks at stays inside its line. ``keepends`` keeps each ``\\n``; a
    final empty line is dropped then, so joining gives ``text`` back.
    """

    lines = text.split("\n")
    if not keepends:
        return lines
    kept = [f"{line}\n" for line in lines[:-1]]
    return [*kept, lines[-1]] if lines[-1] else kept


def find_template_variables(text: str) -> list[TemplateVariableUse]:
    """Return every ``{{…}}`` in ``text``, known or not, in reading order."""

    uses: list[TemplateVariableUse] = []
    for number, line in enumerate(template_text_lines(text), start=1):
        for match in _TEXT_VARIABLE_RE.finditer(line):
            uses.append(
                TemplateVariableUse(
                    name=match.group(1), line=number, start=match.start(), end=match.end()
                )
            )
    return uses


def _is_comment_line(line: str) -> bool:
    return line.lstrip().startswith("#")


def _runs_castep(line: str) -> bool:
    """Whether ``line`` is a command using ``{{castep_command}}`` or ``{{seed_name}}``."""

    return not _is_comment_line(line) and any(
        match.group(1) in _RUNS_CASTEP_NAMES for match in _TEXT_VARIABLE_RE.finditer(line)
    )


#: How alike a mistyped name and a catalogue name must be (``SequenceMatcher``
#: ratio) for the name to be offered in its place.
_CLOSE_NAME_CUTOFF = 0.8


def close_template_variable(name: str, names: Iterable[str] | None = None) -> str | None:
    """Return the one catalogue name close to ``name``, or ``None``.

    ``name`` is compared without regard to case, with ``SequenceMatcher``'s
    ratio, against ``names`` (the catalogue by default). A name is offered
    only when it alone reaches ``_CLOSE_NAME_CUTOFF``; two or more close
    names, or none, offer nothing.
    """

    typed = name.strip().lower()
    close = [
        candidate
        for candidate in (TEMPLATE_VARIABLE_NAMES if names is None else names)
        if SequenceMatcher(None, typed, candidate.lower()).ratio() >= _CLOSE_NAME_CUTOFF
    ]
    return close[0] if len(close) == 1 else None


def _variable_problems(text: str) -> list[TemplateProblem]:
    """Unknown or empty ``{{…}}`` names and unclosed ``{{``, line by line.

    An unknown name close to one catalogue name carries the edit that puts
    that name in its place.
    """

    problems: list[TemplateProblem] = []
    for number, line in enumerate(template_text_lines(text), start=1):
        for match in _TEXT_VARIABLE_RE.finditer(line):
            name = match.group(1)
            if not name:
                problems.append(TemplateProblem(number, "{{}} names no variable."))
            elif name not in _TEMPLATE_VARIABLES_BY_NAME:
                message = f"{{{{{name}}}}} is not a template variable."
                close = close_template_variable(name)
                if close is None:
                    problems.append(TemplateProblem(number, message))
                else:
                    written = f"{{{{{close}}}}}"
                    problems.append(
                        TemplateProblem(
                            number,
                            message,
                            f"Use {written}",
                            TemplateEdit(number, match.start(), match.end(), written),
                        )
                    )
        if "{{" in _TEXT_VARIABLE_RE.sub("", line):
            problems.append(TemplateProblem(number, "{{ is not closed with }}."))
    return problems


def validate_template_text(text: str) -> list[TemplateProblem]:
    """Return what stops ``text`` being used as a job script template.

    The first line must start with ``#!`` (``sbatch`` refuses a script that
    does not), a ``{{…}}`` must name a catalogue variable, every ``{{`` must be
    closed on its line, and the template must run CASTEP:
    ``{{castep_command}}`` or ``{{seed_name}}`` on a line that is not a
    comment. An empty list means the text can be rendered.
    """

    problems: list[TemplateProblem] = []
    if text.strip() and not text.startswith("#!"):
        problems.append(
            TemplateProblem(
                1, "A job script must start with #! and its shell, such as #!/bin/bash."
            )
        )
    problems.extend(_variable_problems(text))
    if not any(_runs_castep(line) for line in template_text_lines(text)):
        problems.append(
            TemplateProblem(
                0,
                "The template does not run CASTEP. Use {{castep_command}}, or "
                "{{seed_name}} on a line that is not a comment.",
            )
        )
    return problems


@dataclass(frozen=True, slots=True)
class OmittedLine:
    """A template text line left out because its optional variables had no value."""

    line: int
    variables: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class FilledTemplate:
    """Template text with its variables filled in, and the lines left out."""

    script: str
    omitted: tuple[OmittedLine, ...] = ()


def fill_template_text(text: str, values: Mapping[str, str | None]) -> FilledTemplate:
    """Fill every ``{{name}}`` in ``text`` without checking that it runs CASTEP.

    A line using an optional variable whose value is ``None`` or ``""`` is
    left out and listed in ``omitted``. Raises :class:`TemplateTextError` for an
    unknown name or an unclosed ``{{``, and ``ValueError`` when a required
    variable is missing from ``values``. Use :func:`render_template_text` for a
    whole job script.
    """

    problems = _variable_problems(text)
    if problems:
        raise TemplateTextError(problems)
    kept: list[str] = []
    omitted: list[OmittedLine] = []
    for number, line in enumerate(template_text_lines(text, keepends=True), start=1):
        names = [match.group(1) for match in _TEXT_VARIABLE_RE.finditer(line)]
        empty_optional = tuple(
            name
            for name in dict.fromkeys(names)
            if _TEMPLATE_VARIABLES_BY_NAME[name].optional and not values.get(name)
        )
        if empty_optional:
            omitted.append(OmittedLine(line=number, variables=empty_optional))
            continue
        for name in names:
            if values.get(name) is None and not _TEMPLATE_VARIABLES_BY_NAME[name].optional:
                raise ValueError(f"No value for the template variable {{{{{name}}}}}.")
        kept.append(_TEXT_VARIABLE_RE.sub(lambda match: str(values[match.group(1)]), line))
    return FilledTemplate(script="".join(kept), omitted=tuple(omitted))


def render_template_text(text: str, values: Mapping[str, str | None]) -> str:
    """Render a ``{{name}}`` template text with ``values``.

    A line that uses an optional variable whose value is ``None`` or ``""`` is
    left out. Nothing else is added: no partition or memory directive is
    spliced in. Raises :class:`TemplateTextError` naming each problem
    :func:`validate_template_text` finds, and when every line that runs CASTEP
    is left out.
    """

    problems = validate_template_text(text)
    if problems:
        raise TemplateTextError(problems)
    filled = fill_template_text(text, values)
    problems = _omitted_run_problems(text, filled)
    if problems:
        raise TemplateTextError(problems)
    return filled.script


def _omitted_run_problems(text: str, filled: FilledTemplate) -> list[TemplateProblem]:
    """A problem for each CASTEP line left out, when every one of them is."""

    run_lines = {
        number
        for number, line in enumerate(template_text_lines(text), start=1)
        if _runs_castep(line)
    }
    omitted_runs = [omitted for omitted in filled.omitted if omitted.line in run_lines]
    if not run_lines or len(omitted_runs) < len(run_lines):
        return []
    return [
        TemplateProblem(
            omitted.line,
            "This line runs CASTEP but is left out because "
            + " and ".join(f"{{{{{name}}}}}" for name in omitted.variables)
            + " has no value.",
        )
        for omitted in omitted_runs
    ]


def submission_template_problems(
    text: str, *, queue_name: str = "", mem_per_cpu_gb: float | None = None
) -> list[TemplateProblem]:
    """Return what stops ``text`` rendering for a submission on this queue and memory.

    The problems of :func:`validate_template_text`, and then whether the
    optional values leave out every line that runs CASTEP. The other values
    do not change which lines are kept, so a submission can be checked before
    anything is sent.
    """

    problems = validate_template_text(text)
    if problems:
        return problems
    values: dict[str, str | None] = {
        variable.name: "x" for variable in TEMPLATE_VARIABLES if not variable.optional
    }
    values["queue"] = queue_name.strip()
    values["mem_per_cpu"] = format_mem_per_cpu(mem_per_cpu_gb)
    return _omitted_run_problems(text, fill_template_text(text, values))


def castep_command(
    *, queue_system: str, num_processes: int, castep_executable: str, seed_name: str
) -> str:
    """Return the command that runs CASTEP: ``srun`` for SLURM, ``mpirun`` otherwise."""

    processes = max(1, int(num_processes))
    launcher = "srun -n" if queue_system.strip().lower() == "slurm" else "mpirun -np"
    return f"{launcher} {processes} {shlex.quote(castep_executable)} {seed_name}"


def template_variable_values(
    *,
    queue_system: str,
    seed_name: str,
    num_processes: int,
    cores_per_node: int,
    walltime: str,
    working_directory: str,
    castep_executable: str,
    queue_name: str = "",
    mem_per_cpu_gb: float | None = None,
) -> dict[str, str]:
    """Return the value of every catalogue variable for one job.

    ``working_directory`` and ``castep_executable`` are shell-quoted, as they
    are in ``castep_command``. An optional variable with nothing to say is
    ``""``.
    """

    processes = max(1, int(num_processes))
    cores = max(1, int(cores_per_node))
    return {
        "job_name": seed_name,
        "seed_name": seed_name,
        "num_processes": str(processes),
        "num_nodes": str(max(1, int(ceil(processes / cores)))),
        "cores_per_node": str(cores),
        "walltime": walltime,
        "working_directory": shlex.quote(working_directory),
        "castep_executable": shlex.quote(castep_executable),
        "castep_command": castep_command(
            queue_system=queue_system,
            num_processes=processes,
            castep_executable=castep_executable,
            seed_name=seed_name,
        ),
        "queue": queue_name.strip(),
        "mem_per_cpu": format_mem_per_cpu(mem_per_cpu_gb),
    }


def format_mem_per_cpu(mem_per_cpu_gb: float | None) -> str:
    """Return a per-CPU memory request in GB as SLURM writes it, or ``""`` for none.

    SLURM's ``--mem-per-cpu`` takes an integer with an optional unit suffix, so
    ``7.5`` GB cannot be written as ``7.5G``. Whole numbers of gigabytes render
    as ``G``; anything else is converted to whole megabytes (``7.5`` → ``7680M``).
    """

    if mem_per_cpu_gb is None:
        return ""
    try:
        value = float(mem_per_cpu_gb)
    except (TypeError, ValueError):
        return ""
    if not isfinite(value) or value <= 0:
        return ""
    if not isfinite(value * 1024):
        return ""
    megabytes = int(round(value * 1024))
    if megabytes <= 0:
        return ""
    if megabytes % 1024 == 0:
        return f"{megabytes // 1024}G"
    return f"{megabytes}M"


def mem_per_cpu_request_gb(mem_per_cpu_gb: float | None) -> float | None:
    """Return, in GB, the per-CPU memory SLURM is sent for ``mem_per_cpu_gb``.

    :func:`format_mem_per_cpu` writes whole megabytes, so ``7.4999`` GB is sent
    as ``7680M``, 7.5 GB; checks against node memory use this figure. ``None``
    when nothing would be sent.
    """

    value = format_mem_per_cpu(mem_per_cpu_gb)
    if not value:
        return None
    return float(value[:-1]) if value.endswith("G") else int(value[:-1]) / 1024


def format_mem_per_cpu_directive(mem_per_cpu_gb: float | None) -> str:
    """Return the ``#SBATCH`` memory directive for a per-CPU request in GB.

    Returns ``""`` when no positive request is set, so callers can treat "no
    memory requested" as "emit nothing" and leave scheduler defaults in place.
    The value is written by :func:`format_mem_per_cpu`.

    ``--mem-per-cpu`` is per *allocated CPU*, not per task. MuFinder submits
    pure-MPI CASTEP runs and never sets ``--cpus-per-task``, which SLURM
    defaults to 1, so one CPU is one MPI rank and this value is the per-rank
    memory ceiling enforced by the cgroup.
    """

    value = format_mem_per_cpu(mem_per_cpu_gb)
    return f"#SBATCH --mem-per-cpu={value}" if value else ""


def format_partition_directive(queue_name: str) -> str:
    """Return the ``#SBATCH -p`` directive for a queue, or ``""`` for none."""

    name = queue_name.strip()
    return f"#SBATCH -p {name}" if name else ""


def template_sets_partition(
    template_script_path: str,
    *,
    cluster_name: str,
    queue_system: str,
    template_script_text: str = "",
) -> bool:
    """Return whether the cluster's job template hard-codes a partition.

    Such a template wins over the queue chosen for a submission, so the dialogs
    use this to say the choice will not reach the script. A template that
    cannot be read sets nothing. Template text sets one when an ``#SBATCH``
    line ``sbatch`` reads (before the first command) names a partition and no
    such partition line uses ``{{queue}}``.
    """

    if queue_system.strip().lower() != "slurm":
        return False
    if template_script_text.strip():
        partition_lines = [
            line
            for _number, line in _active_directives(template_script_text)
            if _SBATCH_PARTITION_LINE_RE.match(line)
        ]
        uses_queue = any(
            any(use.name == "queue" for use in find_template_variables(line))
            for line in partition_lines
        )
        return bool(partition_lines) and not uses_queue
    try:
        template = load_template_for_cluster(
            template_script_path,
            cluster_name=cluster_name,
            queue_system=queue_system,
        )
    except (ValueError, OSError):
        return False
    return any(_SBATCH_PARTITION_LINE_RE.match(line) for line in template.template.splitlines())


def sbatch_header_length(lines: list[str]) -> int:
    """How many leading lines are blank or comments: where ``sbatch`` reads directives."""

    for index, line in enumerate(lines):
        if line.strip() and not line.lstrip().startswith("#"):
            return index
    return len(lines)


def _active_directives(text: str) -> list[tuple[int, str]]:
    """The ``#SBATCH`` lines ``sbatch`` reads, before the first command, by number."""

    lines = template_text_lines(text)
    return [
        (number, line)
        for number, line in enumerate(lines[: sbatch_header_length(lines)], start=1)
        if _SBATCH_LINE_RE.match(line)
    ]


def _directive_insert_index(lines: list[str], *, header_only: bool = False) -> int:
    """Where a new ``#SBATCH`` line goes: the index of the line it goes before.

    After the last ``#SBATCH`` line, else after a ``#!`` first line, else
    first. With ``header_only`` (the editor's fixes), only lines before the
    first command count, since ``sbatch`` ignores any later directive;
    rendering a template file keeps placing lines after its last one.
    """

    insert_at = 0
    searched = lines[: sbatch_header_length(lines)] if header_only else lines
    for index, line in enumerate(searched):
        if _SBATCH_LINE_RE.match(line):
            insert_at = index + 1
    if insert_at == 0 and lines and lines[0].startswith("#!"):
        insert_at = 1
    return insert_at


def insert_sbatch_directive(
    script: str, directive: str, *, unless: re.Pattern[str] | None = None
) -> str:
    """Insert one ``#SBATCH`` directive into a rendered batch script.

    The directive is placed after the last existing ``#SBATCH`` line so it stays
    inside the leading comment block, where ``sbatch`` stops parsing directives.
    A script with a line matching ``unless`` is left untouched, so a
    hand-written template line always wins over the dialog. ``unless`` defaults
    to any memory request (``--mem``/``--mem-per-cpu``/``--mem-per-gpu``).

    Templates with no ``#SBATCH`` line at all still receive the directive, just
    after the shebang (or at the top when there is none). ``#SBATCH`` is only a
    comment to the shell, so this cannot break a script that the scheduler
    ignores it in.
    """

    if not directive:
        return script

    lines = script.splitlines(keepends=True)
    existing = _SBATCH_MEMORY_LINE_RE if unless is None else unless
    if any(existing.match(line) for line in lines):
        return script

    insert_at = _directive_insert_index(lines)
    if insert_at > 0 and not lines[insert_at - 1].endswith("\n"):
        lines[insert_at - 1] = f"{lines[insert_at - 1]}\n"
    lines.insert(insert_at, f"{directive}\n")
    return "".join(lines)


def insert_partition_directive(script: str, queue_name: str) -> str:
    """Add ``#SBATCH -p <queue>`` unless the script already names a partition."""

    return insert_sbatch_directive(
        script,
        format_partition_directive(queue_name),
        unless=_SBATCH_PARTITION_LINE_RE,
    )


def read_template_file(path: Path | str) -> str:
    """Return the text of a template file; raises ``OSError`` or ``UnicodeDecodeError``."""

    return Path(path).read_text(encoding="utf-8")


def load_template(path: Path | str) -> Template:
    """Load a script template from disk."""

    token = str(path).strip()
    if token in _BUILTIN_TEMPLATES:
        return Template(_BUILTIN_TEMPLATES[token])
    return Template(read_template_file(path))


def is_builtin_template(template_script_path: str) -> bool:
    """Return whether a configured template names a built-in, not a file."""

    return template_script_path.strip() in _BUILTIN_TEMPLATE_LABELS


def template_display_name(
    template_script_path: str, *, cluster_name: str, template_script_text: str = ""
) -> str:
    """Name the template a SLURM profile uses, as the user knows it.

    Template text is :data:`CUSTOM_TEMPLATE_LABEL`. A file is shown by its
    name. An empty setting names the built-in that ``load_template_for_cluster``
    falls back to.
    """

    if template_script_text.strip():
        return CUSTOM_TEMPLATE_LABEL
    configured = template_script_path.strip()
    if configured in _BUILTIN_TEMPLATE_LABELS:
        return _BUILTIN_TEMPLATE_LABELS[configured]
    if configured:
        return Path(configured).name or configured
    return _BUILTIN_TEMPLATE_LABELS[_fallback_builtin_token(cluster_name)]


def _fallback_builtin_token(cluster_name: str) -> str:
    """The built-in a SLURM profile with no template set uses."""

    return (
        _BUILTIN_TEMPLATE_TOKEN_SCARF
        if cluster_name.strip().lower() == "scarf"
        else _BUILTIN_TEMPLATE_TOKEN_SLURM
    )


def builtin_template_text(template_script_path: str, *, cluster_name: str) -> str:
    """Return the built-in template a SLURM profile uses, written as template text.

    ``template_script_path`` naming a built-in picks it; anything else (empty,
    or a file) picks the built-in the profile falls back to without one. The
    text renders the script that built-in does, partition and memory lines
    included, for a working directory that needs no shell quoting.
    """

    configured = template_script_path.strip()
    token = configured if configured in _BUILTIN_TEMPLATE_TEXTS else None
    return _BUILTIN_TEMPLATE_TEXTS[token or _fallback_builtin_token(cluster_name)]


def load_template_for_cluster(
    template_script_path: str,
    *,
    cluster_name: str,
    queue_system: str,
) -> Template:
    """Load either a configured template path or a sensible built-in fallback."""

    configured = template_script_path.strip()
    if configured:
        return load_template(configured)

    if cluster_name.strip().lower() == "scarf":
        return load_template(_BUILTIN_TEMPLATE_TOKEN_SCARF)

    if queue_system.strip().lower() == "slurm":
        return load_template(_BUILTIN_TEMPLATE_TOKEN_SLURM)

    raise ValueError("No template script is configured for this cluster.")


def populate_template(template: Template, variables: dict[str, str]) -> str:
    """Populate a loaded template with runtime variables."""

    stringified = {key: str(value) for key, value in variables.items()}
    return template.safe_substitute(stringified)


def render_job_script(
    *,
    template_script_path: str,
    cluster_name: str,
    queue_system: str,
    seed_name: str,
    num_processes: int,
    cores_per_node: int,
    walltime: str,
    remote_dir: str,
    castep_executable: str,
    mem_per_cpu_gb: float | None = None,
    queue_name: str = "",
    template_script_text: str = "",
) -> str:
    """Render a cluster scheduler submission script from its runtime inputs.

    This is the rendering step that ``ClusterJobRunner.submit`` used to
    inline. It loads the configured (or built-in) template — reading from
    disk when ``template_script_path`` names a file — derives the node count
    from ``num_processes`` / ``cores_per_node``, builds the launcher command
    (``srun`` for slurm, ``mpirun`` otherwise), and substitutes the eight
    template variables. It returns only the rendered script text; the caller
    remains responsible for writing, uploading, and chmod-ing it. Beyond the
    template read it is stateless and touches no runner or SSH machinery.

    Design note — why this lives here and not in
    ``JobExecutionController.prepare_cluster_submission``: rendering consumes
    values that are only resolved at submit time. ``remote_dir`` is computed
    inside ``submit`` (from the working directory and seed name), and the
    CASTEP executable is resolved there against the runner's cluster config
    fallback. Relocating rendering to the controller's GUI-thread prepare step
    would force that same resolution to be duplicated there. So the extraction
    keeps this a self-contained rendering function called from ``submit`` at
    exactly the same point, with the already-resolved ``remote_dir`` and
    ``castep_executable`` passed in.

    :param template_script_path: Configured template path, or "" to fall back
        to a built-in template for the cluster/queue.
    :param cluster_name: Raw cluster name (normalized by the template loader).
    :param queue_system: Raw queue system (normalized here for the launcher
        choice and by the template loader for its fallback selection).
    :param seed_name: CASTEP seed; populates both ``job_name`` and
        ``seed_name`` template variables.
    :param num_processes: Total MPI ranks (clamped to at least 1).
    :param cores_per_node: Cores per node used for the node ceiling math
        (clamped to at least 1).
    :param walltime: Scheduler walltime string.
    :param remote_dir: Resolved remote working directory; populates the
        ``working_directory`` template variable.
    :param castep_executable: Already-resolved CASTEP executable (the submit
        caller applies its config fallback before calling this). Shell-quoted
        into the launcher command.
    :param mem_per_cpu_gb: Optional per-CPU memory request in GB, emitted as an
        ``#SBATCH --mem-per-cpu`` directive on the slurm path only. ``None``
        (the default) emits nothing and leaves the rendered script byte-for-byte
        as it was before this option existed.
    :param queue_name: Optional SLURM partition, emitted as ``#SBATCH -p`` on
        the slurm path only, unless the template already names a partition.
        ``""`` (the default) emits nothing.
    :param template_script_text: Template text stored in the profile. When it
        is not blank it is used instead of ``template_script_path`` and rendered
        by :func:`render_template_text`, with no directive spliced in; it raises
        :class:`TemplateTextError` when the text cannot be used.
    """

    if template_script_text.strip():
        return render_template_text(
            template_script_text,
            template_variable_values(
                queue_system=queue_system,
                seed_name=seed_name,
                num_processes=num_processes,
                cores_per_node=cores_per_node,
                walltime=walltime,
                working_directory=remote_dir,
                castep_executable=castep_executable,
                queue_name=queue_name,
                mem_per_cpu_gb=mem_per_cpu_gb,
            ),
        )
    template = load_template_for_cluster(
        template_script_path,
        cluster_name=cluster_name,
        queue_system=queue_system,
    )
    values = template_variable_values(
        queue_system=queue_system,
        seed_name=seed_name,
        num_processes=num_processes,
        cores_per_node=cores_per_node,
        walltime=walltime,
        working_directory=remote_dir,
        castep_executable=castep_executable,
    )
    # ``$name`` templates keep the eight variables they have always had, with
    # the working directory as it is, so a file renders as it did.
    values["working_directory"] = remote_dir
    script = populate_template(template, {name: values[name] for name in DOLLAR_TEMPLATE_VARIABLES})
    is_slurm = queue_system.strip().lower() == "slurm"
    if not is_slurm:
        return script
    script = insert_partition_directive(script, queue_name)
    return insert_sbatch_directive(script, format_mem_per_cpu_directive(mem_per_cpu_gb))


# --------------------------------------------------------------------------
# The template editor: what it marks, previews, advises and offers to fix.

#: The seed name the editor's preview is rendered with.
PREVIEW_SEED_NAME = "Si_relax"
#: The job folder's parent in the preview when the profile's cannot be filled in.
PREVIEW_WORKING_DIRECTORY = "/path/to/jobs"

#: Why a line using an optional variable is left out, by variable.
_OMITTED_REASONS = {"queue": "no queue chosen", "mem_per_cpu": "no memory request"}

#: An option value: quoted, or unquoted up to the next space, but no variable.
_OPTION_VALUE = r"""(?P<value>"[^"{}]*"|'[^'{}]*'|[^\s{}'"]\S*)"""
#: A hard-coded partition option on an ``#SBATCH`` line, from the space before it.
_PARTITION_OPTION_RE = re.compile(
    r"\s(?P<option>(?:-p\s*|--partition(?:=|\s+))" + _OPTION_VALUE + ")"
)
#: A hard-coded memory option on an ``#SBATCH`` line, from the space before it.
_MEMORY_OPTION_RE = re.compile(
    r"\s(?P<option>--mem(?:-per-cpu|-per-gpu)?(?:=|\s+)" + _OPTION_VALUE + ")"
)


def is_comment_line(line: str) -> bool:
    """Whether ``line`` is a shell comment: ``#``, but not an ``#SBATCH`` or ``#!`` line."""

    stripped = line.lstrip()
    return (
        stripped.startswith("#")
        and not stripped.startswith("#!")
        and not _SBATCH_LINE_RE.match(line)
    )


@dataclass(frozen=True, slots=True)
class TemplateSpan:
    """A marked part of one line: ``start`` to just before ``end``, in columns.

    ``kind`` is ``"variable"`` for a catalogue ``{{name}}``, ``"unknown"`` for
    a ``{{…}}`` naming none or a ``{{`` left open, and, in a preview line,
    ``"value"`` for a filled-in value.
    """

    start: int
    end: int
    kind: str


def template_line_spans(line: str) -> list[TemplateSpan]:
    """Mark each ``{{…}}`` on one template line, and each ``{{`` left open."""

    spans: list[TemplateSpan] = []
    covered: list[tuple[int, int]] = []
    for match in _TEXT_VARIABLE_RE.finditer(line):
        kind = "variable" if match.group(1) in _TEMPLATE_VARIABLES_BY_NAME else "unknown"
        spans.append(TemplateSpan(match.start(), match.end(), kind))
        covered.append((match.start(), match.end()))
    spans.extend(_unclosed_braces(line, covered))
    return sorted(spans, key=lambda span: span.start)


def _unclosed_braces(line: str, covered: list[tuple[int, int]]) -> list[TemplateSpan]:
    spans: list[TemplateSpan] = []
    position = line.find("{{")
    while position >= 0:
        if not any(start <= position < end for start, end in covered):
            spans.append(TemplateSpan(position, position + 2, "unknown"))
            position = line.find("{{", position + 2)
        else:
            end = next(end for start, end in covered if start <= position < end)
            position = line.find("{{", end)
    return spans


@dataclass(frozen=True, slots=True)
class PreviewLine:
    """One line of a template's preview, for the template line it stands beside.

    ``text`` is the line filled in, with ``spans`` marking the filled-in
    values and any ``{{…}}`` left as written because it names no variable.
    A line left out of the script keeps its template text, and ``omitted``
    names the optional variables with no value that leave it out.
    """

    text: str
    spans: tuple[TemplateSpan, ...] = ()
    omitted: tuple[str, ...] = ()


def preview_template_lines(text: str, values: Mapping[str, str | None]) -> list[PreviewLine]:
    """Fill ``text`` line for line, so each preview line stands beside its template line.

    A line using an optional variable with no value is kept, marked as left
    out. Unlike :func:`fill_template_text` this never refuses: a ``{{…}}``
    that names no variable, or has no value, is left as written and marked.
    Lines are split on ``\\n`` alone, as a text editor counts them.
    """

    lines: list[PreviewLine] = []
    for line in template_text_lines(text):
        names = [match.group(1) for match in _TEXT_VARIABLE_RE.finditer(line)]
        omitted = tuple(
            name
            for name in dict.fromkeys(names)
            if name in _TEMPLATE_VARIABLES_BY_NAME
            and _TEMPLATE_VARIABLES_BY_NAME[name].optional
            and not values.get(name)
        )
        if omitted:
            lines.append(PreviewLine(text=line, omitted=omitted))
            continue
        lines.append(_filled_preview_line(line, values))
    return lines


def _filled_preview_line(line: str, values: Mapping[str, str | None]) -> PreviewLine:
    parts: list[str] = []
    spans: list[TemplateSpan] = []
    length = 0
    position = 0

    def add_gap(gap: str) -> None:
        nonlocal length
        for span in _unclosed_braces(gap, []):
            spans.append(TemplateSpan(length + span.start, length + span.end, "unknown"))
        parts.append(gap)
        length += len(gap)

    for match in _TEXT_VARIABLE_RE.finditer(line):
        add_gap(line[position : match.start()])
        value = values.get(match.group(1))
        if match.group(1) in _TEMPLATE_VARIABLES_BY_NAME and value is not None:
            piece, kind = str(value), "value"
        else:
            piece, kind = match.group(0), "unknown"
        if piece:
            spans.append(TemplateSpan(length, length + len(piece), kind))
        parts.append(piece)
        length += len(piece)
        position = match.end()
    add_gap(line[position:])
    return PreviewLine(text="".join(parts), spans=tuple(spans))


def omitted_line_reason(variables: tuple[str, ...]) -> str:
    """Say why a line using the optional ``variables``, all with no value, is left out."""

    return " and ".join(_OMITTED_REASONS.get(name, f"no {{{{{name}}}}}") for name in variables)


def preview_template_values(config: ClusterConfig, queue_name: str | None = None) -> dict[str, str]:
    """Return the variable values the editor's preview uses for a SLURM profile.

    The profile's defaults on ``queue_name`` (its default queue when ``None``),
    with that queue's overrides: walltime, cores per node, CASTEP executable
    and, when it requests one, memory per CPU. The job runs on one node's
    cores, under :data:`PREVIEW_SEED_NAME`, in a folder of that name in the
    default working directory, or in :data:`PREVIEW_WORKING_DIRECTORY` when
    that needs a username the profile does not have.
    """

    name = config.default_queue_name if queue_name is None else queue_name
    applied = config.for_queue(name)
    cores = max(1, int(applied.cores_per_node))
    base = applied.working_directory_for() or PREVIEW_WORKING_DIRECTORY
    return template_variable_values(
        queue_system="slurm",
        seed_name=PREVIEW_SEED_NAME,
        num_processes=cores,
        cores_per_node=cores,
        walltime=applied.default_walltime,
        working_directory=posixpath.join(base, PREVIEW_SEED_NAME),
        castep_executable=applied.castep_executable.strip() or "castep.mpi",
        queue_name=name.strip(),
        mem_per_cpu_gb=applied.default_mem_per_cpu_gb,
    )


@dataclass(frozen=True, slots=True)
class TemplateAdvice:
    """A warning about template text that never stops it being used.

    ``line`` counts from 1; ``0`` means the template as a whole. ``fix`` is
    the edit the warning's button makes, labelled ``fix_label``.
    """

    line: int
    message: str
    fix_label: str = ""
    fix: TemplateEdit | None = None

    def __str__(self) -> str:
        return f"Line {self.line}: {self.message}" if self.line else self.message


def template_text_advice(text: str) -> list[TemplateAdvice]:
    """Return the warnings the editor shows for ``text``; none stops it being used.

    The template does not use ``{{queue}}``, or does not use
    ``{{mem_per_cpu}}``: each offers a fix that adds an ``#SBATCH`` line after
    the last one, or puts the variable in place of a hard-coded partition or
    memory request. And an optional variable on a line that is not an
    ``#SBATCH`` line, which is then left out whole when it has no value.
    """

    if not text.strip():
        return []
    lines = template_text_lines(text)
    uses = [
        replace(use, line=number)
        for number, line in enumerate(lines, start=1)
        for use in find_template_variables(line)
    ]
    # Only a directive sbatch reads puts the queue or memory into the request.
    active = {number for number, _line in _active_directives(text)}
    used = {use.name for use in uses if use.line in active}
    advice: list[TemplateAdvice] = []
    if "queue" not in used:
        advice.append(
            _variable_advice(
                lines,
                pattern=_PARTITION_OPTION_RE,
                replace_value=True,
                replacement="{{queue}}",
                directive="#SBATCH -p {{queue}}",
                message="The template does not use {{queue}}, so the chosen queue is not "
                "written into the script.",
                use_label="Use {{queue}}",
                add_label="Add queue line",
            )
        )
    if "mem_per_cpu" not in used:
        advice.append(
            _variable_advice(
                lines,
                pattern=_MEMORY_OPTION_RE,
                replace_value=False,
                replacement="--mem-per-cpu={{mem_per_cpu}}",
                directive="#SBATCH --mem-per-cpu={{mem_per_cpu}}",
                message="The template does not use {{mem_per_cpu}}, so the memory request "
                "is not written into the script.",
                use_label="Use {{mem_per_cpu}}",
                add_label="Add memory line",
            )
        )
    seen: set[tuple[int, str]] = set()
    for use in uses:
        variable = template_variable(use.name)
        if variable is None or not variable.optional or (use.line, use.name) in seen:
            continue
        seen.add((use.line, use.name))
        if _SBATCH_LINE_RE.match(lines[use.line - 1]):
            continue
        advice.append(
            TemplateAdvice(
                use.line,
                f"{{{{{use.name}}}}} is not on an #SBATCH line; the whole line is left "
                "out when it has no value.",
            )
        )
    return advice


def _variable_advice(
    lines: list[str],
    *,
    pattern: re.Pattern[str],
    replace_value: bool,
    replacement: str,
    directive: str,
    message: str,
    use_label: str,
    add_label: str,
) -> TemplateAdvice:
    """A missing-variable warning: replace a hard-coded option, else add a line.

    Only directives ``sbatch`` reads are looked at, and only options outside
    quotes. An option alone on its line is changed in place (its value, or
    the whole option when ``replace_value`` is false); one sharing its line
    moves to a line of its own, so leaving it out keeps the other options.
    """

    for number, line in enumerate(lines[: sbatch_header_length(lines)], start=1):
        if not _SBATCH_LINE_RE.match(line):
            continue
        match = next(
            (m for m in pattern.finditer(line) if _outside_quotes(line, m.start("option"))),
            None,
        )
        if match is None:
            continue
        before = line[: match.start()].strip()
        after = line[match.end() :]
        if before == "#SBATCH" and (not after.strip() or after.lstrip().startswith("#")):
            start, end = match.span("value" if replace_value else "option")
            edit = TemplateEdit(number, start, end, replacement)
        else:
            edit = TemplateEdit(number, match.start(), len(line), f"{after}\n{directive}")
        return TemplateAdvice(number, message, use_label, edit)
    insert_at = _directive_insert_index(lines, header_only=True)
    if insert_at == 0:
        edit = TemplateEdit(1, 0, 0, f"{directive}\n")
    else:
        end = len(lines[insert_at - 1])
        edit = TemplateEdit(insert_at, end, end, f"\n{directive}")
    return TemplateAdvice(0, message, add_label, edit)


def _outside_quotes(line: str, position: int) -> bool:
    """Whether ``position`` in ``line`` is outside any quoted string."""

    quote = ""
    for character in line[:position]:
        if quote:
            if character == quote:
                quote = ""
        elif character in "'\"":
            quote = character
    return not quote


def _directives_request(text: str, name: str, pattern: re.Pattern[str]) -> bool:
    """Whether a directive ``sbatch`` reads uses ``{{name}}`` or matches ``pattern``."""

    return any(
        pattern.match(line) or any(use.name == name for use in find_template_variables(line))
        for _number, line in _active_directives(text)
    )


def template_text_ignores_queue(text: str) -> bool:
    """Whether no directive ``sbatch`` reads names a partition or uses ``{{queue}}``."""

    return not _directives_request(text, "queue", _SBATCH_PARTITION_LINE_RE)


def template_text_ignores_memory(text: str) -> bool:
    """Whether no directive ``sbatch`` reads requests memory or uses ``{{mem_per_cpu}}``."""

    return not _directives_request(text, "mem_per_cpu", _SBATCH_MEMORY_LINE_RE)


def template_sends_memory_request(config: ClusterConfig, *, queue_name: str) -> bool:
    """Whether the queue's job script carries the submission's per-CPU memory request.

    Template text carries it where a memory directive ``sbatch`` reads uses
    ``{{mem_per_cpu}}``. A file or built-in has the request's directive written
    in unless the template has a memory line of its own, which wins. A
    template that cannot be read is taken to carry it, as the writer would add
    the line.
    """

    queue_config = config.for_queue(queue_name) if queue_name.strip() else config
    text = queue_config.template_script_text
    if text.strip():
        return any(
            _SBATCH_MEMORY_LINE_RE.match(line)
            and any(use.name == "mem_per_cpu" for use in find_template_variables(line))
            for _number, line in _active_directives(text)
        )
    try:
        template = load_template_for_cluster(
            queue_config.template_script_path,
            cluster_name=config.name,
            queue_system=config.queue_system,
        )
    except (ValueError, OSError):
        return True
    return not any(
        _SBATCH_MEMORY_LINE_RE.match(line) and "mem_per_cpu" not in line
        for line in template.template.splitlines()
    )


@dataclass(frozen=True, slots=True)
class SubmissionTemplateNotes:
    """What the submission dialog warns about a queue's job script template.

    ``queue`` is about the chosen queue, ``memory`` about the memory
    request; ``""`` means nothing to say.
    """

    queue: str = ""
    memory: str = ""


def submission_template_notes(
    config: ClusterConfig, *, queue_name: str, memory_requested: bool
) -> SubmissionTemplateNotes:
    """Say what of a submission's choices the queue's template leaves unused.

    The queue: a template (file, built-in or text) that names a partition of
    its own wins over the chosen queue; template text that neither names a
    partition nor uses ``{{queue}}`` drops it. The memory request: template
    text with no memory line and no ``{{mem_per_cpu}}`` drops it, when one is
    asked for. A file or built-in has the memory line written in. Only SLURM
    profiles have a script.
    """

    if config.queue_system.strip().lower() != "slurm" or not queue_name.strip():
        queue_note = ""
    else:
        queue_config = config.for_queue(queue_name)
        text = queue_config.template_script_text
        if template_sets_partition(
            queue_config.template_script_path,
            cluster_name=config.name,
            queue_system=config.queue_system,
            template_script_text=text,
        ):
            queue_note = "The job script template sets its own partition, which takes precedence."
        elif text.strip() and template_text_ignores_queue(text):
            queue_note = "The job script template does not use the chosen queue."
        else:
            queue_note = ""
    memory_note = ""
    if config.queue_system.strip().lower() == "slurm" and memory_requested:
        text = config.for_queue(queue_name).template_script_text
        if text.strip() and template_text_ignores_memory(text):
            memory_note = "The job script template does not use the memory request."
    return SubmissionTemplateNotes(queue=queue_note, memory=memory_note)
