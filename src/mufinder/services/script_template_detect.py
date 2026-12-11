"""Find the values in a SLURM job script that should be template variables.

:func:`detect_template_variables` reads a pasted or loaded job script and
suggests where a hard-coded value should become a ``{{name}}`` variable from
:data:`~mufinder.services.script_template.TEMPLATE_VARIABLES`. Nothing is
changed until :func:`apply_suggestions` is given the suggestions the user
ticked. What is looked at:

- ``#SBATCH`` lines: the values of ``-J``/``--job-name``, ``-n``/``--ntasks``,
  ``-N``/``--nodes``, ``--ntasks-per-node``, ``-t``/``--time``,
  ``-p``/``--partition`` and ``--mem-per-cpu``. Long options take ``=`` or a
  space, short options a space. Every other option is left alone. A partition
  or memory value on a line with another option starts unticked, because a
  line whose optional variable is empty is left out of the script whole.
- Run lines: a command line whose program, run directly or through ``srun``,
  ``mpirun`` or ``mpiexec``, is a CASTEP binary (base name ``castep`` or
  ``castep.<suffix>``). The launcher's ``-n``/``-np``/``--ntasks`` count, the
  binary and the seed name after it are suggested. A word straight after a
  launcher option is taken for the binary only when no other word is. When
  run lines disagree on one of these (a count written as a shell variable
  counts), its suggestions start unticked.
- ``cd`` to an absolute path on a line of its own; different paths start
  unticked.
- A seed name from a run line, wherever else it stands as a whole word on a
  command line. These are offered unticked.
- ``$name`` and ``${name}`` for the eight variables ``$name`` templates are
  filled with, unless the script assigns that name itself (``name=`` or
  ``for name``). One in single quotes or a trailing comment starts unticked.

Comment lines other than ``#SBATCH`` are never changed, nor is anything
already inside ``{{…}}``, written as another shell variable, or in the body of
a here-document. An ``#SBATCH`` value after the first command, which
``sbatch`` does not read, starts unticked.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace
from enum import Enum
import posixpath
import re

from mufinder.services.script_template import (
    DOLLAR_TEMPLATE_VARIABLES,
    find_template_variables,
    sbatch_header_length,
    template_text_lines,
    template_variable,
)

__all__ = [
    "SuggestionConfidence",
    "TemplateSuggestion",
    "apply_suggestions",
    "detect_template_variables",
]


class SuggestionConfidence(Enum):
    """How sure detection is about a suggestion.

    ``HIGH`` suggestions (``#SBATCH`` values, run lines, ``cd``, ``$name``)
    start ticked; ``LOW`` ones (a seed name found elsewhere) start unticked.
    """

    HIGH = "high"
    LOW = "low"


@dataclass(frozen=True, slots=True)
class TemplateSuggestion:
    """One hard-coded value that could become a ``{{name}}`` variable.

    ``line`` counts from 1, with lines split at ``\\n`` only, as
    :func:`~mufinder.services.script_template.template_text_lines` and the
    editor count them;
    ``start`` and ``end`` are the columns of ``original`` on that line.
    ``line_before`` is the whole line and ``line_after`` the line with only
    this suggestion applied.
    """

    line: int
    start: int
    end: int
    original: str
    replacement: str
    variable: str
    reason: str
    line_before: str
    line_after: str
    confidence: SuggestionConfidence

    @property
    def preselected(self) -> bool:
        """Whether a review list should start with this suggestion ticked."""

        return self.confidence is SuggestionConfidence.HIGH


# ``#SBATCH`` option → variable. Only these standard ``sbatch`` options are read.
_SBATCH_LONG_OPTIONS = {
    "--job-name": "job_name",
    "--ntasks": "num_processes",
    "--nodes": "num_nodes",
    "--ntasks-per-node": "cores_per_node",
    "--time": "walltime",
    "--partition": "queue",
    "--mem-per-cpu": "mem_per_cpu",
}
_SBATCH_SHORT_OPTIONS = {
    "-J": "job_name",
    "-n": "num_processes",
    "-N": "num_nodes",
    "-t": "walltime",
    "-p": "queue",
}
_SBATCH_REASONS = {
    "job_name": "sets the job name.",
    "num_processes": "sets the number of processes.",
    "num_nodes": "sets the number of nodes.",
    "cores_per_node": "sets the processes on each node.",
    "walltime": "sets the walltime.",
    "queue": "sets the partition.",
    "mem_per_cpu": "sets the memory per CPU.",
}

_LAUNCHERS = frozenset({"srun", "mpirun", "mpiexec"})
_LAUNCHER_COUNT_OPTIONS = frozenset({"-n", "-np", "--ntasks"})

_DOLLAR_NAMES = "|".join(DOLLAR_TEMPLATE_VARIABLES)

_SBATCH_RE = re.compile(r"^(\s*)#SBATCH(?=\s|$)")
#: A shell word: quoted parts stay inside it, so ``--comment="a -p b"`` is one word.
_WORD = r"""(?:[^\s"']|"[^"]*"|'[^']*')+"""
_TOKEN_RE = re.compile(_WORD)
_CD_RE = re.compile(rf"^\s*cd\s+({_WORD})\s*$")
_SEED_RE = re.compile(r"^[A-Za-z0-9_.+-]+$")
#: A word that starts a redirection or joins commands: ``>``, ``2>&1``, ``|``, ``&&``, ``;``.
_OPERATOR_WORD_RE = re.compile(r"^[0-9]*[<>|;&]")
#: The start of a here-document, and its end word.
_HEREDOC_RE = re.compile(r"<<-?\s*(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\1")
_DOLLAR_RE = re.compile(rf"(?<!\$)\$(?:\{{({_DOLLAR_NAMES})\}}|({_DOLLAR_NAMES})\b)")


@dataclass(frozen=True, slots=True)
class _Token:
    text: str
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class _Found:
    """A suggestion before its line context is attached."""

    line: int
    start: int
    end: int
    variable: str
    reason: str
    confidence: SuggestionConfidence = SuggestionConfidence.HIGH
    #: ``False`` for a value written as a shell variable: it is never
    #: suggested, but run lines are still compared with it.
    literal: bool = True


def _tokens(line: str, offset: int = 0) -> list[_Token]:
    """The shell words of ``line`` from ``offset``; a ``{{ name }}`` is one word."""

    masked = list(line)
    for use in find_template_variables(line):
        for index in range(use.start, use.end):
            if masked[index].isspace():
                masked[index] = "_"
    return [
        _Token(
            line[match.start() + offset : match.end() + offset],
            *(position + offset for position in match.span()),
        )
        for match in _TOKEN_RE.finditer("".join(masked)[offset:])
    ]


def _shell_context(line: str, position: int, begin: int = 0) -> str | None:
    """Whether ``position`` is inside ``'…'``, ``"…"`` or a trailing comment.

    Returns ``"single"``, ``"double"``, ``"comment"`` or ``None``. Scanning
    starts at ``begin``, so an ``#SBATCH`` prefix is not a comment.
    """

    quote: str | None = None
    for index in range(begin, position):
        char = line[index]
        if quote is not None:
            if char == quote:
                quote = None
        elif char in "\"'":
            quote = char
        elif char == "#" and (index == begin or line[index - 1].isspace()):
            return "comment"
    return {"'": "single", '"': "double"}.get(quote or "")


def _plain_value(text: str) -> str | None:
    """The value a token holds, or ``None`` when it is not a plain literal.

    A token wrapped in one pair of matching quotes holds what is inside them.
    A token with any other quote, a shell variable, braces, a shell operator
    or nothing in it is not plain.
    """

    if len(text) >= 2 and text[0] in "\"'" and text[-1] == text[0]:
        text = text[1:-1]
    if not text or any(mark in text for mark in "\"'$`{}();&|<>"):
        return None
    return text


def _is_comment(line: str) -> bool:
    return line.lstrip().startswith("#")


def _sbatch_suggestions(number: int, line: str) -> list[_Found]:
    match = _SBATCH_RE.match(line)
    if match is None:
        return []
    tokens = _tokens(line, match.end())
    options = 0
    for token in tokens:
        if token.text.startswith("#"):
            break
        options += token.text.startswith("-")
    found: list[_Found] = []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        index += 1
        if token.text.startswith("#"):
            break
        option, equals, value = token.text.partition("=")
        if option.startswith("--") and option in _SBATCH_LONG_OPTIONS:
            variable = _SBATCH_LONG_OPTIONS[option]
        elif not equals and option in _SBATCH_SHORT_OPTIONS:
            variable = _SBATCH_SHORT_OPTIONS[option]
        else:
            continue
        if equals:
            start, end = token.start + len(option) + 1, token.end
        elif index < len(tokens) and not tokens[index].text.startswith(("-", "#")):
            start, end = tokens[index].start, tokens[index].end
            index += 1
        else:
            continue
        if _plain_value(line[start:end]) is None:
            continue
        catalogue_entry = template_variable(variable)
        # A line with an empty optional variable is left out of the script, so
        # one that also holds another option is not offered ticked.
        confidence = (
            SuggestionConfidence.LOW
            if catalogue_entry is not None and catalogue_entry.optional and options > 1
            else SuggestionConfidence.HIGH
        )
        found.append(
            _Found(
                number, start, end, variable, f"{option} {_SBATCH_REASONS[variable]}", confidence
            )
        )
    return found


def _is_castep_binary(text: str) -> bool:
    """Whether a word names a CASTEP binary: ``castep`` or ``castep.<suffix>``."""

    value = _plain_value(text)
    if value is None or value.startswith("-"):
        return False
    name = posixpath.basename(value)
    return name == "castep" or name.startswith("castep.")


def _runs_binary(text: str) -> bool:
    """Whether a word is the program a run line starts: a CASTEP binary or its variable."""

    return _is_castep_binary(text) or "".join(text.split()) == "{{castep_executable}}"


def _is_bare_option(text: str) -> bool:
    """Whether a launcher word is an option that may take the next word as its value."""

    return text.startswith("-") and "=" not in text


def _run_line_suggestions(number: int, line: str) -> tuple[list[_Found], str | None]:
    """Suggestions on a line that runs CASTEP, and the hard-coded seed it names."""

    tokens = _tokens(line)
    # The command ends at the first redirection or operator word, so
    # ``> castep.out`` is never taken for the program or the seed.
    for index, token in enumerate(tokens):
        if _OPERATOR_WORD_RE.match(token.text):
            tokens = tokens[:index]
            break
    if not tokens:
        return [], None
    found: list[_Found] = []
    launcher = posixpath.basename(tokens[0].text)
    if launcher in _LAUNCHERS:
        candidates = [
            index for index, token in enumerate(tokens[1:], start=1) if _runs_binary(token.text)
        ]
        if not candidates:
            return [], None
        # ``--output /scratch/castep.out`` names a file, not the program: prefer
        # a candidate that is not the word after an option.
        binary_index = next(
            (index for index in candidates if not _is_bare_option(tokens[index - 1].text)),
            candidates[0],
        )
        found.extend(_launcher_count(number, line, tokens[1:binary_index], launcher))
    elif _runs_binary(tokens[0].text):
        binary_index = 0
    else:
        return [], None
    binary = tokens[binary_index]
    if _is_castep_binary(binary.text):
        name = posixpath.basename(_plain_value(binary.text) or "")
        found.append(
            _Found(
                number,
                binary.start,
                binary.end,
                "castep_executable",
                f"{name} is the CASTEP program this line runs.",
            )
        )
    else:
        # A program already written as a variable still counts when run
        # lines are compared.
        found.append(
            _Found(number, binary.start, binary.end, "castep_executable", "", literal=False)
        )
    seed: str | None = None
    for token in tokens[binary_index + 1 :]:
        if token.text.startswith("-"):
            continue
        # ``quartz>quartz.log``: the seed ends where a shell operator starts.
        text = re.split(r"[<>|;&]", token.text, maxsplit=1)[0]
        if text != token.text and text.isdigit():
            break
        value = _plain_value(text)
        if value is not None and _SEED_RE.match(value):
            seed = value
            found.append(
                _Found(
                    number,
                    token.start,
                    token.start + len(text),
                    "seed_name",
                    f"{seed} is the seed name CASTEP runs with.",
                )
            )
        elif text:
            found.append(
                _Found(number, token.start, token.start + len(text), "seed_name", "", literal=False)
            )
        break
    return found, seed


def _launcher_count(number: int, line: str, options: list[_Token], launcher: str) -> list[_Found]:
    for index, token in enumerate(options):
        option, equals, _value = token.text.partition("=")
        if option not in _LAUNCHER_COUNT_OPTIONS or (equals and option != "--ntasks"):
            continue
        if equals:
            start, end = token.start + len(option) + 1, token.end
        elif index + 1 < len(options):
            start, end = options[index + 1].start, options[index + 1].end
        else:
            continue
        return [
            _Found(
                number,
                start,
                end,
                "num_processes",
                f"{option} sets the number of processes {launcher} starts.",
                literal=line[start:end].isdigit(),
            )
        ]
    return []


def _cd_suggestion(number: int, line: str) -> list[_Found]:
    match = _CD_RE.match(line)
    if match is None:
        return []
    path = _plain_value(match.group(1))
    if path is None or not path.startswith("/"):
        return []
    return [
        _Found(
            number,
            match.start(1),
            match.end(1),
            "working_directory",
            "cd moves into the job's directory.",
        )
    ]


def _here_document_lines(lines: list[str]) -> set[int]:
    """The numbers (from 1) of here-document bodies and their end lines.

    A body is text a command reads, not commands the job runs, so detection
    leaves it alone.
    """

    skipped: set[int] = set()
    end_word: str | None = None
    for number, line in enumerate(lines, start=1):
        if end_word is not None:
            skipped.add(number)
            if line.strip() == end_word:
                end_word = None
            continue
        if _is_comment(line):
            continue
        match = _HEREDOC_RE.search(line)
        if match is not None and _shell_context(line, match.start()) is None:
            end_word = match.group(2)
    return skipped


def _assigned_names(lines: list[str]) -> set[str]:
    """The ``$name`` variables the script sets itself, as shell variables."""

    assigned: set[str] = set()
    for line in lines:
        if _is_comment(line):
            continue
        for name in DOLLAR_TEMPLATE_VARIABLES:
            pattern = (
                rf"(?:^|[\s;])(?:(?:export|local|readonly|declare)\s+)?({name})="
                rf"|\bfor\s+({name})\b"
            )
            for match in re.finditer(pattern, line):
                position = match.start(1) if match.group(1) else match.start(2)
                if _shell_context(line, position) is None:
                    assigned.add(name)
    return assigned


def _dollar_suggestions(number: int, line: str, assigned: set[str], begin: int = 0) -> list[_Found]:
    found: list[_Found] = []
    for match in _DOLLAR_RE.finditer(line):
        name = match.group(1) or match.group(2)
        if name in assigned:
            continue
        start, end = match.start(), match.end()
        context = _shell_context(line, start, begin)
        # In single quotes, after a backslash or in a trailing comment a
        # pasted shell script means the text literally, so the change is
        # offered unticked.
        confidence = (
            SuggestionConfidence.LOW
            if context in {"single", "comment"} or line[start - 1 : start] == "\\"
            else SuggestionConfidence.HIGH
        )
        # ``{{working_directory}}`` is filled already shell-quoted, so the
        # double quotes round ``"$working_directory"`` go with it; inside a
        # longer double-quoted word the quoting would break, so it is unticked.
        if name == "working_directory" and context == "double":
            if line[start - 1 : start] == line[end : end + 1] == '"':
                start, end = start - 1, end + 1
            else:
                confidence = SuggestionConfidence.LOW
        found.append(
            _Found(
                number,
                start,
                end,
                name,
                f"{match.group()} is the $name form of {{{{{name}}}}}.",
                confidence,
            )
        )
    return found


def _seed_cross_checks(number: int, line: str, seed: str) -> list[_Found]:
    pattern = re.compile(rf"(?<![\w${{!-]){re.escape(seed)}(?![\w=-])")
    return [
        _Found(
            number,
            match.start(),
            match.end(),
            "seed_name",
            f"{seed} is the seed name on the CASTEP line.",
            SuggestionConfidence.LOW,
        )
        for match in pattern.finditer(line)
        if _shell_context(line, match.start()) != "comment"
    ]


def _overlaps(start: int, end: int, spans: Iterable[tuple[int, int]]) -> bool:
    return any(start < other_end and other_start < end for other_start, other_end in spans)


def detect_template_variables(text: str) -> list[TemplateSuggestion]:
    """Suggest where ``text`` should use ``{{name}}`` variables, in reading order.

    The suggestions never overlap, never touch an existing ``{{…}}``, and
    applying all of them leaves nothing for a second detection to find.
    """

    all_lines = template_text_lines(text)
    skipped = _here_document_lines(all_lines)
    # Here-document bodies are blanked, so nothing in them is read but their
    # line numbers stay as they are.
    lines = ["" if number in skipped else line for number, line in enumerate(all_lines, 1)]
    header = sbatch_header_length(lines)
    assigned = _assigned_names(lines)
    primary: list[_Found] = []
    # Run-line values and ``cd`` paths: one job value each, compared below.
    grouped: list[_Found] = []
    seeds: list[str] = []
    for number, line in enumerate(lines, start=1):
        sbatch = _SBATCH_RE.match(line)
        if sbatch:
            found = _sbatch_suggestions(number, line)
            if number > header:
                # ``sbatch`` reads no directive after the first command.
                found = [replace(item, confidence=SuggestionConfidence.LOW) for item in found]
            primary.extend(found)
            primary.extend(_dollar_suggestions(number, line, assigned, sbatch.end()))
            continue
        if _is_comment(line):
            continue
        run_found, seed = _run_line_suggestions(number, line)
        grouped.extend(run_found)
        if seed is not None and seed not in seeds:
            seeds.append(seed)
        grouped.extend(_cd_suggestion(number, line))
        primary.extend(_dollar_suggestions(number, line, assigned))

    # Run lines that disagree (a serial set-up step before the parallel run),
    # or ``cd`` lines to different directories, cannot all take the job's one
    # value, so their values start unticked.
    originals: dict[str, set[str]] = {}
    for item in grouped:
        originals.setdefault(item.variable, set()).add(
            lines[item.line - 1][item.start : item.end].strip("\"'")
        )
    primary.extend(
        replace(item, confidence=SuggestionConfidence.LOW)
        if len(originals[item.variable]) > 1
        else item
        for item in grouped
        if item.literal
    )
    primary.sort(key=lambda item: (item.line, item.start))

    taken: dict[int, list[tuple[int, int]]] = {}
    for number, line in enumerate(lines, start=1):
        taken[number] = [(use.start, use.end) for use in find_template_variables(line)]
    accepted: list[_Found] = []
    for item in primary:
        if not _overlaps(item.start, item.end, taken[item.line]):
            accepted.append(item)
            taken[item.line].append((item.start, item.end))
    for seed in seeds:
        for number, line in enumerate(lines, start=1):
            if _is_comment(line):
                continue
            for item in _seed_cross_checks(number, line, seed):
                if not _overlaps(item.start, item.end, taken[number]):
                    accepted.append(item)
                    taken[number].append((item.start, item.end))

    accepted.sort(key=lambda item: (item.line, item.start))
    suggestions: list[TemplateSuggestion] = []
    for item in accepted:
        line = lines[item.line - 1]
        replacement = f"{{{{{item.variable}}}}}"
        suggestions.append(
            TemplateSuggestion(
                line=item.line,
                start=item.start,
                end=item.end,
                original=line[item.start : item.end],
                replacement=replacement,
                variable=item.variable,
                reason=item.reason,
                line_before=line,
                line_after=line[: item.start] + replacement + line[item.end :],
                confidence=item.confidence,
            )
        )
    return suggestions


def apply_suggestions(text: str, suggestions: Iterable[TemplateSuggestion]) -> str:
    """Return ``text`` with each of ``suggestions`` applied; line endings are kept.

    Raises ``ValueError`` when a suggestion does not match ``text`` (it was
    detected on other text) or two suggestions overlap.
    """

    pieces = template_text_lines(text, keepends=True)
    contents = [piece.removesuffix("\n") for piece in pieces]
    by_line: dict[int, list[TemplateSuggestion]] = {}
    for suggestion in suggestions:
        index = suggestion.line - 1
        if (
            not 0 <= index < len(contents)
            or contents[index] != suggestion.line_before
            or contents[index][suggestion.start : suggestion.end] != suggestion.original
        ):
            raise ValueError(
                f"The suggestion for line {suggestion.line} does not match the script."
            )
        by_line.setdefault(index, []).append(suggestion)
    for index, line_suggestions in by_line.items():
        line_suggestions.sort(key=lambda suggestion: suggestion.start)
        for left, right in zip(line_suggestions, line_suggestions[1:], strict=False):
            if right.start < left.end:
                raise ValueError(f"Two suggestions overlap on line {left.line}.")
        content = contents[index]
        for suggestion in reversed(line_suggestions):
            content = (
                content[: suggestion.start] + suggestion.replacement + content[suggestion.end :]
            )
        pieces[index] = content + pieces[index][len(contents[index]) :]
    return "".join(pieces)
