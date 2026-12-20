"""Shared helpers for text shown to the user.

The house style for that text is ``docs/ui_text.rst``. The helpers live in
``domain`` because services and science build user-facing messages as well as
the app.
"""

from __future__ import annotations

from collections.abc import Sequence
import errno
import math
import re
import textwrap
from typing import NamedTuple

from mufinder.domain.constants import MEV_PER_EV


#: The one wording for a 1×1×1 / identity supercell in UI text.
UNIT_CELL_TEXT = "Unit cell"

#: Non-breaking space, keeping multi-word quoted control names on one line.
NBSP = "\N{NO-BREAK SPACE}"

_IDENTITY_SUPERCELL = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?]) (?=[A-Z'\"])")
_CLAUSE_BOUNDARY = re.compile(r"[;:,] ")
_CONJUNCTION_BOUNDARY = re.compile(r" (?:and|or) ")


def quote_control(name: str) -> str:
    """Return a UI control name in single quotes with non-breaking spaces.

    Multi-word button, menu or field names such as ``'Check\\u00a0now'`` or
    ``'Refresh\\u00a0queue'`` then never wrap in the middle of the name.
    """

    return f"'{name.replace(' ', NBSP)}'"


def _wrap_tooltip_clause(text: str, max_width: int) -> list[str]:
    if len(text) <= max_width:
        return [text]
    mid = len(text) / 2
    for pattern, keep_delimiter_left in ((_CLAUSE_BOUNDARY, True), (_CONJUNCTION_BOUNDARY, False)):
        best: tuple[float, str, str] | None = None
        for match in pattern.finditer(text):
            pos = match.end() if keep_delimiter_left else match.start()
            # Never split inside a single-quoted name or phrase.
            if text[:pos].count("'") % 2 != 0:
                continue
            left = text[:pos].rstrip()
            right = text[pos:].lstrip()
            if left and right and len(left) <= max_width and len(right) <= max_width:
                score = abs(len(left) - mid)
                if best is None or score < best[0]:
                    best = (score, left, right)
        if best is not None:
            return [best[1], best[2]]

    line_count = math.ceil(len(text) / max_width)
    target = min(max_width, math.ceil(len(text) / line_count) + 4)
    for width in (target, max_width):
        wrapped = textwrap.wrap(
            text,
            width=width,
            break_long_words=False,
            break_on_hyphens=False,
            replace_whitespace=False,
            drop_whitespace=True,
        )
        if len(wrapped) <= line_count or width == max_width:
            return wrapped
    return [text]


def wrap_tooltip_text(text: str, *, max_width: int = 72) -> str:
    """Wrap long plain-text tooltip lines cleanly without breaking mid-phrase.

    Paragraph breaks (``\\n\\n``) and explicit line breaks (``\\n``) are
    preserved, lines already within ``max_width`` are untouched, and non-breaking
    spaces inside quoted control names (:func:`quote_control`) stay intact.
    """

    if not text:
        return ""
    paragraphs: list[str] = []
    for paragraph in text.split("\n\n"):
        lines: list[str] = []
        for line in paragraph.split("\n"):
            if len(line) <= max_width:
                lines.append(line)
                continue
            for sentence in _SENTENCE_SPLIT.split(line):
                lines.extend(_wrap_tooltip_clause(sentence, max_width))
        paragraphs.append("\n".join(lines))
    return "\n\n".join(paragraphs)


def grid_text(values: Sequence[int]) -> str:
    """Return integer grid or repeat counts in one form: ``4×4×6``."""

    return "\N{MULTIPLICATION SIGN}".join(str(int(value)) for value in values)


def dimensions_text(values: Sequence[int | float]) -> str:
    """Return numeric dimensions joined with ``×`` and no spaces: ``2×3×4`` or ``1.5×2×3``."""

    return "\N{MULTIPLICATION SIGN}".join(
        str(value)
        if isinstance(value, int) and not isinstance(value, bool)
        else f"{float(value):g}"
        for value in values
    )


def supercell_text(
    matrix: Sequence[Sequence[int]] | None,
    *,
    unit_cell: str = UNIT_CELL_TEXT,
    spell_out_custom: bool = False,
    custom: str = "Custom 3×3",
) -> str:
    """Return a supercell matrix in one form: ``Unit cell``, ``4×4×6``, or a custom label.

    ``None`` and the 3×3 identity matrix read ``unit_cell`` (``"Unit cell"`` by
    default). A positive diagonal scaling matrix reads ``grid_text((n1, n2, n3))``.
    Any other 3×3 integer matrix reads ``custom`` (``"Custom 3×3"`` by default),
    or its rows as ``[a b c; d e f; g h i]`` when ``spell_out_custom`` is true.
    """

    if matrix is None:
        return unit_cell
    rows = tuple(tuple(int(value) for value in row) for row in matrix)
    if rows == _IDENTITY_SUPERCELL:
        return unit_cell
    if (
        len(rows) == 3
        and all(len(row) == 3 for row in rows)
        and all(rows[i][j] == 0 for i in range(3) for j in range(3) if i != j)
        and all(rows[i][i] > 0 for i in range(3))
    ):
        return grid_text((rows[0][0], rows[1][1], rows[2][2]))
    if not spell_out_custom:
        return custom
    return "[" + "; ".join(" ".join(str(value) for value in row) for row in rows) + "]"


def format_whole_mev(energy_ev: float | None, *, signed: bool = False, missing: str = "—") -> str:
    """Format an energy in eV as whole meV, returning ``missing`` for ``None`` or non-finite values.

    Zero has no sign even when ``signed`` is true. A negative value takes the
    minus sign (U+2212), as the plots' tick labels do, not a hyphen.
    """

    if energy_ev is None or not math.isfinite(energy_ev):
        return missing
    rounded = round(float(energy_ev) * MEV_PER_EV)
    text = f"{rounded:+d} meV" if signed and rounded else f"{rounded:d} meV"
    return text.replace("-", "\N{MINUS SIGN}")


def plural(n: int, singular: str, plural: str | None = None) -> str:
    """Return ``n`` followed by the word that agrees with it.

    ``plural(1, "job")`` is ``"1 job"`` and ``plural(3, "job")`` is ``"3 jobs"``.
    Pass ``plural`` when the plural is not the singular with an ``s``
    (``plural(2, "analysis", "analyses")``), or to make a verb agree as well
    (``plural(n, "job is", "jobs are")``). Write counts through this helper,
    never with ``(s)``.
    """

    word = singular if n == 1 else (plural if plural is not None else f"{singular}s")
    return f"{n} {word}"


def path_too_long(exc: OSError) -> bool:
    """Recognise path length errors even when Windows reports a missing file."""

    return exc.errno == errno.ENAMETOOLONG or getattr(exc, "winerror", None) == 206


def plain_error(exc: BaseException) -> str:
    """Return why something failed in words, without an errno, a path or an end stop.

    ``str()`` of an ``OSError`` reads ``[Errno 13] Permission denied: '/the/whole/path'``.
    The message around this names the file. Any other exception's text is its own.
    """

    # A parser's "Failed to read '/the/path': ..." wraps the error worth reporting.
    if isinstance(exc.__cause__, (OSError, UnicodeError)):
        exc = exc.__cause__
    if isinstance(exc, UnicodeError):
        return "it is not a text file"
    if isinstance(exc, OSError):
        if path_too_long(exc):
            return "the path is too long"
        if isinstance(exc, PermissionError):
            return "permission denied"
        if isinstance(exc, FileNotFoundError):
            return "it is no longer there"
        return (exc.strerror or str(exc) or "the file system refused it").lower()
    return str(exc).rstrip(" .")


#: ``Job.execution_target`` of a job run on the user's own computer; any other
#: target is the name of a cluster from ``Setup > HPC Clusters``.
LOCAL_EXECUTION_TARGET = "local"


def execution_target_text(target: str | None) -> str:
    """Return where a job runs, as text names it: ``"this computer"``, or the cluster's name."""

    name = str(target or "").strip()
    if not name or name.casefold() == LOCAL_EXECUTION_TARGET:
        return "this computer"
    return name


_SUBSCRIPT_DIGITS = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")


def space_group_text(symbol: str) -> str:
    """Return a spglib international symbol as it is printed: ``"P4_2/mnm"`` is ``"P4₂/mnm"``.

    A screw axis's ``_n`` becomes a subscript digit; the rest is unchanged.
    """

    return re.sub(r"_(\d)", lambda match: match.group(1).translate(_SUBSCRIPT_DIGITS), symbol)


def space_group_label(symbol: str | None, number: int) -> str:
    """Return a space group as symbol and number: ``"P4₂/mnm (136)"``, or ``"136"`` with no symbol."""

    return f"{space_group_text(symbol)} ({number})" if symbol else str(number)


def file_stem(text: str) -> str:
    """``text`` as a file name stem: lower case, keeping letters, digits, ``-`` and ``.``.

    Every other run of characters becomes one ``_``, and a stem never starts or
    ends with ``_`` or ``.``; ``"8g · site 1 → 16m · site 2"`` is
    ``"8g_site_1_16m_site_2"``. Empty when ``text`` holds none of them.
    """

    return re.sub(r"[^a-z0-9.\-]+", "_", text.strip().lower()).strip("_.")


def natural_sort_key(label: str) -> tuple[tuple[int, object], ...]:
    """Return a key that orders labels the way a reader expects.

    Runs of digits compare as numbers and the rest compares case-insensitively,
    so ``site_2`` sorts before ``site_10`` and ``Site_1`` beside ``site_1``.
    """

    parts: list[tuple[int, object]] = []
    for part in re.split(r"(\d+)", str(label)):
        if not part:
            continue
        if part.isdecimal():
            parts.append((0, int(part)))
        else:
            parts.append((1, part.casefold()))
    return tuple(parts)


def listed(items: Sequence[str]) -> str:
    """Join ``items`` as a sentence lists them: ``a``, ``a and b``, ``a, b and c``."""

    if len(items) <= 1:
        return "".join(items)
    return f"{', '.join(items[:-1])} and {items[-1]}"


def folder_phrase(verb: str, names: Sequence[str]) -> str:
    """Return what happened to named folders, in order: ``deleted folders 'a' and 'b'``."""

    quoted = [f"'{name}'" for name in sorted(names, key=natural_sort_key)]
    return f"{verb} {'folder' if len(names) == 1 else 'folders'} {listed(quoted)}"


class KeptFolder(NamedTuple):
    """A folder a clean-up left in place, and why: the words for one folder, and for several.

    Empty words for several mean the reason only reads for one folder.
    """

    name: str
    because: tuple[str, str]


def folder_outcome_status(done: str, *, deleted: int = 0, archived: int = 0, kept: int = 0) -> str:
    """Return the status for a clean-up: ``Removed 10 jobs; deleted 7 folders; kept 3``.

    Counts only, so it fits the status bar whatever the folders are called; the first count
    names the noun for the rest. ``archived`` folders are reported as ``moved``, the word of
    the ``Move files`` button that sent them away. The names of kept folders go in
    :func:`kept_folders_message`.
    """

    parts = [done]
    for verb, count in (
        ("deleted", deleted),
        ("moved", archived),
        ("kept", kept),
    ):
        if count:
            parts.append(
                f"{verb} {count}" if len(parts) > 1 else f"{verb} {plural(count, 'folder')}"
            )
    return "; ".join(parts)


class KeptFoldersMessage(NamedTuple):
    """Why folders were kept: the line to show and a line per folder."""

    summary: str
    details: str


def kept_folders_message(kept: Sequence[KeptFolder]) -> KeptFoldersMessage:
    """Return why folders were kept, saying each thing once.

    Each entry is a folder of its own: two in different charge folders can share a name.
    """

    folders = sorted(kept, key=lambda folder: natural_sort_key(folder.name))
    count = plural(len(folders), "folder")
    reasons = {folder.because for folder in folders}
    one, several = next(iter(reasons))
    reason = one if len(folders) == 1 else several
    lines = "\n".join(f"- '{folder.name}': {folder.because[0]}." for folder in folders)
    if len(reasons) == 1 and reason:
        return KeptFoldersMessage(f"MuFinder kept {count} because {reason}.", lines)
    return KeptFoldersMessage(f"MuFinder kept {count}.", lines)


def submission_failures_summary(lines: Sequence[str], labels: Sequence[str]) -> str:
    """Return one sentence on jobs that failed to submit, with the reason when they share one.

    ``lines`` are the ``- <label>: <reason>`` lines the submission paths write,
    one per job; they go in full under Details. ``labels`` are the labels of
    the jobs submitted, which tell where a label that itself holds ``": "``
    ends. The reason is quoted only when every job has the same one and it
    is a short single line. A line naming no job, MuFinder's own note such as
    a submission that stopped responding, follows as it stands.
    """

    known = sorted({label for label in labels if label}, key=len, reverse=True)
    failed: list[tuple[str, str]] = []
    notes: list[str] = []
    for line in lines:
        text = line.strip().removeprefix("- ")
        label = next((label for label in known if text.startswith(f"{label}:")), None)
        if label is not None:
            failed.append((label, text[len(label) + 1 :].strip().rstrip(".")))
        elif text:
            notes.append(text if text.endswith(".") else f"{text}.")
    parts: list[str] = []
    if failed:
        who = f"'{failed[0][0]}'" if len(failed) == 1 else plural(len(failed), "job")
        reasons = {reason for _label, reason in failed}
        reason = failed[0][1]
        if len(reasons) == 1 and reason and "\n" not in reason and len(reason) <= 160:
            parts.append(f"{who} failed to submit: {reason}.")
        else:
            parts.append(f"{who} failed to submit.")
    return " ".join(parts + notes)
