"""Keyword-level comparison of a job's CASTEP ``.cell`` and ``.param`` inputs.

The Continue-relaxation dialog shows what rewriting a job's inputs will change.
:func:`diff_job_inputs` compares two :class:`JobInputTexts` keyword by keyword
and block by block, in both files. Formatting that CASTEP reads the same way
(case, spacing, comments, ``500 eV`` against ``500.0 eV``, a value written in
another unit CASTEP accepts, such as ``18.374 Ha``) is not a change.

The structure blocks (``LATTICE_CART``, ``LATTICE_ABC``, ``POSITIONS_FRAC``,
``POSITIONS_ABS``) are left out: they describe the structure, not the run's
parameters.

A continued relaxation keeps some of the inputs its run used.
:func:`overlay_job_inputs` builds them: one version of the files with only the
named keywords taken from another.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
import math
from pathlib import Path
import re
from typing import Literal

from mufinder.domain.constants import BOHR_RADIUS_ANGSTROM, HARTREE_EV, MEV_PER_EV

from .cell_parser import GEOMETRY_BLOCKS
from .gui_metadata import exclusive_partner_names
from .param_parser import _split_assignment, _strip_comment, parse_param_value
from .schema import canonical_keyword_name, get_keyword_spec
from .types import ValueWithUnit

InputFileKind = Literal["cell", "param"]
KeywordChangeKind = Literal["Added", "Changed", "Removed"]


@dataclass(frozen=True, slots=True)
class JobInputTexts:
    """The text of one job's ``.cell`` and ``.param`` files."""

    cell: str
    param: str


@dataclass(frozen=True, slots=True)
class InputSections:
    """The keywords and blocks of one CASTEP input file, by canonical name.

    A scalar keeps its value text as written (empty for a bare flag such as
    ``SYMMETRY_GENERATE``); a block keeps its non-empty lines.
    """

    scalars: dict[str, str]
    blocks: dict[str, tuple[str, ...]]


@dataclass(frozen=True, slots=True)
class InputKeywordChange:
    """One keyword or block that differs between two versions of an input file.

    ``old_lines``/``new_lines`` hold a scalar's value as a single line and a
    block's content line by line; the side where the keyword is absent is empty.
    """

    file: InputFileKind
    keyword: str
    change: KeywordChangeKind
    is_block: bool
    old_lines: tuple[str, ...]
    new_lines: tuple[str, ...]


def split_input_sections(text: str, file: InputFileKind) -> InputSections:
    """Split CASTEP input text into its scalar keywords and blocks.

    Lenient by design: it reads a file only to compare it, so an unterminated
    block keeps the lines it gathered and a stray ``%ENDBLOCK`` is ignored
    rather than raising. Use :func:`~mufinder.castep_io.cell_parser.parse_cell_text`
    or :func:`~mufinder.castep_io.param_parser.parse_param_text` to validate.
    """

    scalars: dict[str, str] = {}
    blocks: dict[str, tuple[str, ...]] = {}
    block_name: str | None = None
    block_lines: list[str] = []
    for raw_line in text.splitlines():
        line = _strip_comment(raw_line.strip())
        if not line:
            continue
        words = line.split()
        marker = words[0].upper()
        if marker == "%BLOCK":
            if block_name is not None:
                blocks[block_name] = tuple(block_lines)
            # A header with no name opens nothing; anything after the name is ignored.
            block_name = canonical_keyword_name(file, words[1]) if len(words) > 1 else None
            block_lines = []
            continue
        if marker == "%ENDBLOCK":
            if block_name is not None:
                blocks[block_name] = tuple(block_lines)
            block_name = None
            continue
        if block_name is not None:
            block_lines.append(" ".join(line.split()))
            continue
        split = _split_assignment(line)
        if split is None:
            continue
        raw_name, raw_value = split
        scalars[canonical_keyword_name(file, raw_name)] = " ".join(raw_value.split())
    if block_name is not None:
        blocks[block_name] = tuple(block_lines)
    return InputSections(scalars=scalars, blocks=blocks)


#: Blocks whose non-numeric tokens carry case-sensitive filesystem paths.
CASE_SENSITIVE_BLOCKS = frozenset({"species_pot"})

#: Keywords where ``DEFAULT`` is a case-insensitive sentinel but other values are file paths.
_CONTINUATION_KEYWORDS = frozenset({"continuation", "reuse"})


#: Units a physical value compares in: each unit's quantity and its size in
#: the quantity's reference unit (eV, Å, Å⁻¹, eV/Å). A unit not listed
#: compares by name.
_UNIT_SCALES: dict[str, tuple[str, float]] = {
    "ev": ("energy", 1.0),
    "mev": ("energy", 1.0 / MEV_PER_EV),
    "ha": ("energy", HARTREE_EV),
    "hartree": ("energy", HARTREE_EV),
    "mha": ("energy", HARTREE_EV / MEV_PER_EV),
    "ry": ("energy", HARTREE_EV / 2.0),
    "mry": ("energy", HARTREE_EV / 2.0 / MEV_PER_EV),
    "ang": ("length", 1.0),
    "bohr": ("length", BOHR_RADIUS_ANGSTROM),
    "a0": ("length", BOHR_RADIUS_ANGSTROM),
    "1/ang": ("inverse length", 1.0),
    "1/bohr": ("inverse length", 1.0 / BOHR_RADIUS_ANGSTROM),
    "ev/ang": ("force", 1.0),
    "ha/bohr": ("force", HARTREE_EV / BOHR_RADIUS_ANGSTROM),
}


#: How far apart, relatively, two values in different units of one quantity
#: may be and still be the same value: the writers give 12 significant figures.
_CONVERTED_TOLERANCE = 1e-10


@dataclass(frozen=True, eq=False)
class _PhysicalValue:
    """A physical value as it compares: exactly in one unit, converted across units.

    Two values in the same unit are equal only when their numbers are, as on
    any other line. Values in two units of one quantity are equal when they
    agree, in the quantity's reference unit, to the precision the writers
    give, so ``500 eV`` and the same cutoff written in Ha are one value.
    """

    value: float
    unit: str
    quantity: str | None
    reference: float

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, _PhysicalValue):
            return NotImplemented
        if self.unit == other.unit:
            return self.value == other.value
        if self.quantity is None or self.quantity != other.quantity:
            return False
        return math.isclose(self.reference, other.reference, rel_tol=_CONVERTED_TOLERANCE)

    def __hash__(self) -> int:
        return hash(self.quantity or self.unit)


def _comparable_physical(value: float, unit: str) -> _PhysicalValue:
    """Return a physical value as it compares (:class:`_PhysicalValue`)."""

    name = "".join(unit.split()).casefold()
    scale = _UNIT_SCALES.get(name)
    if scale is None:
        return _PhysicalValue(float(value), name, None, float(value))
    quantity, size = scale
    return _PhysicalValue(float(value), name, quantity, float(value) * size)


def _comparable_parsed_value(
    file: InputFileKind,
    canonical: str,
    value: object,
    *,
    unit: str | None,
    value_type: str | None,
) -> object:
    if isinstance(value, ValueWithUnit):
        return _comparable_physical(float(value.value), value.unit)
    if isinstance(value, bool):
        return ("bool", value)
    if isinstance(value, (int, float)):
        if unit:
            return _comparable_physical(float(value), unit)
        return ("number", float(value))
    if isinstance(value, str):
        stripped = value.strip()
        if canonical in _CONTINUATION_KEYWORDS and stripped.upper() == "DEFAULT":
            return ("str", "DEFAULT")
        if value_type == "enum":
            return ("str", stripped.upper())
        # Preserve exact case for text/file-reference scalars (e.g. CONTINUATION paths).
        return ("str", stripped)
    if isinstance(value, (list, tuple)):
        if value_type == "int_triplet":
            try:
                return ("triplet", tuple(int(entry) for entry in value))
            except (TypeError, ValueError):
                pass
        return (
            "seq",
            tuple(
                _comparable_parsed_value(file, canonical, entry, unit=None, value_type=None)
                for entry in value
            ),
        )
    if isinstance(value, dict):
        return (
            "dict",
            tuple(
                sorted(
                    (
                        str(k),
                        _comparable_parsed_value(file, canonical, v, unit=None, value_type=None),
                    )
                    for k, v in value.items()
                )
            ),
        )
    return ("raw", str(value))


def comparable_scalar_value(file: InputFileKind, name: str, value: object) -> object:
    """Return a canonical comparison key for one CASTEP scalar value.

    Numeric formatting (``500 eV`` vs ``500.0 eV``), default units, unit case,
    units CASTEP converts between (``500 eV`` vs ``18.374 Ha``),
    booleans and CASTEP enum case are normalised; case-sensitive text values
    such as ``CONTINUATION`` / ``REUSE`` file references keep their exact case
    (except the ``DEFAULT`` sentinel).
    """

    canonical = canonical_keyword_name(file, name)
    spec = get_keyword_spec(file, canonical)
    unit = spec.unit if spec is not None else None
    value_type = str(spec.value_type) if spec is not None else None
    if isinstance(value, str):
        try:
            parsed = parse_param_value(value, spec)
        except ValueError:
            parsed = value.strip()
        if parsed is None:
            parsed = True if (spec is not None and spec.kind == "flag") else ""
        return _comparable_parsed_value(file, canonical, parsed, unit=unit, value_type=value_type)
    return _comparable_parsed_value(file, canonical, value, unit=unit, value_type=value_type)


def _comparable_token(token: str, *, case_sensitive: bool = False) -> object:
    try:
        return float(token)
    except ValueError:
        return token if case_sensitive else token.casefold()


def comparable_block_lines(name: str, lines: tuple[str, ...]) -> tuple[tuple[object, ...], ...]:
    """Return a canonical comparison key for one CASTEP block's lines.

    Numeric tokens compare by float value; non-numeric tokens preserve case in
    :data:`CASE_SENSITIVE_BLOCKS` (such as ``SPECIES_POT`` pseudopotential
    filenames) and fold case elsewhere.
    """

    case_sensitive = name.strip().lower() in CASE_SENSITIVE_BLOCKS
    return tuple(
        tuple(_comparable_token(token, case_sensitive=case_sensitive) for token in line.split())
        for line in lines
    )


def _comparable_scalar(file: InputFileKind, name: str, value: str) -> object:
    return comparable_scalar_value(file, name, value)


def _comparable_block(name: str, lines: tuple[str, ...]) -> tuple[tuple[object, ...], ...]:
    return comparable_block_lines(name, lines)


def diff_input_text(
    old_text: str,
    new_text: str,
    file: InputFileKind,
    *,
    ignored_blocks: frozenset[str] = frozenset(),
) -> tuple[InputKeywordChange, ...]:
    """Return the keywords and blocks added, changed or removed in one input file.

    Changes are ordered by keyword name. Blocks named in ``ignored_blocks``
    (canonical lowercase names) are left out.
    """

    old = split_input_sections(old_text, file)
    new = split_input_sections(new_text, file)
    changes: list[InputKeywordChange] = []

    for name in sorted(set(old.scalars) | set(new.scalars) | set(old.blocks) | set(new.blocks)):
        if name in ignored_blocks:
            continue
        is_block = name in old.blocks or name in new.blocks
        if is_block:
            old_lines = old.blocks.get(name)
            new_lines = new.blocks.get(name)
            same = (
                old_lines is not None
                and new_lines is not None
                and _comparable_block(name, old_lines) == _comparable_block(name, new_lines)
            )
        else:
            old_value = old.scalars.get(name)
            new_value = new.scalars.get(name)
            old_lines = None if old_value is None else (old_value,)
            new_lines = None if new_value is None else (new_value,)
            same = (
                old_value is not None
                and new_value is not None
                and _comparable_scalar(file, name, old_value)
                == _comparable_scalar(file, name, new_value)
            )
        if same:
            continue
        if old_lines is None:
            change: KeywordChangeKind = "Added"
        elif new_lines is None:
            change = "Removed"
        else:
            change = "Changed"
        changes.append(
            InputKeywordChange(
                file=file,
                keyword=name.upper(),
                change=change,
                is_block=is_block,
                old_lines=old_lines or (),
                new_lines=new_lines or (),
            )
        )
    return tuple(changes)


def diff_job_inputs(old: JobInputTexts, new: JobInputTexts) -> tuple[InputKeywordChange, ...]:
    """Return every keyword and block change across a job's ``.cell`` and ``.param``.

    ``.cell`` changes come first, then ``.param`` changes, each ordered by
    keyword name. The ``.cell`` structure blocks are left out.
    """

    return diff_input_text(
        old.cell, new.cell, "cell", ignored_blocks=GEOMETRY_BLOCKS
    ) + diff_input_text(old.param, new.param, "param")


def read_job_inputs(directory: Path, seed_name: str) -> JobInputTexts | None:
    """Read ``{seed_name}.cell`` and ``{seed_name}.param`` from ``directory``.

    Returns ``None`` when either file is missing or unreadable.
    """

    try:
        return JobInputTexts(
            cell=(directory / f"{seed_name}.cell").read_text(encoding="utf-8"),
            param=(directory / f"{seed_name}.param").read_text(encoding="utf-8"),
        )
    except (OSError, UnicodeDecodeError):
        return None


def write_job_inputs(directory: Path, seed_name: str, inputs: JobInputTexts) -> None:
    """Write ``inputs`` as ``{seed_name}.cell`` and ``{seed_name}.param`` in ``directory``.

    Written as the workflow writes a job's inputs (UTF-8, ``\\n`` line ends), so the
    ``.param`` is fresh, as a rewritten input always is.
    """

    (directory / f"{seed_name}.cell").write_text(inputs.cell, encoding="utf-8", newline="\n")
    (directory / f"{seed_name}.param").write_text(inputs.param, encoding="utf-8", newline="\n")


def _input_entries(text: str, file: InputFileKind) -> list[tuple[str | None, list[str]]]:
    """Split ``text`` into entries ``(canonical name, raw lines)``, in file order.

    A scalar keyword is one line; a block runs from its ``%BLOCK`` line to its
    ``%ENDBLOCK`` line. Blank and comment lines, and anything else that names no
    keyword, are entries with no name.
    """

    entries: list[tuple[str | None, list[str]]] = []
    block: tuple[str | None, list[str]] | None = None
    for raw_line in text.splitlines():
        line = _strip_comment(raw_line.strip())
        words = line.split()
        marker = words[0].upper() if words else ""
        if block is not None:
            block[1].append(raw_line)
            if marker == "%ENDBLOCK":
                entries.append(block)
                block = None
            continue
        if marker == "%BLOCK":
            name = canonical_keyword_name(file, words[1]) if len(words) > 1 else None
            block = (name, [raw_line])
            continue
        split = _split_assignment(line) if line else None
        if split is None or marker == "%ENDBLOCK":
            entries.append((None, [raw_line]))
            continue
        entries.append((canonical_keyword_name(file, split[0]), [raw_line]))
    if block is not None:
        entries.append(block)
    return entries


def with_exclusive_partners(names: Collection[str]) -> frozenset[str]:
    """Return ``names`` with every keyword that cannot be set together with one of them.

    ``names`` are keyword names in any case, of either file; the result holds
    canonical names (``cut_off_energy`` brings ``basis_precision``,
    ``kpoint_mp_grid`` brings ``kpoint_mp_spacing``).
    """

    result: set[str] = set()
    for file in ("cell", "param"):
        for name in names:
            canonical = canonical_keyword_name(file, str(name))
            result.add(canonical)
            spec = get_keyword_spec(file, canonical)
            if spec is not None:
                result.update(exclusive_partner_names(spec))
    return frozenset(result)


def _overlay_text(base: str, new: str, names: frozenset[str], file: InputFileKind) -> str:
    new_entries = {name: lines for name, lines in _input_entries(new, file) if name in names}
    lines: list[str] = []
    placed: set[str] = set()
    for name, entry_lines in _input_entries(base, file):
        if name is None or name not in names:
            lines.extend(entry_lines)
            continue
        if name in new_entries and name not in placed:
            lines.extend(new_entries[name])
            placed.add(name)
    for name, entry_lines in new_entries.items():
        if name not in placed:
            lines.extend(entry_lines)
    text = "\n".join(lines)
    return f"{text}\n" if text and (base.endswith("\n") or not base) else text


_POSITION_BLOCK_NAMES = frozenset({"positions_frac", "positions_abs"})
_SPIN_TOKEN_RE = re.compile(
    r"\s+SPIN\s*[:=](?:\s*[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eEdD][-+]?\d+)?)?",
    re.IGNORECASE,
)


def _split_inline_comment(line: str) -> tuple[str, str, str]:
    """Return ``(code, gap_before_comment, comment)`` for one CASTEP line."""

    comment_index = -1
    for marker in ("#", "!"):
        index = line.find(marker)
        if index != -1 and (comment_index == -1 or index < comment_index):
            comment_index = index
    if comment_index == -1:
        return line.rstrip(), "", ""
    prefix = line[:comment_index]
    code = prefix.rstrip()
    gap = prefix[len(code) :]
    return code, gap, line[comment_index:]


def _is_atom_position_line(line: str) -> bool:
    code, _gap, _comment = _split_inline_comment(line)
    tokens = code.split()
    return len(tokens) >= 4 and not tokens[0].startswith("%")


def _extract_spin_token(line: str) -> str | None:
    code, _gap, _comment = _split_inline_comment(line)
    match = _SPIN_TOKEN_RE.search(code)
    return match.group(0).strip() if match is not None else None


def _replace_spin_token(line: str, new_token: str | None) -> str:
    code, gap, comment = _split_inline_comment(line)
    cleaned = _SPIN_TOKEN_RE.sub("", code).rstrip()
    if new_token is not None:
        cleaned = f"{cleaned} {new_token}"
    return f"{cleaned}{gap}{comment}"


def _overlay_position_spins(base_cell: str, new_cell: str) -> str:
    """Update per-atom ``SPIN=`` tokens in ``base_cell`` from ``new_cell``.

    Atomic coordinates, species, comments and unrelated tokens stay as written
    in ``base_cell``; only ``SPIN=`` tokens on matching position-block atom
    rows are added, changed or removed.
    """

    new_spins: dict[str, list[str | None]] = {}
    for name, entry_lines in _input_entries(new_cell, "cell"):
        if name not in _POSITION_BLOCK_NAMES or len(entry_lines) < 2:
            continue
        new_spins[name] = [
            _extract_spin_token(line) for line in entry_lines[1:-1] if _is_atom_position_line(line)
        ]
    if not new_spins:
        return base_cell

    lines: list[str] = []
    for name, entry_lines in _input_entries(base_cell, "cell"):
        target_spins = new_spins.get(name) if name is not None else None
        if target_spins is None or len(entry_lines) < 2:
            lines.extend(entry_lines)
            continue
        atom_positions = [
            index
            for index in range(1, len(entry_lines) - 1)
            if _is_atom_position_line(entry_lines[index])
        ]
        if len(atom_positions) != len(target_spins):
            lines.extend(entry_lines)
            continue
        updated = list(entry_lines)
        for line_index, spin_token in zip(atom_positions, target_spins, strict=True):
            updated[line_index] = _replace_spin_token(updated[line_index], spin_token)
        lines.extend(updated)
    text = "\n".join(lines)
    return f"{text}\n" if text and (base_cell.endswith("\n") or not base_cell) else text


GeometryPart = Literal["lattice", "positions", "spins"]

_LATTICE_BLOCK_NAMES = frozenset({"lattice_cart", "lattice_abc"})


def geometry_differences(old_cell: str, new_cell: str) -> frozenset[GeometryPart]:
    """Return which parts of the structure differ between two ``.cell`` texts.

    ``lattice`` for the ``LATTICE_CART`` / ``LATTICE_ABC`` blocks, ``positions``
    for the atoms of ``POSITIONS_FRAC`` / ``POSITIONS_ABS``, and ``spins`` for
    their per-atom ``SPIN=`` values. Numbers compare by value, as
    :func:`comparable_block_lines` compares them.
    """

    old = split_input_sections(old_cell, "cell").blocks
    new = split_input_sections(new_cell, "cell").blocks
    parts: set[GeometryPart] = set()
    for name in _LATTICE_BLOCK_NAMES:
        old_lines, new_lines = old.get(name), new.get(name)
        if (old_lines is None) != (new_lines is None) or (
            old_lines is not None
            and new_lines is not None
            and comparable_block_lines(name, old_lines) != comparable_block_lines(name, new_lines)
        ):
            parts.add("lattice")
    for name in _POSITION_BLOCK_NAMES:
        old_lines, new_lines = old.get(name), new.get(name)
        if old_lines is None and new_lines is None:
            continue
        if old_lines is None or new_lines is None:
            parts.add("positions")
            continue
        if comparable_block_lines(
            name, tuple(_replace_spin_token(line, None) for line in old_lines)
        ) != comparable_block_lines(
            name, tuple(_replace_spin_token(line, None) for line in new_lines)
        ):
            parts.add("positions")
        if [_comparable_spin(line) for line in old_lines] != [
            _comparable_spin(line) for line in new_lines
        ]:
            parts.add("spins")
    return frozenset(parts)


def _comparable_spin(line: str) -> float | None:
    token = _extract_spin_token(line)
    if token is None:
        return None
    value = token.split("=", 1)[-1].split(":", 1)[-1].strip()
    try:
        return float(value.replace("d", "e").replace("D", "e"))
    except ValueError:
        return None


def overlay_job_inputs(
    base: JobInputTexts, new: JobInputTexts, names: Collection[str]
) -> JobInputTexts:
    """Return ``base`` with the keywords and blocks ``names`` taken from ``new``.

    Every other line of ``base`` is kept exactly as written. A named keyword or
    block replaces the one in ``base`` where it stands, is appended when ``base``
    lacks it, and is dropped when ``new`` lacks it. A name carries its exclusive
    partners with it (:func:`with_exclusive_partners`), so the result never
    holds both members of an either-or pair. When ``spin_polarized`` is taken,
    per-atom ``SPIN=`` tokens in ``POSITIONS_FRAC`` / ``POSITIONS_ABS`` are
    updated from ``new`` without changing the atomic coordinates in ``base``.
    ``names`` are keyword names in any case, of either file.
    """

    taken = with_exclusive_partners(names)
    cell = _overlay_text(base.cell, new.cell, taken, "cell")
    if "spin_polarized" in taken:
        cell = _overlay_position_spins(cell, new.cell)
    return JobInputTexts(
        cell=cell,
        param=_overlay_text(base.param, new.param, taken, "param"),
    )


__all__ = [
    "CASE_SENSITIVE_BLOCKS",
    "InputKeywordChange",
    "InputSections",
    "JobInputTexts",
    "comparable_block_lines",
    "comparable_scalar_value",
    "diff_input_text",
    "diff_job_inputs",
    "geometry_differences",
    "overlay_job_inputs",
    "read_job_inputs",
    "split_input_sections",
    "with_exclusive_partners",
    "write_job_inputs",
]
