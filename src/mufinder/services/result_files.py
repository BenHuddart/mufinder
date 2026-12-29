"""Which file on disk a completed result's payload refers to.

A result records a file it was read from under a key of its ``data``, such as
``phonon_file``. :func:`stored_result_file` writes that reference and
:func:`resolve_result_file` reads it, including the absolute and native-separator
references of projects that have since moved to another folder or platform.
"""

from __future__ import annotations

import math
import os
from pathlib import Path, PureWindowsPath

from mufinder.domain.models import Result
from mufinder.science.quantum_phonons import PhononCalculation
from mufinder.services.job_paths import resolved_path, stored_output_directory

PHONON_FILE_KEY = "phonon_file"
BAND_FILE_KEY = "transition_state_file"

#: What messages call the file under each key.
_FILE_NOUNS = {PHONON_FILE_KEY: "phonon file", BAND_FILE_KEY: "NEB band file"}


class ResultFileNotFoundError(ValueError):
    """A file a result recorded is missing, or several files could be it.

    ``short`` names the file alone, for places too narrow for its path.
    """

    def __init__(self, reason: str, path: str | Path) -> None:
        super().__init__(f"{reason}:\n{path}")
        self.short = f"{reason}:\n{PureWindowsPath(path).name}"


def stored_result_file(path: Path, project_root: Path) -> str:
    """Return the reference to store: project-relative with ``/``, or the external path."""

    if not path.is_relative_to(project_root):
        real_path, real_root = resolved_path(path), resolved_path(project_root)
        if real_path.is_relative_to(real_root):
            path, project_root = real_path, real_root
    return stored_output_directory(path, project_root)


def record_located_phonon_file(result: Result, path: Path, project_root: Path) -> None:
    """Make ``path``, which the user picked, the phonon file of ``result``.

    A file outside the project is also listed in ``output_files``, which marks the
    reference as external on purpose rather than left behind by a moved project.
    """

    stored = stored_result_file(path, project_root)
    result.data[PHONON_FILE_KEY] = stored
    if Path(stored).is_absolute() and stored not in result.output_files:
        result.output_files.append(stored)


def phonon_matches_result(calculation: PhononCalculation, result: Result) -> bool:
    """Return whether ``calculation`` has the Gamma frequencies ``result`` recorded.

    A result that recorded none matches any calculation.
    """

    recorded = result.data.get("phonon_mode_eigenvalues_cm")
    if not isinstance(recorded, list) or not recorded:
        return True
    found = calculation.gamma_point().frequencies_cm
    return len(found) == len(recorded) and all(
        math.isclose(float(a), float(b), abs_tol=1e-3) for a, b in zip(found, recorded, strict=True)
    )


def _is_file(path: Path) -> bool:
    try:
        return path.is_file()
    except OSError:
        return False


def _local_paths(project_root: Path, raw: str) -> list[Path]:
    """Return the places inside the project a relative ``raw`` can mean, on any platform.

    Backslashes separate folders in a reference written on Windows. On POSIX they can
    also be literal, and are only literal after the leading ``./`` that
    :func:`~mufinder.services.job_paths.stored_output_directory` marks them with.
    """

    windows = PureWindowsPath(raw)
    if "\0" in raw or windows.anchor or ".." in windows.parts:
        return []
    nested = project_root.joinpath(*windows.parts)
    if os.name == "nt" or "\\" not in raw:
        return [nested]
    literal = project_root / raw
    return [literal] if raw.startswith("./") else [literal, nested]


def _in_another_project(path: Path, project_root: Path) -> bool:
    real_path = resolved_path(path)
    if real_path.is_relative_to(resolved_path(project_root)):
        return False
    return any(_is_file(folder / "project.json") for folder in real_path.parents)


def resolve_result_file(result: Result, key: str, project_root: Path) -> Path | None:
    """Return the existing file ``result`` records under ``key``, or ``None`` without one.

    A reference inside the project, or to an external file, is used as it is. An
    absolute reference is not followed when it ends in one of the result's own
    project-relative ``output_files``, or leads into another project: the project
    moved, and the old folder may still be there. The file then comes from the files
    of the same name among the result's own outputs, never from a search of the
    project.

    Raises :class:`ResultFileNotFoundError` with a user-facing reason when no file,
    or more than one, fits.
    """

    raw = result.data.get(key) if isinstance(result.data, dict) else None
    if not isinstance(raw, str) or not raw.strip():
        return None
    raw = raw.strip()
    noun = _FILE_NOUNS[key]
    ambiguous = ResultFileNotFoundError(
        f"More than one file in this project could be the {noun}", raw
    )
    direct = [path for path in _local_paths(project_root, raw) if _is_file(path)]
    if len(direct) > 1:
        raise ambiguous
    if direct:
        return direct[0]

    reference = PureWindowsPath(raw)
    parts = reference.parts
    outputs = [
        name
        for name in result.output_files
        if isinstance(name, str) and PureWindowsPath(name).name == reference.name
    ]
    # The outputs that spell the end of the reference are the ones it was written for.
    relative = [name for name in outputs if _local_paths(project_root, name)]
    ending = [
        name
        for name in relative
        if parts[-len(PureWindowsPath(name).parts) :] == PureWindowsPath(name).parts
    ]

    native = Path(raw)
    stale = native.is_absolute() and _is_file(native)
    if stale:
        inside = ".." not in native.parts and native.is_relative_to(project_root)
        if inside or raw in outputs:
            return native
        if not ending and not _in_another_project(native, project_root):
            return native

    own = {
        path
        for name in ending or relative
        for path in _local_paths(project_root, name)
        if _is_file(path) and not _in_another_project(path, project_root)
    }
    if len(own) > 1:
        raise ambiguous
    if own:
        return own.pop()
    if stale and not ending:
        raise ResultFileNotFoundError(f"The recorded {noun} is in another project", raw)
    expected = _local_paths(project_root, ending[0])[-1] if ending else raw
    raise ResultFileNotFoundError(f"Could not find {noun}", expected)
