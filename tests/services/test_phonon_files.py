"""Tests for finding the ``.phonon`` file a quantum-phonon result refers to."""

from __future__ import annotations

import os
from pathlib import Path
import shutil

import pytest

from mufinder.domain.models import Result
from mufinder.services.phonon_files import (
    PhononFileNotFoundError,
    record_located_phonon_file,
    resolve_phonon_file,
    stored_phonon_file,
)
from mufinder.services.project_service import ProjectService

RELATIVE = "files/quantum_corrections/example/example.phonon"
WINDOWS_RELATIVE = RELATIVE.replace("/", "\\")


def _write(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("phonon", encoding="utf-8")
    return path


def _result(raw: object, *outputs: str) -> Result:
    return Result(data={"phonon_file": raw}, output_files=list(outputs))


@pytest.fixture
def root(tmp_path: Path) -> Path:
    path = tmp_path / "Demo.mufinder"
    path.mkdir()
    return path


@pytest.mark.parametrize(
    "raw",
    [
        f"C:\\work\\Demo.mufinder\\{WINDOWS_RELATIVE}",
        f"\\\\host\\share\\Demo.mufinder\\{WINDOWS_RELATIVE}",
        f"/Users/someone/Demo.mufinder/{RELATIVE}",
        WINDOWS_RELATIVE,
        RELATIVE,
    ],
)
@pytest.mark.parametrize("output", [RELATIVE, WINDOWS_RELATIVE])
def test_references_written_on_either_platform_resolve(root: Path, raw: str, output: str) -> None:
    expected = _write(root / RELATIVE)
    _write(root / "files/quantum_corrections/another/example.phonon")
    assert resolve_phonon_file(_result(raw, "files/example.castep", output), root) == expected


def test_a_result_without_a_reference_resolves_to_none(root: Path) -> None:
    assert resolve_phonon_file(_result(""), root) is None
    assert resolve_phonon_file(Result(), root) is None


def test_a_relocated_saved_project_ignores_the_old_folder(tmp_path: Path) -> None:
    service = ProjectService()
    document = service.create_project(tmp_path / "Old.mufinder", "Demo")
    old_file = _write(document.project_root / RELATIVE)
    listed = _result(str(old_file), RELATIVE)
    unlisted = _result(str(old_file))
    portable = _result(stored_phonon_file(old_file, document.project_root))
    for result in (listed, unlisted, portable):
        document.results[result.id] = result
    service.save_project(document)
    new_root = tmp_path / "New.mufinder"
    shutil.copytree(document.project_root, new_root)

    moved = service.load_project(new_root)
    assert portable.data["phonon_file"] == RELATIVE
    for result in (listed, portable):
        assert resolve_phonon_file(moved.results[result.id], new_root) == new_root / RELATIVE
    with pytest.raises(PhononFileNotFoundError, match="in another project"):
        resolve_phonon_file(moved.results[unlisted.id], new_root)

    (new_root / RELATIVE).unlink()
    for result in (listed, portable):
        with pytest.raises(PhononFileNotFoundError, match="Could not find phonon file"):
            resolve_phonon_file(moved.results[result.id], new_root)


@pytest.mark.parametrize(
    ("raw", "outputs"),
    [
        # Another run's file has the same name, but the result does not list it.
        (r"C:\work\example.phonon", ()),
        (r"C:\work\example.phonon", ("files/quantum_corrections/other/other.phonon",)),
        ("../outside/example.phonon", ()),
        (r"..\outside\example.phonon", (r"..\outside\example.phonon",)),
        ("bad\0name.phonon", ()),
        (".", ()),
    ],
)
def test_unproven_and_escaping_references_are_missing(
    root: Path, raw: str, outputs: tuple[str, ...]
) -> None:
    _write(root / RELATIVE)
    _write(root / "files/quantum_corrections/other/other.phonon")
    _write(root.parent / "outside" / "example.phonon")
    with pytest.raises(PhononFileNotFoundError, match="Could not find phonon file"):
        resolve_phonon_file(_result(raw, *outputs), root)


def test_two_listed_files_of_the_same_name_are_ambiguous(root: Path) -> None:
    other = "files/quantum_corrections/other/example.phonon"
    expected = _write(root / RELATIVE)
    _write(root / other)
    with pytest.raises(PhononFileNotFoundError, match="More than one file"):
        resolve_phonon_file(_result(r"C:\work\example.phonon", RELATIVE, other), root)
    # The one that spells the end of the reference is the one it was written for.
    raw = rf"C:\work\{WINDOWS_RELATIVE}"
    assert resolve_phonon_file(_result(raw, RELATIVE, other), root) == expected


@pytest.mark.skipif(os.name == "nt", reason="Backslashes in POSIX names")
def test_a_literal_backslash_name_competes_with_nested_folders(root: Path) -> None:
    literal = _write(root / WINDOWS_RELATIVE)
    assert resolve_phonon_file(_result(WINDOWS_RELATIVE), root) == literal
    _write(root / RELATIVE)
    with pytest.raises(PhononFileNotFoundError, match="More than one file"):
        resolve_phonon_file(_result(WINDOWS_RELATIVE), root)
    assert resolve_phonon_file(_result(stored_phonon_file(literal, root)), root) == literal


def test_a_linked_job_folder_is_followed_unless_it_is_another_projects(
    root: Path, folder_symlinks
) -> None:
    raw = rf"C:\work\{WINDOWS_RELATIVE}"
    scratch = _write(root.parent / "scratch" / "example.phonon").parent
    link = (root / RELATIVE).parent
    link.parent.mkdir(parents=True)
    link.symlink_to(scratch, target_is_directory=True)
    assert resolve_phonon_file(_result(raw, RELATIVE), root) == root / RELATIVE

    (scratch / "project.json").touch()
    with pytest.raises(PhononFileNotFoundError):
        resolve_phonon_file(_result(raw, RELATIVE), root)


def test_external_references_are_kept(root: Path) -> None:
    external = _write(root.parent / "archive" / "example.phonon")
    _write(root / RELATIVE)
    stored = stored_phonon_file(external, root)
    assert stored == str(external)
    assert resolve_phonon_file(_result(stored, RELATIVE), root) == external


def test_a_located_file_resolves_even_in_another_project(root: Path) -> None:
    result = _result(r"C:\work\example.phonon", RELATIVE)
    inside = _write(root / "files" / "kept" / "example.phonon")
    record_located_phonon_file(result, inside, root)
    assert result.data["phonon_file"] == "files/kept/example.phonon"
    assert result.output_files == [RELATIVE]
    assert resolve_phonon_file(result, root) == inside

    elsewhere = _write(root.parent / "Other.mufinder" / RELATIVE)
    (root.parent / "Other.mufinder" / "project.json").touch()
    record_located_phonon_file(result, elsewhere, root)
    assert resolve_phonon_file(result, root) == elsewhere
