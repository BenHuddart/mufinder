"""Tests for finding the file a completed result refers to."""

from __future__ import annotations

import os
from pathlib import Path
import shutil

import pytest

from mufinder.domain.models import Result
from mufinder.services.result_files import (
    BAND_FILE_KEY,
    PHONON_FILE_KEY,
    ResultFileNotFoundError,
    record_located_phonon_file,
    resolve_result_file,
    stored_result_file,
)
from mufinder.services.project_service import ProjectService

RELATIVE = "files/quantum_corrections/example/example.phonon"
WINDOWS_RELATIVE = RELATIVE.replace("/", "\\")


def _write(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("phonon", encoding="utf-8")
    return path


def _result(raw: object, *outputs: str) -> Result:
    return Result(data={PHONON_FILE_KEY: raw}, output_files=list(outputs))


def _resolve(result: Result, root: Path) -> Path | None:
    return resolve_result_file(result, PHONON_FILE_KEY, root)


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
    assert _resolve(_result(raw, "files/example.castep", output), root) == expected


def test_each_key_reads_its_own_file_and_names_it(root: Path) -> None:
    band = "files/energy_barriers_neb/hop/hop_farm001.ts"
    result = Result(
        data={
            PHONON_FILE_KEY: rf"C:\work\{WINDOWS_RELATIVE}",
            BAND_FILE_KEY: "C:\\work\\" + band.replace("/", "\\"),
        },
        output_files=[RELATIVE, band],
    )
    expected = _write(root / band)
    assert resolve_result_file(result, BAND_FILE_KEY, root) == expected
    with pytest.raises(ResultFileNotFoundError, match="Could not find phonon file"):
        _resolve(result, root)
    expected.unlink()
    with pytest.raises(ResultFileNotFoundError, match="Could not find NEB band file"):
        resolve_result_file(result, BAND_FILE_KEY, root)


def test_a_result_without_a_reference_resolves_to_none(root: Path) -> None:
    assert _resolve(_result(""), root) is None
    assert _resolve(Result(), root) is None


def test_a_relocated_saved_project_ignores_the_old_folder(tmp_path: Path) -> None:
    service = ProjectService()
    document = service.create_project(tmp_path / "Old.mufinder", "Demo")
    old_file = _write(document.project_root / RELATIVE)
    listed = _result(str(old_file), RELATIVE)
    unlisted = _result(str(old_file))
    portable = _result(stored_result_file(old_file, document.project_root))
    for result in (listed, unlisted, portable):
        document.results[result.id] = result
    service.save_project(document)
    new_root = tmp_path / "New.mufinder"
    shutil.copytree(document.project_root, new_root)

    moved = service.load_project(new_root)
    assert portable.data["phonon_file"] == RELATIVE
    for result in (listed, portable):
        assert _resolve(moved.results[result.id], new_root) == new_root / RELATIVE
    with pytest.raises(ResultFileNotFoundError, match="in another project"):
        _resolve(moved.results[unlisted.id], new_root)

    (new_root / RELATIVE).unlink()
    for result in (listed, portable):
        with pytest.raises(ResultFileNotFoundError, match="Could not find phonon file"):
            _resolve(moved.results[result.id], new_root)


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
    with pytest.raises(ResultFileNotFoundError, match="Could not find phonon file"):
        _resolve(_result(raw, *outputs), root)


def test_two_listed_files_of_the_same_name_are_ambiguous(root: Path) -> None:
    other = "files/quantum_corrections/other/example.phonon"
    expected = _write(root / RELATIVE)
    _write(root / other)
    with pytest.raises(ResultFileNotFoundError, match="More than one file"):
        _resolve(_result(r"C:\work\example.phonon", RELATIVE, other), root)
    # The one that spells the end of the reference is the one it was written for.
    raw = rf"C:\work\{WINDOWS_RELATIVE}"
    assert _resolve(_result(raw, RELATIVE, other), root) == expected


@pytest.mark.skipif(os.name == "nt", reason="Backslashes in POSIX names")
def test_a_literal_backslash_name_competes_with_nested_folders(root: Path) -> None:
    literal = _write(root / WINDOWS_RELATIVE)
    assert _resolve(_result(WINDOWS_RELATIVE), root) == literal
    _write(root / RELATIVE)
    with pytest.raises(ResultFileNotFoundError, match="More than one file"):
        _resolve(_result(WINDOWS_RELATIVE), root)
    assert _resolve(_result(stored_result_file(literal, root)), root) == literal


def test_a_linked_job_folder_is_followed_unless_it_is_another_projects(
    root: Path, folder_symlinks
) -> None:
    raw = rf"C:\work\{WINDOWS_RELATIVE}"
    scratch = _write(root.parent / "scratch" / "example.phonon").parent
    link = (root / RELATIVE).parent
    link.parent.mkdir(parents=True)
    link.symlink_to(scratch, target_is_directory=True)
    assert _resolve(_result(raw, RELATIVE), root) == root / RELATIVE

    (scratch / "project.json").touch()
    with pytest.raises(ResultFileNotFoundError):
        _resolve(_result(raw, RELATIVE), root)


def test_external_references_are_kept(root: Path) -> None:
    external = _write(root.parent / "archive" / "example.phonon")
    _write(root / RELATIVE)
    stored = stored_result_file(external, root)
    assert stored == str(external)
    assert _resolve(_result(stored, RELATIVE), root) == external


def test_a_located_file_resolves_even_in_another_project(root: Path) -> None:
    result = _result(r"C:\work\example.phonon", RELATIVE)
    inside = _write(root / "files" / "kept" / "example.phonon")
    record_located_phonon_file(result, inside, root)
    assert result.data["phonon_file"] == "files/kept/example.phonon"
    assert result.output_files == [RELATIVE]
    assert _resolve(result, root) == inside

    elsewhere = _write(root.parent / "Other.mufinder" / RELATIVE)
    (root.parent / "Other.mufinder" / "project.json").touch()
    record_located_phonon_file(result, elsewhere, root)
    assert _resolve(result, root) == elsewhere
