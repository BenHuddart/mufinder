"""The check that the release and preview builds run on the packaged application."""

from __future__ import annotations

import pytest

from mufinder.app import self_test

pytestmark = pytest.mark.gui


@pytest.fixture
def checks(monkeypatch):
    names = ("_load_lazy_modules", "_load_vtk_modules", "_read_structure_data", "_draw_structure")
    ran: list[str] = []

    def stand_in(name):
        def check() -> None:
            ran.append(name)

        check.__name__ = name
        return check

    for name in names:
        monkeypatch.setattr(self_test, name, stand_in(name))
    return ran


@pytest.mark.parametrize("draw", [True, False])
def test_a_complete_installation_passes_and_draws_only_when_asked(checks, tmp_path, draw) -> None:
    report = tmp_path / "report.txt"

    assert self_test.run_self_test(report, draw=draw) == 0

    text = report.read_text(encoding="utf-8")
    assert ("_draw_structure" in checks) is draw
    assert text.count("passed:") == (4 if draw else 3)
    assert "FAILED" not in text and "started" not in text


def test_a_failed_check_is_reported_and_the_rest_still_run(checks, monkeypatch, tmp_path) -> None:
    def _load_vtk_modules() -> None:
        raise ImportError("vtkCommonCore is missing")

    monkeypatch.setattr(self_test, "_load_vtk_modules", _load_vtk_modules)
    report = tmp_path / "report.txt"

    assert self_test.run_self_test(report) == 1

    text = report.read_text(encoding="utf-8")
    assert "FAILED: load vtk modules" in text
    assert "vtkCommonCore is missing" in text
    assert checks[-1] == "_draw_structure"


def test_the_report_names_a_check_that_ends_the_process(checks, monkeypatch, tmp_path) -> None:
    report = tmp_path / "report.txt"
    seen: list[str] = []

    def _draw_structure() -> None:
        seen.append(report.read_text(encoding="utf-8"))

    monkeypatch.setattr(self_test, "_draw_structure", _draw_structure)
    self_test.run_self_test(report)

    assert seen[0].endswith("started: draw structure\n")


def test_the_structure_data_check_passes() -> None:
    self_test._read_structure_data()
