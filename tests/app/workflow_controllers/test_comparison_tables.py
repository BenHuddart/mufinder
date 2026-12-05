"""Tests for the comparison-table controller: generate, rename and delete."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest

from mufinder.app import workflow_table_utils
from mufinder.app.workflow_controllers.comparison_tables import (
    ComparisonTablesController,
    ComparisonTablesDeps,
    comparison_route,
    comparison_table_id_from_route,
)
from mufinder.domain.models import ComparisonTable, Structure
from mufinder.services.project_service import ProjectService
from mufinder.services.source_candidates import CompletedPristineJob
from tests.support.controllers import make_context


class _FakePage:
    def __init__(self) -> None:
        self.tables: list[ComparisonTable] = []
        self.labels: list[tuple[UUID, str]] = []

    def set_tables(self, tables) -> None:
        self.tables = list(tables)

    def set_table_label(self, table_id: UUID, label: str) -> None:
        self.labels.append((table_id, label))


def _cubic(label: str, a: float) -> Structure:
    return Structure(
        label=label,
        lattice_vectors=[[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )


def _completed(
    structure_id: UUID, label: str = "alpha", **parameter_values: object
) -> CompletedPristineJob:
    return CompletedPristineJob(
        job_id=uuid4(),
        job_label=label,
        structure_id=structure_id,
        supercell_label="Unit cell",
        status="completed",
        total_energy=None,
        lattice_a=None,
        lattice_b=None,
        lattice_c=None,
        parameter_values=dict(parameter_values),
    )


@dataclass
class _Harness:
    """A controller on a real project, recording everything it asks the window for."""

    service: ProjectService
    document: object
    relaxed: Structure | None
    page: _FakePage = field(default_factory=_FakePage)
    jobs: list[CompletedPristineJob] = field(default_factory=list)
    choice: object = None
    infos: list[tuple[str, str]] = field(default_factory=list)
    statuses: list[str] = field(default_factory=list)
    persisted: list[str] = field(default_factory=list)
    persist_fails: bool = False
    warnings: list[tuple[str, str]] = field(default_factory=list)
    calls: list[str] = field(default_factory=list)
    routes: list[str] = field(default_factory=list)
    tree_labels: list[tuple[str, str]] = field(default_factory=list)
    current_route: object = "pristine_relaxation"
    closing: bool = False
    offered: list[tuple[list[CompletedPristineJob], str]] = field(default_factory=list)

    def controller(self) -> ComparisonTablesController:
        def choose(jobs, default_label):
            self.offered.append((jobs, default_label))
            return self.choice

        def persist(*, failure_message: str):
            self.persisted.append(failure_message)
            if self.persist_fails:
                self.statuses.append(failure_message)
                return False
            return None

        context = replace(
            make_context(
                document=self.document,
                project_service=self.service,
                infos=self.infos,
                statuses=self.statuses,
            ),
            persist_ui_state=persist,
        )
        return ComparisonTablesController(
            context,
            ComparisonTablesDeps(
                dialog_parent=lambda: None,  # type: ignore[return-value]
                completed_jobs=lambda: self.jobs,
                choose_jobs=choose,
                show_warning=lambda title, text: self.warnings.append((title, text)),
                refresh_navigator=lambda: self.calls.append("navigator"),
                refresh_journal_view=lambda: self.calls.append("journal"),
                set_navigator_label=lambda route, label: self.tree_labels.append((route, label)),
                active_route=lambda: self.current_route,
                open_route=self.routes.append,
                shutting_down=lambda: self.closing,
            ),
            self.page,
        )


@pytest.fixture
def harness(tmp_path: Path) -> _Harness:
    service = ProjectService()
    document = service.create_project(tmp_path / "tables.mufinder", "Tables")
    host = _cubic("Host", 5.0)
    relaxed = _cubic("Relaxed", 5.1)
    service.add_structure(document, host)
    service.add_structure(document, relaxed)
    document.project.host_structure_id = host.id
    return _Harness(service=service, document=document, relaxed=relaxed)


def _saved_table(harness: _Harness, label: str = "Comparison 1") -> ComparisonTable:
    table = ComparisonTable(label=label)
    harness.service.add_comparison_table(harness.document, table)
    return table


def test_route_round_trips_and_other_routes_name_no_table() -> None:
    table_id = uuid4()

    assert comparison_table_id_from_route(comparison_route(table_id)) == table_id
    assert comparison_table_id_from_route("pristine_relaxation") is None
    assert comparison_table_id_from_route("pristine_relaxation/comparison/") is None
    assert comparison_table_id_from_route("pristine_relaxation/comparison/not-a-uuid") is None
    assert comparison_table_id_from_route(None) is None


def test_generate_saves_opens_and_records_the_chosen_jobs(harness: _Harness) -> None:
    chosen = _completed(harness.relaxed.id)
    other = _completed(harness.relaxed.id, "beta")
    harness.jobs = [chosen, other]
    harness.choice = ([chosen.job_id], "My table")

    harness.controller().generate_table()

    assert harness.offered == [([chosen, other], "Comparison 1")]
    table = next(iter(harness.document.comparison_tables.values()))
    assert table.label == "My table"
    assert table.dft_labels == ["DFT (alpha)"]
    assert "metric_definitions" not in table.result_data
    assert harness.page.tables == [table]
    assert harness.calls == ["navigator", "journal"]
    assert harness.routes == [comparison_route(table.id)]
    assert harness.persisted == ["Comparison table was generated, but autosave failed"]
    assert harness.statuses == ["Generated comparison table 'My table'"]
    assert harness.warnings == []
    assert [
        entry.action
        for entry in harness.document.provenance
        if entry.action == "create_comparison_table"
    ] == ["create_comparison_table"]


def test_generate_reports_autosave_failure_without_overwriting_status(harness: _Harness) -> None:
    chosen = _completed(harness.relaxed.id)
    harness.jobs = [chosen]
    harness.choice = ([chosen.job_id], "My table")
    harness.persist_fails = True

    harness.controller().generate_table()

    assert len(harness.document.comparison_tables) == 1
    assert harness.statuses == ["Comparison table was generated, but autosave failed"]


def test_generate_uses_unrelaxed_parent_host_when_active_host_is_promoted_relaxation(
    harness: _Harness,
) -> None:
    original = harness.document.structures[harness.document.project.host_structure_id]
    promoted = Structure(
        label="Relaxed — relax_1",
        lattice_vectors=[[5.1, 0.0, 0.0], [0.0, 5.1, 0.0], [0.0, 0.0, 5.1]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
        origin="pristine_relaxation",
        parent_structure_id=original.id,
    )
    harness.service.add_structure(harness.document, promoted)
    harness.document.project.host_structure_id = promoted.id

    job = _completed(promoted.id, "relax_1")
    harness.jobs = [job]
    harness.choice = ([job.job_id], "Against original")

    harness.controller().generate_table()

    table = next(iter(harness.document.comparison_tables.values()))
    assert table.experimental_structure_id == original.id
    assert table.result_data["experimental_values"]["a"]["display"] == "5"
    assert table.result_data["dft_columns"][0]["values"]["a"]["display"] == "5.1 (+2.00 %)"


def test_generate_without_a_project_says_so(harness: _Harness) -> None:
    harness.document = None

    harness.controller().generate_table()

    assert harness.infos == [("No project", "Create or open a project first.")]


def test_generate_without_a_host_warns(harness: _Harness) -> None:
    harness.document.project.host_structure_id = None
    harness.document.structures.clear()

    harness.controller().generate_table()

    assert harness.warnings == [
        ("No host structure", "Load a host structure before generating a comparison table.")
    ]
    assert harness.offered == []


def test_generate_without_completed_jobs_says_so(harness: _Harness) -> None:
    harness.controller().generate_table()

    assert harness.infos == [
        (
            "No completed pristine relaxations",
            "Run and complete one or more pristine-relaxation jobs first.",
        )
    ]
    assert harness.offered == []


def test_cancelling_the_dialog_changes_nothing(harness: _Harness) -> None:
    harness.jobs = [_completed(harness.relaxed.id)]
    harness.choice = None

    harness.controller().generate_table()

    assert harness.document.comparison_tables == {}
    assert harness.routes == []


def test_generate_warns_when_the_selected_structures_are_gone(harness: _Harness) -> None:
    job = _completed(uuid4())
    harness.jobs = [job]
    harness.choice = ([job.job_id], "Label")

    harness.controller().generate_table()

    assert harness.warnings == [
        (
            "Comparison unavailable",
            "The selected jobs did not provide relaxed structures for comparison.",
        )
    ]
    assert harness.document.comparison_tables == {}


def test_generate_keeps_each_parameter_value_under_its_own_job_when_a_structure_is_gone(
    harness: _Harness,
) -> None:
    other = _cubic("Other", 5.2)
    harness.service.add_structure(harness.document, other)
    first = _completed(harness.relaxed.id, "first", cut_off_energy=600)
    gone = _completed(uuid4(), "gone", cut_off_energy=700)
    third = _completed(other.id, "third", cut_off_energy=800)
    harness.jobs = [first, gone, third]
    harness.choice = ([first.job_id, gone.job_id, third.job_id], "Label")

    harness.controller().generate_table()

    table = next(iter(harness.document.comparison_tables.values()))
    columns = [column["label"] for column in table.result_data["dft_columns"]]
    assert columns == ["DFT (first)", "DFT (third)"]
    assert table.result_data["parameter_differences"] == [
        {"name": "Cutoff Energy (eV)", "values": ["600", "800"]}
    ]


def test_generate_reports_a_failed_comparison(
    harness: _Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = _completed(harness.relaxed.id)
    harness.jobs = [job]
    harness.choice = ([job.job_id], "Label")

    def fail(**_kwargs):
        raise ValueError("cells differ")

    monkeypatch.setattr(
        "mufinder.app.workflow_controllers.comparison_tables.build_comparison_table", fail
    )

    harness.controller().generate_table()

    assert harness.warnings == [("Comparison failed", "cells differ")]
    assert harness.document.comparison_tables == {}


def test_rename_stores_the_title_updates_the_tree_and_saves(
    harness: _Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    table = _saved_table(harness)
    saves: list[object] = []
    monkeypatch.setattr(harness.service, "save_project", saves.append)

    harness.controller().rename_table(table.id, "  Renamed  ")

    assert table.label == "Renamed"
    assert harness.page.labels == [(table.id, "Renamed")]
    assert harness.tree_labels == [(comparison_route(table.id), "Renamed")]
    assert saves == [harness.document]
    assert harness.statuses == ["Renamed comparison table to 'Renamed'"]


def test_rename_does_not_navigate(harness: _Harness) -> None:
    table = _saved_table(harness)
    harness.current_route = "provenance_log"

    harness.controller().rename_table(table.id, "Renamed")

    assert harness.routes == []
    assert harness.calls == []


def test_rename_to_nothing_falls_back_to_the_default_title(harness: _Harness) -> None:
    table = _saved_table(harness)

    harness.controller().rename_table(table.id, "   ")

    assert table.label == "Comparison Table"


@pytest.mark.parametrize(
    "error",
    [ValueError("save blocked"), PermissionError("read-only folder"), OSError("disk full")],
)
def test_rename_reports_a_failed_autosave(
    harness: _Harness, monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    table = _saved_table(harness)

    def fail(_document):
        raise error

    monkeypatch.setattr(harness.service, "save_project", fail)

    harness.controller().rename_table(table.id, "Renamed")

    assert table.label == "Renamed"
    assert harness.tree_labels == [(comparison_route(table.id), "Renamed")]
    assert harness.statuses == ["Comparison table title was updated, but autosave failed"]


def test_rename_does_nothing_while_the_window_closes_or_for_an_unknown_table(
    harness: _Harness,
) -> None:
    table = _saved_table(harness)
    controller = harness.controller()

    controller.rename_table(uuid4(), "Unknown")
    harness.closing = True
    controller.rename_table(table.id, "Closing")

    assert table.label == "Comparison 1"
    assert harness.statuses == []


def test_delete_confirms_removes_persists_and_returns_to_parent_page(
    harness: _Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    table = _saved_table(harness)
    kept = _saved_table(harness, "Kept")
    harness.current_route = comparison_route(table.id)
    prompts: list[tuple[str, str, str]] = []

    def _confirm(_parent, title, text, detail="", accept_label="Remove", **_kwargs):
        prompts.append((title, text, accept_label))
        return True

    monkeypatch.setattr(workflow_table_utils, "confirm_destructive", _confirm)

    harness.controller().delete_table(table.id)

    assert prompts == [
        ("Delete comparison table", "Delete comparison table 'Comparison 1'?", "Delete table")
    ]
    assert list(harness.document.comparison_tables) == [kept.id]
    assert harness.page.tables == [kept]
    assert harness.calls == ["navigator", "journal"]
    assert harness.routes == ["pristine_relaxation"]
    assert harness.persisted == ["Comparison table was deleted, but autosave failed"]
    assert harness.statuses == ["Deleted comparison table"]


def test_delete_cancelled_at_confirmation_leaves_table_alone(
    harness: _Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    table = _saved_table(harness)
    monkeypatch.setattr(workflow_table_utils, "confirm_destructive", lambda *_a, **_k: False)

    harness.controller().delete_table(table.id)

    assert table.id in harness.document.comparison_tables
    assert harness.persisted == []
    assert harness.statuses == []


def test_delete_leaves_route_alone_when_viewing_another_comparison_table_or_page(
    harness: _Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = _saved_table(harness, "Comparison 1")
    second = _saved_table(harness, "Comparison 2")
    monkeypatch.setattr(workflow_table_utils, "confirm_destructive", lambda *_a, **_k: True)

    harness.current_route = comparison_route(second.id)
    harness.controller().delete_table(first.id)
    assert harness.routes == []

    third = _saved_table(harness, "Comparison 3")
    harness.current_route = None
    harness.controller().delete_table(third.id)
    assert harness.routes == []

    fourth = _saved_table(harness, "Comparison 4")
    harness.current_route = "journal"
    harness.controller().delete_table(fourth.id)
    assert harness.routes == []


def test_delete_reports_autosave_failure_without_overwriting_status(
    harness: _Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    table = _saved_table(harness)
    harness.persist_fails = True
    monkeypatch.setattr(workflow_table_utils, "confirm_destructive", lambda *_a, **_k: True)

    harness.controller().delete_table(table.id)

    assert table.id not in harness.document.comparison_tables
    assert harness.statuses == ["Comparison table was deleted, but autosave failed"]


def test_delete_of_an_unknown_table_does_nothing(harness: _Harness) -> None:
    harness.controller().delete_table(uuid4())

    assert harness.statuses == []
    assert harness.calls == []


def test_delete_reports_unexpected_errors_through_action_errors(
    harness: _Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mufinder.app import action_errors

    table = _saved_table(harness)
    monkeypatch.setattr(workflow_table_utils, "confirm_destructive", lambda *_a, **_k: True)

    def _boom(_document, _table_id):
        raise RuntimeError("boom")

    monkeypatch.setattr(harness.service, "remove_comparison_table", _boom)
    reported: list[tuple[str | None, BaseException]] = []
    monkeypatch.setattr(
        action_errors,
        "report_unexpected_action_error",
        lambda action, exc, **_kwargs: reported.append((action, exc)),
    )

    harness.controller().delete_table(table.id)

    assert len(reported) == 1
    assert reported[0][0] == "deleting comparison table"
    assert isinstance(reported[0][1], RuntimeError)


def test_sync_view_clears_the_page_without_a_project() -> None:
    page = _FakePage()
    page.tables = [SimpleNamespace()]
    controller = ComparisonTablesController(
        make_context(document=None),
        ComparisonTablesDeps(
            dialog_parent=lambda: None,  # type: ignore[return-value]
            completed_jobs=list,
            choose_jobs=lambda _jobs, _label: None,
            show_warning=lambda _title, _text: None,
            refresh_navigator=lambda: None,
            refresh_journal_view=lambda: None,
            set_navigator_label=lambda _route, _label: None,
            active_route=lambda: None,
            open_route=lambda _route: None,
            shutting_down=lambda: False,
        ),
        page,
    )

    controller.sync_view()

    assert page.tables == []
