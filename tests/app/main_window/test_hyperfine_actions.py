"""Hyperfine Coupling actions in the main window: handing a coupling to Magnetic Fields."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import pytest
from PySide6.QtWidgets import QMessageBox

from mufinder.app import workflow_table_utils
from mufinder.domain.models import STOPPING_SITE_CLUSTER_ORIGIN, Result, StoppingSite
from mufinder.services.magnetic_field_rows import (
    add_row_from_stopping_site,
    list_magnetic_field_rows,
)
from mufinder.workflow.hyperfine import HYPERFINE_CALC_TYPE
from tests.support.hyperfine import add_hyperfine_handoff_result
from tests.support.main_window import open_project_with_host


def _add_mf_row(
    document,
    relaxation_job_id: str,
    *,
    label: str = "Site 1",
    contact_nnn: int | None = None,
    contact_rcont: float | None = None,
    contact_coupling: float = 0.0,
    contact_coupling_unit: str = "angstrom^-3",
):
    from uuid import UUID

    site = StoppingSite(
        name=label,
        host_structure_id=document.project.host_structure_id,
        origin_kind=STOPPING_SITE_CLUSTER_ORIGIN,
        representative_job_id=UUID(relaxation_job_id),
        fractional_position=[0.25, 0.25, 0.25],
    )
    document.stopping_sites[site.id] = site
    return add_row_from_stopping_site(
        document,
        site.id,
        label=label,
        contact_nnn=contact_nnn,
        contact_rcont=contact_rcont,
        contact_coupling=contact_coupling,
        contact_coupling_unit=contact_coupling_unit,
    )


def test_use_in_magnetic_fields_confirms_before_replacing_a_coupling(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = main_window
    _service, document, _host = open_project_with_host(window, tmp_path)
    relaxation_job_id = str(uuid4())
    add_hyperfine_handoff_result(document, relaxation_job_id)
    row = _add_mf_row(
        document,
        relaxation_job_id,
        label="Row 1",
        contact_coupling=-0.5,
        contact_coupling_unit="T_per_muB",
    )
    window._hyperfine_coupling_controller.refresh_view()
    window._hyperfine_coupling_view._sources_table.selectRow(0)
    prompts: list[tuple] = []
    answers = [False, True]
    monkeypatch.setattr(
        workflow_table_utils,
        "confirm_destructive",
        lambda _parent, *prompt, **kwargs: prompts.append((*prompt, kwargs)) or answers.pop(0),
    )
    messages: list[str] = []
    monkeypatch.setattr(
        QMessageBox,
        "information",
        lambda _parent, _title, text: messages.append(text),
    )

    window._hyperfine_coupling_view._use_in_magnetic_fields_button.click()

    assert len(prompts) == 1
    assert row.contact_coupling == -0.5
    assert messages == []

    window._hyperfine_coupling_view._use_in_magnetic_fields_button.click()

    assert row.contact_coupling_unit == "angstrom^-3"
    assert row.contact_coupling < 0
    assert messages and messages[-1].startswith(
        "Filled the hyperfine coupling of 1 Magnetic Fields row."
    )
    assert window._magnetic_field_view.row_count() == 1


def test_use_in_magnetic_fields_without_a_matching_row_creates_one_or_reports_missing_site(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = main_window
    _service, document, _host = open_project_with_host(window, tmp_path)
    result = add_hyperfine_handoff_result(document, str(uuid4()))
    messages: list[str] = []
    monkeypatch.setattr(
        QMessageBox,
        "information",
        lambda _parent, _title, text: messages.append(text),
    )

    # No matching StoppingSite or MagneticFieldRow exists -> reports clearly.
    window._hyperfine_coupling_view.use_in_magnetic_fields_requested.emit(str(result.id))

    assert len(messages) == 1
    assert messages[0].startswith(
        "No Magnetic Fields row or active-host stopping site matches this hyperfine result."
    )
    assert list_magnetic_field_rows(document) == []

    # Once a matching StoppingSite exists (even with no row yet), creates & fills a new row.
    site = StoppingSite(
        name="Relaxed site 1",
        host_structure_id=document.project.host_structure_id,
        origin_kind=STOPPING_SITE_CLUSTER_ORIGIN,
        representative_job_id=result.data["source_relaxation_job_id"]
        if not isinstance(result.data["source_relaxation_job_id"], str)
        else __import__("uuid").UUID(result.data["source_relaxation_job_id"]),
        fractional_position=[0.25, 0.25, 0.25],
    )
    document.stopping_sites[site.id] = site
    window._hyperfine_coupling_view.use_in_magnetic_fields_requested.emit(str(result.id))
    rows = list_magnetic_field_rows(document)
    assert len(rows) == 1
    assert rows[0].stopping_site_id == site.id
    assert rows[0].contact_coupling < 0


def test_use_in_magnetic_fields_fills_multiple_rows_for_the_same_site(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = main_window
    _service, document, _host = open_project_with_host(window, tmp_path)
    relaxation_job_id = str(uuid4())
    result = add_hyperfine_handoff_result(document, relaxation_job_id)
    row_a = _add_mf_row(document, relaxation_job_id, label="Row A")
    row_b = _add_mf_row(document, relaxation_job_id, label="Row B")
    prompts: list[tuple] = []
    monkeypatch.setattr(
        workflow_table_utils,
        "confirm_destructive",
        lambda _parent, *prompt, **kwargs: prompts.append(prompt) or True,
    )
    messages: list[str] = []
    monkeypatch.setattr(
        QMessageBox,
        "information",
        lambda _parent, _title, text: messages.append(text),
    )

    window._hyperfine_coupling_view.use_in_magnetic_fields_requested.emit(str(result.id))

    assert row_a.contact_coupling < 0
    assert row_b.contact_coupling < 0
    # Default 0.0 coupling is empty, not a value to confirm replacing.
    assert prompts == []
    assert messages and messages[-1].startswith(
        "Filled the hyperfine coupling of 2 Magnetic Fields rows."
    )


def test_use_in_magnetic_fields_warns_when_the_row_shell_splits_a_tie(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = main_window
    _service, document, _host = open_project_with_host(window, tmp_path)
    relaxation_job_id = str(uuid4())
    result = add_hyperfine_handoff_result(document, relaxation_job_id, tied=True)
    _add_mf_row(document, relaxation_job_id, label="Row 1", contact_nnn=1)
    messages: list[str] = []
    monkeypatch.setattr(
        QMessageBox,
        "information",
        lambda _parent, _title, text: messages.append(text),
    )

    window._hyperfine_coupling_view.use_in_magnetic_fields_requested.emit(str(result.id))

    (message,) = messages
    assert message.startswith("Filled the hyperfine coupling of 1 Magnetic Fields row.")
    assert "\n\nWarning:\nRow 1: Contact neighbours (nnn) = 1 keeps 1 of the 2" in message
    assert "nnn = 2 includes them all" in message


def test_use_in_magnetic_fields_skips_invalid_shell_and_names_it(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = main_window
    _service, document, _host = open_project_with_host(window, tmp_path)
    relaxation_job_id = str(uuid4())
    result = add_hyperfine_handoff_result(document, relaxation_job_id)
    good_row = _add_mf_row(document, relaxation_job_id, label="Main row")
    bad_row = _add_mf_row(document, relaxation_job_id, label="Narrow shell", contact_rcont=0.5)
    messages: list[str] = []
    monkeypatch.setattr(
        QMessageBox,
        "information",
        lambda _parent, _title, text: messages.append(text),
    )

    window._hyperfine_coupling_view.use_in_magnetic_fields_requested.emit(str(result.id))

    (message,) = messages
    assert message.startswith("Filled the hyperfine coupling of 1 Magnetic Fields row.")
    assert "\n\nSkipped:\nNarrow shell:" in message
    assert good_row.contact_coupling < 0
    assert bad_row.contact_coupling == 0.0


def test_use_in_magnetic_fields_reports_autosave_failure_in_status_bar(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = main_window
    _service, document, _host = open_project_with_host(window, tmp_path)
    relaxation_job_id = str(uuid4())
    result = add_hyperfine_handoff_result(document, relaxation_job_id)
    row = _add_mf_row(document, relaxation_job_id, label="Row 1")
    monkeypatch.setattr(
        window._project_service,
        "save_project",
        lambda _doc: (_ for _ in ()).throw(OSError("disk full")),
    )
    messages: list[str] = []
    monkeypatch.setattr(
        QMessageBox,
        "information",
        lambda _parent, _title, text: messages.append(text),
    )

    window._hyperfine_coupling_view.use_in_magnetic_fields_requested.emit(str(result.id))

    assert row.contact_coupling < 0
    assert (
        window.statusBar().currentMessage()
        == "The hyperfine coupling was handed to Magnetic Fields, but autosave failed."
    )
    assert messages and messages[-1].startswith(
        "Filled the hyperfine coupling of 1 Magnetic Fields row."
    )


# --- running a completed row again with other parameters ---


class _ChangingConfigDialog:
    """The Configure dialog, accepted with a looser SCF tolerance than the run used."""

    def __init__(self, opened: list[dict[str, object]], *, change: bool = True, **kwargs) -> None:
        self._opened = opened
        self._seed = dict(kwargs["values"])
        self._change = change
        opened.append(kwargs)

    def setWindowTitle(self, title: str) -> None:  # noqa: N802 - Qt API naming.
        self._opened[-1]["title"] = title

    def exec(self):
        from PySide6.QtWidgets import QDialog

        return QDialog.DialogCode.Accepted

    def deleteLater(self) -> None:  # noqa: N802 - Qt API naming.
        pass

    def collect_values(self) -> dict[str, object]:
        from mufinder.castep_io.types import ValueWithUnit

        if not self._change:
            return dict(self._seed)
        return {**self._seed, "elec_energy_tol": ValueWithUnit(1e-8, "eV")}

    def advanced_names(self) -> tuple[str, ...]:
        return ()

    def untouched_mixed_names(self) -> set[str]:
        return set()


def _complete_with_result(doc, job, directory: Path, *, isotropic: float) -> Result:
    """Stand for a magres job's collection: completed, with its result and output files."""

    from mufinder.domain.enums import JobStatus
    from mufinder.domain.models import CalculationRun

    job.status = JobStatus.COMPLETED
    run = CalculationRun(job_id=job.id, status=JobStatus.COMPLETED)
    (directory / f"{directory.name}.magres").write_text("magres\n", encoding="utf-8")
    (directory / f"{directory.name}.castep").write_text("castep\n", encoding="utf-8")
    result = Result(
        calculation_run_id=run.id,
        result_type=HYPERFINE_CALC_TYPE,
        data={"isotropic_mhz": isotropic, "charge_state": "positive_muon"},
    )
    run.result_id = result.id
    doc.runs[run.id] = run
    doc.results[result.id] = result
    return result


def _completed_hyperfine_row(window, tmp_path: Path):
    """A completed Hyperfine Coupling row whose coupling is already in a Magnetic Fields form.

    The form holds the coupling "Use in Magnetic Fields" wrote and a field
    result computed with it.
    """

    from mufinder.services.magnetic_field_results import (
        MAGNETIC_FIELD_PAGE_OWNER,
        MAGNETIC_FIELD_RESULT_TYPE,
    )
    from mufinder.services.project_service import ProjectService

    from tests.support.main_window import stage_quantum_row

    service = ProjectService()
    doc = service.create_project(tmp_path / "hyperfine_rerun.mufinder", "HyperfineRerun")
    window._document = doc
    _definition, candidate, _singlepoint = stage_quantum_row(window, service, doc)
    controller = window._hyperfine_coupling_controller
    (job,) = controller.materialize([candidate.key])
    directory = window._job_output_directory(job)
    result = _complete_with_result(doc, job, directory, isotropic=12.5)
    doc.ui_state["magnetic_field_form"] = {
        "hyperfine_coupling": "0.123",
        "hyperfine_coupling_unit": "angstrom^-3",
    }
    field = Result(
        result_type=MAGNETIC_FIELD_RESULT_TYPE, data={"owner": MAGNETIC_FIELD_PAGE_OWNER}
    )
    doc.results[field.id] = field
    window._refresh_ui_after_project_change()
    window._hyperfine_coupling_controller.refresh_view()
    return doc, candidate, job, result, directory, field


def _magnetic_fields_untouched(doc, field) -> bool:
    form = doc.ui_state["magnetic_field_form"]
    return (
        form["hyperfine_coupling"] == "0.123"
        and form["hyperfine_coupling_unit"] == "angstrom^-3"
        and field.id in doc.results
    )


def _source_row(window, key: str):
    return next(row for row in window._hyperfine_coupling_view._source_rows if row.key == key)


def _result_keys(window) -> list[str]:
    return [row.result_id for row in window._hyperfine_coupling_view._source_rows if row.result_id]


def _files(directory: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in sorted(directory.iterdir())}


def _edit(window, candidate, monkeypatch: pytest.MonkeyPatch, *, change: bool = True) -> list:
    import mufinder.app.workflow_controllers.hyperfine_coupling as module

    opened: list[dict[str, object]] = []
    monkeypatch.setattr(
        module,
        "HyperfineCouplingConfigDialog",
        lambda **kwargs: _ChangingConfigDialog(opened, change=change, **kwargs),
    )
    window._hyperfine_coupling_view.configure_requested.emit([candidate.key])
    return opened


def test_configure_on_a_completed_row_opens_editable_and_unchanged_writes_nothing(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, confirmed_destructive_actions
) -> None:
    window = main_window
    doc, candidate, _job, _result, _directory, _field = _completed_hyperfine_row(window, tmp_path)
    window._save_project()
    before = {
        str(path.relative_to(doc.project_root)): path.read_bytes()
        for path in sorted(doc.project_root.rglob("*"))
        if path.is_file()
    }

    opened = _edit(window, candidate, monkeypatch, change=False)

    assert opened[-1]["read_only"] is False
    assert opened[-1]["title"] == "Configure hyperfine coupling parameters"
    assert confirmed_destructive_actions == []
    after = {
        str(path.relative_to(doc.project_root)): path.read_bytes()
        for path in sorted(doc.project_root.rglob("*"))
        if path.is_file()
    }
    assert after == before
    window.close()


def test_a_confirmed_change_then_a_cancelled_submission_keeps_the_result_and_magnetic_fields(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, confirmed_destructive_actions
) -> None:
    from mufinder.domain.enums import JobStatus

    from tests.support.main_window import fake_local_submission

    window = main_window
    doc, candidate, job, result, directory, field = _completed_hyperfine_row(window, tmp_path)
    files = _files(directory)

    _edit(window, candidate, monkeypatch)

    (prompt,) = confirmed_destructive_actions
    assert prompt["title"] == "Change parameters"
    assert prompt["detail"].endswith(
        "A coupling already used in Magnetic Fields stays as it is until 'Use in Magnetic "
        "Fields' is run again on the new result."
    )
    assert _source_row(window, candidate.key).status == "edited"
    assert _result_keys(window) == [str(result.id)]
    assert _magnetic_fields_untouched(doc, field)
    submitted = fake_local_submission(window, monkeypatch, accept=False)

    window._hyperfine_coupling_view.submit_local_requested.emit([candidate.key])

    assert submitted == []
    assert job.status == JobStatus.COMPLETED
    assert result.id in doc.results
    assert _files(directory) == files
    assert _source_row(window, candidate.key).status == "edited"
    assert _result_keys(window) == [str(result.id)]
    assert not any(record.action == "job_reset" for record in doc.provenance)
    assert _magnetic_fields_untouched(doc, field)
    window.close()


def test_running_an_edited_row_replaces_its_result_once_the_new_run_completes(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, answered_choices
) -> None:
    from mufinder.domain.enums import JobStatus

    from tests.support.main_window import fake_local_submission

    window = main_window
    doc, candidate, job, result, directory, field = _completed_hyperfine_row(window, tmp_path)
    _edit(window, candidate, monkeypatch)
    submitted = fake_local_submission(window, monkeypatch)

    window._hyperfine_coupling_view.submit_local_requested.emit([candidate.key])

    # Accepted: the job starts again in its own, cleared folder with the new inputs, and the
    # run-again question is not asked, since replacing the result was confirmed already.
    assert answered_choices == []
    assert submitted == [[job]]
    assert job.status == JobStatus.DEFINED
    assert result.id not in doc.results
    assert all(run.result_id is None for run in doc.runs.values() if run.job_id == job.id)
    assert sorted(_files(directory)) == [f"{directory.name}.cell", f"{directory.name}.param"]
    assert "ELEC_ENERGY_TOL : 1e-08 eV" in (directory / f"{directory.name}.param").read_text(
        encoding="utf-8"
    )
    (reset,) = [record for record in doc.provenance if record.action == "job_reset"]
    assert reset.parameters["removed_result"] is True
    # Nothing shows the old result while the new run goes.
    assert _source_row(window, candidate.key).status == "ready"
    assert _result_keys(window) == []
    assert _magnetic_fields_untouched(doc, field)

    new_result = _complete_with_result(doc, job, directory, isotropic=13.0)
    window._hyperfine_coupling_controller.refresh_view()

    assert _source_row(window, candidate.key).status == "completed"
    assert _result_keys(window) == [str(new_result.id)]
    assert _magnetic_fields_untouched(doc, field)
    window.close()


def test_a_failed_rerun_of_an_edited_row_reads_failed_without_a_result(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mufinder.domain.enums import EndReason, JobStatus

    from tests.support.main_window import fake_local_submission

    window = main_window
    doc, candidate, job, result, _directory, field = _completed_hyperfine_row(window, tmp_path)
    _edit(window, candidate, monkeypatch)
    fake_local_submission(window, monkeypatch)
    window._hyperfine_coupling_view.submit_local_requested.emit([candidate.key])

    job.status = JobStatus.ENDED
    job.end_reason = EndReason.UNKNOWN
    window._hyperfine_coupling_controller.refresh_view()

    assert _source_row(window, candidate.key).status == "failed"
    assert _result_keys(window) == []
    assert result.id not in doc.results
    request = window._hyperfine_coupling_controller.configure_request([candidate.key])
    assert request is not None and request.read_only is False
    assert _magnetic_fields_untouched(doc, field)
    window.close()


@pytest.mark.parametrize("signal", ["submit_local_requested", "submit_cluster_requested"])
def test_running_an_unchanged_completed_row_says_how_to_run_it_again(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, signal: str
) -> None:
    from PySide6.QtWidgets import QMessageBox

    from tests.support.main_window import fake_local_submission

    window = main_window
    doc, candidate, _job, result, _directory, _field = _completed_hyperfine_row(window, tmp_path)
    shown: list[tuple[str, str]] = []
    monkeypatch.setattr(
        QMessageBox, "information", lambda _parent, title, text, *_a: shown.append((title, text))
    )
    submitted = fake_local_submission(window, monkeypatch)

    getattr(window._hyperfine_coupling_view, signal).emit([candidate.key])

    assert shown == [
        (
            "Nothing to run",
            "'siteA, positive muon' has completed. To run it again, change one of its "
            "parameters with 'Configure…' first; running it then replaces its hyperfine result.",
        )
    ]
    assert submitted == []
    assert result.id in doc.results
    window.close()


def test_site_catalogue_used_in_selection_enables_use_in_magnetic_fields(
    main_window, tmp_path: Path
) -> None:
    from mufinder.services.hyperfine_results import contact_shell_inputs, hyperfine_result_payload
    from mufinder.castep_io.magres import hyperfine_tensor_for_species, parse_magres_hyperfine
    from tests.support.hyperfine import HYPERFINE_FIXTURES

    window = main_window
    doc, candidate, _job, result, _directory, _field = _completed_hyperfine_row(window, tmp_path)
    # Give the completed result valid contact-shell moments so hand-off is enabled.
    tensor = hyperfine_tensor_for_species(
        parse_magres_hyperfine(HYPERFINE_FIXTURES / "fe_tetrahedral_muon.magres"), "H:mu"
    )
    shell = contact_shell_inputs(candidate.structure, (2.2, 2.0, 0.0))
    result.data = hyperfine_result_payload(
        tensor,
        shell=shell,
        source={
            "source_site_id": str(candidate.site.id),
            "source_relaxation_job_id": str(candidate.job.id),
            "relaxed_structure_id": str(candidate.structure.id),
            "charge_state": "positive_muon",
        },
    )
    window._hyperfine_coupling_controller.refresh_view()
    view = window._hyperfine_coupling_view
    view._sources_table.clearSelection()
    assert not view._use_in_magnetic_fields_button.isEnabled()

    # Exact navigation step the Site catalogue's "Used in" link performs.
    assert view.select_rows_for_keys({candidate.key}) is True
    assert view._use_in_magnetic_fields_button.isEnabled()
    window.close()


def test_site_catalogue_used_in_route_selects_active_and_historical_hyperfine_rows(
    main_window, tmp_path: Path
) -> None:
    from datetime import timedelta

    from mufinder.castep_io.magres import hyperfine_tensor_for_species, parse_magres_hyperfine
    from mufinder.domain.enums import JobStatus
    from mufinder.domain.models import CalculationRun, utc_now
    from mufinder.services.hyperfine_results import (
        contact_shell_inputs,
        hyperfine_result_payload,
        hyperfine_result_row_key,
    )
    from mufinder.services.source_candidates import serialize_quantum_sources
    from mufinder.services.stopping_sites import (
        SiteUseKind,
        reconcile_stopping_sites,
        site_usage,
        stopping_sites_by_key,
    )
    from tests.support.hyperfine import HYPERFINE_FIXTURES
    from tests.support.muon_sites import add_relaxed_muon_site

    window = main_window
    doc, candidate_a, _job_a, result_a, _directory, _field = _completed_hyperfine_row(
        window, tmp_path
    )
    controller = window._hyperfine_coupling_controller
    tensor = hyperfine_tensor_for_species(
        parse_magres_hyperfine(HYPERFINE_FIXTURES / "fe_tetrahedral_muon.magres"), "H:mu"
    )

    def _fill_handoff(result: Result, candidate) -> None:
        shell = contact_shell_inputs(candidate.structure, (2.2, 2.0, 0.0))
        result.data = hyperfine_result_payload(
            tensor,
            shell=shell,
            source={
                "source_site_id": str(candidate.site.id),
                "source_relaxation_job_id": str(candidate.job.id),
                "relaxed_structure_id": str(candidate.structure.id),
                "charge_state": "positive_muon",
            },
        )

    _fill_handoff(result_a, candidate_a)

    # Make the first definition older (holding siteA as a historical completed result),
    # then create a newer active definition with a completed result for siteB.
    old_def = controller.active_definition()
    assert old_def is not None
    old_def.created_at = utc_now() - timedelta(minutes=10)

    site_b = add_relaxed_muon_site(doc, label="siteB", species=("Fe", "Fe", "H:mu"))
    candidate_b = controller.candidate_by_key(str(site_b.id))
    assert candidate_b is not None
    active_def = controller.register_definition(
        doc,
        input_structure_ids=[candidate_b.structure.id],
        input_site_ids=[site_b.id],
        parameters={
            "sources": serialize_quantum_sources(doc, [candidate_b.key]),
            "selected_sources": [candidate_b.key],
            **controller.new_definition_parameters(),
        },
        output_directory=doc.project_root / "files" / "hyperfine_coupling",
    )
    active_def.created_at = utc_now()
    (job_b,) = controller.materialize([candidate_b.key])
    job_b.status = JobStatus.COMPLETED
    run_b = CalculationRun(job_id=job_b.id, status=JobStatus.COMPLETED)
    result_b = Result(calculation_run_id=run_b.id, result_type=HYPERFINE_CALC_TYPE, data={})
    _fill_handoff(result_b, candidate_b)
    run_b.result_id = result_b.id
    doc.runs[run_b.id] = run_b
    doc.results[result_b.id] = result_b

    reconcile_stopping_sites(doc)
    controller.refresh_view()
    view = window._hyperfine_coupling_view
    records = stopping_sites_by_key(doc)

    # Active completed site -> Site catalogue Used in link routes to bare source_key.
    uses_b = [
        u
        for u in site_usage(doc, records[candidate_b.key])
        if u.kind is SiteUseKind.HYPERFINE_COUPLING
    ]
    assert len(uses_b) == 1
    assert uses_b[0].row_key == candidate_b.key
    view._sources_table.clearSelection()
    window._site_catalogue.open_route(uses_b[0].route, uses_b[0].row_key, uses_b[0].label)
    assert view.selected_source_keys() == [candidate_b.key]
    assert view._use_in_magnetic_fields_button.isEnabled()

    # Historical completed site -> Site catalogue Used in link routes to result:<id>.
    uses_a = [
        u
        for u in site_usage(doc, records[candidate_a.key])
        if u.kind is SiteUseKind.HYPERFINE_COUPLING
    ]
    assert len(uses_a) == 1
    assert uses_a[0].row_key == hyperfine_result_row_key(result_a.id)
    view._sources_table.clearSelection()
    window._site_catalogue.open_route(uses_a[0].route, uses_a[0].row_key, uses_a[0].label)
    assert view.selected_source_keys() == [hyperfine_result_row_key(result_a.id)]
    assert view._use_in_magnetic_fields_button.isEnabled()
    window.close()


def test_removing_a_completed_hyperfine_row_cleans_up_job_and_keeps_site_in_catalogue(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, confirmed_destructive_actions
) -> None:
    from mufinder.services.stopping_sites import reconcile_stopping_sites, stopping_sites_by_key

    window = main_window
    doc, candidate, job, result, directory, _field = _completed_hyperfine_row(window, tmp_path)
    reconcile_stopping_sites(doc)
    assert candidate.key in stopping_sites_by_key(doc)
    assert directory.is_dir()

    monkeypatch.setattr(
        workflow_table_utils,
        "confirm_choice",
        lambda *_args, **_kwargs: "delete",
    )
    view = window._hyperfine_coupling_view
    view._sources_table.selectRow(0)
    view._remove_selected_button.click()

    assert len(confirmed_destructive_actions) == 1
    assert "already has a submitted job" in confirmed_destructive_actions[0]["detail"]
    assert view._sources_table.rowCount() == 0
    assert job.id not in doc.jobs
    assert result.id not in doc.results
    assert not directory.exists()
    # The relaxed site remains in the Site catalogue.
    assert candidate.key in stopping_sites_by_key(doc)
    window.close()


def test_bulk_removing_active_and_historical_rows_of_stale_site_warns_that_it_leaves_catalogue(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, confirmed_destructive_actions
) -> None:
    from datetime import timedelta

    from mufinder.domain.enums import JobStatus
    from mufinder.domain.models import utc_now
    from mufinder.services.hyperfine_results import hyperfine_result_row_key
    from mufinder.services.stopping_sites import reconcile_stopping_sites, stopping_sites_by_key
    from tests.support.muon_sites import add_relaxed_muon_site

    window = main_window
    _service, doc, _host = open_project_with_host(window, tmp_path)
    site = add_relaxed_muon_site(doc, label="siteA", species=("Fe", "Fe", "H:mu"))
    controller = window._hyperfine_coupling_controller
    candidate = controller.candidate_by_key(str(site.id))
    assert candidate is not None
    (old_job,) = controller.materialize([candidate.key])
    directory = window._job_output_directory(old_job)
    old_result = _complete_with_result(doc, old_job, directory, isotropic=12.5)
    reconcile_stopping_sites(doc)
    record = stopping_sites_by_key(doc)[candidate.key]
    record.name = "Preferred site"
    record.notes = "Keep these notes"

    # Make the first definition older (holding the completed job), then add a newer active
    # definition that also selects the same site as an unsubmitted row.
    old_def = controller.active_definition()
    assert old_def is not None
    old_def.created_at = utc_now() - timedelta(minutes=10)
    active_def = controller.register_definition(
        doc,
        input_structure_ids=[candidate.structure.id],
        input_site_ids=[candidate.site.id],
        parameters={
            "sources": [],
            "selected_sources": [candidate.key],
            **controller.new_definition_parameters(),
        },
        output_directory=doc.project_root / "files" / "hyperfine_coupling",
    )
    active_def.created_at = utc_now()

    # Reset the source relaxation so the StoppingSite goes stale and is kept alive by BOTH rows.
    doc.jobs[candidate.job.id].status = JobStatus.DEFINED
    reconcile_stopping_sites(doc)
    assert stopping_sites_by_key(doc)[candidate.key].stale_reason

    controller.refresh_view()
    view = window._hyperfine_coupling_view
    assert [row.key for row in view._source_rows] == [
        candidate.key,
        hyperfine_result_row_key(old_result.id),
    ]
    # Neither row alone drops the last use of the stale site.
    assert [row.leaves_catalogue for row in view._source_rows] == [False, False]

    monkeypatch.setattr(
        workflow_table_utils,
        "confirm_choice",
        lambda *_args, **_kwargs: "delete",
    )
    view._sources_table.selectAll()
    view._remove_selected_button.click()

    assert len(confirmed_destructive_actions) == 1
    detail = confirmed_destructive_actions[0]["detail"]
    assert (
        "'Preferred site' leaves the Site catalogue with its name and notes: "
        "it is stale and no other page uses it."
    ) in detail
    assert detail.count("'Preferred site'") == 1
    assert view._sources_table.rowCount() == 0
    assert old_job.id not in doc.jobs
    assert old_result.id not in doc.results
    assert candidate.key not in stopping_sites_by_key(doc)
    window.close()


def test_use_in_magnetic_fields_creating_first_row_updates_navigator_status(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Creating the first Magnetic Fields row via Hyperfine immediately moves Navigator to In progress."""

    from PySide6.QtWidgets import QMessageBox

    from mufinder.app.project_navigator import ProjectNavigator
    from mufinder.services.project_summary import StageStatus

    window = main_window
    _service, document, host = open_project_with_host(window, tmp_path)
    relaxation_job_id = uuid4()
    result = add_hyperfine_handoff_result(document, str(relaxation_job_id))
    site = StoppingSite(
        name="Relaxed site 1",
        host_structure_id=host.id,
        origin_kind=STOPPING_SITE_CLUSTER_ORIGIN,
        representative_job_id=relaxation_job_id,
        fractional_position=[0.5, 0.0, 0.0],
    )
    document.stopping_sites[site.id] = site
    window._refresh_ui_after_project_change()

    nav = window.findChild(ProjectNavigator)
    assert nav is not None

    def _mf_stage_status() -> StageStatus:
        for row in nav._model._rows:
            if row.route == "magnetic_fields":
                return row.status
        raise AssertionError("magnetic_fields row not found in navigator")

    assert _mf_stage_status() is StageStatus.NOT_STARTED
    monkeypatch.setattr(
        QMessageBox, "information", lambda *_a, **_kw: QMessageBox.StandardButton.Ok
    )

    window._hyperfine_coupling_view.use_in_magnetic_fields_requested.emit(str(result.id))

    assert len(document.magnetic_field_rows) == 1
    assert _mf_stage_status() is StageStatus.IN_PROGRESS
    window.close()
