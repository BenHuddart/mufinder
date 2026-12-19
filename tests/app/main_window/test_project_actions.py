"""Project actions in the main window: new, open, recent, save, close, journal and file helpers."""

from __future__ import annotations

from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
from PySide6.QtWidgets import QLabel, QPushButton
from ase import Atoms
from ase.io import write as ase_write

import mufinder.app.file_dialogs as file_dialogs_module
import mufinder.app.main_window as main_window_module
import mufinder.app.jobs_controller as jobs_controller_module
from mufinder.app import workflow_table_utils
from mufinder.app.main_window import MainWindow
from mufinder.castep_setup import CastepSetup
from mufinder.domain.models import Structure
from mufinder.domain.text import quote_control
from mufinder.services.project_service import ProjectService, UnsavedChanges
from tests.support.muon_sites import choose_page_sites
from tests.support.main_window import answer_new_project, select_route
from tests.support.qt import shown_text


def test_new_project_success(main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    window = main_window

    answer_new_project(monkeypatch, "MyProj", location=tmp_path)

    window._new_project()

    assert window._document is not None
    assert window._document.project.name == "MyProj"
    assert (tmp_path / "MyProj.mufinder" / "project.json").exists()
    window.close()


def test_open_invalid_project_shows_error(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "not_project"
    folder.mkdir()

    window = main_window
    errors: list[str] = []
    monkeypatch.setattr(
        file_dialogs_module.QFileDialog,
        "getExistingDirectory",
        lambda *args, **kwargs: str(folder),
    )
    monkeypatch.setattr(
        main_window_module.QMessageBox,
        "critical",
        lambda *args, **kwargs: errors.append("critical"),
    )

    window._open_project()
    assert errors == ["critical"]
    window.close()


def test_main_window_recent_projects_tracks_latest_first(qapp, tmp_path: Path) -> None:
    service = ProjectService()
    first = service.create_project(tmp_path / "first_recent.mufinder", "FirstRecent")
    second = service.create_project(tmp_path / "second_recent.mufinder", "SecondRecent")

    window = MainWindow()

    assert window._open_project_from_path(first.project_root)
    assert window._open_project_from_path(second.project_root)

    recents = window._recent_projects.paths()
    assert recents[:2] == [str(second.project_root), str(first.project_root)]

    menu_actions = [
        shown_text(action.text())
        for action in window._recent_projects_menu.actions()
        if action.text()
    ]
    assert str(second.project_root) in menu_actions
    assert str(first.project_root) in menu_actions
    assert "Clear recent projects" in menu_actions
    window.close()


def test_open_project_accepts_the_folder_or_its_manifest(main_window, tmp_path: Path) -> None:
    created = ProjectService().create_project(tmp_path / "cli.mufinder", "FromCommandLine")

    assert main_window.open_project(created.project_root)
    assert main_window._document.project.name == "FromCommandLine"
    assert main_window.open_project(created.project_root / "project.json")
    assert main_window._document.project_root == created.project_root


def test_open_project_records_a_relative_path_as_absolute(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    created = ProjectService().create_project(tmp_path / "relative.mufinder", "Relative")
    monkeypatch.chdir(tmp_path)

    assert main_window.open_project(Path("relative.mufinder"))

    assert main_window._recent_projects.paths()[0] == str(created.project_root.resolve())


@pytest.mark.parametrize("make_target", ["missing", "empty_folder"])
def test_open_project_reports_a_path_without_a_project(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, make_target: str
) -> None:
    target = tmp_path / "not_a_project"
    if make_target == "empty_folder":
        target.mkdir()
    errors: list[tuple[str, str]] = []
    monkeypatch.setattr(
        main_window_module.QMessageBox,
        "critical",
        lambda _parent, title, text: errors.append((title, text)),
    )

    assert not main_window.open_project(target)

    assert errors == [("Invalid project", f"{target} does not contain project.json.")]
    assert main_window._document is None


def test_open_project_reports_an_unreadable_project(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "broken.mufinder"
    target.mkdir()
    (target / "project.json").write_text("{not json", encoding="utf-8")
    errors: list[str] = []
    monkeypatch.setattr(
        main_window_module.QMessageBox,
        "critical",
        lambda _parent, title, _text: errors.append(title),
    )

    assert not main_window.open_project(target)

    assert errors == ["Open failed"]
    assert main_window._document is None


def test_project_pages_are_built_once_on_demand_from_the_latest_project(main_window, tmp_path):
    from tests.support.main_window import project_with_host

    window = main_window
    stack = window._main_stack
    eager = stack.count()
    for index in (1, 2):
        service, document, host = project_with_host(tmp_path, f"Project {index}")
        document.ui_state["muon_generation_form"] = {
            "method": "manual",
            "manual": {"x": index / 10},
        }
        service.save_project(document)
        assert window.open_project(document.project_root)
        window._refresh_jobs_table()
        assert stack.count() == eager

    current = window._document
    before = window._project_service.unsaved_changes(current)
    assert before is not UnsavedChanges.UI_STATE
    assert window.show_page("muon_candidates")
    view = stack.currentWidget()
    assert view._host_structure.id == host.id
    assert view.collect_state()["manual"]["x"] == pytest.approx(0.2)
    assert window._project_service.unsaved_changes(current) is before
    view._manual_x.setValue(0.3)
    assert current.ui_state["muon_generation_form"]["manual"]["x"] == pytest.approx(0.3)
    assert window._project_service.unsaved_changes(current) is UnsavedChanges.UI_STATE

    assert stack.count() == eager + 1
    assert window.show_page("magnetic_fields:polarisation")
    magnetic = stack.currentWidget()
    assert magnetic.active_tab_key() == "polarisation"
    assert window.show_page("magnetic_fields")
    assert stack.currentWidget() is magnetic
    assert magnetic.active_tab_key() == "local_fields"
    assert window.show_page("polarisation")
    assert stack.currentWidget() is magnetic
    assert magnetic.active_tab_key() == "polarisation"
    assert window.show_page("muon_sites")
    summary = stack.currentWidget()
    assert window.show_page("host_structure")
    host_page = stack.currentWidget()
    assert stack.count() == eager + 4
    assert (
        stack.indexOf(host_page)
        < stack.indexOf(view)
        < stack.indexOf(summary)
        < stack.indexOf(magnetic)
    )
    assert window.show_page("muon_candidates")
    assert stack.currentWidget() is view
    assert stack.count() == eager + 4
    assert view.collect_state()["manual"]["x"] == pytest.approx(0.3)
    assert window._project_service.unsaved_changes(current) is UnsavedChanges.UI_STATE
    window._save_project()
    assert window.open_project(document.project_root)
    assert window.show_page("muon_candidates")
    assert stack.currentWidget() is view
    assert view.collect_state()["manual"]["x"] == pytest.approx(0.3)


@pytest.mark.parametrize("first_visit", ["at_open", "after_switch", "after_return"])
def test_generation_uses_the_new_host_after_switching(main_window, tmp_path, first_visit):
    from tests.support.main_window import project_with_host
    from tests.support.structures import host_structure

    service, document, initial = project_with_host(
        tmp_path, "Hosts", host=host_structure(species=("Co", "F"))
    )
    iron = host_structure(label="Iron", lattice=6.0, species=("Fe",), positions=((0, 0, 0),))
    service.add_structure(document, iron)
    document.ui_state["muon_generation_form"] = {
        "method": "near_element",
        "near_element": {"element": "F"},
        "random": {"selection_mode": "count", "count": 12, "min_muon_muon": 0.25},
    }
    service.save_project(document)
    assert main_window.open_project(document.project_root)
    if first_visit == "at_open":
        assert main_window.show_page("muon_candidates")
        saved = main_window._muon_generation_view.collect_state()
        assert saved["near_element"]["element"] == "F"
        assert saved["random"]["min_muon_muon"] == 0.25

    assert main_window.show_page("host_structure")
    main_window._host_structure_view.active_host_change_requested.emit(str(iron.id))
    assert main_window._document.project.host_structure_id == iron.id
    if first_visit != "after_return":
        assert main_window.show_page("muon_candidates")
        view = main_window._muon_generation_view
        state = view.collect_state()
        assert state["near_element"]["element"] == "Fe"
        assert view._near_element.count() == 1
        assert state["random"]["count"] == 12
        assert state["random"]["min_muon_muon"] != 0.25

    # A round trip through iron also drops the saved F selection.
    main_window._host_structure_view.active_host_change_requested.emit(str(initial.id))
    assert main_window.show_page("muon_candidates")
    assert main_window._muon_generation_view.collect_state()["near_element"]["element"] == "Co"


def test_refresh_and_close_leave_unvisited_project_pages_unbuilt(main_window, tmp_path):
    from tests.support.main_window import open_project_with_host

    window = main_window
    count = window._main_stack.count()
    open_project_with_host(window, tmp_path)
    window._request_dashboard_flush(failure_message="Could not save")
    window._flush_dashboard()
    window.close()
    assert window._main_stack.count() == count


def test_project_pages_without_a_document_show_no_host(main_window):
    host = main_window._host_structure_view
    generation = main_window._muon_generation_view
    assert not host._viewer._atoms
    assert generation._host_structure is None
    assert generation._active_host is None


def test_show_page_selects_a_workflow_page(project_with_host) -> None:
    window, _service, _document = project_with_host

    assert window.show_page("uep")

    assert window._main_stack.currentWidget() is window._uep_view


def test_show_page_warns_about_an_unknown_page(
    project_with_host, monkeypatch: pytest.MonkeyPatch
) -> None:
    window, _service, _document = project_with_host
    current = window._main_stack.currentWidget()
    warnings: list[str] = []
    monkeypatch.setattr(
        main_window_module.QMessageBox,
        "warning",
        lambda _parent, title, text: warnings.append(text),
    )

    assert not window.show_page("no_such_page")

    assert warnings == ["MuFinder has no page named 'no_such_page' for the open project."]
    assert window._main_stack.currentWidget() is current


def test_show_page_treats_the_removed_supercell_editor_route_as_unknown(
    project_with_host, monkeypatch: pytest.MonkeyPatch
) -> None:
    window, _service, _document = project_with_host
    current = window._main_stack.currentWidget()
    warnings: list[str] = []
    monkeypatch.setattr(
        main_window_module.QMessageBox,
        "warning",
        lambda _parent, title, _text: warnings.append(title),
    )

    assert not window.show_page("supercell_editor")

    assert warnings == ["Unknown page"]
    assert window._main_stack.currentWidget() is current


def test_show_page_needs_an_open_project(main_window, monkeypatch: pytest.MonkeyPatch) -> None:
    warnings: list[str] = []
    monkeypatch.setattr(
        main_window_module.QMessageBox,
        "warning",
        lambda _parent, title, _text: warnings.append(title),
    )

    assert not main_window.show_page("uep")

    assert warnings == ["No project open"]


def test_page_routes_match_the_project_navigator(project_with_host) -> None:
    from mufinder.app.project_navigator import PROJECT_HOME_ROUTE
    from mufinder.main import PAGE_ROUTES

    window, _service, _document = project_with_host
    # Saved workspaces and comparison tables add routes of their own under a "/";
    # the project home is where a project opens, so it needs no --page value.
    routes = {
        row.route
        for row in window._project_navigator.rows()
        if row.route is not None and "/" not in row.route and row.route != PROJECT_HOME_ROUTE
    }

    assert routes == set(PAGE_ROUTES)


def test_open_recent_project_removes_missing_entry(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = MainWindow()
    missing_path = str(tmp_path / "missing_recent.mufinder")
    window._recent_projects.set_paths([missing_path])

    warnings: list[str] = []
    monkeypatch.setattr(
        main_window_module.QMessageBox, "warning", lambda *args, **kwargs: warnings.append("warn")
    )

    window._open_recent_project(missing_path)

    assert warnings == ["warn"]
    assert window._recent_projects.paths() == []
    window.close()


def test_file_dialogs_use_scoped_last_selected_directory(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_root = tmp_path / "dialog_reuse.mufinder"
    ProjectService().create_project(project_root, "DialogReuse")

    window = MainWindow()

    chosen_dirs: list[str] = []

    def fake_get_existing_directory(*args, **kwargs) -> str:
        start_dir = args[2] if len(args) > 2 else kwargs.get("dir", "")
        chosen_dirs.append(start_dir)
        if len(chosen_dirs) == 1:
            return str(project_root)
        return ""

    source_dir = tmp_path / "imports"
    source_dir.mkdir()
    source = source_dir / "host.cif"
    atoms = Atoms(
        "Si",
        scaled_positions=[[0.0, 0.0, 0.0]],
        cell=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        pbc=True,
    )
    ase_write(source, atoms)

    structure_dialog_dirs: list[str] = []

    def fake_get_open_file_name(*args, **kwargs) -> tuple[str, str]:
        start_dir = args[2] if len(args) > 2 else kwargs.get("dir", "")
        structure_dialog_dirs.append(start_dir)
        return (str(source), "Structure Files")

    monkeypatch.setattr(
        file_dialogs_module.QFileDialog,
        "getExistingDirectory",
        fake_get_existing_directory,
    )
    monkeypatch.setattr(
        file_dialogs_module.QFileDialog,
        "getOpenFileName",
        fake_get_open_file_name,
    )

    window._open_project()
    window._on_load_structure_requested()
    window._open_project()

    assert structure_dialog_dirs == [str(project_root)]
    assert len(chosen_dirs) == 2
    assert chosen_dirs[1] == str(project_root)
    window.close()


def test_journal_write_does_not_change_active_workflow_view_on_submission(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = main_window
    service = ProjectService()
    doc = service.create_project(
        tmp_path / "journal_route_preserved.mufinder", "JournalRoutePreserved"
    )
    host = Structure(
        label="Host",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(doc, host)
    doc.project.host_structure_id = host.id
    job = service.add_job(
        doc,
        label="conv_ecut_300",
        workflow_stage=main_window_module.WorkflowStage.CONVERGENCE_CUTOFF,
        calc_type="castep_convergence_cutoff",
    )
    output_dir = doc.project_root / "files" / "convergence_cutoff"
    (output_dir / job.label).mkdir(parents=True, exist_ok=True)
    service.register_convergence_cutoff_definition(
        doc,
        host_structure_id=host.id,
        parameters={
            "name_prefix": "conv",
            "sweep_values": [300.0],
            "shared_params": {"task": "SINGLEPOINT"},
            "overrides": [],
        },
        output_directory=output_dir,
        job_ids_by_cutoff={main_window_module.MainWindow._cutoff_key(300.0): str(job.id)},
    )
    window._document = doc
    window._refresh_ui_after_project_change()

    monkeypatch.setattr(
        jobs_controller_module,
        "load_castep_setup",
        lambda _settings: CastepSetup(executable_path="/usr/bin/castep", mpirun_path=""),
    )

    class _FakeDialog:
        DialogCode = SimpleNamespace(Accepted=1)

        def __init__(self, **_kwargs) -> None:
            pass

        def exec(self) -> int:
            return 1

        def config(self):
            return SimpleNamespace(num_cores=1, parallel=False, max_concurrent=1)

    monkeypatch.setattr(jobs_controller_module, "LocalSubmissionDialog", _FakeDialog)
    monkeypatch.setattr(window._local_runner, "submit", lambda **kwargs: None)

    select_route(window, "host_structure")
    assert window._main_stack.currentWidget() is window._host_structure_view

    window._jobs.submit_jobs_locally([job])

    assert window._main_stack.currentWidget() is window._host_structure_view
    assert window._project_navigator.active_route() == "host_structure"
    window.close()


def test_main_window_navigator_uses_journal_route_and_view(main_window, tmp_path: Path) -> None:
    window = main_window
    doc = ProjectService().create_project(tmp_path / "journal_route.mufinder", "JournalRoute")
    window._document = doc
    window._refresh_ui_after_project_change()

    journal_row = window._project_navigator.row("provenance_log")
    assert journal_row is not None
    assert journal_row.label == "Journal"
    # Journal is the second row, under Project Home.
    assert window._project_navigator.rows()[1] == journal_row

    select_route(window, "provenance_log")

    assert window._main_stack.currentWidget() is window._journal_view
    window.close()


def test_main_window_journal_populates_from_imported_provenance(
    main_window, tmp_path: Path
) -> None:
    window = main_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "journal_populated.mufinder", "JournalPopulated")
    window._document = doc

    source = tmp_path / "host.cif"
    atoms = Atoms(
        "Si",
        scaled_positions=[[0.0, 0.0, 0.0]],
        cell=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        pbc=True,
    )
    ase_write(source, atoms)
    service.import_structure_file(doc, source, make_active=True)

    window._refresh_ui_after_project_change()
    select_route(window, "provenance_log")

    texts = [label.text() for label in window._journal_view.findChildren(QLabel)]
    expected_day = doc.provenance[-1].timestamp.astimezone().strftime("%A %d %B %Y")
    assert expected_day in texts
    assert "Host structure imported" in texts
    window.close()


def test_journal_open_in_shows_the_workflow_page(main_window, tmp_path: Path) -> None:
    window = main_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "journal_open.mufinder", "JournalOpen")
    window._document = doc
    service.set_recommended_cutoff(doc, 600.0)
    window._refresh_ui_after_project_change()
    select_route(window, "provenance_log")

    card = window._journal_view._cards()[-1]
    card.set_expanded(True)
    button = card.findChild(QPushButton)
    assert button.text() == "Open in Convergence Testing > Cutoff Energy"
    assert not button.isHidden()

    button.click()

    assert window._main_stack.currentWidget() is window._convergence_view
    window.close()


def test_main_window_close_prompts_to_save_visible_project(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = main_window
    service = ProjectService()
    window._document = service.create_project(tmp_path / "close_prompt.mufinder", "ClosePrompt")

    saves: list[bool] = []
    shutdowns: list[bool] = []
    monkeypatch.setattr(window._project_service, "save_project", lambda _doc: saves.append(True))
    monkeypatch.setattr(window._local_runner, "shutdown", lambda: shutdowns.append(True))

    window.show()
    window.close()

    assert saves == [True]
    assert shutdowns == [True]


def test_main_window_close_cancel_keeps_window_open(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = main_window
    service = ProjectService()
    window._document = service.create_project(tmp_path / "close_cancel.mufinder", "CloseCancel")

    shutdowns: list[bool] = []
    monkeypatch.setattr(workflow_table_utils, "confirm_choice", lambda *_a, **_k: "cancel")
    monkeypatch.setattr(window._local_runner, "shutdown", lambda: shutdowns.append(True))

    window.show()
    window.close()

    assert shutdowns == []
    assert window.isVisible() is True
    window._document = None
    window.close()


def test_main_window_file_helpers_cover_file_prompt_and_unique_archive(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    answers: list[str] = []
    asked: list[list[str]] = []

    details: list[str] = []

    def _choose(_parent, _title, _text, choices, *, default, escape, **kwargs) -> str:
        asked.append([key for key, _label in choices])
        details.append(kwargs["detail"])
        assert (default, escape) == ("cancel", "cancel")
        return answers.pop(0)

    window = main_window
    monkeypatch.setattr(workflow_table_utils, "confirm_choice", _choose)
    ask = partial(
        window._jobs.prompt_job_file_disposition,
        title="Remove cutoff with files",
        text="Cutoff 300 eV has associated files in job.",
        keep_text="or 'Cancel' to keep the cutoff entry.",
    )

    answers[:] = ["delete", "archive", "cancel"]
    assert ask() == "delete"
    assert ask() == "archive"
    assert ask() is None
    assert asked[0] == ["delete", "archive", "cancel"]
    answers[:] = ["delete", "delete_all", "archive_all"]
    assert ask(include_apply_all=True) == "delete"
    assert ask(include_apply_all=True) == "delete_all"
    assert ask(include_apply_all=True) == "archive_all"
    assert asked[-1] == ["delete", "archive", "delete_all", "archive_all", "cancel"]
    # The detail names every button shown, then what Cancel keeps.
    assert details[0] == (
        f"Choose {quote_control('Delete files')} to delete those files, "
        f"{quote_control('Move files')} to move them into a "
        "separate 'removed_from_workflow' subfolder, or 'Cancel' to keep the cutoff entry."
    )
    assert details[-1] == (
        f"Choose {quote_control('Delete files')} to delete those files, "
        f"{quote_control('Move files')} to move them into a "
        f"separate 'removed_from_workflow' subfolder, {quote_control('Delete all')} or "
        f"{quote_control('Move all')} to do the "
        "same with these files and with all the files still to be asked about, or 'Cancel' "
        "to keep the cutoff entry."
    )

    file_path = tmp_path / "orphan.txt"
    file_path.write_text("x", encoding="utf-8")
    window._job_file_cleanup.delete_path(file_path)
    assert not file_path.exists()

    output_root = tmp_path / "files"
    source = output_root / "job_a"
    archive_root = output_root / "removed_from_workflow"
    archive_root.mkdir(parents=True, exist_ok=True)
    (archive_root / "job_a").mkdir()
    source.mkdir(parents=True, exist_ok=True)

    archived = window._job_file_cleanup.archive_directory(source, output_root)

    assert archived.name == "job_a_1"
    assert archived.exists()
    assert not source.exists()
    window.close()


def test_every_workflow_table_resolves_job_files_through_its_controller(main_window) -> None:
    """Open Containing Folder / Export Inputs/Outputs… in each row menu ask its controller."""

    window = main_window
    pairs = [
        (window._convergence_view, window._convergence_controller),
        (window._kpoint_convergence_view, window._kpoint_convergence_controller),
        (window._pristine_relaxation_view, window._pristine_relaxation_controller),
        (window._uep_view, window._uep_controller),
        (window._muon_relaxation_view, window._muon_relaxation_controller),
        (window._quantum_corrections_view, window._quantum_corrections_controller),
        (window._ensure_energy_barriers_view(), window._energy_barriers_controller),
    ]
    for view, controller in pairs:
        assert view.job_files_menu._source == controller.job_files_exports


def _seed_downstream_views_project(window, tmp_path: Path, name: str):
    """Open a project with Hyperfine, Quantum (with phonon result), and Energy Barriers rows."""
    import mufinder.app.workflow_controllers.quantum_corrections as quantum_controller_module
    from mufinder.domain.enums import JobStatus
    from mufinder.domain.models import CalculationRun, Result
    from mufinder.workflow.quantum import QUANTUM_PHONON_CALC_TYPE
    from PySide6.QtWidgets import QDialog

    from tests.support.main_window import stage_quantum_row

    class _ShownDialog(QDialog):
        def __init__(self, *, parent=None, **_kwargs) -> None:
            super().__init__(parent)

    service = ProjectService()
    doc = service.create_project(tmp_path / f"{name}.mufinder", name)
    window._document = doc
    _definition, candidate, _singlepoint = stage_quantum_row(window, service, doc)
    (phonon,) = window._quantum_corrections_controller.materialize([candidate.key])
    phonon_dir = window._job_output_directory(phonon)
    assert phonon_dir is not None
    phonon_file = phonon_dir / f"{phonon_dir.name}.phonon"
    phonon_file.write_text("phonon", encoding="utf-8")
    phonon.status = JobStatus.COMPLETED
    run = CalculationRun(job_id=phonon.id, status=JobStatus.COMPLETED)
    doc.runs[run.id] = run
    result = Result(
        calculation_run_id=run.id,
        result_type=QUANTUM_PHONON_CALC_TYPE,
        data={"muon_zpe_eV": 0.25, "phonon_file": str(phonon_file)},
    )
    run.result_id = result.id
    doc.results[result.id] = result
    choose_page_sites(
        window._hyperfine_coupling_controller,
        [c.key for c in window._hyperfine_coupling_controller.candidates()],
    )
    choose_page_sites(
        window._quantum_corrections_controller,
        [c.key for c in window._quantum_corrections_controller.candidates()],
    )
    window._energy_barriers_controller.select_endpoints(candidate.key, candidate.key)
    service.save_project(doc)

    window._refresh_ui_after_project_change()
    select_route(window, "hyperfine_coupling")
    select_route(window, "quantum_corrections")
    select_route(window, "energy_barriers")
    return service, doc, result, _ShownDialog, quantum_controller_module


def test_clearing_document_clears_downstream_views_and_closes_quantum_analysis_dialog(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = main_window
    _service, _doc, result, shown_dialog, quantum_module = _seed_downstream_views_project(
        window, tmp_path, "clear_downstream"
    )
    monkeypatch.setattr(quantum_module, "QuantumPhononAnalysisDialog", shown_dialog)
    window._quantum_corrections_controller.open_analysis(str(result.id))
    dialog = window._quantum_corrections_controller.analysis_dialog(result.id)
    assert dialog is not None and dialog.isVisible()
    assert len(window._hyperfine_coupling_view._source_rows) == 1
    assert len(window._quantum_corrections_view._source_rows) == 1
    assert window._energy_barriers_view is not None
    selected_endpoints = window._energy_barriers_view.selected_endpoint_keys()
    assert selected_endpoints[0] and selected_endpoints[0] == selected_endpoints[1]

    window._document = None
    window._refresh_jobs_table()

    assert window._hyperfine_coupling_view._source_rows == []
    assert window._quantum_corrections_view._source_rows == []
    assert window._energy_barriers_view.selected_endpoint_keys() == ("", "")
    assert window._energy_barriers_view._source_rows == []
    assert window._quantum_corrections_controller.analysis_dialog(result.id) is None
    assert not dialog.isVisible()
    window.close()


def test_switching_project_refreshes_downstream_views_and_closes_analysis_dialogs(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PySide6.QtWidgets import QDialog

    window = main_window
    service, _doc_a, result_a, shown_dialog, quantum_module = _seed_downstream_views_project(
        window, tmp_path, "project_a"
    )
    monkeypatch.setattr(quantum_module, "QuantumPhononAnalysisDialog", shown_dialog)
    window._quantum_corrections_controller.open_analysis(str(result_a.id))
    quantum_dialog = window._quantum_corrections_controller.analysis_dialog(result_a.id)
    assert quantum_dialog is not None and quantum_dialog.isVisible()

    # Also track a live UEP analysis dialog whose closeEvent emits state_changed.
    class _FakeUepDialog(QDialog):
        def flush_pending_state(self) -> None:
            pass

        def closeEvent(self, event) -> None:
            window._uep_controller.analysis_state_changed(
                result_a.id, {"leaked_from_project_a": True}
            )
            super().closeEvent(event)

    uep_dialog = _FakeUepDialog(window)
    uep_dialog.show()
    window._uep_controller._analysis_dialogs[result_a.id] = uep_dialog
    assert uep_dialog.isVisible()

    doc_b = service.create_project(tmp_path / "project_b.mufinder", "ProjectB")
    service.save_project(doc_b)

    assert window.open_project(doc_b.project_root) is True

    # All three downstream views refreshed immediately without needing to revisit their routes.
    assert window._hyperfine_coupling_view._source_rows == []
    assert window._quantum_corrections_view._source_rows == []
    assert window._energy_barriers_view is not None
    assert window._energy_barriers_view.selected_endpoint_keys() == ("", "")
    assert window._energy_barriers_view._source_rows == []
    # Both open analysis dialogs from Project A were closed, and Project B's ui_state is clean.
    assert window._quantum_corrections_controller.analysis_dialog(result_a.id) is None
    assert not quantum_dialog.isVisible()
    assert not uep_dialog.isVisible()
    assert window._uep_controller._analysis_dialogs == {}
    assert "uep_analysis_states" not in window._document.ui_state
    window.close()


def test_background_job_completion_dispatches_before_lazy_workflow_page_is_visited(
    main_window, tmp_path: Path
) -> None:
    from mufinder.castep_io.output_parser import CastepResult
    from mufinder.domain.enums import JobStatus, WorkflowStage
    from tests.support.jobs import set_job_state
    from tests.support.main_window import flush_dashboard, project_with_host

    window = main_window
    service, doc, host = project_with_host(tmp_path, "LazyCompletion")
    job = service.add_job(
        doc,
        label="conv_350",
        workflow_stage=WorkflowStage.CONVERGENCE_CUTOFF,
        calc_type="castep_singlepoint",
    )
    service.register_convergence_cutoff_definition(
        doc,
        host_structure_id=host.id,
        parameters={
            "name_prefix": "conv",
            "sweep_values": [350.0],
            "shared_params": {"task": "SINGLEPOINT"},
            "overrides": [],
        },
        output_directory=doc.project_root / "files" / "convergence_cutoff",
        job_ids_by_cutoff={"350": str(job.id)},
    )
    doc.ui_state["convergence_form"] = {"name_prefix": "conv", "cutoff_energies": [350.0]}
    service.save_project(doc)

    assert window.open_project(doc.project_root) is True
    assert window._pages.cutoff is None
    assert window._pages.convergence_overview is None

    # Job starts and completes in the background before Cutoff Convergence is ever visited.
    assert window._document is not None
    live_job = window._document.jobs[job.id]
    set_job_state(live_job, JobStatus.ACTIVE)
    window._jobs._on_local_job_finished(
        job.id, CastepResult(completed=True, total_energy=-123.45, max_force=0.01)
    )
    flush_dashboard(window)

    assert window._pages.cutoff is None
    assert window._document is not None
    assert window._document.jobs[job.id].status == JobStatus.COMPLETED
    run = window._run_for_job(job.id)
    assert run is not None and run.result_id in window._document.results

    # Visiting the page afterwards builds it once, shows the completed row, and stays clean.
    assert window._project_service.unsaved_changes(window._document) is UnsavedChanges.NONE
    assert window.show_page("convergence_cutoff") is True
    assert window._pages.cutoff is not None
    assert window._project_service.unsaved_changes(window._document) is UnsavedChanges.NONE
    table = window._convergence_view._table
    assert table.rowCount() == 1
    assert table.item(0, window._convergence_view._KEY_COLUMN).text() == "350"
    assert table.item(0, window._convergence_view._STATUS_COLUMN).text().lower() == "completed"
    window.close()


def test_project_switch_and_reload_before_and_after_visiting_lazy_workflow_routes(
    main_window, tmp_path: Path
) -> None:
    from tests.support.main_window import project_with_host

    def _make_project(folder: str, name: str, cutoffs: list[float], pristine_label: str) -> Path:
        service, doc, _host = project_with_host(tmp_path / folder, name)
        doc.ui_state["convergence_form"] = {
            "name_prefix": f"{name.lower()}_conv",
            "cutoff_energies": cutoffs,
        }
        doc.ui_state["pristine_relaxation_form"] = {
            "name_prefix": "pristine",
            "rows": [
                {
                    "label": pristine_label,
                    "fix_all_cell": False,
                    "supercell_matrix": None,
                    "params": {},
                    "added_advanced": [],
                }
            ],
        }
        service.save_project(doc)
        return doc.project_root

    lazy_slots = (
        "convergence_overview",
        "cutoff",
        "kpoint",
        "pristine_relaxation",
        "uep",
        "muon_relaxation",
        "hyperfine_coupling",
        "quantum_corrections",
    )

    root_a = _make_project("a", "ProjectA", [300.0, 400.0], "pristine_a")
    root_b = _make_project("b", "ProjectB", [500.0, 600.0], "pristine_b")

    window = main_window
    assert window.open_project(root_a) is True
    assert all(getattr(window._pages, slot) is None for slot in lazy_slots)

    # Switch to Project B before visiting any lazy workflow route: all stay unbuilt.
    assert window.open_project(root_b) is True
    assert all(getattr(window._pages, slot) is None for slot in lazy_slots)
    assert window._project_service.unsaved_changes(window._document) is UnsavedChanges.NONE

    # Visit Cutoff Convergence and Pristine Relaxation: build in canonical order, clean state.
    assert window.show_page("pristine_relaxation") is True
    assert window.show_page("convergence_cutoff") is True
    assert window._pages.cutoff is not None
    assert window._pages.pristine_relaxation is not None
    assert window._main_stack.indexOf(window._pages.cutoff) < window._main_stack.indexOf(
        window._pages.pristine_relaxation
    )
    assert all(
        getattr(window._pages, slot) is None
        for slot in lazy_slots
        if slot not in {"cutoff", "pristine_relaxation"}
    )
    assert window._project_service.unsaved_changes(window._document) is UnsavedChanges.NONE
    cutoff_table = window._convergence_view._table
    assert [
        cutoff_table.item(row, window._convergence_view._KEY_COLUMN).text()
        for row in range(cutoff_table.rowCount())
    ] == ["500", "600"]
    pristine_table = window._pristine_relaxation_view._table
    assert pristine_table.item(0, window._pristine_relaxation_view._LABEL_COLUMN).text() == (
        "pristine_b"
    )

    # Switch back to Project A and reload: visited pages update; unvisited pages stay unbuilt.
    for target_root in (root_a, root_a):
        assert window.open_project(target_root) is True
        assert window._project_service.unsaved_changes(window._document) is UnsavedChanges.NONE
        active_cutoff_table = window._convergence_view._table
        assert [
            active_cutoff_table.item(row, window._convergence_view._KEY_COLUMN).text()
            for row in range(active_cutoff_table.rowCount())
        ] == ["300", "400"]
        assert pristine_table.item(0, window._pristine_relaxation_view._LABEL_COLUMN).text() == (
            "pristine_a"
        )
        assert all(
            getattr(window._pages, slot) is None
            for slot in lazy_slots
            if slot not in {"cutoff", "pristine_relaxation"}
        )
    window.close()
