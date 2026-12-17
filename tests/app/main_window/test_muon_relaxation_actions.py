"""Muon relaxation actions in the main window."""

from __future__ import annotations

import mufinder.app.workflow_controllers.muon_relaxation as muon_relaxation_controller_module
from mufinder.app.relaxation_types import MuonRelaxationConfig, MuonRelaxationRow
from mufinder.domain.charge_states import muon_relaxation_calc_type
from mufinder.app.workflow_config_codecs import muon_relaxation_row_signature
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from PySide6.QtCore import Qt

import mufinder.app.main_window as main_window_module
from mufinder.app import workflow_table_utils
from mufinder.app.workflow_table_utils import confirm_choice as _real_confirm_choice
from tests.support.jobs import set_job_state
from tests.support.qt import answer_next_message_box, record_warnings
import mufinder.services.job_artifacts as job_artifacts_module
from mufinder.castep_io.output_parser import CastepResult
from mufinder.domain.charge_states import MUON_RELAXATION_CALC_TYPES
from mufinder.domain.enums import EndReason, JobActivity, JobStatus, WorkflowStage
from mufinder.domain.models import (
    CalculationDefinition,
    CalculationRun,
    MuonSite,
    Result,
    Structure,
)
from mufinder.services.project_service import ProjectService
from mufinder.services.failure_diagnosis import failure_log_files
from mufinder.app.workflow_config_codecs import (
    deserialize_muon_relaxation_config,
    serialize_muon_relaxation_config,
)


def test_main_window_muon_job_uses_row_label_and_charge_seed_directory(
    main_window, tmp_path: Path
) -> None:
    window = main_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "muon_seed_dir.mufinder", "MuonSeedDir")
    host = Structure(
        label="Host",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(doc, host)
    job = service.add_job(
        doc,
        label="Random Site 1",
        workflow_stage=main_window_module.WorkflowStage.MUON_RELAXATION,
        calc_type="castep_positivemuon_relaxation",
    )
    definition = CalculationDefinition(
        workflow_stage=main_window_module.WorkflowStage.MUON_RELAXATION,
        calc_type="castep_muon_relaxation",
        parameters={
            "output_directory": "files/muon_relaxation",
            "job_ids_by_label": {"positivemuon:Random Site 1": str(job.id)},
            "job_seed_names_by_label": {"positivemuon:Random Site 1": "positivemuon_Random_Site_1"},
        },
        input_structure_ids=[host.id],
    )
    doc.calculations[definition.id] = definition
    window._document = doc

    output_dir = (
        doc.project_root
        / "files"
        / "muon_relaxation"
        / "positivemuon"
        / "positivemuon_Random_Site_1"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    assert job.label == "Random Site 1"
    assert window._job_output_directory(job) == output_dir
    assert window._job_seed_name(job) == "positivemuon_Random_Site_1"
    assert (
        window._jobs._cluster_workflow_directory_fragment([job]) == "muon_relaxation/positivemuon"
    )
    window.close()


def test_main_window_muon_cluster_job_recovers_seed_from_remote_directory(
    main_window,
    tmp_path: Path,
) -> None:
    window = main_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "muon_remote_seed_dir.mufinder", "MuonRemoteSeedDir")
    job = service.add_job(
        doc,
        label="Random Site 20",
        workflow_stage=main_window_module.WorkflowStage.MUON_RELAXATION,
        calc_type="castep_positivemuon_relaxation",
    )
    job.remote_job_id = "703535"
    job.remote_directory = (
        "/mnt/redwoodfs/bmh/CoF2/muon_relaxation/positivemuon/positivemuon_Random_Site_20"
    )
    definition = CalculationDefinition(
        workflow_stage=main_window_module.WorkflowStage.MUON_RELAXATION,
        calc_type="castep_muon_relaxation",
        parameters={
            "output_directory": "files/muon_relaxation",
            "job_ids_by_label": {"positivemuon:Random Site 20": str(job.id)},
            "job_seed_names_by_label": {},
        },
    )
    doc.calculations[definition.id] = definition
    window._document = doc

    output_dir = (
        doc.project_root
        / "files"
        / "muon_relaxation"
        / "positivemuon"
        / "positivemuon_Random_Site_20"
    )
    stale_label_dir = (
        doc.project_root / "files" / "muon_relaxation" / "positivemuon" / "Random Site 20"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    stale_label_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "positivemuon_Random_Site_20.0001.err").write_text(
        "rank error\n", encoding="utf-8"
    )
    (output_dir / "castep.mpi-703535.out").write_text("scheduler error\n", encoding="utf-8")

    candidates = failure_log_files(job, output_dir, window._job_seed_name(job))

    assert window._job_output_directory(job) == output_dir
    assert window._job_seed_name(job) == "positivemuon_Random_Site_20"
    assert [path.name for path in candidates] == [
        "castep.mpi-703535.out",
        "positivemuon_Random_Site_20.0001.err",
    ]
    window.close()


def test_main_window_muon_job_recovers_legacy_sanitized_seed_directory(
    main_window,
    tmp_path: Path,
) -> None:
    window = main_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "muon_legacy_seed_dir.mufinder", "MuonLegacySeedDir")
    job = service.add_job(
        doc,
        label="Random Site 16",
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        calc_type=MUON_RELAXATION_CALC_TYPES["positive_muon"],
    )
    definition = CalculationDefinition(
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        calc_type="castep_muon_relaxation",
        parameters={
            "output_directory": "files/muon_relaxation",
            "job_ids_by_label": {"positivemuon:Random Site 16": str(job.id)},
            "job_seed_names_by_label": {},
        },
    )
    doc.calculations[definition.id] = definition
    window._document = doc

    output_dir = (
        doc.project_root
        / "files"
        / "muon_relaxation"
        / "positivemuon"
        / "positivemuon_Random_Site_16"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    assert window._job_output_directory(job) == output_dir
    assert window._job_seed_name(job) == "positivemuon_Random_Site_16"
    assert window._cluster_runner.invalid_remote_job_labels([window._job_seed_name(job)]) == []
    window.close()


def test_materialize_muon_relaxation_filters_charge_qualified_selection(
    main_window, tmp_path: Path
) -> None:
    window = main_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "muon_charge_selection.mufinder", "MuonChargeSelection")
    host = Structure(
        label="Host",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(doc, host)
    site_id = uuid4()
    definition = CalculationDefinition(
        workflow_stage=main_window_module.WorkflowStage.MUON_RELAXATION,
        calc_type="castep_muon_relaxation",
        parameters={
            "configuration": {
                "rows": [
                    {
                        "site_id": str(site_id),
                        "label": "Shared Site",
                        "initial_fractional_position": [0.1, 0.2, 0.3],
                        "charge_state": "positive_muon",
                    },
                    {
                        "site_id": str(site_id),
                        "label": "Shared Site",
                        "initial_fractional_position": [0.1, 0.2, 0.3],
                        "charge_state": "muonium",
                    },
                ]
            },
            "output_directory": "files/muon_relaxation",
            "job_ids_by_label": {},
        },
        input_structure_ids=[host.id],
    )
    doc.calculations[definition.id] = definition
    doc.ui_state[window._ACTIVE_MUON_RELAXATION_DEFINITION_KEY] = str(definition.id)
    window._document = doc
    save_calls: list[str] = []
    original_save = window._project_service.save_project

    def _save_project(document) -> None:
        save_calls.append("save")
        original_save(document)

    window._project_service.save_project = _save_project

    jobs = window._muon_relaxation_controller.materialize(["muonium:Shared Site"])

    assert len(jobs) == 1
    assert save_calls == ["save"]
    assert jobs[0].calc_type == "castep_muonium_relaxation"
    assert definition.parameters["job_ids_by_label"] == {"muonium:Shared Site": str(jobs[0].id)}
    assert "positivemuon:Shared Site" not in definition.parameters["job_ids_by_label"]
    assert (
        doc.project_root
        / "files"
        / "muon_relaxation"
        / "muonium"
        / "muonium_Shared_Site"
        / "muonium_Shared_Site.cell"
    ).exists()
    assert not (doc.project_root / "files" / "muon_relaxation" / "positivemuon").exists()
    window.close()


def test_muon_relaxation_staging_saves_the_project(main_window, tmp_path: Path) -> None:
    window = main_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "muon_stage_autosave.mufinder", "MuonStageAutosave")
    site = MuonSite(
        label="Random Site 1",
        status="generated",
        initial_fractional_position=[0.1, 0.2, 0.3],
        generation_method="random",
    )
    doc.sites[site.id] = site
    service.save_project(doc)
    window._document = doc
    save_calls: list[str] = []
    original_save = window._project_service.save_project

    def _save_project(document) -> None:
        save_calls.append("save")
        original_save(document)

    window._project_service.save_project = _save_project

    class _AcceptedChargeDialog:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def exec(self):
            return main_window_module.QDialog.DialogCode.Accepted

        def selected_charge_states(self):
            return ("positive_muon",)

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(
        muon_relaxation_controller_module, "MuonChargeStateDialog", _AcceptedChargeDialog
    )

    window._muon_relaxation_controller.stage_sites(str(site.id))

    assert save_calls == ["save"]
    assert site.status == "staged"
    reloaded = service.load_project(doc.project_root)
    assert reloaded.sites[site.id].status == "staged"
    monkeypatch.undo()
    window.close()


def test_muon_relaxation_staging_rejected_charge_dialog_leaves_site_generated(
    main_window, tmp_path: Path
) -> None:
    window = main_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "muon_stage_rejected.mufinder", "MuonStageRejected")
    site = MuonSite(
        label="Random Site 1",
        status="generated",
        initial_fractional_position=[0.1, 0.2, 0.3],
        generation_method="random",
    )
    doc.sites[site.id] = site
    window._document = doc

    class _RejectedChargeDialog:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def exec(self):
            return main_window_module.QDialog.DialogCode.Rejected

    patch = pytest.MonkeyPatch()
    patch.setattr(muon_relaxation_controller_module, "MuonChargeStateDialog", _RejectedChargeDialog)

    window._muon_relaxation_controller.stage_sites(str(site.id))

    assert site.status == "generated"
    assert "muon_relaxation_form" not in doc.ui_state
    patch.undo()
    window.close()


def test_muon_relaxation_row_removal_returns_staged_site_to_generated_without_autosave(
    main_window, tmp_path: Path
) -> None:
    window = main_window
    service = ProjectService()
    doc = service.create_project(
        tmp_path / "muon_remove_unsaved_stage.mufinder", "MuonRemoveUnsavedStage"
    )
    site = MuonSite(
        label="Random Site 1",
        status="staged",
        initial_fractional_position=[0.1, 0.2, 0.3],
        generation_method="random",
    )
    doc.sites[site.id] = site
    doc.ui_state["muon_relaxation_form"] = {
        "rows": [
            {
                "site_id": str(site.id),
                "label": "Random Site 1",
                "fractional_position": [0.1, 0.2, 0.3],
                "charge_state": "positive_muon",
            }
        ]
    }
    window._document = doc
    save_calls: list[str] = []

    def _save_project(document) -> None:
        save_calls.append("save")

    window._project_service.save_project = _save_project

    window._muon_relaxation_controller.remove_keys(["positivemuon:Random Site 1"])

    assert save_calls == []
    assert site.status == "generated"
    assert doc.ui_state["muon_relaxation_form"]["rows"] == []
    window.close()


def test_muon_relaxation_row_removal_autosaves_persisted_staged_site_revert(
    main_window, tmp_path: Path
) -> None:
    window = main_window
    service = ProjectService()
    doc = service.create_project(
        tmp_path / "muon_remove_saved_stage.mufinder", "MuonRemoveSavedStage"
    )
    site = MuonSite(
        label="Random Site 1",
        status="staged",
        initial_fractional_position=[0.1, 0.2, 0.3],
        generation_method="random",
    )
    doc.sites[site.id] = site
    doc.ui_state["muon_relaxation_form"] = {
        "rows": [
            {
                "site_id": str(site.id),
                "label": "Random Site 1",
                "fractional_position": [0.1, 0.2, 0.3],
                "charge_state": "positive_muon",
            }
        ]
    }
    service.save_project(doc)
    window._document = doc
    save_calls: list[str] = []
    original_save = window._project_service.save_project

    def _save_project(document) -> None:
        save_calls.append("save")
        original_save(document)

    window._project_service.save_project = _save_project

    window._muon_relaxation_controller.remove_keys(["positivemuon:Random Site 1"])

    assert save_calls == ["save"]
    assert site.status == "generated"
    reloaded = service.load_project(doc.project_root)
    assert reloaded.sites[site.id].status == "generated"
    assert reloaded.ui_state["muon_relaxation_form"]["rows"] == []
    window.close()


def test_a_muon_removal_whose_save_fails_says_so_in_its_status(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = main_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "muon_remove_save_fails.mufinder", "MuonSaveFails")
    site = MuonSite(
        label="Random Site 1",
        status="staged",
        initial_fractional_position=[0.1, 0.2, 0.3],
        generation_method="random",
    )
    doc.sites[site.id] = site
    doc.ui_state["muon_relaxation_form"] = {
        "rows": [
            {
                "site_id": str(site.id),
                "label": "Random Site 1",
                "fractional_position": [0.1, 0.2, 0.3],
                "charge_state": "positive_muon",
            }
        ]
    }
    service.save_project(doc)
    window._document = doc

    def _save_project(_document) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(window._project_service, "save_project", _save_project)

    window._muon_relaxation_controller.remove_keys(["positivemuon:Random Site 1"])

    assert doc.ui_state["muon_relaxation_form"]["rows"] == []
    assert window.statusBar().currentMessage() == "Removed 1 relaxation; autosave failed"
    window.close()


def test_muon_relaxation_row_removal_keeps_site_staged_when_other_jobs_share_site(
    main_window, tmp_path: Path
) -> None:
    window = main_window
    service = ProjectService()
    doc = service.create_project(
        tmp_path / "muon_remove_shared_site.mufinder", "MuonRemoveSharedSite"
    )
    site = MuonSite(
        label="Random Site 1",
        status="staged",
        initial_fractional_position=[0.1, 0.2, 0.3],
        generation_method="random",
    )
    doc.sites[site.id] = site
    doc.ui_state["muon_relaxation_form"] = {
        "rows": [
            {
                "site_id": str(site.id),
                "label": "Random Site 1",
                "fractional_position": [0.1, 0.2, 0.3],
                "charge_state": "positive_muon",
            },
            {
                "site_id": str(site.id),
                "label": "Random Site 1",
                "fractional_position": [0.1, 0.2, 0.3],
                "charge_state": "muonium",
            },
        ]
    }
    window._document = doc

    window._muon_relaxation_controller.remove_keys(["positivemuon:Random Site 1"])

    assert site.status == "staged"
    rows = doc.ui_state["muon_relaxation_form"]["rows"]
    assert len(rows) == 1
    assert rows[0]["charge_state"] == "muonium"
    assert rows[0]["site_id"] == str(site.id)
    window.close()


def _stage_one_site_from_generation(window, tmp_path: Path, monkeypatch, charge_states):
    """Stage one generated site, saved, in ``charge_states``; return it and a reader of its
    status on the Generation page."""

    service = ProjectService()
    doc = service.create_project(tmp_path / "muon_remove_refresh.mufinder", "MuonRemoveRefresh")
    site = MuonSite(
        label="Random Site 1",
        status="generated",
        initial_fractional_position=[0.1, 0.2, 0.3],
        generation_method="random",
    )
    doc.sites[site.id] = site
    service.save_project(doc)
    window._document = doc

    class _ChargeDialog:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def exec(self):
            return main_window_module.QDialog.DialogCode.Accepted

        def selected_charge_states(self):
            return tuple(charge_states)

    monkeypatch.setattr(muon_relaxation_controller_module, "MuonChargeStateDialog", _ChargeDialog)
    generation_table = window._muon_generation_view._site_table

    def generation_status() -> str:
        (row,) = [
            row
            for row in range(generation_table.rowCount())
            if generation_table.item(row, 0).text() == "Random Site 1"
        ]
        return generation_table.item(row, 2).text()

    window._muon_relaxation_controller.stage_sites(str(site.id))
    expected_badges = {
        ("positive_muon",): "Staged (μ⁺)",
        ("muonium",): "Staged (Mu)",
        ("positive_muon", "muonium"): "Staged (μ⁺, Mu)",
    }
    assert generation_status() == expected_badges[tuple(charge_states)]
    return site, generation_status


def _click_remove_on_only_row(window, charge_state: str) -> None:
    from PySide6.QtTest import QTest

    view = window._muon_relaxation_view
    table = view._tables_by_charge_state[charge_state]
    assert table.rowCount() == 1
    QTest.mouseClick(table.cellWidget(0, view._REMOVE_COLUMN), Qt.MouseButton.LeftButton)
    assert table.rowCount() == 0


@pytest.mark.parametrize("charge_state", ["positive_muon", "muonium"])
def test_generation_page_shows_a_site_generated_once_its_only_row_is_removed(
    main_window, tmp_path: Path, monkeypatch, confirmed_destructive_actions, charge_state: str
) -> None:
    window = main_window
    site, generation_status = _stage_one_site_from_generation(
        window, tmp_path, monkeypatch, [charge_state]
    )

    _click_remove_on_only_row(window, charge_state)

    assert [prompt["text"] for prompt in confirmed_destructive_actions] == ["Remove 1 row?"]
    assert generation_status() == "Generated"
    reloaded = ProjectService().load_project(window._document.project_root)
    assert reloaded.sites[site.id].status == "generated"
    assert any(record.action == "unstage_muon_relaxation_sites" for record in reloaded.provenance)
    window.close()


def test_generation_page_keeps_a_site_staged_until_its_last_tab_row_is_removed(
    main_window, tmp_path: Path, monkeypatch, confirmed_destructive_actions
) -> None:
    window = main_window
    site, generation_status = _stage_one_site_from_generation(
        window, tmp_path, monkeypatch, ["positive_muon", "muonium"]
    )

    _click_remove_on_only_row(window, "positive_muon")
    assert generation_status() == "Staged (Mu)"

    _click_remove_on_only_row(window, "muonium")
    assert site.status == "generated"
    assert generation_status() == "Generated"
    assert any(
        record.action == "unstage_muon_relaxation_sites" for record in window._document.provenance
    )
    window.close()


def test_muon_relaxation_staging_can_create_both_charge_state_tabs(
    main_window, tmp_path: Path
) -> None:
    window = main_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "muon_stage_both.mufinder", "MuonStageBoth")
    site = MuonSite(
        label="Random Site 1",
        status="generated",
        initial_fractional_position=[0.1, 0.2, 0.3],
        generation_method="random",
    )
    doc.sites[site.id] = site
    window._document = doc

    class _BothChargeDialog:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def exec(self):
            return main_window_module.QDialog.DialogCode.Accepted

        def selected_charge_states(self):
            return ("positive_muon", "muonium")

    patch = pytest.MonkeyPatch()
    patch.setattr(muon_relaxation_controller_module, "MuonChargeStateDialog", _BothChargeDialog)

    window._muon_relaxation_controller.stage_sites(str(site.id))

    rows = window._document.ui_state["muon_relaxation_form"]["rows"]
    assert [row["charge_state"] for row in rows] == ["positive_muon", "muonium"]
    assert rows[0]["label"] == "Random Site 1"
    assert rows[1]["label"] == "Random Site 1"
    assert window._muon_relaxation_view._tables_by_charge_state["positive_muon"].rowCount() == 1
    assert window._muon_relaxation_view._tables_by_charge_state["muonium"].rowCount() == 1
    patch.undo()
    window.close()


def test_muon_relaxation_configuration_updates_memory_without_autosave(
    main_window, tmp_path: Path
) -> None:
    window = main_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "muon_config_autosave.mufinder", "MuonConfigAutosave")
    host = Structure(
        label="Host",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(doc, host)
    doc.project.host_structure_id = host.id
    window._document = doc
    save_calls: list[str] = []
    original_save = window._project_service.save_project

    def _save_project(document) -> None:
        save_calls.append("save")
        original_save(document)

    window._project_service.save_project = _save_project

    window._muon_relaxation_controller.configure(
        MuonRelaxationConfig(
            rows=(
                MuonRelaxationRow(
                    site_id=uuid4(),
                    label="Random Site 1",
                    initial_fractional_position=(0.1, 0.2, 0.3),
                    charge_state="positive_muon",
                ),
            )
        )
    )

    assert save_calls == []
    definition_id = UUID(doc.ui_state[window._ACTIVE_MUON_RELAXATION_DEFINITION_KEY])
    assert definition_id in doc.calculations
    reloaded = service.load_project(doc.project_root)
    assert definition_id not in reloaded.calculations
    assert window._ACTIVE_MUON_RELAXATION_DEFINITION_KEY not in reloaded.ui_state
    window.close()


def test_muon_relaxation_form_state_change_remains_manual_save_state(
    main_window, tmp_path: Path
) -> None:
    window = main_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "muon_form_manual_save.mufinder", "MuonFormManualSave")
    window._document = doc
    save_calls: list[str] = []

    def _save_project(document) -> None:
        save_calls.append("save")

    window._project_service.save_project = _save_project

    window._muon_relaxation_controller.store_form_state({"rows": [{"label": "Unsaved UI row"}]})

    assert save_calls == []
    assert doc.ui_state["muon_relaxation_form"]["rows"][0]["label"] == "Unsaved UI row"
    reloaded = service.load_project(doc.project_root)
    assert "muon_relaxation_form" not in reloaded.ui_state
    window.close()


def test_main_window_jobs_table_refresh_syncs_muon_relaxation_status(
    main_window, tmp_path: Path
) -> None:
    window = main_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "muon_status_sync.mufinder", "MuonStatusSync")
    host = Structure(
        label="Host",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(doc, host)
    site = MuonSite(
        label="Shared Site",
        status="staged",
        initial_fractional_position=[0.1, 0.2, 0.3],
        source_structure_id=host.id,
    )
    doc.sites[site.id] = site
    job = service.add_job(
        doc,
        label="Shared Site",
        workflow_stage=main_window_module.WorkflowStage.MUON_RELAXATION,
        calc_type="castep_positivemuon_relaxation",
    )
    job.status = JobStatus.ACTIVE
    job.activity = JobActivity.QUEUED
    definition = CalculationDefinition(
        workflow_stage=main_window_module.WorkflowStage.MUON_RELAXATION,
        calc_type="castep_muon_relaxation",
        parameters={
            "configuration": {
                "rows": [
                    {
                        "site_id": str(site.id),
                        "label": "Shared Site",
                        "initial_fractional_position": [0.1, 0.2, 0.3],
                        "charge_state": "positive_muon",
                    }
                ]
            },
            "output_directory": "files/muon_relaxation",
            "job_ids_by_label": {"positivemuon:Shared Site": str(job.id)},
        },
        input_structure_ids=[host.id],
    )
    doc.calculations[definition.id] = definition
    doc.ui_state[main_window_module.MainWindow._ACTIVE_MUON_RELAXATION_DEFINITION_KEY] = str(
        definition.id
    )
    window._document = doc
    window._muon_relaxation_view.set_form_state(
        {
            "rows": [
                {
                    "site_id": str(site.id),
                    "label": "Shared Site",
                    "fractional_position": [0.1, 0.2, 0.3],
                    "charge_state": "positive_muon",
                }
            ]
        }
    )

    window._refresh_jobs_table()

    status_item = window._muon_relaxation_view._table.item(
        0,
        window._muon_relaxation_view._STATUS_COLUMN,
    )
    assert status_item.text() == "queued"
    window.close()


def test_main_window_local_finish_muon_relaxation_records_folded_final_muon_position(
    main_window,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = main_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "muon_final_position.mufinder", "MuonFinalPosition")
    host = Structure(
        label="Host",
        lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(doc, host)
    doc.project.host_structure_id = host.id
    site = MuonSite(
        label="Shared Site",
        status="staged",
        initial_fractional_position=[0.1, 0.2, 0.3],
        source_structure_id=host.id,
    )
    doc.sites[site.id] = site
    job = service.add_job(
        doc,
        label="Shared Site",
        workflow_stage=main_window_module.WorkflowStage.MUON_RELAXATION,
        calc_type="castep_muonium_relaxation",
    )
    job.status = JobStatus.ACTIVE
    job.activity = JobActivity.RUNNING
    run = CalculationRun(job_id=job.id, run_index=1, status=JobStatus.ACTIVE)
    doc.runs[run.id] = run
    definition = CalculationDefinition(
        workflow_stage=main_window_module.WorkflowStage.MUON_RELAXATION,
        calc_type="castep_muon_relaxation",
        parameters={
            "configuration": {
                "rows": [
                    {
                        "site_id": str(site.id),
                        "label": "Shared Site",
                        "initial_fractional_position": [0.1, 0.2, 0.3],
                        "charge_state": "muonium",
                        "supercell_matrix": [[2, 0, 0], [0, 2, 0], [0, 0, 1]],
                    }
                ]
            },
            "output_directory": "files/muon_relaxation",
            "job_ids_by_label": {"muonium:Shared Site": str(job.id)},
            "job_seed_names_by_label": {"muonium:Shared Site": "muonium_Shared_Site"},
        },
        input_structure_ids=[host.id],
    )
    doc.calculations[definition.id] = definition
    newer_definition = CalculationDefinition(
        workflow_stage=main_window_module.WorkflowStage.MUON_RELAXATION,
        calc_type="castep_muon_relaxation",
        parameters={
            "configuration": {
                "rows": [
                    {
                        "site_id": str(site.id),
                        "label": "Newer Site",
                        "initial_fractional_position": [0.1, 0.2, 0.3],
                        "charge_state": "muonium",
                    }
                ]
            },
            "output_directory": "files/muon_relaxation",
            "job_ids_by_label": {},
        },
        input_structure_ids=[host.id],
    )
    doc.calculations[newer_definition.id] = newer_definition
    doc.ui_state[main_window_module.MainWindow._ACTIVE_MUON_RELAXATION_DEFINITION_KEY] = str(
        newer_definition.id
    )
    window._document = doc
    window._active_run_by_job[job.id] = run.id
    window._muon_relaxation_view.set_form_state(
        {
            "rows": [
                {
                    "site_id": str(site.id),
                    "label": "Shared Site",
                    "fractional_position": [0.1, 0.2, 0.3],
                    "charge_state": "muonium",
                    "supercell_matrix": [[2, 0, 0], [0, 2, 0], [0, 0, 1]],
                }
            ]
        }
    )

    output_dir = doc.project_root / "files" / "muon_relaxation" / "muonium" / "muonium_Shared_Site"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "muonium_Shared_Site-out.cell").write_text("dummy", encoding="utf-8")
    # The relaxed -out.cell is parsed once by the off-thread collector
    # (mufinder.services.job_artifacts); patch its helpers, not main_window's.
    monkeypatch.setattr(
        job_artifacts_module,
        "parse_cell_file",
        lambda _path, **_kwargs: SimpleNamespace(
            lattice_vectors=((8.0, 0.0, 0.0), (0.0, 8.0, 0.0), (0.0, 0.0, 4.0)),
            species=("Si", "H:mu"),
            fractional_positions=((0.0, 0.0, 0.0), (0.3, 0.4, 0.5)),
            atomic_spins=None,
        ),
    )
    monkeypatch.setattr(
        job_artifacts_module,
        "lattice_parameters",
        lambda _vectors: (8.0, 8.0, 4.0, 90.0, 90.0, 90.0),
    )

    parsed = CastepResult(
        completed=True,
        total_energy=-12.0,
        warnings=(),
        geom_converged=True,
    )
    assert window._muon_relaxation_controller.active_definition().id == newer_definition.id

    window._jobs._on_local_job_finished(job.id, parsed)

    assert run.result_id is not None
    result = doc.results[run.result_id]
    assert result.data["muon_final_fractional_position_supercell"] == pytest.approx([0.3, 0.4, 0.5])
    assert result.data["muon_final_fractional_position_host"] == pytest.approx([0.6, 0.8, 0.5])
    # The site keeps where the muon started and copies where it ended up.
    assert site.status == "relaxed"
    assert site.relaxation_run_id == run.id
    assert site.initial_fractional_position == pytest.approx([0.1, 0.2, 0.3])
    assert site.relaxed_fractional_position == pytest.approx([0.6, 0.8, 0.5])
    assert site.current_fractional_position() == pytest.approx([0.6, 0.8, 0.5])
    doc.ui_state[main_window_module.MainWindow._ACTIVE_MUON_RELAXATION_DEFINITION_KEY] = str(
        definition.id
    )
    states = window._muon_relaxation_controller.build_states()
    assert states["muonium:Shared Site"].final_fractional_position == pytest.approx((0.6, 0.8, 0.5))
    window._refresh_muon_relaxation_rows()
    muonium_table = window._muon_relaxation_view._tables_by_charge_state["muonium"]
    assert (
        muonium_table.item(
            0,
            window._muon_relaxation_view._FINAL_FX_COLUMN,
        ).text()
        == "0.600"
    )
    assert (
        muonium_table.item(
            0,
            window._muon_relaxation_view._TOTAL_ENERGY_COLUMN,
        ).text()
        == "-12"
    )
    window.close()


def test_main_window_form_muon_relaxation_shows_ready_before_submission(
    main_window, tmp_path: Path
) -> None:
    window = main_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "muon_form_ready.mufinder", "MuonFormReady")
    site = MuonSite(label="Site 1", initial_fractional_position=[0.25, 0.25, 0.25])
    doc.sites[site.id] = site
    doc.ui_state["muon_relaxation_form"] = {
        "rows": [
            {
                "site_id": str(site.id),
                "label": "Site 1",
                "initial_fractional_position": [0.25, 0.25, 0.25],
                "charge_state": "positive_muon",
                "parameter_values": {},
                "added_advanced": [],
            },
        ],
    }

    window._document = doc
    window._refresh_ui_after_project_change()

    table = window._muon_relaxation_view._tables_by_charge_state["positive_muon"]
    assert window._job_dashboard.table.rowCount() == 0
    assert table.item(0, window._muon_relaxation_view._STATUS_COLUMN).text() == "ready"
    window.close()


def test_main_window_muon_relaxation_existing_defined_job_shows_ready(
    main_window, tmp_path: Path
) -> None:
    window = main_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "muon_defined_status.mufinder", "MuonDefinedStatus")
    host = Structure(
        label="Host",
        lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(doc, host)
    site = MuonSite(label="Site 1", initial_fractional_position=[0.25, 0.25, 0.25])
    doc.sites[site.id] = site
    window._document = doc

    row = MuonRelaxationRow(
        site_id=site.id,
        label="Site 1",
        initial_fractional_position=(0.0, 0.0, 0.0),
        charge_state="positive_muon",
    )
    definition = service.register_muon_relaxation_definition(
        doc,
        input_structure_id=host.id,
        parameters=serialize_muon_relaxation_config(MuonRelaxationConfig(rows=(row,))),
        output_directory=doc.project_root / "files" / "muon_relaxation",
    )
    job = service.add_job(
        doc,
        label="Site 1",
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        calc_type=muon_relaxation_calc_type("positive_muon"),
    )
    assert job.status == JobStatus.DEFINED
    definition.parameters["job_ids_by_label"] = {"positivemuon:Site 1": str(job.id)}
    doc.ui_state[window._ACTIVE_MUON_RELAXATION_DEFINITION_KEY] = str(definition.id)
    doc.ui_state["muon_relaxation_form"] = serialize_muon_relaxation_config(
        MuonRelaxationConfig(rows=(row,))
    )

    window._refresh_ui_after_project_change()

    table = window._muon_relaxation_view._tables_by_charge_state["positive_muon"]
    assert table.item(0, window._muon_relaxation_view._STATUS_COLUMN).text() == "ready"
    assert (
        window._muon_relaxation_controller.build_states()["positivemuon:Site 1"].status == "ready"
    )
    window.close()


def test_main_window_muon_relaxation_sync_prefers_defined_job_over_cancelled_history(
    main_window, tmp_path: Path
) -> None:
    window = main_window
    service = ProjectService()
    doc = service.create_project(
        tmp_path / "muon_defined_beats_cancelled.mufinder", "MuonDefinedBeatsCancelled"
    )
    host = Structure(
        label="Host",
        lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(doc, host)
    site = MuonSite(label="Site 1", initial_fractional_position=[0.25, 0.25, 0.25])
    doc.sites[site.id] = site
    window._document = doc

    row = MuonRelaxationRow(
        site_id=site.id,
        label="Site 1",
        initial_fractional_position=(0.0, 0.0, 0.0),
        charge_state="positive_muon",
    )
    config = MuonRelaxationConfig(rows=(row,))
    serialized = serialize_muon_relaxation_config(config)
    output_directory = doc.project_root / "files" / "muon_relaxation"
    historical_definition = service.register_muon_relaxation_definition(
        doc,
        input_structure_id=host.id,
        parameters=serialized,
        output_directory=output_directory,
    )
    active_definition = service.register_muon_relaxation_definition(
        doc,
        input_structure_id=host.id,
        parameters=serialized,
        output_directory=output_directory,
    )
    cancelled_job = service.add_job(
        doc,
        label="Site 1",
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        calc_type=muon_relaxation_calc_type("positive_muon"),
    )
    service.end_job(cancelled_job, EndReason.CANCELLED)
    defined_job = service.add_job(
        doc,
        label="Site 1",
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        calc_type=muon_relaxation_calc_type("positive_muon"),
    )
    key = "positivemuon:Site 1"
    historical_definition.parameters["job_ids_by_label"] = {key: str(cancelled_job.id)}
    active_definition.parameters["job_ids_by_label"] = {key: str(defined_job.id)}
    doc.ui_state[window._ACTIVE_MUON_RELAXATION_DEFINITION_KEY] = str(active_definition.id)
    doc.ui_state["muon_relaxation_form"] = serialized

    window._refresh_ui_after_project_change()

    table = window._muon_relaxation_view._tables_by_charge_state["positive_muon"]
    assert active_definition.parameters["job_ids_by_label"][key] == str(defined_job.id)
    assert table.item(0, window._muon_relaxation_view._STATUS_COLUMN).text() == "ready"
    assert window._muon_relaxation_controller.jobs_for_keys([key]) == [defined_job]
    window.close()


def test_main_window_muon_relaxation_sync_keeps_a_rows_defined_job_and_seed(
    main_window, tmp_path: Path
) -> None:
    window = main_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "muon_defined_history.mufinder", "MuonDefinedHistory")
    host = Structure(
        label="Host",
        lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(doc, host)
    site = MuonSite(label="Site 1", initial_fractional_position=[0.25, 0.25, 0.25])
    doc.sites[site.id] = site
    window._document = doc

    row = MuonRelaxationRow(
        site_id=site.id,
        label="Site 1",
        initial_fractional_position=(0.25, 0.25, 0.25),
        charge_state="positive_muon",
    )
    config = MuonRelaxationConfig(rows=(row,))
    serialized = serialize_muon_relaxation_config(config)
    output_directory = doc.project_root / "files" / "muon_relaxation"
    historical_definition = service.register_muon_relaxation_definition(
        doc,
        input_structure_id=host.id,
        parameters=serialized,
        output_directory=output_directory,
    )
    active_definition = service.register_muon_relaxation_definition(
        doc,
        input_structure_id=host.id,
        parameters=serialized,
        output_directory=output_directory,
    )
    defined_job = service.add_job(
        doc,
        label="Site 1",
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        calc_type=muon_relaxation_calc_type("positive_muon"),
    )
    key = "positivemuon:Site 1"
    historical_definition.parameters["job_ids_by_label"] = {key: str(defined_job.id)}
    historical_definition.parameters["job_seed_names_by_label"] = {key: "positivemuon_Site_1"}
    doc.ui_state[window._ACTIVE_MUON_RELAXATION_DEFINITION_KEY] = str(active_definition.id)
    doc.ui_state["muon_relaxation_form"] = serialized

    window._refresh_ui_after_project_change()

    # The page's Run configures a new definition each time, so the row keeps its job.
    assert active_definition.parameters["job_ids_by_label"] == {key: str(defined_job.id)}
    assert active_definition.parameters["job_seed_names_by_label"] == {key: "positivemuon_Site_1"}
    assert window._muon_relaxation_controller.jobs_for_keys([key]) == [defined_job]
    window.close()


def test_main_window_muon_relaxation_recovers_active_dashboard_job_mapping(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = main_window
    service = ProjectService()
    doc = service.create_project(
        tmp_path / "muon_dashboard_recover.mufinder", "MuonDashboardRecover"
    )
    host = Structure(
        label="Host",
        lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(doc, host)
    site = MuonSite(label="Site 1", initial_fractional_position=[0.25, 0.25, 0.25])
    doc.sites[site.id] = site
    window._document = doc
    # Post-Milestone-6.3, the only active jobs still present on project open are
    # cluster jobs (active local jobs are reconciled to STOPPED). Use a cluster
    # target so this test keeps exercising the active-mapping recovery path.
    monkeypatch.setattr(window, "_job_output_directory", lambda job: tmp_path / "out" / job.label)
    monkeypatch.setattr(window, "_job_seed_name", lambda job: job.label)

    row = MuonRelaxationRow(
        site_id=site.id,
        label="Site 1",
        initial_fractional_position=(0.25, 0.25, 0.25),
        charge_state="positive_muon",
    )
    serialized = serialize_muon_relaxation_config(MuonRelaxationConfig(rows=(row,)))
    definition = service.register_muon_relaxation_definition(
        doc,
        input_structure_id=host.id,
        parameters=serialized,
        output_directory=doc.project_root / "files" / "muon_relaxation",
    )
    queued_job = service.add_job(
        doc,
        label="Site 1",
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        calc_type=muon_relaxation_calc_type("positive_muon"),
        execution_target="SCARF",
    )
    queued_job.status = JobStatus.ACTIVE
    queued_job.activity = JobActivity.QUEUED
    queued_job.submitted_at = datetime(2026, 5, 1, tzinfo=UTC)
    queued_job.remote_job_id = "12345"
    queued_job.remote_directory = "/remote/work/site1"
    doc.ui_state[window._ACTIVE_MUON_RELAXATION_DEFINITION_KEY] = str(definition.id)
    doc.ui_state["muon_relaxation_form"] = serialized

    window._refresh_ui_after_project_change()

    key = "positivemuon:Site 1"
    table = window._muon_relaxation_view._tables_by_charge_state["positive_muon"]
    assert definition.parameters["job_ids_by_label"][key] == str(queued_job.id)
    assert table.item(0, window._muon_relaxation_view._STATUS_COLUMN).text() == "queued"
    window.close()


def test_main_window_muon_relaxation_added_form_rows_preserve_existing_job_states(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = main_window
    service = ProjectService()
    doc = service.create_project(
        tmp_path / "muon_add_rows_preserve_status.mufinder", "MuonAddRowsPreserveStatus"
    )
    host = Structure(
        label="Host",
        lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(doc, host)
    first_site = MuonSite(label="Site 1", initial_fractional_position=[0.25, 0.25, 0.25])
    second_site = MuonSite(label="Site 2", initial_fractional_position=[0.5, 0.25, 0.25])
    doc.sites[first_site.id] = first_site
    doc.sites[second_site.id] = second_site
    window._document = doc

    existing_row = MuonRelaxationRow(
        site_id=first_site.id,
        label="Site 1",
        initial_fractional_position=(0.0, 0.0, 0.0),
        charge_state="positive_muon",
    )
    new_row = MuonRelaxationRow(
        site_id=second_site.id,
        label="Site 2",
        initial_fractional_position=(0.5, 0.25, 0.25),
        charge_state="positive_muon",
    )
    definition = service.register_muon_relaxation_definition(
        doc,
        input_structure_id=host.id,
        parameters=serialize_muon_relaxation_config(MuonRelaxationConfig(rows=(existing_row,))),
        output_directory=doc.project_root / "files" / "muon_relaxation",
    )
    # Cluster target so the running job survives orphaned-local-job
    # reconciliation on refresh (Milestone 6.3); this test is about existing
    # row-status preservation when a new row is added, not local reconciliation.
    monkeypatch.setattr(window, "_job_output_directory", lambda job: tmp_path / "out" / job.label)
    monkeypatch.setattr(window, "_job_seed_name", lambda job: job.label)
    job = service.add_job(
        doc,
        label="Site 1",
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        calc_type=muon_relaxation_calc_type("positive_muon"),
        execution_target="SCARF",
    )
    job.status = JobStatus.ACTIVE
    job.activity = JobActivity.RUNNING
    job.remote_job_id = "12345"
    job.remote_directory = "/remote/work/site1"
    definition.parameters["job_ids_by_label"] = {"positivemuon:Site 1": str(job.id)}
    doc.ui_state[window._ACTIVE_MUON_RELAXATION_DEFINITION_KEY] = str(definition.id)
    doc.ui_state["muon_relaxation_form"] = serialize_muon_relaxation_config(
        MuonRelaxationConfig(rows=(existing_row, new_row))
    )

    window._refresh_ui_after_project_change()

    table = window._muon_relaxation_view._tables_by_charge_state["positive_muon"]
    assert table.item(0, window._muon_relaxation_view._STATUS_COLUMN).text() == "running"
    assert table.item(1, window._muon_relaxation_view._STATUS_COLUMN).text() == "ready"
    states = window._muon_relaxation_controller.build_states()
    assert states["positivemuon:Site 1"].status == "running"
    assert states["positivemuon:Site 2"].status == "ready"
    window.close()


def test_muon_relaxation_preserves_running_row_across_reconfiguration(
    main_window, tmp_path: Path
) -> None:
    window = main_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "muon_running.mufinder", "MuonRunning")
    host = Structure(
        label="Host",
        lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(doc, host)
    site = MuonSite(label="Site 1", initial_fractional_position=[0.25, 0.25, 0.25])
    doc.sites[site.id] = site
    window._document = doc

    row = MuonRelaxationRow(
        site_id=site.id,
        label="Site 1",
        initial_fractional_position=(0.25, 0.25, 0.25),
        charge_state="positive_muon",
    )
    old_definition = service.register_muon_relaxation_definition(
        doc,
        input_structure_id=host.id,
        parameters=serialize_muon_relaxation_config(MuonRelaxationConfig(rows=(row,))),
        output_directory=doc.project_root / "files" / "muon_relaxation",
    )
    running_job = service.add_job(
        doc,
        label="Site 1",
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        calc_type=muon_relaxation_calc_type("positive_muon"),
    )
    running_job.status = JobStatus.ACTIVE
    running_job.activity = JobActivity.RUNNING
    key = "positivemuon:Site 1"
    old_definition.parameters["job_ids_by_label"] = {key: str(running_job.id)}
    old_definition.parameters["job_seed_names_by_label"] = {key: "positivemuon_Site_1"}

    new_definition = service.register_muon_relaxation_definition(
        doc,
        input_structure_id=host.id,
        parameters=serialize_muon_relaxation_config(MuonRelaxationConfig(rows=(row,))),
        output_directory=doc.project_root / "files" / "muon_relaxation",
    )
    doc.ui_state[window._ACTIVE_MUON_RELAXATION_DEFINITION_KEY] = str(new_definition.id)

    states = window._muon_relaxation_controller.build_states()

    assert states["positivemuon:Site 1"].status == "running"
    assert states["positivemuon:Site 1"].job_id == running_job.id
    assert new_definition.parameters["job_ids_by_label"][key] == str(running_job.id)
    assert new_definition.parameters["job_seed_names_by_label"][key] == "positivemuon_Site_1"
    window.close()


def test_muon_relaxation_row_parameter_edit_touches_only_its_charge_state(
    main_window, tmp_path: Path
) -> None:
    """Two rows can share a label, so the edit is keyed by the charge-qualified
    row key and must leave the other charge state's row alone."""

    window = main_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "muon_param_edit.mufinder", "MuonParamEdit")
    host = Structure(
        label="Host",
        lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(doc, host)
    doc.project.host_structure_id = host.id
    site = MuonSite(label="Site 1", initial_fractional_position=[0.25, 0.25, 0.25])
    doc.sites[site.id] = site
    window._document = doc

    rows = (
        MuonRelaxationRow(
            site_id=site.id,
            label="Site 1",
            initial_fractional_position=(0.25, 0.25, 0.25),
            charge_state="positive_muon",
            parameter_values={"geom_max_iter": 120},
        ),
        MuonRelaxationRow(
            site_id=site.id,
            label="Site 1",
            initial_fractional_position=(0.25, 0.25, 0.25),
            charge_state="muonium",
            parameter_values={"geom_max_iter": 400},
        ),
    )
    definition = service.register_muon_relaxation_definition(
        doc,
        input_structure_id=host.id,
        parameters=serialize_muon_relaxation_config(MuonRelaxationConfig(rows=rows)),
        output_directory=doc.project_root / "files" / "muon_relaxation",
    )
    doc.ui_state[window._ACTIVE_MUON_RELAXATION_DEFINITION_KEY] = str(definition.id)
    job = service.add_job(
        doc,
        label="Site 1",
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        calc_type=muon_relaxation_calc_type("positive_muon"),
    )
    job.status = JobStatus.ENDED
    job.end_reason = EndReason.UNKNOWN
    definition.parameters["job_ids_by_label"] = {"positivemuon:Site 1": str(job.id)}
    window._muon_relaxation_view.set_form_state(
        {
            "rows": [
                {
                    "site_id": str(site.id),
                    "label": "Site 1",
                    "fractional_position": [0.25, 0.25, 0.25],
                    "charge_state": row.charge_state,
                    "parameter_values": dict(row.parameter_values),
                }
                for row in rows
            ]
        }
    )
    assert window._muon_relaxation_controller.build_states()["positivemuon:Site 1"].job_id == job.id

    updated = window._muon_relaxation_controller.update_row_parameters(
        "positivemuon:Site 1", {"geom_max_iter": 500}
    )

    assert updated is True
    assert [
        candidate.id
        for candidate in doc.calculations.values()
        if candidate.workflow_stage == WorkflowStage.MUON_RELAXATION
    ] == [definition.id]
    assert definition.parameters["job_ids_by_label"] == {"positivemuon:Site 1": str(job.id)}
    states = window._muon_relaxation_controller.build_states()
    assert states["positivemuon:Site 1"].job_id == job.id
    assert states["positivemuon:Site 1"].status == "failed"

    config = deserialize_muon_relaxation_config(definition.parameters["configuration"])
    by_charge = {row.charge_state: row for row in config.rows}
    assert by_charge["positive_muon"].parameter_values["geom_max_iter"] == 500
    assert by_charge["muonium"].parameter_values["geom_max_iter"] == 400
    form_config = window._muon_relaxation_controller.form_config()
    form_by_charge = {row.charge_state: row for row in form_config.rows}
    for charge_state in ("positive_muon", "muonium"):
        assert muon_relaxation_row_signature(
            form_by_charge[charge_state]
        ) == muon_relaxation_row_signature(by_charge[charge_state])
    window.close()


def test_muon_relaxation_deleted_row_does_not_reinherit_stale_status(
    main_window, tmp_path: Path
) -> None:
    window = main_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "muon_deleted_stale.mufinder", "MuonDeletedStale")
    host = Structure(
        label="Host",
        lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(doc, host)
    site = MuonSite(label="Site 1", initial_fractional_position=[0.25, 0.25, 0.25])
    doc.sites[site.id] = site
    window._document = doc

    row = MuonRelaxationRow(
        site_id=site.id,
        label="Site 1",
        initial_fractional_position=(0.25, 0.25, 0.25),
        charge_state="positive_muon",
    )
    old_definition = service.register_muon_relaxation_definition(
        doc,
        input_structure_id=host.id,
        parameters=serialize_muon_relaxation_config(MuonRelaxationConfig(rows=(row,))),
        output_directory=doc.project_root / "files" / "muon_relaxation",
    )
    running_job = service.add_job(
        doc,
        label="Site 1",
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        calc_type=muon_relaxation_calc_type("positive_muon"),
    )
    running_job.status = JobStatus.ACTIVE
    running_job.activity = JobActivity.RUNNING
    old_definition.parameters["job_ids_by_label"] = {"positivemuon:Site 1": str(running_job.id)}

    window._muon_relaxation_controller.remove_keys(["positivemuon:Site 1"])

    new_definition = service.register_muon_relaxation_definition(
        doc,
        input_structure_id=host.id,
        parameters=serialize_muon_relaxation_config(MuonRelaxationConfig(rows=(row,))),
        output_directory=doc.project_root / "files" / "muon_relaxation",
    )
    doc.ui_state[window._ACTIVE_MUON_RELAXATION_DEFINITION_KEY] = str(new_definition.id)

    states = window._muon_relaxation_controller.build_states()

    # Its cancel is not confirmed yet, so its record waits, bound to no row: the
    # row added again with its label does not take it back.
    assert running_job.id in doc.jobs
    assert states["positivemuon:Site 1"].status == "ready"
    assert new_definition.parameters.get("job_ids_by_label", {}) == {}
    assert old_definition.id not in doc.calculations
    window.close()


def test_muon_relaxation_remove_row_archives_associated_files_and_job(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = main_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "muon_remove_archive.mufinder", "MuonRemoveArchive")
    host = Structure(
        label="Host",
        lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(doc, host)
    site = MuonSite(label="Site 1", initial_fractional_position=[0.25, 0.25, 0.25])
    doc.sites[site.id] = site
    window._document = doc

    row = MuonRelaxationRow(
        site_id=site.id,
        label="Site 1",
        initial_fractional_position=(0.25, 0.25, 0.25),
        charge_state="positive_muon",
    )
    definition = service.register_muon_relaxation_definition(
        doc,
        input_structure_id=host.id,
        parameters=serialize_muon_relaxation_config(MuonRelaxationConfig(rows=(row,))),
        output_directory=doc.project_root / "files" / "muon_relaxation",
    )
    job = service.add_job(
        doc,
        label="Site 1",
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        calc_type=muon_relaxation_calc_type("positive_muon"),
    )
    definition.parameters["job_ids_by_label"] = {"positivemuon:Site 1": str(job.id)}
    definition.parameters["job_seed_names_by_label"] = {
        "positivemuon:Site 1": "positivemuon_Site_1"
    }
    run = CalculationRun(job_id=job.id, status=JobStatus.COMPLETED, run_index=1)
    result = Result(
        calculation_run_id=run.id, result_type=job.calc_type, data={"total_energy": -1.0}
    )
    run.result_id = result.id
    doc.runs[run.id] = run
    doc.results[result.id] = result
    site.record_relaxation(run.id, total_energy_eV=-1.0, fractional_position=[0.3, 0.3, 0.3])
    job_dir = (
        doc.project_root / "files" / "muon_relaxation" / "positivemuon" / "positivemuon_Site_1"
    )
    job_dir.mkdir(parents=True, exist_ok=True)
    (job_dir / "positivemuon_Site_1.cell").write_text("cell", encoding="utf-8")
    save_calls: list[str] = []
    original_save = window._project_service.save_project

    def _save_project(document) -> None:
        save_calls.append("save")
        original_save(document)

    window._project_service.save_project = _save_project
    monkeypatch.setattr(window._jobs, "prompt_job_file_disposition", lambda **_kwargs: "archive")

    window._muon_relaxation_controller.remove_keys(["positivemuon:Site 1"])

    assert save_calls == ["save"]
    archived = (
        doc.project_root
        / "files"
        / "muon_relaxation"
        / "positivemuon"
        / "removed_from_workflow"
        / "positivemuon_Site_1"
    )
    assert archived.exists()
    assert not job_dir.exists()
    assert job.id not in doc.jobs
    assert run.id not in doc.runs
    assert result.id not in doc.results
    assert site.relaxation_run_id is None
    assert site.total_energy_eV is None
    assert site.relaxed_fractional_position is None
    assert site.current_fractional_position() == pytest.approx([0.25, 0.25, 0.25])
    assert site.status == "generated"
    assert definition.id not in doc.calculations
    assert service.validate_document(doc) == []
    reloaded = service.load_project(doc.project_root)
    assert job.id not in reloaded.jobs
    assert run.id not in reloaded.runs
    assert reloaded.sites[site.id].relaxation_run_id is None
    assert reloaded.sites[site.id].status == "generated"
    window.close()


@pytest.mark.parametrize(
    "answer",
    [
        pytest.param({"click": "Cancel"}, id="cancel"),
        pytest.param({"key": Qt.Key.Key_Escape}, id="escape"),
        pytest.param({"key": Qt.Key.Key_Return}, id="enter"),
    ],
)
def test_cancelling_the_file_question_keeps_a_row_not_yet_configured(
    project_with_host, monkeypatch: pytest.MonkeyPatch, answer
) -> None:
    window, service, doc = project_with_host
    view = window._muon_relaxation_view
    configured = MuonSite(label="Site 1", initial_fractional_position=[0.25, 0.25, 0.25])
    configured.status = "staged"
    staged = MuonSite(label="Site 2", initial_fractional_position=[0.5, 0.25, 0.25])
    staged.status = "staged"
    doc.sites[configured.id] = configured
    doc.sites[staged.id] = staged
    row = MuonRelaxationRow(
        site_id=configured.id,
        label="Site 1",
        initial_fractional_position=(0.25, 0.25, 0.25),
        charge_state="positive_muon",
        parameter_values={"geom_max_iter": 120},
    )
    definition = service.register_muon_relaxation_definition(
        doc,
        input_structure_id=doc.project.host_structure_id,
        parameters=serialize_muon_relaxation_config(MuonRelaxationConfig(rows=(row,))),
        output_directory=doc.project_root / "files" / "muon_relaxation",
    )
    doc.ui_state[window._ACTIVE_MUON_RELAXATION_DEFINITION_KEY] = str(definition.id)
    job = service.add_job(
        doc,
        label="Site 1",
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        calc_type=muon_relaxation_calc_type("positive_muon"),
    )
    definition.parameters["job_ids_by_label"] = {"positivemuon:Site 1": str(job.id)}
    definition.parameters["job_seed_names_by_label"] = {
        "positivemuon:Site 1": "positivemuon_Site_1"
    }
    job_dir = (
        doc.project_root / "files" / "muon_relaxation" / "positivemuon" / "positivemuon_Site_1"
    )
    job_dir.mkdir(parents=True, exist_ok=True)
    (job_dir / "positivemuon_Site_1.cell").write_text("cell", encoding="utf-8")
    # Site 1 is configured; Site 2 is a staged row with a value but never configured.
    view.set_form_state(
        {
            "rows": [
                {
                    "site_id": str(configured.id),
                    "label": "Site 1",
                    "fractional_position": [0.25, 0.25, 0.25],
                    "charge_state": "positive_muon",
                    "parameter_values": {"geom_max_iter": 120},
                },
                {
                    "site_id": str(staged.id),
                    "label": "Site 2",
                    "fractional_position": [0.5, 0.25, 0.25],
                    "charge_state": "positive_muon",
                    "parameter_values": {"geom_max_iter": 450},
                },
            ]
        }
    )
    before = view.collect_state()
    assert [state["label"] for state in before["rows"]] == ["Site 1", "Site 2"]
    assert before["rows"][1]["parameter_values"] == {"geom_max_iter": 450}
    monkeypatch.setattr(workflow_table_utils, "confirm_choice", _real_confirm_choice)

    seen = answer_next_message_box(**answer)
    view._table.cellWidget(0, view._REMOVE_COLUMN).click()

    assert seen["text"].startswith("Relaxation Site 1 (positive muon) has associated files in ")
    assert view.collect_state() == before
    assert doc.ui_state["muon_relaxation_form"] == before
    assert (configured.status, staged.status) == ("staged", "staged")
    assert (job_dir / "positivemuon_Site_1.cell").read_text(encoding="utf-8") == "cell"
    assert job.id in doc.jobs
    assert definition.id in doc.calculations
    assert definition.parameters["job_ids_by_label"] == {"positivemuon:Site 1": str(job.id)}


def _a_running_muon_row_and_its_repeat(project_with_host, monkeypatch):
    """A positive-muon row with a running job and files, and a saved row repeating its label.

    The repeat, from a form saved before repeats were refused, lists a site of
    its own. Returns ``(window, doc, definition,
    job, job_dir, sites, asked, cancelled)``: the file questions asked and the
    jobs each cancel request named are recorded.
    """

    window, service, doc = project_with_host
    sites = []
    for position in ([0.25, 0.25, 0.25], [0.5, 0.25, 0.25]):
        site = MuonSite(label="Site 1", initial_fractional_position=position)
        site.status = "staged"
        doc.sites[site.id] = site
        sites.append(site)
    row = MuonRelaxationRow(
        site_id=sites[0].id,
        label="Site 1",
        initial_fractional_position=(0.25, 0.25, 0.25),
        charge_state="positive_muon",
    )
    definition = service.register_muon_relaxation_definition(
        doc,
        input_structure_id=doc.project.host_structure_id,
        parameters=serialize_muon_relaxation_config(MuonRelaxationConfig(rows=(row,))),
        output_directory=doc.project_root / "files" / "muon_relaxation",
    )
    doc.ui_state[window._ACTIVE_MUON_RELAXATION_DEFINITION_KEY] = str(definition.id)
    job = service.add_job(
        doc,
        label="Site 1",
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        calc_type=muon_relaxation_calc_type("positive_muon"),
    )
    job.status = JobStatus.ACTIVE
    job.activity = JobActivity.RUNNING
    definition.parameters["job_ids_by_label"] = {"positivemuon:Site 1": str(job.id)}
    definition.parameters["job_seed_names_by_label"] = {
        "positivemuon:Site 1": "positivemuon_Site_1"
    }
    job_dir = (
        doc.project_root / "files" / "muon_relaxation" / "positivemuon" / "positivemuon_Site_1"
    )
    job_dir.mkdir(parents=True, exist_ok=True)
    (job_dir / "positivemuon_Site_1.cell").write_text("cell", encoding="utf-8")
    window._muon_relaxation_view.set_form_state(
        {
            "rows": [
                {
                    "site_id": str(site.id),
                    "label": "Site 1",
                    "fractional_position": site.initial_fractional_position,
                    "charge_state": "positive_muon",
                }
                for site in sites
            ]
        }
    )
    window._muon_relaxation_controller.refresh_view()
    asked: list[str] = []
    cancelled: list[list[object]] = []
    monkeypatch.setattr(
        window._jobs,
        "prompt_job_file_disposition",
        lambda **kwargs: asked.append(kwargs["text"]) or "delete",
    )
    # Each cancel is confirmed at once, as the local runner does for a queued job.
    monkeypatch.setattr(
        window._jobs,
        "cancel_jobs",
        lambda jobs, **_kw: cancelled.append([set_job_state(job, "cancelled").id for job in jobs]),
    )
    return window, doc, definition, job, job_dir, sites, asked, cancelled


@pytest.mark.parametrize("row", [1, 0], ids=["the-repeat", "the-first"])
def test_a_saved_repeat_is_not_removed_without_the_row_it_repeats(
    project_with_host, monkeypatch: pytest.MonkeyPatch, row: int
) -> None:
    # A form saved before repeats were refused: its two rows share the job.
    window, doc, definition, job, job_dir, sites, asked, cancelled = (
        _a_running_muon_row_and_its_repeat(project_with_host, monkeypatch)
    )
    view = window._muon_relaxation_view
    warnings = record_warnings(monkeypatch)

    view._table.cellWidget(row, view._REMOVE_COLUMN).click()

    assert [title for title, _text in warnings] == ["Duplicate label"]
    assert asked == []
    assert cancelled == []
    assert job.id in doc.jobs
    assert (job_dir / "positivemuon_Site_1.cell").read_text(encoding="utf-8") == "cell"
    assert definition.parameters["job_ids_by_label"] == {"positivemuon:Site 1": str(job.id)}
    assert len(view.collect_state()["rows"]) == 2
    assert [site.status for site in sites] == ["staged", "staged"]


def test_removing_both_rows_of_a_saved_repeat_removes_its_job_once(
    project_with_host, monkeypatch: pytest.MonkeyPatch
) -> None:
    window, doc, definition, job, job_dir, sites, asked, cancelled = (
        _a_running_muon_row_and_its_repeat(project_with_host, monkeypatch)
    )
    view = window._muon_relaxation_view

    view._table.selectAll()
    view._remove_selected_button.click()

    assert len(asked) == 1
    assert cancelled == [[job.id]]
    assert job.id not in doc.jobs
    assert not job_dir.exists()
    assert definition.id not in doc.calculations
    assert view.collect_state()["rows"] == []
    assert [site.status for site in sites] == ["generated", "generated"]


def _saved_muon_project(
    tmp_path: Path,
    name: str,
    *,
    cutoff: float | None = None,
    rows: tuple[dict[str, object], ...] = (
        {"label": "Site 1", "charge_state": "positive_muon"},
        {"label": "Site 1", "charge_state": "muonium"},
    ),
) -> Path:
    """Save a project whose Muon Relaxations page holds ``rows``."""

    from tests.support.main_window import project_with_host

    service, doc, host = project_with_host(tmp_path, name)
    if cutoff is not None:
        service.set_recommended_cutoff(doc, cutoff, method="manual", cell_id=str(host.id))
    form_rows: list[dict[str, object]] = []
    for index, entry in enumerate(rows):
        site = MuonSite(
            label=str(entry["label"]),
            initial_fractional_position=[0.1 + 0.05 * index, 0.2, 0.3],
            status="staged",
            source_structure_id=host.id,
        )
        doc.sites[site.id] = site
        form_rows.append(
            {
                "site_id": str(site.id),
                "label": str(entry["label"]),
                "fractional_position": list(site.initial_fractional_position),
                "charge_state": str(entry.get("charge_state", "positive_muon")),
                "parameter_values": dict(entry.get("parameter_values", {})),  # type: ignore[arg-type]
            }
        )
    doc.ui_state["muon_relaxation_form"] = {"rows": form_rows}
    service.save_project(doc)
    return doc.project_root


def _run_muon_row(
    window,
    label: str,
    charge_state: str,
    monkeypatch: pytest.MonkeyPatch,
) -> str:
    """Run one Muon Relaxations row locally and return its ``.param`` text."""

    from mufinder.domain.charge_states import muon_charge_state_prefix
    from tests.support.main_window import run_workflow_row_param

    return run_workflow_row_param(
        window,
        page_key="muon_relaxations",
        view=window._muon_relaxation_view,
        row_key=f"{muon_charge_state_prefix(charge_state)}:{label}",
        monkeypatch=monkeypatch,
    )


@pytest.mark.parametrize("charge_state", ["positive_muon", "muonium"])
def test_clearing_the_project_cutoff_gives_unconfigured_muon_rows_basis_precision_again(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, charge_state: str
) -> None:
    window = main_window
    assert window.open_project(
        _saved_muon_project(
            tmp_path,
            f"MuonBasis_{charge_state}",
            rows=(
                {"label": "with_cutoff", "charge_state": charge_state},
                {"label": "after_clear", "charge_state": charge_state},
                {
                    "label": "own_cutoff",
                    "charge_state": charge_state,
                    "parameter_values": {"cut_off_energy": 450.0},
                },
                {
                    "label": "own_basis",
                    "charge_state": charge_state,
                    "parameter_values": {"basis_precision": "PRECISE"},
                },
            ),
        )
    )
    strip = window._muon_relaxation_view.project_defaults_strip

    strip.cutoff_energy_change_requested.emit(500.0)
    with_cutoff = _run_muon_row(window, "with_cutoff", charge_state, monkeypatch)
    own_basis_with_cutoff = _run_muon_row(window, "own_basis", charge_state, monkeypatch)

    strip.cutoff_energy_change_requested.emit(None)
    assert window._document.project.recommended_cutoff_energy is None
    cleared = _run_muon_row(window, "after_clear", charge_state, monkeypatch)
    own_cutoff_after_clear = _run_muon_row(window, "own_cutoff", charge_state, monkeypatch)
    own_basis_after_clear = _run_muon_row(window, "own_basis", charge_state, monkeypatch)

    assert "CUT_OFF_ENERGY : 500 eV" in with_cutoff
    assert "BASIS_PRECISION" not in with_cutoff
    assert "BASIS_PRECISION : PRECISE" in own_basis_with_cutoff
    assert "CUT_OFF_ENERGY" not in own_basis_with_cutoff
    assert "BASIS_PRECISION : FINE" in cleared
    assert "CUT_OFF_ENERGY" not in cleared
    assert "CUT_OFF_ENERGY : 450 eV" in own_cutoff_after_clear
    assert "BASIS_PRECISION" not in own_cutoff_after_clear
    assert "BASIS_PRECISION : PRECISE" in own_basis_after_clear
    assert "CUT_OFF_ENERGY" not in own_basis_after_clear
    if charge_state == "muonium":
        assert "SPIN_POLARIZED : TRUE" in cleared
        assert "CHARGE : 0" in cleared
    else:
        assert "CHARGE : 1" in cleared


@pytest.mark.parametrize("charge_state", ["positive_muon", "muonium"])
def test_opening_a_project_without_a_cutoff_gives_muon_rows_basis_precision_again(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, charge_state: str
) -> None:
    window = main_window
    assert window.open_project(
        _saved_muon_project(
            tmp_path,
            f"MuonWithCutoff_{charge_state}",
            cutoff=500.0,
            rows=({"label": "Site 1", "charge_state": charge_state},),
        )
    )
    with_cutoff = _run_muon_row(window, "Site 1", charge_state, monkeypatch)

    assert window.open_project(
        _saved_muon_project(
            tmp_path,
            f"MuonWithoutCutoff_{charge_state}",
            rows=(
                {"label": "Site 1", "charge_state": charge_state},
                {
                    "label": "own_cutoff",
                    "charge_state": charge_state,
                    "parameter_values": {"cut_off_energy": 450.0},
                },
                {
                    "label": "own_basis",
                    "charge_state": charge_state,
                    "parameter_values": {"basis_precision": "PRECISE"},
                },
            ),
        )
    )
    without_cutoff = _run_muon_row(window, "Site 1", charge_state, monkeypatch)
    own_cutoff = _run_muon_row(window, "own_cutoff", charge_state, monkeypatch)
    own_basis = _run_muon_row(window, "own_basis", charge_state, monkeypatch)

    assert "CUT_OFF_ENERGY : 500 eV" in with_cutoff
    assert "BASIS_PRECISION" not in with_cutoff
    assert "BASIS_PRECISION : FINE" in without_cutoff
    assert "CUT_OFF_ENERGY" not in without_cutoff
    assert "CUT_OFF_ENERGY : 450 eV" in own_cutoff
    assert "BASIS_PRECISION" not in own_cutoff
    assert "BASIS_PRECISION : PRECISE" in own_basis
    assert "CUT_OFF_ENERGY" not in own_basis


@pytest.mark.parametrize("charge_state", ["positive_muon", "muonium"])
def test_a_muon_row_that_chose_fine_over_the_project_cutoff_keeps_it(
    main_window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, charge_state: str
) -> None:
    from PySide6.QtWidgets import QDialog, QRadioButton

    from mufinder.app.param_dialog import ParameterDialog
    from tests.support.qt import click_button

    window = main_window
    assert window.open_project(
        _saved_muon_project(
            tmp_path,
            f"MuonFine_{charge_state}",
            cutoff=600.0,
            rows=({"label": "Site 1", "charge_state": charge_state},),
        )
    )
    view = window._muon_relaxation_view
    strip = view.project_defaults_strip
    table = view._tables_by_charge_state[charge_state]

    def _choose_fine(dialog: ParameterDialog) -> int:
        (radio,) = [
            radio
            for radio in dialog.findChildren(QRadioButton)
            if radio.accessibleName() == "Basis Precision"
        ]
        radio.click()
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(ParameterDialog, "exec", _choose_fine)
    click_button(table.cellWidget(0, view._CONFIGURE_COLUMN))

    strip.cutoff_energy_change_requested.emit(None)
    monkeypatch.setattr(ParameterDialog, "exec", lambda _dialog: QDialog.DialogCode.Accepted)
    click_button(table.cellWidget(0, view._CONFIGURE_COLUMN))

    strip.cutoff_energy_change_requested.emit(700.0)
    rendered = _run_muon_row(window, "Site 1", charge_state, monkeypatch)

    assert "BASIS_PRECISION : FINE" in rendered
    assert "CUT_OFF_ENERGY" not in rendered


@pytest.mark.parametrize(
    ("row_count", "expected"),
    [
        (1, "Configured 1 muon relaxation job; input files will be generated on submission"),
        (2, "Configured 2 muon relaxation jobs; input files will be generated on submission"),
    ],
    ids=["singular", "plural"],
)
def test_muon_relaxation_configure_status_message_uses_singular_and_plural(
    main_window,
    tmp_path: Path,
    row_count: int,
    expected: str,
) -> None:
    window = main_window
    assert window.open_project(
        _saved_muon_project(
            tmp_path,
            f"MuonStatus_{row_count}",
            rows=({"label": "Site 1", "charge_state": "positive_muon"},),
        )
    )
    rows = tuple(
        MuonRelaxationRow(
            site_id=uuid4(),
            label=f"Site {index}",
            initial_fractional_position=(0.1 * index, 0.2, 0.3),
            charge_state="positive_muon",
        )
        for index in range(1, row_count + 1)
    )

    window._muon_relaxation_view.configure_requested.emit(MuonRelaxationConfig(rows=rows))

    assert window.statusBar().currentMessage() == expected


def test_muon_row_rename_and_configure_invalidate_relaxation_analysis(
    main_window, tmp_path: Path
) -> None:
    """Renaming a completed muon row or re-configuring invalidates Relaxation Analysis."""

    from mufinder.domain.charge_states import POSITIVE_MUON_CHARGE_STATE
    from mufinder.services.analysis_workspaces import default_workspace_state

    window = main_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "muon_analysis_stale.mufinder", "MuonAnalysisStale")
    host = Structure(
        label="Host",
        lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    service.add_structure(doc, host)
    doc.project.host_structure_id = host.id

    site = MuonSite(
        label="Site 1",
        initial_fractional_position=(0.25, 0.25, 0.25),
        generation_method="random",
        source_structure_id=host.id,
    )
    doc.sites[site.id] = site

    row = MuonRelaxationRow(
        site_id=site.id,
        label="Site 1",
        initial_fractional_position=(0.25, 0.25, 0.25),
        charge_state=POSITIVE_MUON_CHARGE_STATE,
    )
    job = service.add_job(
        doc,
        label="Site 1",
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        calc_type=muon_relaxation_calc_type(POSITIVE_MUON_CHARGE_STATE),
    )
    set_job_state(job, "completed")
    relaxed = Structure(
        label="Relaxed Site 1",
        lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        species=["Si", "H:mu"],
        fractional_positions=[[0.0, 0.0, 0.0], [0.26, 0.25, 0.25]],
        parent_structure_id=host.id,
    )
    service.add_structure(doc, relaxed)
    result = Result(
        result_type=job.calc_type,
        data={
            "total_energy": -100.0,
            "muon_final_fractional_position_host": [0.26, 0.25, 0.25],
        },
        derived_structure_ids=[relaxed.id],
    )
    doc.results[result.id] = result
    run = CalculationRun(job_id=job.id, result_id=result.id, convergence_achieved=True)
    doc.runs[run.id] = run

    config = MuonRelaxationConfig(rows=(row,))
    payload = serialize_muon_relaxation_config(config)
    definition = service.register_muon_relaxation_definition(
        doc,
        input_structure_id=host.id,
        parameters=payload,
        output_directory=doc.project_root / "files" / "muon_relaxation",
        job_ids_by_label={"positivemuon:Site 1": str(job.id)},
    )
    from mufinder.services.analysis_workspaces import set_analysis_workspaces

    doc.ui_state[window._ACTIVE_MUON_RELAXATION_DEFINITION_KEY] = str(definition.id)
    doc.ui_state["muon_relaxation_form"] = payload
    set_analysis_workspaces(
        doc,
        [
            default_workspace_state(
                name="Workspace 1",
                charge_state=POSITIVE_MUON_CHARGE_STATE,
                host_structure_id=host.id,
                job_ids=[job.id],
            )
        ],
    )
    service.save_project(doc)

    assert window.open_project(doc.project_root)

    # Opening Relaxation Analysis builds the page with the original label and clears staleness.
    window._set_active_route("muon_analysis")
    assert window._relaxation_analysis_context_stale is False
    assert window._relaxation_analysis_view._sources_by_job_id[job.id].job_label == "Site 1"

    # Switch to Muon Relaxations and rename the completed row through the widget.
    window._set_active_route("muon_relaxations")
    table = window._muon_relaxation_view._table_for_charge_state(POSITIVE_MUON_CHARGE_STATE)
    table.item(0, 0).setText("Renamed Site")
    assert window._relaxation_analysis_context_stale is True

    # Navigating back to Relaxation Analysis rebuilds with the new label immediately.
    window._set_active_route("muon_analysis")
    assert window._relaxation_analysis_context_stale is False
    assert window._relaxation_analysis_view._sources_by_job_id[job.id].job_label == "Renamed Site"

    # Re-configuring muon relaxations while off the Analysis page also marks it stale.
    window._set_active_route("muon_relaxations")
    window._muon_relaxation_view.configure_requested.emit(
        MuonRelaxationConfig(
            rows=(
                MuonRelaxationRow(
                    site_id=site.id,
                    label="Renamed Site",
                    initial_fractional_position=(0.25, 0.25, 0.25),
                    charge_state=POSITIVE_MUON_CHARGE_STATE,
                ),
            )
        )
    )
    assert window._relaxation_analysis_context_stale is True


def test_main_window_staging_inherits_supercell_per_host_and_stages_unstaged_all(
    main_window, tmp_path: Path, monkeypatch
) -> None:
    window = main_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "muon_stage_supercell.mufinder", "MuonStageSupercell")
    host_a = Structure(
        label="Host A",
        lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        species=["Fe"],
        fractional_positions=[[0.0, 0.0, 0.0]],
        origin="imported",
    )
    host_b = Structure(
        label="Host B",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Fe"],
        fractional_positions=[[0.0, 0.0, 0.0]],
        origin="imported",
    )
    doc.structures[host_a.id] = host_a
    doc.structures[host_b.id] = host_b
    doc.project.host_structure_id = host_a.id
    site_a1 = MuonSite(
        label="Random Site 1",
        status="generated",
        initial_fractional_position=[0.1, 0.2, 0.3],
        source_structure_id=host_a.id,
        generation_method="random",
    )
    site_a2 = MuonSite(
        label="Random Site 2",
        status="generated",
        initial_fractional_position=[0.4, 0.5, 0.6],
        source_structure_id=host_a.id,
        generation_method="random",
    )
    site_b1 = MuonSite(
        label="Random Site 3",
        status="generated",
        initial_fractional_position=[0.2, 0.2, 0.2],
        source_structure_id=host_b.id,
        generation_method="random",
    )
    for site in (site_a1, site_a2, site_b1):
        doc.sites[site.id] = site
    service.save_project(doc)
    assert window.open_project(doc.project_root)

    class _PositiveChargeDialog:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def exec(self):
            return main_window_module.QDialog.DialogCode.Accepted

        def selected_charge_states(self):
            return ("positive_muon",)

    monkeypatch.setattr(
        muon_relaxation_controller_module, "MuonChargeStateDialog", _PositiveChargeDialog
    )

    # With no rows selected on Generation, clicking "Create relaxation jobs…" stages both active-host starts.
    gen_view = window._muon_generation_view
    assert gen_view._create_jobs_btn.text() == "Create relaxation jobs…"
    assert gen_view._create_jobs_btn.isEnabled()
    gen_view._create_jobs_btn.click()

    relax_view = window._muon_relaxation_view
    assert relax_view._table.rowCount() == 2
    assert relax_view.row_supercell_matrix(relax_view._row_id_at(0)) is None
    assert not gen_view._create_jobs_btn.isEnabled()

    # Set row 0's supercell to 2x2x2, add a 3rd site on Host A, and stage it -> inherits 2x2x2.
    supercell_2x2x2 = ((2, 0, 0), (0, 2, 0), (0, 0, 2))
    relax_view.set_row_supercell(relax_view._row_id_at(0), supercell_2x2x2)
    site_a3 = MuonSite(
        label="Random Site 4",
        status="generated",
        initial_fractional_position=[0.3, 0.3, 0.3],
        source_structure_id=host_a.id,
        generation_method="random",
    )
    window._document.sites[site_a3.id] = site_a3
    window._refresh_muon_generation_table()
    gen_view._create_jobs_btn.click()
    assert relax_view._table.rowCount() == 3
    assert relax_view.row_supercell_matrix(relax_view._row_id_at(2)) == supercell_2x2x2

    # Switch active host to fresh Host B and stage site_b1 -> defaults back to Unit cell (None).
    window._project_service.set_active_host_structure(window._document, host_b.id)
    window._refresh_after_active_host_change()
    gen_view._create_jobs_btn.click()
    assert relax_view._table.rowCount() == 4
    assert relax_view.row_supercell_matrix(relax_view._row_id_at(3)) is None
    window.close()


def test_analysis_workspace_button_stays_enabled_for_eligible_completed_host_a_row_after_host_b_configure(
    main_window, tmp_path: Path
) -> None:
    """Completing on Host A, configuring on Host B, and switching back to Host A keeps the
    Create analysis workspace button enabled for Host A's eligible completed row even when
    the table displays ``ready``."""

    from mufinder.app.relaxation_types import MuonRelaxationConfig, MuonRelaxationRow
    from mufinder.domain.enums import JobStatus, WorkflowStage
    from mufinder.domain.models import CalculationRun, Job, Result

    window = main_window
    service = ProjectService()
    doc = service.create_project(tmp_path / "host_switch_analysis.mufinder", "HostSwitchAnalysis")
    host_a = Structure(
        label="Host A",
        lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        species=["Fe"],
        fractional_positions=[[0.0, 0.0, 0.0]],
        origin="imported",
    )
    host_b = Structure(
        label="Host B",
        lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
        species=["Fe"],
        fractional_positions=[[0.0, 0.0, 0.0]],
        origin="imported",
    )
    doc.structures[host_a.id] = host_a
    doc.structures[host_b.id] = host_b
    doc.project.host_structure_id = host_a.id

    site_a = MuonSite(
        label="Site A",
        status="staged",
        initial_fractional_position=[0.25, 0.25, 0.25],
        source_structure_id=host_a.id,
        generation_method="random",
    )
    site_b = MuonSite(
        label="Site B",
        status="staged",
        initial_fractional_position=[0.5, 0.5, 0.5],
        source_structure_id=host_b.id,
        generation_method="random",
    )
    doc.sites[site_a.id] = site_a
    doc.sites[site_b.id] = site_b

    # Register Host A's definition with a completed, converged relaxation job + derived structure.
    row_a = MuonRelaxationRow(
        site_id=site_a.id,
        label="Site A",
        initial_fractional_position=(0.25, 0.25, 0.25),
        charge_state="positive_muon",
    )
    config_a = MuonRelaxationConfig(rows=(row_a,))
    def_a = service.register_muon_relaxation_definition(
        doc,
        input_structure_id=host_a.id,
        parameters=serialize_muon_relaxation_config(config_a),
        output_directory=doc.project_root / "files" / "muon_relaxation",
    )
    relaxed_a = Structure(
        label="Site A relaxed",
        lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        species=["Fe", "H:mu"],
        fractional_positions=[[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
        origin="muon_relaxation",
        parent_structure_id=host_a.id,
    )
    doc.structures[relaxed_a.id] = relaxed_a
    job_a = Job(
        label="Site A",
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        calc_type="castep_positivemuon_relaxation",
        status=JobStatus.COMPLETED,
    )
    doc.jobs[job_a.id] = job_a
    result_a = Result(
        result_type="muon_relaxation",
        data={
            "total_energy": -100.5,
            "muon_final_fractional_position_host": [0.25, 0.25, 0.25],
        },
        derived_structure_ids=[relaxed_a.id],
    )
    doc.results[result_a.id] = result_a
    run_a = CalculationRun(
        job_id=job_a.id,
        result_id=result_a.id,
        convergence_achieved=True,
    )
    doc.runs[run_a.id] = run_a
    def_a.parameters["job_ids_by_label"] = {"positivemuon:Site A": str(job_a.id)}

    # Now register a newer definition on Host B as the active muon-relaxation definition.
    row_b = MuonRelaxationRow(
        site_id=site_b.id,
        label="Site B",
        initial_fractional_position=(0.5, 0.5, 0.5),
        charge_state="positive_muon",
    )
    config_b = MuonRelaxationConfig(rows=(row_b,))
    def_b = service.register_muon_relaxation_definition(
        doc,
        input_structure_id=host_b.id,
        parameters=serialize_muon_relaxation_config(config_b),
        output_directory=doc.project_root / "files" / "muon_relaxation",
    )
    doc.ui_state["active_muon_relaxation_definition_id"] = str(def_b.id)
    doc.ui_state["muon_relaxation_form"] = {
        "rows": [
            {
                "site_id": str(site_a.id),
                "label": "Site A",
                "fractional_position": [0.25, 0.25, 0.25],
                "charge_state": "positive_muon",
            },
            {
                "site_id": str(site_b.id),
                "label": "Site B",
                "fractional_position": [0.5, 0.5, 0.5],
                "charge_state": "positive_muon",
            },
        ]
    }
    service.save_project(doc)
    assert window.open_project(doc.project_root)

    # Host A is active while def_b is the active definition -> Site A renders "ready"
    # yet still has an eligible completed relaxation on Host A.
    relax_view = window._muon_relaxation_view
    assert relax_view._row_status(0) == "ready"
    relax_view._table.selectRow(0)
    assert relax_view._create_analysis_button.isEnabled()

    # Selecting Site B (no completed job) disables the button.
    relax_view._table.selectRow(1)
    assert not relax_view._create_analysis_button.isEnabled()

    # Switching active host to Host B while Host A's definition is active displays
    # "completed" on Site A, yet Host B has no eligible completed result -> disabled.
    assert window._document is not None
    window._document.ui_state["active_muon_relaxation_definition_id"] = str(def_a.id)
    window._document.project.host_structure_id = host_b.id
    window._muon_relaxation_controller.refresh_view()
    assert relax_view._row_status(0) == "completed"
    relax_view._table.selectRow(0)
    assert not relax_view._create_analysis_button.isEnabled()
    window.close()
