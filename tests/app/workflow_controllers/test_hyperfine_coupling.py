"""Tests for :class:`HyperfineCouplingController`.

Covers one magres job per relaxed-site row, ``validate_artifacts`` on the
``.magres`` carrier, ``build_result`` on a real CASTEP ``.magres`` with the
source relaxation's Mulliken spins, and the Configure request.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from uuid import UUID

import pytest

from mufinder.castep_io.types import ValueWithUnit
from mufinder.domain.enums import JobStatus, WorkflowStage
from mufinder.domain.models import CalculationRun, Result
from mufinder.services.hyperfine_results import NO_MULLIKEN_SPINS_WARNING
from mufinder.services.job_artifacts import ParsedJobArtifacts, collect_job_artifacts
from mufinder.services.project_service import ProjectService
from mufinder.workflow.hyperfine import HYPERFINE_CALC_TYPE

from mufinder.app.workflow_config_codecs import workflow_row_configuration
from mufinder.app.workflow_controllers.hyperfine_coupling import (
    HyperfineCouplingController,
    HyperfineCouplingDeps,
)

from tests.support.castep_output import SHIELDING_WARNING
from tests.support.controllers import RecordingBackend, completed_castep_result, make_context
from tests.support.hyperfine import (
    HYPERFINE_FIXTURES as FIXTURES,
    add_hyperfine_handoff_result,
)
from tests.support.muon_sites import (
    choose_page_sites,
    add_relaxed_muon_site,
    relaxation_job_id,
)
from tests.support.structures import host_structure
from tests.support.parameter_dialogs import record_parameter_dialog_intros

_MULLIKEN = """
     Atomic Populations (Mulliken)
     -----------------------------
Species          Ion Spin      s       p       d       f      Total   Charge (e)  Spin (hbar/2)
==============================================================================================
  Fe              1   up:     1.0     1.0     4.0     0.0     6.0     0.00     2.20
                      dn:     1.0     1.0     2.0     0.0     4.0
  Fe              2   up:     1.0     1.0     4.0     0.0     6.0     0.00     2.10
                      dn:     1.0     1.0     2.0     0.0     4.0
  H:mu            1   up:     0.5     0.0     0.0     0.0     0.5    -0.10    -0.02
                      dn:     0.5     0.0     0.0     0.0     0.5
==============================================================================================
"""


class _FakeView:
    def __init__(self) -> None:
        self.sources: list[list] = []

    def set_sources(self, rows) -> None:
        self.sources.append(list(rows))

    def window(self) -> None:
        return None


def _deps(
    *,
    handle_structure_host_mismatch=lambda _m: True,
    handle_site_host_mismatch=lambda _m: True,
    show_page=lambda _route: None,
    refresh_magnetic_field_view=lambda: None,
    select_magnetic_field_rows=None,
    shutting_down=lambda: False,
) -> HyperfineCouplingDeps:
    return HyperfineCouplingDeps(
        handle_structure_host_mismatch=handle_structure_host_mismatch,
        handle_site_host_mismatch=handle_site_host_mismatch,
        show_page=show_page,
        refresh_magnetic_field_view=refresh_magnetic_field_view,
        select_magnetic_field_rows=select_magnetic_field_rows,
        shutting_down=shutting_down,
    )


def _setup(
    tmp_path: Path,
    *,
    mulliken: bool = True,
    refresh_magnetic_field_view=lambda: None,
    select_magnetic_field_rows=None,
    shutting_down=lambda: False,
    **context,
):
    service = ProjectService()
    document = service.create_project(tmp_path / "h.mufinder", "H")
    site = add_relaxed_muon_site(document, label="siteA", species=("Fe", "Fe", "H:mu"))
    relaxation = document.jobs[relaxation_job_id(document, site)]
    relaxation_dir = tmp_path / "relax"
    relaxation_dir.mkdir()
    if mulliken:
        (relaxation_dir / f"{relaxation.label}.castep").write_text(_MULLIKEN, encoding="utf-8")
    output_root = document.project_root / "files" / "hyperfine_coupling"

    def job_output_directory(job):
        return relaxation_dir if job.id == relaxation.id else output_root / job.label

    view = _FakeView()
    controller = HyperfineCouplingController(
        make_context(
            document=document,
            project_service=service,
            definition_output_directory=lambda _definition: output_root,
            job_output_directory=job_output_directory,
            **context,
        ),
        _deps(
            refresh_magnetic_field_view=refresh_magnetic_field_view,
            select_magnetic_field_rows=select_magnetic_field_rows,
            shutting_down=shutting_down,
        ),
        view,  # type: ignore[arg-type]
    )
    return document, controller, view, str(site.id), output_root


def test_materialize_writes_one_spin_polarised_magres_job_per_row(tmp_path: Path) -> None:
    _document, controller, _view, key, output_root = _setup(tmp_path)

    (job,) = controller.materialize([key])

    assert job.calc_type == HYPERFINE_CALC_TYPE
    assert job.label == "hyperfine_siteA"
    assert job.status == JobStatus.DEFINED
    definition = controller.active_definition()
    assert definition is not None
    assert definition.parameters["job_ids_by_label"] == {key: str(job.id)}
    param = (output_root / "hyperfine_siteA" / "hyperfine_siteA.param").read_text(encoding="utf-8")
    cell = (output_root / "hyperfine_siteA" / "hyperfine_siteA.cell").read_text(encoding="utf-8")
    assert "TASK : MAGRES" in param
    assert "MAGRES_TASK : HYPERFINE" in param
    assert "SPIN_POLARIZED : TRUE" in param
    assert "WRITE_FORMATTED_DENSITY" not in param
    assert "ELEC_ENERGY_TOL : 1e-09 eV" in param
    assert "%BLOCK SPECIES_GAMMA" in cell
    # The row's job is reused, not duplicated.
    assert controller.materialize([key]) == [job]


def test_configure_request_hides_workflow_controlled_parameters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import mufinder.castep_io.schema as schema_module
    from mufinder.castep_io.schema import CatalogSourceInfo, refresh_keyword_catalog
    from tests.support.keyword_catalogs import write_complete_catalog

    catalog = write_complete_catalog(tmp_path / "castep_keywords.json")
    monkeypatch.setattr(
        schema_module,
        "_candidate_catalog_sources",
        lambda: (CatalogSourceInfo(path=catalog, origin="setup"),),
    )
    refresh_keyword_catalog(allow_fallback=True)

    _document, controller, _view, key, _output_root = _setup(tmp_path)

    request = controller.configure_request([key])
    names = {spec.name for spec in controller.parameter_specs()}

    assert request is not None
    assert not request.read_only
    assert "spin_polarized" not in request.row_values[0]
    assert {
        "task",
        "magres_task",
        "spin_polarized",
        "write_formatted_density",
        "charge",
    }.isdisjoint(names)


def _run(document, job) -> CalculationRun:
    run = CalculationRun(job_id=job.id, status=JobStatus.ACTIVE)
    document.runs[run.id] = run
    return run


def test_validate_artifacts_fails_a_missing_or_unreadable_magres(tmp_path: Path) -> None:
    document, controller, _view, key, _output_root = _setup(tmp_path)
    (job,) = controller.materialize([key])
    run = _run(document, job)
    parsed = completed_castep_result()

    missing = controller.validate_artifacts(
        job, parsed, run, ParsedJobArtifacts(magres_missing=True)
    )
    broken = controller.validate_artifacts(job, parsed, run, ParsedJobArtifacts(magres_error="bad"))

    assert missing == "Expected CASTEP magres output was not found: hyperfine_siteA.magres"
    assert broken == "Failed to read CASTEP magres output: bad"


def test_validate_artifacts_reports_castep_error_and_stale_magres(tmp_path: Path) -> None:
    from dataclasses import replace
    from datetime import UTC, datetime, timedelta
    import os

    from mufinder.castep_io.magres import parse_magres_hyperfine

    document, controller, _view, key, _output_root = _setup(tmp_path)
    (job,) = controller.materialize([key])
    run = _run(document, job)
    unconverged = replace(
        completed_castep_result(),
        error_message="electronic_minimisation of initial cell failed.",
    )

    # CASTEP stopped before writing a .magres: its own error is the reason.
    assert (
        controller.validate_artifacts(
            job, unconverged, run, ParsedJobArtifacts(magres_missing=True)
        )
        == "electronic_minimisation of initial cell failed."
    )

    # A .magres left by an earlier run is not this run's result.
    stale = tmp_path / "stale.magres"
    shutil.copy(FIXTURES / "muonium_vacuum.magres", stale)
    old = (datetime.now(UTC) - timedelta(hours=2)).timestamp()
    os.utime(stale, (old, old))
    run.started_at = datetime.now(UTC)
    (tensor,) = parse_magres_hyperfine(stale)
    artifacts = ParsedJobArtifacts(magres=tensor, magres_path=stale)
    message = controller.validate_artifacts(job, completed_castep_result(), run, artifacts)
    assert message is not None and "predates this run" in message


def test_build_result_stores_the_coupling_and_contact_shell(
    tmp_path: Path,
) -> None:
    document, controller, view, key, output_root = _setup(tmp_path)
    (job,) = controller.materialize([key])
    job_dir = output_root / job.label
    shutil.copy(FIXTURES / "fe_tetrahedral_muon.magres", job_dir / f"{job.label}.magres")
    artifacts = collect_job_artifacts(job_dir, job.label, want_magres=True)
    run = _run(document, job)

    assert controller.validate_artifacts(job, completed_castep_result(), run, artifacts) is None
    contribution = controller.build_result(job, completed_castep_result(), run, artifacts)

    payload = contribution.payload
    assert contribution.warnings == []
    assert payload["isotropic_mhz"] == pytest.approx(-324.2122)
    assert payload["contact_field_T"] == pytest.approx(-1.1946, abs=1e-3)
    assert "pseudo_spin_density_bohr3" not in payload
    assert "pseudo_contact_field_T" not in payload
    shell = payload["contact_shell"]
    assert shell["host_moments_muB"] == [2.2, 2.1]
    assert shell["muon_cartesian_ang"] == pytest.approx([1.25, 1.25, 1.25])
    assert payload["source_site_id"] == key
    assert payload["charge_state"] == "positive_muon"

    from mufinder.domain.models import Result

    job.status = JobStatus.COMPLETED
    result = Result(calculation_run_id=run.id, result_type=job.calc_type, data=payload)
    run.result_id = result.id
    document.results[result.id] = result
    controller.refresh_view()
    (row,) = view.sources[-1]
    assert row.label == "siteA"
    assert row.isotropic == "-324.21"
    assert row.contact_field == "-1.1946"
    assert row.result_id == str(result.id)
    assert row.handoff_reason == ""
    assert row.warnings == ()

    run.warnings = [SHIELDING_WARNING]
    controller.refresh_view()
    (row,) = view.sources[-1]
    assert row.warnings == ()
    assert any(SHIELDING_WARNING in note for note in row.notes)
    assert row.isotropic == "-324.21" and row.handoff_reason == ""
    other = [SHIELDING_WARNING.splitlines()[0], SHIELDING_WARNING.replace("Shielding", "Response")]
    run.warnings.extend(other)
    controller.refresh_view()
    (row,) = view.sources[-1]
    assert row.warnings == tuple(other)
    assert any(SHIELDING_WARNING in note for note in row.notes)


def test_a_completed_result_journal_entry_reads_the_numbers_its_row_shows(
    tmp_path: Path,
) -> None:
    from mufinder.services.job_findings import record_job_finding
    from mufinder.services.journal import build_journal, entry_details

    document, controller, view, key, output_root = _setup(tmp_path)
    (job,) = controller.materialize([key])
    job_dir = output_root / job.label
    shutil.copy(FIXTURES / "fe_tetrahedral_muon.magres", job_dir / f"{job.label}.magres")
    artifacts = collect_job_artifacts(job_dir, job.label, want_magres=True)
    run = _run(document, job)
    payload = controller.build_result(job, completed_castep_result(), run, artifacts).payload
    job.status = JobStatus.COMPLETED
    result = Result(calculation_run_id=run.id, result_type=job.calc_type, data=payload)
    run.result_id = result.id
    document.results[result.id] = result

    assert record_job_finding(document, job, result)
    controller.refresh_view()

    (row,) = view.sources[-1]
    (entry,) = [
        entry
        for day in build_journal("H", document.provenance).days
        for entry in day.entries
        if entry.title == "Hyperfine coupling calculated"
    ]
    assert entry.body == (
        f"Hyperfine coupling at {row.label}: A_iso {row.isotropic} MHz, "
        f"contact field {row.contact_field} T"
    )
    assert entry.body == "Hyperfine coupling at siteA: A_iso -324.21 MHz, contact field -1.1946 T"
    assert f"Dipolar principal values {row.dipolar} MHz" in entry_details(entry).lines


def test_build_result_warns_without_mulliken_spins(tmp_path: Path) -> None:
    document, controller, _view, key, output_root = _setup(tmp_path, mulliken=False)
    (job,) = controller.materialize([key])
    job_dir = output_root / job.label
    shutil.copy(FIXTURES / "fe_tetrahedral_muon.magres", job_dir / f"{job.label}.magres")
    artifacts = collect_job_artifacts(job_dir, job.label, want_magres=True)

    contribution = controller.build_result(
        job, completed_castep_result(), _run(document, job), artifacts
    )

    assert contribution.payload["contact_shell"] is None
    assert "pseudo_contact_field_T" not in contribution.payload
    assert contribution.warnings == [NO_MULLIKEN_SPINS_WARNING]


def test_materialize_starts_from_the_relaxed_structure_spins(tmp_path: Path) -> None:
    document, controller, _view, key, output_root = _setup(tmp_path)
    (relaxed,) = (
        structure
        for structure in document.structures.values()
        if structure.properties.get("source_workflow_stage") == "muon_relaxation"
    )
    relaxed.properties["atomic_spins"] = [2.2, -2.2, 0.0]

    controller.materialize([key])

    cell = (output_root / "hyperfine_siteA" / "hyperfine_siteA.cell").read_text(encoding="utf-8")
    fe_lines = [line for line in cell.splitlines() if line.startswith("Fe ")]
    assert [line.rsplit(" ", 1)[-1] for line in fe_lines] == ["SPIN=2.2", "SPIN=-2.2"]


def test_results_name_a_site_by_its_record_as_the_jobs_table_does(tmp_path: Path) -> None:
    from mufinder.domain.models import Result
    from mufinder.services.stopping_sites import (
        reconcile_stopping_sites,
        site_browser_rows,
        stopping_site_by_key,
    )

    from tests.support.muon_sites import ClusterSpec, clustered_workspace, pin_workspace
    from tests.support.structures import host_structure

    document, controller, view, key, _output_root = _setup(tmp_path)
    host = host_structure()
    document.structures[host.id] = host
    document.project.host_structure_id = host.id
    relaxation = document.jobs[relaxation_job_id(document, document.sites[UUID(key)])]
    workspace = clustered_workspace(
        host,
        [ClusterSpec(cluster_index=1, representative_job_id=relaxation.id, wyckoff_label="12d")],
    )
    pin_workspace(document, workspace)
    reconcile_stopping_sites(document)
    record = stopping_site_by_key(document, key)
    assert record is not None
    choose_page_sites(controller, [key])
    (job,) = controller.materialize([key])
    job.status = JobStatus.COMPLETED
    run = CalculationRun(job_id=job.id, status=JobStatus.COMPLETED)
    result = Result(
        calculation_run_id=run.id,
        result_type=HYPERFINE_CALC_TYPE,
        data={
            "source_site_id": key,
            "source_relaxation_job_id": str(relaxation.id),
            "charge_state": "positive_muon",
        },
    )
    run.result_id = result.id
    document.runs[run.id] = run
    document.results[result.id] = result

    controller.refresh_view()

    (source,) = view.sources[-1]
    # The record's name, 12d · site 1, not the relaxed site's own label.
    assert source.label == record.name == "12d · site 1"
    assert source.result_id == str(result.id)
    # A new Journal entry names the site the same way.
    candidate = controller.candidate_by_key(key)
    assert controller.site_names([candidate]) == ["'12d · site 1' (positive muon)"]
    # The Site catalogue's Used in link reads as the row does.
    (catalogue_row,) = [r for r in site_browser_rows(document) if r.site_id == record.id]
    assert [use.label for use in catalogue_row.uses] == [source.label]


def test_legacy_saved_result_with_pseudo_keys_loads_and_renders_cleanly(tmp_path: Path) -> None:
    document, controller, view, key, output_root = _setup(tmp_path)
    (job,) = controller.materialize([key])
    job.status = JobStatus.COMPLETED
    run = _run(document, job)
    legacy_result = Result(
        calculation_run_id=run.id,
        result_type=HYPERFINE_CALC_TYPE,
        data={
            "source_site_id": key,
            "charge_state": "positive_muon",
            "isotropic_mhz": -324.2122,
            "contact_field_T": -1.1946,
            "spin_density_bohr3": -0.0228,
            "pseudo_spin_density_bohr3": -0.0180,
            "pseudo_contact_field_T": -0.9434,
            "dipolar_principal_mhz": [-137.61, 68.80, 68.81],
            "contact_shell": None,
        },
    )
    run.warnings = [SHIELDING_WARNING, NO_MULLIKEN_SPINS_WARNING]
    run.result_id = legacy_result.id
    document.results[legacy_result.id] = legacy_result
    service = ProjectService()
    service.save_project(document)
    loaded = service.load_project(document.project_root)

    relaxation_dir = tmp_path / "relax"
    relaxation_ids = {relaxation_job_id(loaded, site) for site in loaded.sites.values()}
    reloaded_view = _FakeView()
    reloaded_controller = HyperfineCouplingController(
        make_context(
            document=loaded,
            project_service=service,
            definition_output_directory=lambda _definition: output_root,
            job_output_directory=lambda item: (
                relaxation_dir if item.id in relaxation_ids else output_root / item.label
            ),
        ),
        _deps(),
        reloaded_view,  # type: ignore[arg-type]
    )
    reloaded_controller.refresh_view()

    (row,) = reloaded_view.sources[-1]
    assert row.label == "siteA"
    assert row.isotropic == "-324.21"
    assert row.contact_field == "-1.1946"
    assert row.dipolar == "-137.61, 68.80, 68.81"
    assert row.warnings == (NO_MULLIKEN_SPINS_WARNING,)
    assert any(SHIELDING_WARNING in note for note in row.notes)
    assert not hasattr(row, "pseudo_contact_field")
    assert not hasattr(row, "ratio")


@pytest.mark.parametrize("with_user_overrides", [False, True])
def test_legacy_completed_job_with_write_formatted_density_stays_completed(
    tmp_path: Path, with_user_overrides: bool, configure_with
) -> None:
    """A completed hyperfine job written by an earlier build stays ``completed``."""

    document, controller, _view, key, output_root = _setup(tmp_path)
    if with_user_overrides:
        configure_with(_LOOSER_TOLERANCE)
        controller.configure_sources([key])
    (job,) = controller.materialize([key])
    job.status = JobStatus.COMPLETED
    run = CalculationRun(job_id=job.id, status=JobStatus.COMPLETED)
    result = Result(
        calculation_run_id=run.id,
        result_type=HYPERFINE_CALC_TYPE,
        data={"source_site_id": key, "charge_state": "positive_muon", "isotropic_mhz": 12.5},
    )
    run.result_id = result.id
    document.runs[run.id] = run
    document.results[result.id] = result

    definition = controller.active_definition()
    assert definition is not None
    if with_user_overrides:
        params, _advanced, _extras = workflow_row_configuration(definition, key)
        assert params

    param_path = output_root / job.label / f"{job.label}.param"
    original = param_path.read_text(encoding="utf-8")
    assert "WRITE_FORMATTED_DENSITY" not in original
    param_path.write_text(f"{original}WRITE_FORMATTED_DENSITY : TRUE\n", encoding="utf-8")

    assert controller.parameters_changed_since_run(definition, key, job) is False
    assert controller.completed_row_is_edited(definition, key, job) is False
    assert controller.build_states()[key].status == "completed"


def test_materialize_gives_a_row_its_own_folder_when_another_job_has_that_name(
    tmp_path: Path,
) -> None:
    """A source's label is numbered among the others, so a new row can get a finished job's name."""

    document, controller, _view, key, output_root = _setup(tmp_path)
    taken = output_root / "hyperfine_siteA"
    taken.mkdir(parents=True)
    (taken / "hyperfine_siteA.magres").write_text("another job's result", encoding="utf-8")
    ProjectService().add_job(
        document,
        label="hyperfine_siteA",
        workflow_stage=WorkflowStage.HYPERFINE_COUPLING,
        calc_type=HYPERFINE_CALC_TYPE,
    )

    (job,) = controller.materialize([key])
    (again,) = controller.materialize([key])

    assert job.id == again.id
    assert job.label == "hyperfine_siteA_2"
    assert (output_root / job.label / f"{job.label}.param").is_file()
    assert sorted(path.name for path in taken.iterdir()) == ["hyperfine_siteA.magres"]


# --- running a completed row again with other parameters ---

_LOOSER_TOLERANCE = {"elec_energy_tol": ValueWithUnit(1e-8, "eV")}

_REPLACE_DETAIL = (
    "Running again deletes the hyperfine result and clears the job's folder. Until that "
    "run's submission is accepted, the row keeps its current result, and setting the "
    "parameters back keeps it for good. A coupling already used in Magnetic Fields stays "
    "as it is until 'Use in Magnetic Fields' is run again on the new result."
)


def _completed_row(tmp_path: Path, **context):
    """Run a row's magres job to a result, its inputs written as a real run writes them."""

    document, controller, view, key, output_root = _setup(tmp_path, **context)
    (job,) = controller.materialize([key])
    job.status = JobStatus.COMPLETED
    run = CalculationRun(job_id=job.id, status=JobStatus.COMPLETED)
    result = Result(
        calculation_run_id=run.id,
        result_type=HYPERFINE_CALC_TYPE,
        data={"source_site_id": key, "charge_state": "positive_muon", "isotropic_mhz": 12.5},
    )
    run.result_id = result.id
    document.runs[run.id] = run
    document.results[result.id] = result
    return document, controller, view, key, job, result, output_root / job.label


class _AcceptingConfigDialog:
    """A Configure dialog accepted with its seed values, ``changes`` applied on top."""

    def __init__(self, changes: dict[str, object], **kwargs) -> None:
        self._values = {**kwargs["values"], **changes}
        self._advanced = kwargs["advanced_names"]

    def setWindowTitle(self, _title: str) -> None:  # noqa: N802 - Qt API naming.
        pass

    def exec(self):
        from PySide6.QtWidgets import QDialog

        return QDialog.DialogCode.Accepted

    def deleteLater(self) -> None:  # noqa: N802 - Qt API naming.
        pass

    def collect_values(self) -> dict[str, object]:
        return dict(self._values)

    def advanced_names(self) -> tuple[str, ...]:
        return tuple(self._advanced)

    def untouched_mixed_names(self) -> set[str]:
        return set()


@pytest.fixture
def configure_with(monkeypatch: pytest.MonkeyPatch):
    """Make ``configure_sources`` accept its dialog with the given changes."""

    import mufinder.app.workflow_controllers.hyperfine_coupling as module

    def accept(changes: dict[str, object]) -> None:
        monkeypatch.setattr(
            module,
            "HyperfineCouplingConfigDialog",
            lambda **kwargs: _AcceptingConfigDialog(changes, **kwargs),
        )

    return accept


@pytest.fixture
def replace_questions(monkeypatch: pytest.MonkeyPatch):
    """Record each replace-result question and answer it with ``answer[0]``."""

    from mufinder.app import workflow_table_utils

    asked: list[dict[str, object]] = []
    answer = [True]

    def _confirm(_parent, title, text, detail="", accept_label="Remove", reject_label="Cancel"):
        asked.append(
            {
                "title": title,
                "text": text,
                "detail": detail,
                "accept": accept_label,
                "reject": reject_label,
            }
        )
        return answer[0]

    monkeypatch.setattr(workflow_table_utils, "confirm_destructive", _confirm)
    return asked, answer


def _files(directory: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in sorted(directory.iterdir())}


def test_configure_opens_editable_on_a_completed_row(tmp_path: Path) -> None:
    """A completed row can be configured again, from its current parameters."""

    _document, controller, _view, key, _job, _result, _directory = _completed_row(tmp_path)

    request = controller.configure_request([key])

    assert request is not None
    assert request.read_only is False
    assert request.title == "Configure hyperfine coupling parameters"
    assert controller.build_states()[key].status == "completed"


def test_a_completed_row_whose_inputs_are_missing_opens_read_only(tmp_path: Path) -> None:
    _document, controller, _view, key, job, _result, directory = _completed_row(tmp_path)
    (directory / f"{job.label}.cell").unlink()

    request = controller.configure_request([key])

    assert request.read_only is True
    assert request.title == "Inspect hyperfine coupling parameters"
    assert request.intro_text.endswith(
        "The input files of a selected row's completed magres job are missing, so its "
        "parameters cannot be compared with its result and stay as they are."
    )
    assert "Job Dashboard" not in request.intro_text


def test_an_active_row_stays_locked(tmp_path: Path) -> None:
    from tests.support.jobs import set_job_state

    _document, controller, _view, key, _output_root = _setup(tmp_path)
    (job,) = controller.materialize([key])
    set_job_state(job, "running")

    request = controller.configure_request([key])

    assert request.read_only is True
    assert request.intro_text.endswith(
        "Parameters are read-only while a selected row's magres job is running; "
        "cancel it to edit them."
    )


def test_accepting_a_completed_row_unchanged_asks_nothing_and_stores_nothing(
    tmp_path: Path, configure_with, replace_questions
) -> None:
    persisted: list[str] = []
    document, controller, _view, key, _job, result, directory = _completed_row(
        tmp_path, persisted=persisted
    )
    asked, _answer = replace_questions
    files = _files(directory)
    persisted.clear()
    configure_with({})

    controller.configure_sources([key])

    assert asked == []
    assert persisted == []
    assert workflow_row_configuration(controller.active_definition(), key) == ({}, (), {})
    assert controller.build_states()[key].status == "completed"
    assert result.id in document.results
    assert _files(directory) == files


def _real_dialog(monkeypatch: pytest.MonkeyPatch, changes: dict[str, object]) -> None:
    """Accept the real Configure dialog, with ``changes`` made over what it opened with."""

    import mufinder.app.workflow_controllers.hyperfine_coupling as module
    from mufinder.app.workflow_dialogs import HyperfineCouplingConfigDialog

    class _Accepted(HyperfineCouplingConfigDialog):
        _accepted = False

        def exec(self):
            self._accepted = True
            return 1

        def collect_values(self):
            values = dict(super().collect_values())
            return {**values, **changes} if self._accepted else values

    monkeypatch.setattr(module, "HyperfineCouplingConfigDialog", _Accepted)


def test_the_real_dialog_accepted_unchanged_leaves_a_completed_row_as_it_was(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, replace_questions
) -> None:
    """Defaults the dialog fills in for keywords the run never had are not a change."""

    document, controller, _view, key, _job, result, directory = _completed_row(tmp_path)
    asked, _answer = replace_questions
    files = _files(directory)
    _real_dialog(monkeypatch, {})

    controller.configure_sources([key])

    assert asked == []
    assert workflow_row_configuration(controller.active_definition(), key) == ({}, (), {})
    assert controller.build_states()[key].status == "completed"
    assert result.id in document.results
    assert _files(directory) == files


def test_the_real_dialog_stores_only_the_change_on_a_completed_row(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, replace_questions
) -> None:
    _document, controller, _view, key, _job, _result, _directory = _completed_row(tmp_path)
    asked, _answer = replace_questions
    _real_dialog(monkeypatch, _LOOSER_TOLERANCE)

    controller.configure_sources([key])

    assert len(asked) == 1
    params, _advanced, _extras = workflow_row_configuration(controller.active_definition(), key)
    assert set(params) == {"elec_energy_tol"}
    assert controller.build_states()[key].status == "edited"


def test_changing_a_completed_row_asks_first_and_cancel_keeps_everything(
    tmp_path: Path, configure_with, replace_questions
) -> None:
    document, controller, _view, key, _job, result, directory = _completed_row(tmp_path)
    asked, answer = replace_questions
    answer[0] = False
    files = _files(directory)
    configure_with(_LOOSER_TOLERANCE)

    controller.configure_sources([key])

    assert asked == [
        {
            "title": "Change parameters",
            "text": "Change the parameters of 'siteA, positive muon'? Running the row again "
            "replaces its hyperfine result.",
            "detail": _REPLACE_DETAIL,
            "accept": "Change parameters",
            "reject": "Cancel",
        }
    ]
    assert workflow_row_configuration(controller.active_definition(), key) == ({}, (), {})
    assert controller.build_states()[key].status == "completed"
    assert result.id in document.results
    assert _files(directory) == files


def test_a_confirmed_change_keeps_the_result_until_the_row_runs_again(
    tmp_path: Path, configure_with, replace_questions
) -> None:
    document, controller, view, key, _job, result, directory = _completed_row(tmp_path)
    asked, _answer = replace_questions
    files = _files(directory)
    configure_with(_LOOSER_TOLERANCE)

    controller.configure_sources([key])

    assert len(asked) == 1
    assert controller.build_states()[key].status == "edited"
    (source,) = view.sources[-1]
    assert source.status == "edited"
    # The row keeps its inline result until it runs again.
    assert source.result_id == str(result.id)
    assert source.isotropic == "12.50"
    request = controller.configure_request([key])
    assert request.read_only is False
    assert request.row_values[0]["elec_energy_tol"] == ValueWithUnit(1e-8, "eV")
    assert _files(directory) == files

    # Changing an edited row again asks nothing more; setting it back makes it completed.
    configure_with({"elec_energy_tol": ValueWithUnit(1e-7, "eV")})
    controller.configure_sources([key])
    assert controller.build_states()[key].status == "edited"
    configure_with({"elec_energy_tol": ValueWithUnit(1e-9, "eV")})
    controller.configure_sources([key])
    assert len(asked) == 1
    assert controller.build_states()[key].status == "completed"
    assert result.id in document.results


def test_an_edited_row_survives_a_save_and_reopen(
    tmp_path: Path, configure_with, replace_questions
) -> None:
    document, controller, _view, key, _job, result, _directory = _completed_row(tmp_path)
    configure_with(_LOOSER_TOLERANCE)
    controller.configure_sources([key])
    service = ProjectService()
    service.save_project(document)

    loaded = service.load_project(document.project_root)
    output_root = document.project_root / "files" / "hyperfine_coupling"
    relaxation_dir = tmp_path / "relax"
    relaxation_ids = {relaxation_job_id(loaded, site) for site in loaded.sites.values()}
    reopened = HyperfineCouplingController(
        make_context(
            document=loaded,
            project_service=service,
            definition_output_directory=lambda _definition: output_root,
            job_output_directory=lambda job: (
                relaxation_dir if job.id in relaxation_ids else output_root / job.label
            ),
        ),
        _deps(),
        _FakeView(),  # type: ignore[arg-type]
    )

    assert reopened.build_states()[key].status == "edited"
    assert result.id in loaded.results


def _two_host_page(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A Hyperfine Coupling page with siteA on 'Host A' (active) and siteB on 'Host B'."""

    from mufinder.app.muon_sites_dialog import SiteChoice

    infos: list[tuple[str, str]] = []
    local = RecordingBackend()
    document, controller, _view, key_a, _output_root = _setup(
        tmp_path, infos=infos, local_backend=local
    )
    host_a, host_b = (
        host_structure(label=label, species=("Fe",), positions=([0.0, 0.0, 0.0],))
        for label in ("Host A", "Host B")
    )
    document.structures[host_a.id] = host_a
    document.structures[host_b.id] = host_b
    document.project.host_structure_id = host_a.id
    site_b = add_relaxed_muon_site(document, label="siteB", species=("Fe", "Fe", "H:mu"))
    key_b = str(site_b.id)
    for key, host in ((key_a, host_a), (key_b, host_b)):
        controller.candidate_by_key(key).structure.parent_structure_id = host.id
        document.sites[UUID(key)].source_structure_id = host.id
    switches: list[object] = []
    controller._deps = _deps(
        handle_structure_host_mismatch=lambda mismatch: switches.append(mismatch) or False,
        handle_site_host_mismatch=lambda mismatch: switches.append(mismatch) or False,
    )
    _answer_catalogue(monkeypatch, SiteChoice((key_a, key_b)))
    controller.add_sites()
    return document, controller, key_a, key_b, infos, local, switches


def test_a_run_over_sites_on_two_hosts_is_refused_with_why(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mufinder.app.workflow_controllers.relaxed_site_sources import MIXED_HOSTS_TITLE

    document, controller, key_a, key_b, infos, local, switches = _two_host_page(
        tmp_path, monkeypatch
    )
    jobs_before = set(document.jobs)

    controller.submit([key_a, key_b], target="local")

    assert infos == [
        (
            MIXED_HOSTS_TITLE,
            "These sites belong to 2 host structures, 'Host A' and 'Host B', so they "
            "cannot run together. Run each host's sites separately.",
        )
    ]
    assert switches == []  # no host switch is offered
    assert local.calls == []
    assert controller.planned_jobs() == ()
    assert set(document.jobs) == jobs_before
    assert document.project.host_structure_id != UUID(key_b)


def test_a_completed_row_on_another_host_does_not_stop_a_run_of_the_rest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    document, controller, key_a, key_b, infos, _local, switches = _two_host_page(
        tmp_path, monkeypatch
    )
    jobs_before = set(document.jobs)
    controller.materialize([key_b])
    (job_b,) = [document.jobs[job_id] for job_id in set(document.jobs) - jobs_before]
    job_b.status = JobStatus.COMPLETED
    assert controller.build_states()[key_b].status == "completed"

    # Run with nothing selected: siteB's completed row does not run, so its host is not checked.
    controller.submit([key_a, key_b], target="local")

    assert infos == []
    assert switches == []


def test_a_run_over_another_hosts_sites_offers_the_switch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _document, controller, _key_a, key_b, infos, local, switches = _two_host_page(
        tmp_path, monkeypatch
    )

    controller.submit([key_b], target="local")

    assert len(switches) == 1  # the switch prompt, declined here
    assert infos == []
    assert local.calls == []


def test_a_run_over_the_active_hosts_sites_asks_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _document, controller, key_a, _key_b, infos, local, switches = _two_host_page(
        tmp_path, monkeypatch
    )

    controller.submit([key_a], target="local")

    assert switches == []
    assert infos == []
    assert len(local.calls) == 1


def test_running_only_an_unchanged_completed_row_says_how_to_run_it_again(
    tmp_path: Path,
) -> None:
    infos: list[tuple[str, str]] = []
    local = RecordingBackend()
    document, controller, _view, key, job, result, _directory = _completed_row(
        tmp_path, infos=infos, local_backend=local
    )

    controller.submit([key], target="local")

    assert infos == [
        (
            "Nothing to run",
            "'siteA, positive muon' has completed. To run it again, change one of its "
            "parameters with 'Configure…' first; running it then replaces its hyperfine result.",
        )
    ]
    assert local.calls == []
    assert job.status == JobStatus.COMPLETED
    assert result.id in document.results


def test_an_edited_rows_job_starts_again_and_a_cancelled_submission_changes_nothing(
    tmp_path: Path, configure_with, replace_questions
) -> None:
    """The edited row's completed job goes to the run-again plan; a cancel changes nothing.

    The accepted submission, with the real jobs controller, is covered in
    ``tests/app/main_window/test_hyperfine_actions.py``.
    """

    local = RecordingBackend(accept=False)
    document, controller, _view, key, job, result, directory = _completed_row(
        tmp_path, local_backend=local
    )
    configure_with(_LOOSER_TOLERANCE)
    controller.configure_sources([key])
    files = _files(directory)

    controller.submit([key], target="local")

    ((submitted, kwargs),) = local.calls
    assert submitted == [job]
    assert job.id in kwargs["run_again"].job_ids
    assert job.status == JobStatus.COMPLETED
    assert result.id in document.results
    assert _files(directory) == files
    assert controller.build_states()[key].status == "edited"


def test_configure_dialog_tells_a_site_s_two_charge_states_apart(tmp_path: Path) -> None:
    from tests.support.muon_sites import MUONIUM_RELAXATION_CALC_TYPE

    document, controller, _view, key, _output_root = _setup(tmp_path)
    muonium = add_relaxed_muon_site(
        document,
        label="siteA",
        charge_calc_type=MUONIUM_RELAXATION_CALC_TYPE,
        species=("Fe", "Fe", "H:mu"),
    )

    request = controller.configure_request([key, str(muonium.id)])

    assert request is not None
    assert request.intro_text.startswith(
        "Included sources: 'siteA' (positive muon), 'siteA' (muonium)\n"
    )


def test_configure_dialog_names_a_blank_source_by_its_visible_table_place(
    tmp_path: Path, configure_with, replace_questions
) -> None:
    infos: list[tuple[str, str]] = []
    document, controller, view, key, _output_root = _setup(tmp_path, infos=infos)
    # Only the blank site has a job, so the page lists it alone at visible row 1,
    # even though it sits second in candidates().
    blank = add_relaxed_muon_site(
        document, label="", species=("Fe", "Fe", "H:mu"), total_energy=-99.0
    )
    blank_key = str(blank.id)
    (job,) = controller.materialize([blank_key])
    job.status = JobStatus.COMPLETED
    candidate = controller.candidate_by_key(blank_key)
    assert candidate is not None
    candidate.site.label = ""
    candidate.job.label = ""
    candidate.structure.label = ""
    controller.refresh_view()

    visible_keys = [row.key for row in view.sources[-1]]
    assert visible_keys == [blank_key]

    request = controller.configure_request([blank_key])

    assert request is not None
    assert request.intro_text.startswith("Included sources: row 1 (positive muon)\n")
    assert controller.site_title(blank_key) == "row 1, positive muon"

    # Public entry point: running an unchanged completed blank row names row 1, never its UUID.
    assert controller.nothing_to_run([blank_key]) is True
    assert len(infos) == 1
    assert infos[0][0] == "Nothing to run"
    assert infos[0][1].startswith("Row 1 (positive muon) has completed.")
    assert blank_key not in infos[0][1]

    # Public entry point: changing parameters on a completed blank row names row 1.
    asked, answer = replace_questions
    answer[0] = False
    configure_with(_LOOSER_TOLERANCE)
    controller.configure_sources([blank_key])
    assert [question["text"] for question in asked] == [
        "Change the parameters of row 1 (positive muon)? Running the row again replaces its "
        "hyperfine result."
    ]

    # An unlisted blank source does not invent a table row number in site_title().
    unlisted = add_relaxed_muon_site(document, label="", species=("Fe", "Fe", "H:mu"))
    unlisted_candidate = controller.candidate_by_key(str(unlisted.id))
    assert unlisted_candidate is not None
    unlisted_candidate.site.label = ""
    unlisted_candidate.job.label = ""
    unlisted_candidate.structure.label = ""
    assert controller.site_title(str(unlisted.id)) == ""

    # Adding 'siteA' to the page puts both rows in the table; the blank site's
    # dialog name matches its new visible row number.
    choose_page_sites(controller, [key])
    visible_keys = [row.key for row in view.sources[-1]]
    blank_place = visible_keys.index(blank_key) + 1
    both = controller.configure_request([key, blank_key])
    assert both is not None
    assert both.intro_text.startswith(
        f"Included sources: 'siteA' (positive muon), row {blank_place} (positive muon)\n"
    )


def test_configure_dialog_for_many_sources_lists_them_all_in_its_tooltip(
    tmp_path: Path, qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    document, controller, _view, key, _output_root = _setup(tmp_path)
    others = [
        add_relaxed_muon_site(document, label=label, species=("Fe", "Fe", "H:mu"))
        for label in ("siteB", "siteC", "siteD")
    ]

    request = controller.configure_request([key, *(str(site.id) for site in others)])
    opened = record_parameter_dialog_intros(monkeypatch)
    controller.run_configure_dialog(request)

    every = ", ".join(f"'site{letter}' (positive muon)" for letter in "ABCD")
    assert request.intro_text.startswith(
        "Included sources: 'siteA' (positive muon), 'siteB' (positive muon), "
        "'siteC' (positive muon) and\u00a01\u00a0more\n"
    )
    assert request.intro_full_text.startswith(f"Included sources: {every}\n")
    assert opened[0].tooltip == request.intro_full_text
    assert opened[0].accessible_name == request.intro_full_text


# --- choosing and removing sites ---------------------------------------------------------


def _answer_catalogue(monkeypatch: pytest.MonkeyPatch, choice) -> list[object]:
    """Answer the Site catalogue's select mode with ``choice``; return each request."""

    from mufinder.app import muon_sites_dialog

    requests: list[object] = []

    def _choose(_document, request, **_kwargs):
        requests.append(request)
        return choice

    monkeypatch.setattr(muon_sites_dialog, "choose_sites", _choose)
    return requests


def test_a_page_lists_no_site_until_one_is_added(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mufinder.app.muon_sites_dialog import SiteChoice
    from mufinder.services.source_candidates import selected_source_keys

    persisted: list[str] = []
    statuses: list[str] = []
    document, controller, view, key, _output_root = _setup(
        tmp_path, persisted=persisted, statuses=statuses
    )
    records_before = len(document.provenance)
    controller.refresh_view()
    assert view.sources[-1] == []

    # Cancel changes nothing.
    requests = _answer_catalogue(monkeypatch, SiteChoice())
    controller.add_sites()
    (request,) = requests
    assert request.prompt == "Select sites for hyperfine coupling"
    assert request.on_page == frozenset()
    assert controller.active_definition() is None
    assert persisted == []

    _answer_catalogue(monkeypatch, SiteChoice((key,)))
    controller.add_sites()

    (row,) = view.sources[-1]
    assert (row.key, row.label, row.status, row.removable, row.stale) == (
        key,
        "siteA",
        "ready",
        True,
        False,
    )
    assert selected_source_keys(controller.active_definition()) == [key]
    assert statuses[-1] == "Added 1 site to Hyperfine Coupling"
    assert persisted == ["Sites were added to Hyperfine Coupling, but autosave failed."]
    # The "Configured" Journal record waits for the first accepted run.
    assert len(document.provenance) == records_before

    # A site the page lists is offered as already on it.
    requests = _answer_catalogue(monkeypatch, SiteChoice())
    controller.add_sites()
    assert requests[0].on_page == frozenset({key})


def test_go_to_muon_sites_from_the_empty_catalogue_opens_that_page(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mufinder.app.muon_sites_dialog import SiteChoice

    document, controller, view, _key, _output_root = _setup(tmp_path)
    shown: list[str] = []
    controller._deps = _deps(show_page=shown.append)
    _answer_catalogue(monkeypatch, SiteChoice(requested_route="muon_sites"))

    controller.add_sites()

    assert shown == ["muon_sites"]
    assert controller.active_definition() is None


def test_every_listed_hyperfine_row_is_removable_and_remove_keys_removes_both(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dataclasses import replace

    from mufinder.app.muon_sites_dialog import SiteChoice
    from mufinder.services.source_candidates import selected_source_keys

    statuses: list[str] = []
    document, controller, view, key, output_root = _setup(tmp_path, statuses=statuses)
    controller._context = replace(
        controller._context,
        prompt_job_file_disposition=lambda **_k: "delete",
    )
    other = add_relaxed_muon_site(document, label="siteB", species=("Fe", "Fe", "H:mu"))
    other_key = str(other.id)
    _answer_catalogue(monkeypatch, SiteChoice((key, other_key)))
    controller.add_sites()
    (job,) = controller.materialize([key])
    job.status = JobStatus.COMPLETED
    run = CalculationRun(job_id=job.id, status=JobStatus.COMPLETED)
    result = Result(
        calculation_run_id=run.id,
        result_type=HYPERFINE_CALC_TYPE,
        data={"source_site_id": key, "charge_state": "positive_muon", "isotropic_mhz": -100.0},
    )
    run.result_id = result.id
    document.runs[run.id] = run
    document.results[result.id] = result
    controller.refresh_view()
    assert [(row.key, row.removable) for row in view.sources[-1]] == [
        (key, True),
        (other_key, True),
    ]
    job_dir = output_root / job.label
    assert job_dir.is_dir()

    controller.remove_keys([key, other_key])

    assert view.sources[-1] == []
    assert job.id not in document.jobs
    assert result.id not in document.results
    assert not job_dir.exists()
    definition = controller.active_definition()
    assert selected_source_keys(definition) == []
    assert definition.parameters["configuration"]["sources"] == []
    assert definition.parameters["job_ids_by_label"] == {}
    # Relaxed sites remain in the project's sites / Site catalogue.
    assert UUID(key) in document.sites and other.id in document.sites


def test_remove_keys_cancels_active_magres_job_and_keeps_row_when_file_question_cancelled(
    tmp_path: Path,
) -> None:
    from dataclasses import replace

    cancelled: list[list] = []
    document, controller, view, key, output_root = _setup(tmp_path)
    (job,) = controller.materialize([key])
    job.status = JobStatus.ACTIVE
    job_dir = output_root / job.label
    assert job_dir.is_dir()

    # Cancelling the file disposition prompt leaves job, files and row untouched.
    controller._context = replace(
        controller._context,
        prompt_job_file_disposition=lambda **_k: None,
        cancel_jobs=lambda jobs: cancelled.append(list(jobs)),
    )
    controller.remove_keys([key])
    assert cancelled == []
    assert job.id in document.jobs
    assert job_dir.is_dir()

    # Choosing delete cancels the active job, removes its folder and drops the row.
    def _cancel(jobs, **_kw) -> None:
        cancelled.append(list(jobs))
        for item in jobs:
            item.status = JobStatus.ENDED

    controller._context = replace(
        controller._context,
        prompt_job_file_disposition=lambda **_k: "delete",
        cancel_jobs=_cancel,
    )
    controller.remove_keys([key])
    assert [[j.id for j in batch] for batch in cancelled] == [[job.id]]
    assert job.id not in document.jobs
    assert not job_dir.exists()
    assert view.sources[-1] == []


def test_orphaned_completed_result_stays_visible_read_only_and_removable(
    tmp_path: Path,
) -> None:
    from dataclasses import replace

    document, controller, view, key, output_root = _setup(tmp_path)
    controller._context = replace(
        controller._context,
        prompt_job_file_disposition=lambda **_k: "delete",
    )
    (job,) = controller.materialize([key])
    job.status = JobStatus.COMPLETED
    run = CalculationRun(job_id=job.id, status=JobStatus.COMPLETED)
    result = Result(
        calculation_run_id=run.id,
        result_type=HYPERFINE_CALC_TYPE,
        data={
            "source_site_id": key,
            "charge_state": "positive_muon",
            "isotropic_mhz": -324.21,
            "contact_field_T": -1.1946,
            "dipolar_principal_mhz": [-137.61, 68.80, 68.81],
            "contact_shell": None,
        },
    )
    run.result_id = result.id
    document.runs[run.id] = run
    document.results[result.id] = result
    # Make the source relaxation no longer eligible (reset to DEFINED).
    document.jobs[relaxation_job_id(document, document.sites[UUID(key)])].status = JobStatus.DEFINED

    controller.refresh_view()
    (orphan,) = view.sources[-1]
    assert orphan.read_only is True
    assert orphan.removable is True
    assert orphan.status == "completed"
    assert orphan.isotropic == "-324.21"
    assert orphan.result_id == str(result.id)
    assert orphan.warnings == (NO_MULLIKEN_SPINS_WARNING,)
    assert any("No eligible site" in note for note in orphan.notes)

    job_dir = output_root / job.label
    assert job_dir.is_dir()
    controller.remove_keys([orphan.key])
    assert view.sources[-1] == []
    assert job.id not in document.jobs
    assert result.id not in document.results
    assert not job_dir.exists()


def test_standalone_orphaned_result_without_job_is_removable(tmp_path: Path) -> None:
    document, controller, view, _key, _output_root = _setup(tmp_path)
    result = add_hyperfine_handoff_result(document, "00000000-0000-0000-0000-000000000009")

    controller.refresh_view()
    (orphan,) = view.sources[-1]
    assert orphan.read_only is True
    assert orphan.has_job is False
    assert orphan.result_id == str(result.id)
    assert orphan.handoff_reason == ""
    assert controller.submitted_job_count([orphan.key]) == 0

    controller.remove_keys([orphan.key])
    assert view.sources[-1] == []
    assert result.id not in document.results


def _refuse_output_folder(
    folder: Path, outside: Path, folder_symlink_error: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise the controller's handling of a refused folder even without link privileges."""

    if folder_symlink_error:
        is_link = Path.is_symlink
        monkeypatch.setattr(Path, "is_symlink", lambda path: path == folder or is_link(path))
    else:
        folder.rename(outside)
        folder.symlink_to(outside, target_is_directory=True)


def test_refused_older_job_cleanup_preserves_older_job_and_result_when_removing_both_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, folder_symlink_error: str | None
) -> None:
    from dataclasses import replace
    from datetime import timedelta

    from mufinder.app.muon_sites_dialog import SiteChoice
    from mufinder.domain.models import utc_now
    from mufinder.services.hyperfine_results import hyperfine_result_row_key

    document, controller, view, key, output_root = _setup(tmp_path)
    controller._context = replace(
        controller._context,
        prompt_job_file_disposition=lambda **_k: "delete",
    )
    # First definition: completed magres job whose folder is a symlink (cleanup refuses it).
    (old_job,) = controller.materialize([key])
    old_def = controller.active_definition()
    assert old_def is not None
    old_def.created_at = utc_now() - timedelta(minutes=10)
    old_job.status = JobStatus.COMPLETED
    old_run = CalculationRun(job_id=old_job.id, status=JobStatus.COMPLETED)
    old_result = Result(
        calculation_run_id=old_run.id,
        result_type=HYPERFINE_CALC_TYPE,
        data={"source_site_id": key, "charge_state": "positive_muon", "isotropic_mhz": -110.0},
    )
    old_run.result_id = old_result.id
    document.runs[old_run.id] = old_run
    document.results[old_result.id] = old_result

    _refuse_output_folder(
        output_root / old_job.label, tmp_path / "external_dir", folder_symlink_error, monkeypatch
    )

    # Newer active definition that also lists the same site as an unsubmitted ready row.
    active_def = controller.register_definition(
        document,
        input_structure_ids=[controller.candidate_by_key(key).structure.id],
        input_site_ids=[UUID(key)],
        parameters={
            "sources": [],
            "selected_sources": [key],
            **controller.new_definition_parameters(),
        },
        output_directory=output_root,
    )
    active_def.created_at = utc_now()
    _answer_catalogue(monkeypatch, SiteChoice((key,)))

    controller.refresh_view()
    old_row_key = hyperfine_result_row_key(old_result.id)
    assert [row.key for row in view.sources[-1]] == [key, old_row_key]
    assert controller.jobs_for_keys([key]) == []
    assert controller.jobs_for_keys([old_row_key]) == [old_job]

    # Select and remove both rows: the active row drops, while the refused older job & result stay.
    controller.remove_keys([key, old_row_key])

    assert old_job.id in document.jobs
    assert old_result.id in document.results
    assert old_def.parameters["job_ids_by_label"].get(key) == str(old_job.id)
    assert [row.key for row in view.sources[-1]] == [old_row_key]


def test_historical_read_only_result_uses_result_key_and_is_excluded_from_submission(
    tmp_path: Path,
) -> None:
    from datetime import timedelta

    from mufinder.domain.models import utc_now
    from mufinder.services.hyperfine_results import hyperfine_result_row_key
    from mufinder.services.source_candidates import serialize_quantum_sources

    document, controller, view, key, output_root = _setup(tmp_path)
    other = add_relaxed_muon_site(document, label="siteB", species=("Fe", "Fe", "H:mu"))
    other_key = str(other.id)

    # Older definition has a completed result for eligible site `key`.
    (old_job,) = controller.materialize([key])
    old_def = controller.active_definition()
    assert old_def is not None
    old_def.created_at = utc_now() - timedelta(minutes=10)
    old_job.status = JobStatus.COMPLETED
    old_run = CalculationRun(job_id=old_job.id, status=JobStatus.COMPLETED)
    old_result = Result(
        calculation_run_id=old_run.id,
        result_type=HYPERFINE_CALC_TYPE,
        data={"source_site_id": key, "charge_state": "positive_muon", "isotropic_mhz": -95.0},
    )
    old_run.result_id = old_result.id
    document.runs[old_run.id] = old_run
    document.results[old_result.id] = old_result

    # Active definition lists only `other_key` (ready), NOT `key`.
    other_candidate = controller.candidate_by_key(other_key)
    assert other_candidate is not None
    active_def = controller.register_definition(
        document,
        input_structure_ids=[other_candidate.structure.id],
        input_site_ids=[other.id],
        parameters={
            "sources": serialize_quantum_sources(document, [other_key]),
            "selected_sources": [other_key],
            **controller.new_definition_parameters(),
        },
        output_directory=output_root,
    )
    active_def.created_at = utc_now()

    controller.refresh_view()
    old_row_key = hyperfine_result_row_key(old_result.id)
    assert [(row.key, row.read_only) for row in view.sources[-1]] == [
        (other_key, False),
        (old_row_key, True),
    ]

    # Submitting both the ready row and the historical read-only row submits ONLY the ready row.
    described = controller.describe_rows([other_key, old_row_key])
    assert described is not None
    _def, _root, rows = described
    assert [row_key for row_key, _spec, _existing in rows] == [other_key]
    materialized = controller.materialize([other_key, old_row_key])
    assert len(materialized) == 1
    assert active_def.parameters["job_ids_by_label"] == {other_key: str(materialized[0].id)}


def test_key_for_job_returns_result_row_key_for_historical_and_orphaned_jobs(
    tmp_path: Path,
) -> None:
    from datetime import timedelta

    from mufinder.domain.models import utc_now
    from mufinder.services.hyperfine_results import hyperfine_result_row_key

    document, controller, _view, key, output_root = _setup(tmp_path)
    other = add_relaxed_muon_site(document, label="siteB", species=("Fe", "Fe", "H:mu"))
    other_key = str(other.id)

    # Older definition completed job for `key`.
    (old_job,) = controller.materialize([key])
    old_def = controller.active_definition()
    assert old_def is not None
    old_def.created_at = utc_now() - timedelta(minutes=10)
    old_job.status = JobStatus.COMPLETED
    old_run = CalculationRun(job_id=old_job.id, status=JobStatus.COMPLETED)
    old_result = Result(
        calculation_run_id=old_run.id,
        result_type=HYPERFINE_CALC_TYPE,
        data={"source_site_id": key, "charge_state": "positive_muon", "isotropic_mhz": -90.0},
    )
    old_run.result_id = old_result.id
    document.runs[old_run.id] = old_run
    document.results[old_result.id] = old_result

    # Active definition completed job for `other_key`.
    other_candidate = controller.candidate_by_key(other_key)
    assert other_candidate is not None
    active_def = controller.register_definition(
        document,
        input_structure_ids=[other_candidate.structure.id],
        input_site_ids=[other.id],
        parameters={
            "sources": [],
            "selected_sources": [other_key],
            **controller.new_definition_parameters(),
        },
        output_directory=output_root,
    )
    active_def.created_at = utc_now()
    (active_job,) = controller.materialize([other_key])
    active_job.status = JobStatus.COMPLETED
    active_run = CalculationRun(job_id=active_job.id, status=JobStatus.COMPLETED)
    active_result = Result(
        calculation_run_id=active_run.id,
        result_type=HYPERFINE_CALC_TYPE,
        data={"source_site_id": other_key, "charge_state": "positive_muon", "isotropic_mhz": -80.0},
    )
    active_run.result_id = active_result.id
    document.runs[active_run.id] = active_run
    document.results[active_result.id] = active_result

    assert controller.key_for_job(old_job.id) == hyperfine_result_row_key(old_result.id)
    assert controller.key_for_job(active_job.id) == other_key

    # Once `other`'s source relaxation is no longer eligible, `active_job` also routes to `result:<id>`.
    document.jobs[relaxation_job_id(document, other)].status = JobStatus.DEFINED
    assert controller.key_for_job(active_job.id) == hyperfine_result_row_key(active_result.id)


def test_removing_last_use_orphaned_result_marks_leaves_catalogue_and_prunes_stale_site(
    tmp_path: Path,
) -> None:
    from dataclasses import replace

    from mufinder.services.stopping_sites import reconcile_stopping_sites, stopping_sites_by_key

    document, controller, view, key, _output_root = _setup(tmp_path)
    controller._context = replace(
        controller._context,
        prompt_job_file_disposition=lambda **_k: "delete",
    )
    reconcile_stopping_sites(document)
    record = stopping_sites_by_key(document)[key]
    record.name = "Preferred site"
    record.notes = "Keep these notes"

    (job,) = controller.materialize([key])
    job.status = JobStatus.COMPLETED
    run = CalculationRun(job_id=job.id, status=JobStatus.COMPLETED)
    result = Result(
        calculation_run_id=run.id,
        result_type=HYPERFINE_CALC_TYPE,
        data={"source_site_id": key, "charge_state": "positive_muon", "isotropic_mhz": -120.0},
    )
    run.result_id = result.id
    document.runs[run.id] = run
    document.results[result.id] = result

    # Restart source relaxation so the StoppingSite becomes stale and is kept only by Hyperfine.
    document.jobs[relaxation_job_id(document, document.sites[UUID(key)])].status = JobStatus.DEFINED
    reconcile_stopping_sites(document)
    assert key in stopping_sites_by_key(document)
    assert stopping_sites_by_key(document)[key].stale_reason

    controller.refresh_view()
    (orphan,) = view.sources[-1]
    assert orphan.read_only is True
    assert orphan.has_job is True
    assert orphan.label == "Preferred site"
    assert orphan.leaves_catalogue is True

    controller.remove_keys([orphan.key])
    assert view.sources[-1] == []
    assert job.id not in document.jobs
    assert result.id not in document.results
    assert key not in stopping_sites_by_key(document)


def test_removal_items_reuses_one_listing_for_bulk_removal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mufinder.app.muon_sites_dialog import SiteChoice

    document, controller, _view, key, _output_root = _setup(tmp_path)
    other = add_relaxed_muon_site(document, label="siteB", species=("Fe", "Fe", "H:mu"))
    third = add_relaxed_muon_site(document, label="siteC", species=("Fe", "Fe", "H:mu"))
    keys = [key, str(other.id), str(third.id)]
    _answer_catalogue(monkeypatch, SiteChoice(tuple(keys)))
    controller.add_sites()

    calls = 0
    real_candidates = controller.candidates

    def _counting_candidates():
        nonlocal calls
        calls += 1
        return real_candidates()

    monkeypatch.setattr(controller, "candidates", _counting_candidates)
    items = controller.removal_items(keys)
    assert [item.key for item in items] == keys
    assert calls == 1


def test_result_linked_only_via_run_result_id_owns_its_job_and_is_preserved_on_refused_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, folder_symlink_error: str | None
) -> None:
    from dataclasses import replace

    from mufinder.services.hyperfine_results import hyperfine_result_row_key

    document, controller, view, key, output_root = _setup(tmp_path)
    controller._context = replace(
        controller._context,
        prompt_job_file_disposition=lambda **_k: "delete",
    )
    (job,) = controller.materialize([key])
    job.status = JobStatus.COMPLETED
    result = Result(
        calculation_run_id=None,
        result_type=HYPERFINE_CALC_TYPE,
        data={"source_site_id": key, "charge_state": "positive_muon", "isotropic_mhz": -105.0},
    )
    run = CalculationRun(job_id=job.id, result_id=result.id, status=JobStatus.COMPLETED)
    document.runs[run.id] = run
    document.results[result.id] = result

    # Make the source relaxation ineligible so the completed result is shown as an orphan row,
    # and make file cleanup refuse removal.
    document.jobs[relaxation_job_id(document, document.sites[UUID(key)])].status = JobStatus.DEFINED
    _refuse_output_folder(
        output_root / job.label, tmp_path / "external_dir", folder_symlink_error, monkeypatch
    )

    controller.refresh_view()
    (orphan,) = view.sources[-1]
    assert orphan.key == hyperfine_result_row_key(result.id)
    assert orphan.has_job is True
    assert controller.jobs_for_keys([orphan.key]) == [job]
    assert controller.submitted_job_count([orphan.key]) == 1

    controller.remove_keys([orphan.key])
    assert job.id in document.jobs
    assert result.id in document.results
    assert [row.key for row in view.sources[-1]] == [orphan.key]


def test_removing_a_site_takes_its_inputs_off_the_definition(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mufinder.app.muon_sites_dialog import SiteChoice

    document, controller, _view, key, _output_root = _setup(tmp_path)
    other = add_relaxed_muon_site(document, label="siteB", species=("Fe", "Fe", "H:mu"))
    _answer_catalogue(monkeypatch, SiteChoice((key, str(other.id))))
    controller.add_sites()
    definition = controller.active_definition()
    assert set(definition.input_site_ids) == {UUID(key), other.id}

    controller.remove_sources([str(other.id)])

    # A Run checks these against the active host, so a removed site must not linger.
    assert definition.input_site_ids == [UUID(key)]
    assert definition.input_structure_ids == [controller.candidate_by_key(key).structure.id]


def test_a_stale_chosen_site_keeps_its_stored_entry_until_it_is_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mufinder.app.muon_sites_dialog import SiteChoice

    document, controller, _view, key, _output_root = _setup(tmp_path)
    other = add_relaxed_muon_site(document, label="siteB", species=("Fe", "Fe", "H:mu"))
    _answer_catalogue(monkeypatch, SiteChoice((key,)))
    controller.add_sites()
    document.jobs[relaxation_job_id(document, document.sites[UUID(key)])].status = JobStatus.DEFINED
    _answer_catalogue(monkeypatch, SiteChoice((str(other.id),)))
    controller.add_sites()
    definition = controller.active_definition()
    stored = definition.parameters["configuration"]["sources"]
    assert {entry["key"] for entry in stored} == {key, str(other.id)}

    controller.remove_sources([key])

    assert [entry["key"] for entry in definition.parameters["configuration"]["sources"]] == [
        str(other.id)
    ]
    assert definition.input_site_ids == [other.id]


def test_the_held_configured_record_describes_the_sites_at_the_first_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mufinder.app.muon_sites_dialog import SiteChoice

    document, controller, _view, key, _output_root = _setup(tmp_path)
    other = add_relaxed_muon_site(document, label="siteB", species=("Fe", "Fe", "H:mu"))
    _answer_catalogue(monkeypatch, SiteChoice((key, str(other.id))))
    controller.add_sites()
    controller.remove_sources([str(other.id)])
    records_before = len(document.provenance)

    controller.write_held_records()

    (record,) = document.provenance[records_before:]
    assert record.description == "Configured Hyperfine Coupling with 1 relaxed site"
    assert other.id not in record.input_entity_ids
    assert record.parameters["configuration"]["selected_sources"] == [key]


def test_sites_added_before_a_reopen_are_recorded_at_the_first_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mufinder.app.muon_sites_dialog import SiteChoice

    document, controller, _view, key, output_root = _setup(tmp_path)
    _answer_catalogue(monkeypatch, SiteChoice((key,)))
    controller.add_sites()
    service = ProjectService()
    service.save_project(document)
    # The session that held the record ends before the sites run.
    loaded = service.load_project(document.project_root)
    relaxation = loaded.jobs[relaxation_job_id(loaded, loaded.sites[UUID(key)])]
    view = _FakeView()
    reopened = HyperfineCouplingController(
        make_context(
            document=loaded,
            project_service=service,
            definition_output_directory=lambda _definition: output_root,
            job_output_directory=lambda job: (
                tmp_path / "relax" if job.id == relaxation.id else output_root / job.label
            ),
        ),
        _deps(),
        view,  # type: ignore[arg-type]
    )
    reopened.refresh_view()
    assert [row.key for row in view.sources[-1]] == [key]
    records_before = len(loaded.provenance)

    jobs = reopened.plan_jobs([key])
    accepted = reopened.accept_submission([key], None, jobs, (), lambda _jobs: ([], []))

    assert accepted is not None and len(accepted.jobs) == 1
    (record,) = [
        record
        for record in loaded.provenance[records_before:]
        if record.action.startswith("configure")
    ]
    assert record.description == "Configured Hyperfine Coupling with 1 relaxed site"
    assert record.output_entity_ids == [reopened.active_definition().id]


def test_an_existing_project_lists_exactly_its_rows_with_jobs(tmp_path: Path) -> None:
    from mufinder.services.source_candidates import SELECTED_SOURCES_KEY, serialize_quantum_sources

    document, controller, view, key, _output_root = _setup(tmp_path)
    other = add_relaxed_muon_site(document, label="siteB", species=("Fe", "Fe", "H:mu"))
    controller.materialize([key])
    # A project saved before sites were chosen: both sites stored, one run, no choice kept.
    config = controller.active_definition().parameters["configuration"]
    config["sources"] = serialize_quantum_sources(document, [key, str(other.id)])
    config.pop(SELECTED_SOURCES_KEY, None)
    service = ProjectService()
    service.save_project(document)
    loaded = service.load_project(document.project_root)
    controller._context = make_context(document=loaded, project_service=service)

    controller.refresh_view()

    assert [row.key for row in view.sources[-1]] == [key]


def test_a_chosen_site_that_goes_stale_before_it_runs_stays_greyed_and_removable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mufinder.app.muon_sites_dialog import SiteChoice
    from mufinder.services.stopping_sites import STALE_RELAXATION_REASON

    document, controller, view, key, _output_root = _setup(tmp_path)
    _answer_catalogue(monkeypatch, SiteChoice((key,)))
    controller.add_sites()
    # Its relaxation is reset, so the site is no longer a relaxed site to start from.
    document.jobs[relaxation_job_id(document, document.sites[UUID(key)])].status = JobStatus.DEFINED

    controller.refresh_view()

    (row,) = view.sources[-1]
    assert (row.label, row.status, row.stale, row.removable) == (
        "siteA",
        STALE_RELAXATION_REASON,
        True,
        True,
    )
    # It cannot run.
    assert controller.describe_rows([key]) is None

    controller.remove_sources([key])
    assert view.sources[-1] == []


def _stale_high_site(tmp_path: Path, variant: str):
    """A page with one site chosen, then made stale the way ``variant`` names."""

    from mufinder.services.stopping_sites import (
        reconcile_after_relaxation_change,
        reconcile_stopping_sites,
    )
    from tests.support.muon_sites import (
        ClusterSpec,
        clustered_workspace,
        store_workspaces,
        two_site_project,
    )

    document, controller, view, _key, _output_root = _setup(tmp_path)
    host = host_structure()
    ProjectService().add_structure(document, host)
    document.project.host_structure_id = host.id
    low_a, low_b, high, workspace = two_site_project(document, host)
    if variant == "regrouped":
        # Every relaxation is in the analysis, so regrouping leaves high's record nothing.
        workspace["job_ids"] = sorted(
            str(relaxation_job_id(document, site)) for site in (low_a, low_b, high)
        )
        store_workspaces(document, workspace)
    reconcile_stopping_sites(document)
    # low_b is in no grouping: its record is its relaxation's own.
    site = low_b if variant == "ungrouped relaxation started again" else high
    key = str(site.id)
    choose_page_sites(controller, [key])
    job = document.jobs[relaxation_job_id(document, site)]
    if variant == "regrouped":
        regrouped = clustered_workspace(host, [ClusterSpec(1, relaxation_job_id(document, low_a))])
        workspace["clustering"] = regrouped["clustering"]
        store_workspaces(document, workspace)
        reconcile_stopping_sites(document)
    elif variant in {"relaxation started again", "ungrouped relaxation started again"}:
        job.status = JobStatus.DEFINED
        reconcile_after_relaxation_change(document, [job])
    else:  # relaxation removed
        document.jobs.pop(job.id)
        reconcile_after_relaxation_change(document, [job])
    controller.refresh_view()
    return document, controller, view, key


def test_a_chosen_site_whose_relaxation_row_is_removed_reads_that_its_relaxation_went(
    tmp_path: Path,
) -> None:
    from mufinder.services.stopping_sites import STALE_RELAXATION_REASON
    from tests.support.muon_sites import remove_relaxation_jobs, two_site_project

    document, controller, view, _key, _output_root = _setup(tmp_path)
    host = host_structure()
    ProjectService().add_structure(document, host)
    document.project.host_structure_id = host.id
    low_a, _low_b, high, _workspace = two_site_project(document, host)
    choose_page_sites(controller, [str(high.id), str(low_a.id)])

    # Removing a member's row clears its analysis's grouping; the removed site's own
    # relaxation going is the reason it gives, not the cleared grouping.
    remove_relaxation_jobs(document, high)
    controller.refresh_view()

    rows = {row.key: row for row in view.sources[-1]}
    assert (rows[str(high.id)].stale, rows[str(high.id)].status) == (True, STALE_RELAXATION_REASON)
    # The other member, now a site of its own, is not stale.
    assert not rows[str(low_a.id)].stale


@pytest.mark.parametrize(
    ("variant", "leaves"),
    [
        ("regrouped", True),
        ("relaxation started again", False),
        ("relaxation removed", False),
        ("ungrouped relaxation started again", True),
    ],
)
def test_removing_a_stale_site_says_what_happens_to_it_and_that_happens(
    tmp_path: Path, variant: str, leaves: bool
) -> None:
    from mufinder.app.workflow_row_widget import STALE_REMOVAL_DETAIL_TEXT, removal_detail_text
    from mufinder.services.stopping_sites import stopping_sites_by_key

    document, controller, view, key = _stale_high_site(tmp_path, variant)
    (row,) = view.sources[-1]
    assert row.stale and row.removable
    detail = removal_detail_text([row])
    record = stopping_sites_by_key(document)[key]

    controller.remove_sources([key])

    assert view.sources[-1] == []
    if leaves:
        assert detail == (
            f"'{row.label}' leaves the Site catalogue with its name and notes: it is stale "
            "and no other page uses it."
        )
        assert record.id not in document.stopping_sites
    else:
        assert detail == STALE_REMOVAL_DETAIL_TEXT
        assert record.id in document.stopping_sites


def test_a_stale_site_another_page_uses_stays_when_one_page_removes_it(tmp_path: Path) -> None:
    from mufinder.app.workflow_row_widget import STALE_REMOVAL_DETAIL_TEXT, removal_detail_text
    from mufinder.domain.models import CalculationDefinition
    from mufinder.services.stopping_sites import stopping_sites_by_key

    document, controller, view, key = _stale_high_site(tmp_path, "regrouped")
    record = stopping_sites_by_key(document)[key]
    other = CalculationDefinition(
        workflow_stage=WorkflowStage.QUANTUM_CORRECTIONS,
        calc_type="quantum_definition",
        parameters={
            "configuration": {"sources": [{"key": key, "label": "high"}], "selected_sources": [key]}
        },
    )
    document.calculations[other.id] = other
    controller.refresh_view()
    (row,) = view.sources[-1]

    assert removal_detail_text([row]) == STALE_REMOVAL_DETAIL_TEXT
    controller.remove_sources([key])
    assert record.id in document.stopping_sites


# --- Magnetic Fields hand-off ------------------------------------------------------------


def _add_mf_row_for_relaxation(
    document,
    relaxation_id: str,
    *,
    label: str,
    contact_rcont: float | None = None,
    contact_coupling: float = 0.0,
    contact_coupling_unit: str = "angstrom^-3",
):
    from mufinder.domain.models import STOPPING_SITE_CLUSTER_ORIGIN, StoppingSite, Structure
    from mufinder.services.magnetic_field_rows import add_row_from_stopping_site

    if document.project.host_structure_id is None:
        host = Structure(
            label="Fe",
            lattice_vectors=[[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]],
            species=["Fe"],
            fractional_positions=[[0.0, 0.0, 0.0]],
        )
        document.structures[host.id] = host
        document.project.host_structure_id = host.id
    site = StoppingSite(
        name=label,
        host_structure_id=document.project.host_structure_id,
        origin_kind=STOPPING_SITE_CLUSTER_ORIGIN,
        representative_job_id=UUID(relaxation_id),
        fractional_position=[0.25, 0.25, 0.25],
    )
    document.stopping_sites[site.id] = site
    return add_row_from_stopping_site(
        document,
        site.id,
        label=label,
        contact_rcont=contact_rcont,
        contact_coupling=contact_coupling,
        contact_coupling_unit=contact_coupling_unit,
    )


def test_use_in_magnetic_fields_runs_callbacks_persists_and_reports_skipped_shells(
    tmp_path: Path,
) -> None:
    events: list[str] = []
    infos: list[tuple[str, str]] = []
    persisted: list[str] = []
    relaxation_id = "00000000-0000-0000-0000-000000000001"
    document, controller, _view, _key, _output_root = _setup(
        tmp_path,
        infos=infos,
        persisted=persisted,
        refresh_magnetic_field_view=lambda: events.append("refresh"),
    )
    result = add_hyperfine_handoff_result(document, relaxation_id)
    good_row = _add_mf_row_for_relaxation(document, relaxation_id, label="Main row")
    bad_row = _add_mf_row_for_relaxation(
        document, relaxation_id, label="Tiny radius", contact_rcont=0.5
    )

    controller.use_in_magnetic_fields(str(result.id))

    assert events == ["refresh"]
    assert persisted == [
        "The hyperfine coupling was handed to Magnetic Fields, but autosave failed."
    ]
    assert good_row.contact_coupling < 0
    assert bad_row.contact_coupling == 0.0
    assert len(infos) == 1
    title, message = infos[0]
    assert title == "Use in Magnetic Fields"
    assert message.startswith("Filled the hyperfine coupling of 1 Magnetic Fields row.")
    assert "\n\nSkipped:\nTiny radius:" in message


def test_use_in_magnetic_fields_is_a_no_op_while_shutting_down(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mufinder.app import workflow_table_utils

    events: list[str] = []
    infos: list[tuple[str, str]] = []
    persisted: list[str] = []
    prompts: list[tuple] = []
    relaxation_id = "00000000-0000-0000-0000-000000000004"
    document, controller, _view, _key, _output_root = _setup(
        tmp_path,
        infos=infos,
        persisted=persisted,
        refresh_magnetic_field_view=lambda: events.append("refresh"),
        shutting_down=lambda: True,
    )
    result = add_hyperfine_handoff_result(document, relaxation_id)
    row = _add_mf_row_for_relaxation(
        document,
        relaxation_id,
        label="Main row",
        contact_coupling=-0.5,
        contact_coupling_unit="T_per_muB",
    )
    monkeypatch.setattr(
        workflow_table_utils,
        "confirm_destructive",
        lambda *_args, **_kwargs: prompts.append((_args, _kwargs)) or True,
    )

    controller.use_in_magnetic_fields(str(result.id))

    assert events == []
    assert prompts == []
    assert infos == []
    assert persisted == []
    assert row.contact_coupling == -0.5
    assert row.contact_coupling_unit == "T_per_muB"


def test_use_in_magnetic_fields_reports_unavailable_result_without_refreshing(
    tmp_path: Path,
) -> None:
    events: list[str] = []
    infos: list[tuple[str, str]] = []
    persisted: list[str] = []
    document, controller, _view, _key, _output_root = _setup(
        tmp_path,
        infos=infos,
        persisted=persisted,
        refresh_magnetic_field_view=lambda: events.append("refresh"),
    )
    result = add_hyperfine_handoff_result(
        document, "00000000-0000-0000-0000-000000000002", with_shell=False
    )

    controller.use_in_magnetic_fields(str(result.id))

    assert events == []
    assert persisted == []
    assert infos == [("Use in Magnetic Fields", NO_MULLIKEN_SPINS_WARNING)]


def test_use_in_magnetic_fields_ignores_missing_result_and_guards_unexpected_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import mufinder.app.action_errors as action_errors
    import mufinder.app.workflow_controllers.hyperfine_coupling as module

    events: list[str] = []
    document, controller, _view, _key, _output_root = _setup(
        tmp_path,
        refresh_magnetic_field_view=lambda: events.append("refresh"),
    )

    controller.use_in_magnetic_fields("not-a-uuid")
    assert events == []

    result = add_hyperfine_handoff_result(document, "00000000-0000-0000-0000-000000000003")
    reported: list[tuple[str | None, BaseException]] = []
    monkeypatch.setattr(
        action_errors,
        "report_unexpected_action_error",
        lambda action, exc, **_kwargs: reported.append((action, exc)),
    )
    monkeypatch.setattr(
        module,
        "plan_magnetic_field_handoff",
        lambda _doc, _res: (_ for _ in ()).throw(RuntimeError("boom")),
    )

    controller.use_in_magnetic_fields(str(result.id))

    assert len(reported) == 1
    assert reported[0][0] == "using hyperfine coupling in Magnetic Fields"
    assert isinstance(reported[0][1], RuntimeError)
    assert str(reported[0][1]) == "boom"


def test_submit_bounds_overlong_imported_labels_including_muonium_and_collisions(
    long_tmp_path: Path,
) -> None:
    from dataclasses import replace

    from mufinder.domain.charge_states import MUONIUM_CHARGE_STATE
    from mufinder.workflow.naming import (
        MAX_JOB_NAME_LENGTH,
        compact_job_name,
        validate_job_folder_name,
    )
    from tests.support.muon_sites import add_second_charge_state_relaxation

    warnings: list[tuple[str, str]] = []
    local = RecordingBackend()
    document, controller, _view, first_key, output_root = _setup(
        long_tmp_path,
        local_backend=local,
    )
    controller._context = replace(
        controller._context,
        show_warning=lambda title, text: warnings.append((title, text)),
    )
    shared_prefix = "imported_" + "h" * 111  # 120 characters
    host = host_structure()
    document.structures[host.id] = host
    document.project.host_structure_id = host.id
    first_site = document.sites[UUID(first_key)]
    first_site.label = f"{shared_prefix}_alpha"

    second_site = add_relaxed_muon_site(
        document, label=f"{shared_prefix}_beta", species=("Fe", "Fe", "H:mu")
    )
    # Also relax the first site in muonium to exercise the charge-qualified key.
    _muonium_job, muonium_key = add_second_charge_state_relaxation(
        document,
        first_site,
        charge_state=MUONIUM_CHARGE_STATE,
        species=("Fe", "Fe", "H:mu"),
    )
    for structure in document.structures.values():
        if structure.id != host.id:
            structure.parent_structure_id = host.id
    for site in document.sites.values():
        site.source_structure_id = host.id

    controller.submit([first_key, str(second_site.id), muonium_key], target="local")

    assert warnings == []
    assert len(local.calls) == 1
    submitted_jobs, _kwargs = local.calls[0]
    assert len(submitted_jobs) == 3
    labels = [job.label for job in submitted_jobs]
    assert len(set(labels)) == 3
    for label in labels:
        assert len(label) <= MAX_JOB_NAME_LENGTH
        assert label.startswith("hyperfine_")
        validate_job_folder_name(label)
        assert (output_root / label / f"{label}.cell").is_file()
        assert (output_root / label / f"{label}.param").is_file()

    # A colliding folder/job on disk for an overlong seed also stays within 128 chars.
    third_site = add_relaxed_muon_site(
        document, label=f"{shared_prefix}_gamma", species=("Fe", "Fe", "H:mu")
    )
    for structure in document.structures.values():
        if structure.id != host.id:
            structure.parent_structure_id = host.id
    third_site.source_structure_id = host.id
    colliding_name = compact_job_name("hyperfine", third_site.label)
    (output_root / colliding_name).mkdir(parents=True, exist_ok=True)
    ProjectService().add_job(
        document,
        label=colliding_name,
        workflow_stage=WorkflowStage.HYPERFINE_COUPLING,
        calc_type=HYPERFINE_CALC_TYPE,
    )
    controller.submit([str(third_site.id)], target="local")
    assert warnings == []
    assert len(local.calls) == 2
    suffixed = local.calls[1][0][0].label
    assert suffixed != colliding_name
    assert suffixed.endswith("_2")
    assert len(suffixed) <= MAX_JOB_NAME_LENGTH
    validate_job_folder_name(suffixed)
    assert (output_root / suffixed / f"{suffixed}.cell").is_file()


def test_hyperfine_stays_strictly_relaxed_equilibrium_stopping_sites_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Quantum Corrections opts into transition states; Hyperfine Coupling must stay equilibrium-only."""

    from mufinder.app import muon_sites_dialog
    from mufinder.app.muon_sites_dialog import SiteChoice
    from mufinder.domain.charge_states import POSITIVE_MUON_CHARGE_STATE
    from mufinder.domain.models import SITE_KIND_TRANSITION_STATE, set_site_kind_for_charge
    from mufinder.services.stopping_sites import (
        create_transition_state_site,
        reconcile_stopping_sites,
    )

    document, controller, _view, eq_key, _output_root = _setup(tmp_path)
    host = host_structure()
    ProjectService().add_structure(document, host)
    document.project.host_structure_id = host.id
    for struct in document.structures.values():
        if struct.id != host.id:
            struct.parent_structure_id = host.id
    for site in document.sites.values():
        site.source_structure_id = host.id

    relaxed_ts = add_relaxed_muon_site(document, label="TS_relaxed", species=("Fe", "Fe", "H:mu"))
    relaxed_ts.source_structure_id = host.id
    set_site_kind_for_charge(relaxed_ts, POSITIVE_MUON_CHARGE_STATE, SITE_KIND_TRANSITION_STATE)
    unrelaxed_ts = create_transition_state_site(document, (0.5, 0.25, 0.25), label="TS_unrelaxed")
    reconcile_stopping_sites(document)

    # Unrelaxed transition states never enter Hyperfine's candidates.
    candidate_keys = {cand.key for cand in controller.candidates()}
    assert eq_key in candidate_keys
    assert unrelaxed_ts.source_key not in candidate_keys

    # Add sites… opens the Site catalogue restricted strictly to relaxed equilibrium stopping sites.
    captured_requests = []
    monkeypatch.setattr(
        muon_sites_dialog,
        "choose_sites",
        lambda _doc, request, **_kwargs: (captured_requests.append(request), SiteChoice(()))[1],
    )
    controller.add_sites()
    assert len(captured_requests) == 1
    assert captured_requests[0].accepted_kinds == "stopping_sites"
    assert captured_requests[0].allow_unrelaxed is False


def test_answering_rows_once_reads_hyperfine_listed_rows_and_results_once_per_block(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Inside answering_rows_once, Hyperfine key_for_job reads listed rows and results once."""

    from mufinder.services.source_candidates import result_row_key
    from tests.support.jobs import set_job_state

    document, controller, _view, first_key, _output_root = _setup(tmp_path)
    second_site = add_relaxed_muon_site(document, label="Site 2", species=("Fe", "Fe", "H:mu"))
    third_site = add_relaxed_muon_site(document, label="Site 3", species=("Fe", "Fe", "H:mu"))
    keys = [first_key, str(second_site.id), str(third_site.id)]
    listed_jobs = controller.materialize(keys)
    for job in listed_jobs:
        set_job_state(job, "failed")

    # Add a completed orphan hyperfine result not bound to any listed row.
    orphan_job = ProjectService().add_job(
        document,
        label="hyperfine_orphan",
        workflow_stage=WorkflowStage.HYPERFINE_COUPLING,
        calc_type=HYPERFINE_CALC_TYPE,
    )
    orphan_job.status = JobStatus.COMPLETED
    orphan_run = CalculationRun(job_id=orphan_job.id, status=JobStatus.COMPLETED)
    document.runs[orphan_run.id] = orphan_run
    orphan_result = Result(
        calculation_run_id=orphan_run.id,
        result_type=HYPERFINE_CALC_TYPE,
        data={"isotropic_MHz": 12.3},
    )
    document.results[orphan_result.id] = orphan_result
    orphan_run.result_id = orphan_result.id

    counts = {"listed_rows": 0, "candidates": 0, "newest_results": 0}
    orig_listed = controller.listed_rows
    orig_candidates = controller.candidates
    orig_newest = controller.newest_results

    def counted_listed(*args, **kwargs):
        counts["listed_rows"] += 1
        return orig_listed(*args, **kwargs)

    def counted_candidates(*args, **kwargs):
        counts["candidates"] += 1
        return orig_candidates(*args, **kwargs)

    def counted_newest(*args, **kwargs):
        counts["newest_results"] += 1
        return orig_newest(*args, **kwargs)

    monkeypatch.setattr(controller, "listed_rows", counted_listed)
    monkeypatch.setattr(controller, "candidates", counted_candidates)
    monkeypatch.setattr(controller, "newest_results", counted_newest)

    with controller.answering_rows_once():
        for _pass in range(2):
            assert [controller.key_for_job(job.id) for job in listed_jobs] == keys
            assert controller.key_for_job(orphan_job.id) == result_row_key(orphan_result.id)

    assert counts == {"listed_rows": 1, "candidates": 1, "newest_results": 1}

    # Outside the block the index is dropped so subsequent lookups read fresh state.
    assert controller.key_for_job(listed_jobs[0].id) == keys[0]
    assert counts["listed_rows"] == 2
