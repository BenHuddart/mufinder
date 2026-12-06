"""Tests for :class:`EnergyBarriersController`.

Covers the lazily created view, the ``.ts`` result payload, source-key
materialization, ``NUM_FARMS`` rendering and ``validate_artifacts``.
"""

from __future__ import annotations

import dataclasses

from datetime import timedelta
from functools import partial
from pathlib import Path
from uuid import UUID

import numpy as np
import pytest
from PySide6.QtWidgets import QDialog

from mufinder.app.workflow_dialogs import (
    NudgedElasticBandConfigDialog,
    run_source_configure_dialog,
)
from mufinder.app.workflow_parameters import mixed_parameter_names
from mufinder.castep_io.types import ValueWithUnit

from mufinder.services.muon_sites_summary import ENERGY_BARRIERS_SCOPE, set_show_every_relaxed_site
from mufinder.castep_io.output_parser import CastepResult
from mufinder.domain.enums import JobActivity, JobStatus, WorkflowStage
from mufinder.domain.models import CalculationDefinition as _CalculationDefinition
from mufinder.domain.models import CalculationRun
from mufinder.services.job_artifacts import ParsedJobArtifacts, collect_job_artifacts
from mufinder.services.project_service import ProjectService
from mufinder.domain.models import Result as _Result
from mufinder.science.energy_barriers import hop_cartesian_vector
from mufinder.services.source_candidates import ENERGY_BARRIERS_FORM_STATE_KEY
from mufinder.domain.models import Structure as _Structure
from mufinder.workflow.energy_barriers import (
    NUDGED_ELASTIC_BAND_CALC_TYPE,
    TRANSITION_STATE_SEARCH_CALC_TYPE,
    TRANSITION_STATE_SEARCH_SET_CALC_TYPE,
)

from mufinder.app.workflow_controllers.energy_barriers import (
    EnergyBarriersController,
    EnergyBarriersDeps,
)

from tests.support.jobs import set_job_state
from tests.support.parameter_dialogs import record_parameter_dialog_intros
from tests.support.energy_barriers import (
    NEB_TS_FIXTURE as _NEB_TS_FIXTURE,
    add_band as _add_band,
    neb_job as _neb_job,
    seed_energy_barriers_document as _seed_energy_barriers_document,
)
from tests.support.controllers import (
    RecordingSweepWindow,
    start_again_by_reset,
    configure_result,
    RecordingBackend,
    completed_castep_result,
    make_context,
    no_artifacts,
)


# --------------------------------------------------------------------------- #
# Energy barriers (NEB): the LAST of the seven migrations. Distinguished by
# source-key provenance, IDPP intermediate interpolation in materialize, a ``.ts``
# transition-state ``build_result`` payload, and a LAZILY-CREATED view reached via
# a ``view_getter`` (the only sanctioned constructor-shape deviation). These tests
# pin: the view_getter no-ops before creation (refresh and result dispatch both
# work with no view), the ``.ts`` payload, and source-key materialize.
# --------------------------------------------------------------------------- #


class _FakeEnergyBarriersView:
    """Minimal EnergyBarriersWidget stand-in for controller tests."""

    def __init__(self) -> None:
        self.endpoint_calls: list[tuple] = []
        self.sources: list[list] = []
        self.site_scopes: list[dict] = []
        self.neb_previews: list[dict] = []
        self.path_previews: list[dict] = []
        self.cleared_previews: list[str | None] = []
        self.path_symmetry_notes: list[str] = []

    def set_path_symmetry_note(self, text: str) -> None:
        self.path_symmetry_notes.append(text)

    def set_site_scope(self, **kwargs) -> None:
        self.site_scopes.append(kwargs)

    def set_endpoint_options(self, rows, **kwargs) -> None:
        self.endpoint_calls.append((list(rows), kwargs))

    def set_sources(self, rows) -> None:
        self.sources.append(list(rows))

    def set_neb_preview(self, **kwargs) -> None:
        self.neb_previews.append(kwargs)

    def set_path_preview(self, **kwargs) -> None:
        self.path_previews.append(kwargs)

    def clear_neb_preview(self, title: str | None = None) -> None:
        self.cleared_previews.append(title)


def _stub_energy_barriers_deps(**overrides) -> EnergyBarriersDeps:
    base = dict(
        handle_structure_host_mismatch=lambda _mismatch: True,
        handle_site_host_mismatch=lambda _mismatch: True,
        show_warning=lambda _title, _text: None,
        dialog_parent=lambda: None,
    )
    base.update(overrides)
    return EnergyBarriersDeps(**base)


def test_energy_barriers_controller_handles_both_ts_and_neb_calc_types(tmp_path: Path) -> None:
    """Both the NEB and transition-state-search calc types are owned so the
    ``.ts``-producing pair is coherent for result dispatch."""

    service = ProjectService()
    document = service.create_project(tmp_path / "eb.mufinder", "EB")
    controller = EnergyBarriersController(
        make_context(document=document),
        _stub_energy_barriers_deps(),
        lambda: _FakeEnergyBarriersView(),
    )
    neb = _neb_job(service, document, "barrier_neb", NUDGED_ELASTIC_BAND_CALC_TYPE)
    tss = _neb_job(service, document, "barrier_tss", TRANSITION_STATE_SEARCH_CALC_TYPE)
    other = service.add_job(
        document,
        label="u",
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        calc_type="castep_uep_source",
    )
    assert controller.handles_job(neb) is True
    assert controller.handles_job(tss) is True
    assert controller.handles_job(other) is False


def test_energy_barriers_controller_refresh_view_noops_when_view_never_created() -> None:
    """The sanctioned lazy-view deviation: when the getter returns ``None`` (the
    view was never opened), refresh_view is a strict no-op — it never touches any
    view. This is what lets refresh run safely before the workflow route opens."""

    calls: list[str] = []

    def _getter():
        calls.append("getter")
        return None

    controller = EnergyBarriersController(
        make_context(document=None), _stub_energy_barriers_deps(), _getter
    )
    controller.refresh_view()  # must not raise, must not build any rows
    assert calls == ["getter"]  # getter consulted, then no-op


def test_energy_barriers_controller_refresh_view_clears_when_document_none() -> None:
    """With a real (lazily-created) view but no document, refresh clears all three
    tables — distinct from the getter-None no-op above."""

    view = _FakeEnergyBarriersView()
    controller = EnergyBarriersController(
        make_context(document=None), _stub_energy_barriers_deps(), lambda: view
    )
    controller.refresh_view()
    assert view.endpoint_calls[-1][0] == []
    assert view.sources == [[]]
    assert view.sources == [[]]


def test_energy_barriers_controller_refresh_view_fills_barriers_in_the_path_row(
    tmp_path: Path,
) -> None:
    """A finished band's barriers land in its path's row, in whole meV."""

    service = ProjectService()
    document, definition, _source, output_root = _seed_energy_barriers_document(
        service, tmp_path, row_settings={"num_farms": 3}
    )
    set_show_every_relaxed_site(document, ENERGY_BARRIERS_SCOPE, True)
    job = _neb_job(service, document, "barrier_neb", NUDGED_ELASTIC_BAND_CALC_TYPE)
    job.status = JobStatus.COMPLETED
    definition.parameters["job_ids_by_label"]["source-key"] = str(job.id)
    run = CalculationRun(job_id=job.id, status=JobStatus.COMPLETED)
    result = _Result(
        calculation_run_id=run.id,
        result_type=NUDGED_ELASTIC_BAND_CALC_TYPE,
        data={
            "num_images": 7,
            "transition_state_file": "/tmp/barrier.ts",
            "image_energies_eV": [-1.0, -0.8, -0.9],
        },
    )
    run.result_id = result.id
    document.runs[run.id] = run
    document.results[result.id] = result

    view = _FakeEnergyBarriersView()
    controller = _neb_controller(service, document, output_root, view_getter=lambda: view)

    controller.refresh_view()

    endpoint_rows, endpoint_options = view.endpoint_calls[-1]
    assert [row.label for row in endpoint_rows] == ["siteA", "siteB"]
    assert endpoint_options["reactant_key"] == endpoint_rows[0].key
    assert endpoint_options["product_key"] == endpoint_rows[1].key
    assert len(view.sources[-1]) == 1
    source_row = view.sources[-1][0]
    assert source_row.hop == "siteA → siteB"
    assert source_row.path_length == "2.5 Å"
    assert source_row.farms == "3"
    assert source_row.status == "completed"
    assert (source_row.barrier_forward, source_row.barrier_reverse, source_row.delta_energy) == (
        "200 meV",
        "100 meV",
        "+100 meV",
    )
    assert source_row.band_key == str(result.id)
    assert source_row.transition_state_file == "/tmp/barrier.ts"


def test_energy_barriers_path_without_a_band_shows_dashes(tmp_path: Path) -> None:
    service = ProjectService()
    document, _definition, _source, output_root = _seed_energy_barriers_document(service, tmp_path)
    view = _FakeEnergyBarriersView()
    controller = _neb_controller(service, document, output_root, view_getter=lambda: view)

    controller.refresh_view()

    row = view.sources[-1][0]
    assert row.status == "ready"
    assert (row.barrier_forward, row.barrier_reverse, row.delta_energy) == ("–", "–", "–")
    assert row.band_key == ""


def test_energy_barriers_band_without_a_path_keeps_its_own_row(tmp_path: Path) -> None:
    """A finished band no path names stays on the page, and can be removed with its job."""

    service = ProjectService()
    document, _definition, _source, output_root = _seed_energy_barriers_document(service, tmp_path)
    job, result = _add_band(service, document)
    view = _FakeEnergyBarriersView()
    controller = _neb_controller(service, document, output_root, view_getter=lambda: view)

    controller.refresh_view()

    assert [row.key for row in view.sources[-1]] == ["source-key", str(result.id)]
    band_row = view.sources[-1][1]
    assert band_row.hop == "barrier_neb"
    assert band_row.path_length == ""
    assert band_row.barrier_forward == "200 meV"
    assert controller.jobs_for_keys([str(result.id)]) == [job]
    assert controller.jobs_for_removed_sources([str(result.id)]) == {str(result.id): [(None, job)]}
    assert controller.configure_request([str(result.id)]) is None


def test_energy_barriers_path_that_ran_again_shows_its_newest_band(tmp_path: Path) -> None:
    service = ProjectService()
    document, definition, _source, output_root = _seed_energy_barriers_document(service, tmp_path)
    job, older = _add_band(service, document)
    definition.parameters["job_ids_by_label"]["source-key"] = str(job.id)
    newer = _Result(
        calculation_run_id=older.calculation_run_id,
        result_type=NUDGED_ELASTIC_BAND_CALC_TYPE,
        data={"image_energies_eV": [-1.0, -0.5, -0.9]},
        created_at=older.created_at + timedelta(hours=1),
    )
    document.results = {newer.id: newer, older.id: older}
    view = _FakeEnergyBarriersView()
    controller = _neb_controller(service, document, output_root, view_getter=lambda: view)

    controller.refresh_view()

    assert [row.barrier_forward for row in view.sources[-1]] == ["500 meV"]


def test_energy_barriers_show_path_shows_the_hop_until_a_band_exists(tmp_path: Path) -> None:
    service = ProjectService()
    document, definition, source, output_root = _seed_energy_barriers_document(service, tmp_path)
    view = _FakeEnergyBarriersView()
    controller = _neb_controller(service, document, output_root, view_getter=lambda: view)

    controller.show_path("source-key")

    preview = view.path_previews[-1]
    assert preview["title"] == "siteA → siteB"
    assert preview["summary"] == "2.5 Å  ·  positive muon  ·  pristine supercell"
    assert preview["structure"].origin == "energy_barriers_path_preview"
    step = np.subtract(preview["end_cartesian"], preview["start_cartesian"])
    assert np.linalg.norm(step) == pytest.approx(
        np.linalg.norm(
            hop_cartesian_vector(
                source["path_start_fractional"],
                source["path_end_fractional"],
                preview["structure"].lattice_vectors,
            )
        )
    )

    ts_path = tmp_path / "barrier.ts"
    ts_path.write_text(_NEB_TS_FIXTURE.read_text(encoding="utf-8"), encoding="utf-8")
    job, _result = _add_band(service, document, ts_path)
    definition.parameters["job_ids_by_label"]["source-key"] = str(job.id)

    controller.show_path("source-key")

    band = view.neb_previews[-1]
    assert band["title"] == "siteA → siteB  ·  2.5 Å  ·  7 images"
    assert band["image_rows"][1].label == "Image 2"
    # The fixture's band moves one atom 1.568 Å in six equal steps.
    assert band["image_rows"][1].distance == "0.261 Å"
    assert band["image_rows"][-1].distance_value == pytest.approx(1.5681, abs=5e-5)
    assert band["image_rows"][0].energy == "0 meV"
    assert band["image_rows"][3].energy == "+121 meV"
    # The profile export names the hop as the page does, the project by name and the band's job.
    assert band["path_name"]() == "siteA → siteB"
    provenance = band["provenance"]()
    assert provenance.project_name == document.project.name
    assert provenance.source_jobs == (f"{job.label} (id {job.id})",)
    # Read at export time: a job renamed since the band was shown is named as it is now,
    # and so is the path, as the page's table names it at that moment.
    job.label = "renamed_neb"
    assert band["provenance"]().source_jobs == (f"renamed_neb (id {job.id})",)
    reactant_site = next(site for site in document.sites.values() if site.label == "siteA")
    reactant_site.label = "siteC"
    controller.refresh_view()
    assert view.sources[-1][0].hop == "siteC → siteB"
    assert band["path_name"]() == "siteC → siteB"

    controller.show_path("")
    assert view.cleared_previews[-1] is None


def test_energy_barriers_show_path_says_why_it_cannot_show_a_path(tmp_path: Path) -> None:
    service = ProjectService()
    document, definition, _source, output_root = _seed_energy_barriers_document(service, tmp_path)
    view = _FakeEnergyBarriersView()
    controller = _neb_controller(service, document, output_root, view_getter=lambda: view)

    host_id = document.project.host_structure_id
    document.project.host_structure_id = None
    controller.show_path("source-key")
    assert "pristine host structure is required" in view.cleared_previews[-1]
    document.project.host_structure_id = host_id

    job, _result = _add_band(service, document, tmp_path / "gone.ts")
    definition.parameters["job_ids_by_label"]["source-key"] = str(job.id)
    controller.show_path("source-key")
    assert view.cleared_previews[-1] == "siteA → siteB: the band file was not found"

    (tmp_path / "gone.ts").write_text("not a band", encoding="utf-8")
    controller.show_path("source-key")
    assert view.cleared_previews[-1] == "siteA → siteB: the band file could not be read"

    # The last image of the band has another cell, so no distance along the band exists.
    lines = _NEB_TS_FIXTURE.read_text(encoding="utf-8").splitlines()
    last_cell_line = max(index for index, line in enumerate(lines) if "<-- h" in line)
    first_value = lines[last_cell_line].split()[0]
    lines[last_cell_line] = lines[last_cell_line].replace(first_value, "9.00000000E+000", 1)
    (tmp_path / "gone.ts").write_text("\n".join(lines), encoding="utf-8")
    controller.show_path("source-key")
    assert view.cleared_previews[-1] == (
        "siteA → siteB: The band's images must share the same simulation cell."
    )


def test_energy_barriers_endpoints_sharing_a_label_name_their_job(tmp_path: Path) -> None:
    service = ProjectService()
    document, _definition, _source, output_root = _seed_energy_barriers_document(service, tmp_path)
    set_show_every_relaxed_site(document, ENERGY_BARRIERS_SCOPE, True)
    for site in document.sites.values():
        site.label = "same"
    controller = _neb_controller(service, document, output_root)

    labels = [row.label for row in controller.endpoint_rows()]

    assert len(set(labels)) == 2
    assert all(label.startswith("same · ") for label in labels)


def test_energy_barriers_band_of_an_ineligible_path_names_sites_and_charge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = ProjectService()
    document, definition, _source, output_root = _seed_energy_barriers_document(service, tmp_path)
    job, _result = _add_band(service, document)
    definition.parameters["job_ids_by_label"]["source-key"] = str(job.id)
    view = _FakeEnergyBarriersView()
    controller = _neb_controller(service, document, output_root, view_getter=lambda: view)
    monkeypatch.setattr(controller, "candidates", lambda: [])

    controller.refresh_view()

    row = view.sources[-1][0]
    assert row.key == "source-key"
    assert row.hop == "siteA → siteB · positive muon"
    assert row.barrier_forward == "200 meV"


def test_energy_barriers_same_named_hops_give_their_direction(tmp_path: Path) -> None:
    service = ProjectService()
    document, _definition, source, output_root = _seed_energy_barriers_document(service, tmp_path)
    second = {
        **source,
        "key": "source-key-2",
        "path_index": 2,
        "path_start_fractional": [0.0, 0.0, 0.0],
        "path_end_fractional": [0.0, 0.0, 0.25],
    }
    first = {
        **source,
        "path_start_fractional": [0.0, 0.0, 0.0],
        "path_end_fractional": [0.25, 0.25, 0.0],
    }
    document.ui_state[ENERGY_BARRIERS_FORM_STATE_KEY]["generated_sources"] = [first, second]
    view = _FakeEnergyBarriersView()
    controller = _neb_controller(service, document, output_root, view_getter=lambda: view)

    controller.refresh_view()

    assert sorted(row.hop for row in view.sources[-1]) == [
        "siteA → siteB along [1 1 0]",
        "siteA → siteB along c",
    ]


def test_energy_barriers_hop_and_endpoints_name_a_site_alike(tmp_path: Path) -> None:
    """The endpoint label minus its energy is the name the hop gives the site."""

    service = ProjectService()
    document, _definition, _source, output_root = _seed_energy_barriers_document(service, tmp_path)
    set_show_every_relaxed_site(document, ENERGY_BARRIERS_SCOPE, True)
    view = _FakeEnergyBarriersView()
    controller = _neb_controller(service, document, output_root, view_getter=lambda: view)

    controller.refresh_view()

    endpoint_rows, _options = view.endpoint_calls[-1]
    names = [row.label.split(" (")[0] for row in endpoint_rows]
    assert view.sources[-1][0].hop == f"{names[0]} → {names[1]}"


def test_energy_barriers_dialog_heading_gives_the_direction_of_same_named_hops(
    tmp_path: Path,
) -> None:
    service = ProjectService()
    document, _definition, source, output_root = _seed_energy_barriers_document(service, tmp_path)
    sources = [
        {
            **source,
            "path_start_fractional": [0.0, 0.0, 0.0],
            "path_end_fractional": [0.0, 0.0, 0.25],
        },
        {
            **source,
            "key": "source-key-2",
            "path_index": 2,
            "path_start_fractional": [0.0, 0.0, 0.0],
            "path_end_fractional": [0.25, 0.25, 0.0],
        },
    ]
    document.ui_state[ENERGY_BARRIERS_FORM_STATE_KEY]["generated_sources"] = sources
    controller = _neb_controller(service, document, output_root)

    request = controller.configure_request(["source-key"])

    assert request.intro_text == "Included paths: 'siteA → siteB along c' · 2.5 Å"


def _path_removal_page(tmp_path: Path, *, file_answer: str | None = "delete"):
    """Three paths, each with its band job and a folder of files, on a recording window.

    Returns the controller, the view, the window, the document, the jobs by
    path key, the output folder and the saves asked for.
    """

    service = ProjectService()
    document, definition, _source, output_root = _seed_energy_barriers_document(
        service, tmp_path, paths=3
    )
    jobs = {}
    for key in ("source-key", "source-key-2", "source-key-3"):
        job = _neb_job(service, document, f"neb_{key}", NUDGED_ELASTIC_BAND_CALC_TYPE)
        job.status = JobStatus.ENDED
        definition.parameters["job_ids_by_label"][key] = str(job.id)
        (output_root / job.label).mkdir(parents=True)
        (output_root / job.label / f"{job.label}.cell").write_text("cell")
        jobs[key] = job
    window = RecordingSweepWindow(file_answer=file_answer)
    persisted: list[str] = []
    view = _FakeEnergyBarriersView()
    controller = _neb_controller(
        service,
        document,
        output_root,
        view_getter=lambda: view,
        window=window,
        persisted=persisted,
        job_output_directory=lambda job: output_root / job.label,
    )
    return controller, view, window, document, jobs, output_root, persisted


def test_energy_barriers_path_removal_asks_about_the_paths_in_the_order_given(
    tmp_path: Path,
) -> None:
    controller, view, window, document, jobs, output_root, persisted = _path_removal_page(tmp_path)

    controller.remove_keys(["source-key-3", "source-key", "source-key-2"])

    folders = [str(question["text"]).rsplit(" ", 1)[-1] for question in window.file_questions]
    assert folders == ["neb_source-key-3.", "neb_source-key.", "neb_source-key-2."]
    assert window.file_questions[0]["title"] == "Remove path with files"
    assert [question["text"] for question in window.file_questions] == [
        f"Path siteA → siteB ({position} of 3 being removed) has associated files in {folder}"
        for position, folder in enumerate(folders, start=1)
    ]
    assert window.file_questions[0]["include_apply_all"] is True
    assert window.file_questions[0]["keep_text"] == (
        "or 'Cancel' to keep every path being removed, with its job and files."
    )
    assert all(job.id not in document.jobs for job in jobs.values())
    assert not any(output_root.iterdir())
    assert controller.neb_candidates() == []
    assert window.cleanup_reports == ["Removed 3 energy-barrier paths"]
    assert view.sources[-1] == []
    assert persisted == ["persist"]


def test_energy_barriers_path_removal_cancels_a_running_job_before_its_record_goes(
    tmp_path: Path,
) -> None:
    controller, _view, window, document, jobs, output_root, _persisted = _path_removal_page(
        tmp_path
    )
    running = jobs["source-key"]
    running.status = JobStatus.ACTIVE
    record_there: list[bool] = []
    # The cancel is confirmed at once, so the record goes with its path.
    window.cancel_jobs = lambda cancelled: (
        record_there.extend(
            job.id in document.jobs and (output_root / job.label).is_dir() for job in cancelled
        )
        or window.cancelled.append([set_job_state(job, "cancelled").id for job in cancelled])
    )

    assert controller.cancelled_job_count(["source-key", "source-key-2"]) == 1
    controller.remove_keys(["source-key", "source-key-2"])

    assert window.cancelled == [[running.id]]
    assert record_there == [True]
    assert running.id not in document.jobs and jobs["source-key-2"].id not in document.jobs
    assert jobs["source-key-3"].id in document.jobs


def test_energy_barriers_path_removal_cancelled_at_a_file_question_changes_nothing(
    tmp_path: Path,
) -> None:
    controller, view, window, document, jobs, output_root, persisted = _path_removal_page(
        tmp_path, file_answer=None
    )
    jobs["source-key"].status = JobStatus.ACTIVE

    controller.remove_keys(["source-key", "source-key-2"])

    assert len(window.file_questions) == 1
    assert window.cancelled == []
    assert all(job.id in document.jobs for job in jobs.values())
    assert all((output_root / job.label).is_dir() for job in jobs.values())
    assert len(controller.neb_candidates()) == 3
    # The page is not redrawn, so its selection stays.
    assert view.sources == []
    assert window.cleanup_reports == [] and persisted == []


def test_energy_barriers_path_that_keeps_one_of_its_jobs_stays_and_the_project_is_saved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    controller, _view, window, document, jobs, output_root, persisted = _path_removal_page(tmp_path)
    # A second job for the first path, in a set an older configuration stored paths in.
    service = controller._context.project_service
    legacy_job = _neb_job(service, document, "tss_source-key", TRANSITION_STATE_SEARCH_CALC_TYPE)
    (output_root / legacy_job.label).mkdir()
    legacy = _CalculationDefinition(
        workflow_stage=WorkflowStage.ENERGY_BARRIERS,
        calc_type=TRANSITION_STATE_SEARCH_SET_CALC_TYPE,
        parameters={"job_ids_by_label": {"source-key": str(legacy_job.id)}},
    )
    document.calculations[legacy.id] = legacy
    cleanup = controller._context.job_file_cleanup
    delete_path = cleanup.delete_path

    def fail_on_neb(path: Path) -> None:
        if path.name == "neb_source-key":
            raise PermissionError("locked")
        delete_path(path)

    monkeypatch.setattr(cleanup, "delete_path", fail_on_neb)
    service.save_project(document)

    def save(**_kwargs) -> None:
        persisted.append("persist")
        service.save_project(document)

    controller._context = dataclasses.replace(controller._context, persist_ui_state=save)

    controller.remove_keys(["source-key"])

    assert window.warnings[0][1].startswith("Could not update files for path siteA → siteB:")
    assert jobs["source-key"].id in document.jobs
    assert legacy_job.id not in document.jobs
    assert "source-key" in [candidate.key for candidate in controller.neb_candidates()]
    assert window.cleanup_reports == ["Removed no energy-barrier paths"]
    # The job that went is gone from disk: the saved project does not bring it back.
    assert persisted == ["persist"]
    reopened = service.load_project(document.project_root)
    assert legacy_job.id not in reopened.jobs
    assert jobs["source-key"].id in reopened.jobs
    assert "source-key" in [
        source["key"] for source in reopened.ui_state["energy_barriers_form"]["generated_sources"]
    ]


def test_energy_barriers_path_removal_without_a_job_just_drops_the_path(tmp_path: Path) -> None:
    service = ProjectService()
    document, _definition, _source, output_root = _seed_energy_barriers_document(
        service, tmp_path, paths=2
    )
    window = RecordingSweepWindow()
    controller = _neb_controller(service, document, output_root, window=window)

    assert controller.cancelled_job_count(["source-key"]) == 0
    controller.remove_keys(["source-key"])

    assert window.file_questions == []
    assert [candidate.key for candidate in controller.neb_candidates()] == ["source-key-2"]
    assert window.cleanup_reports == ["Removed 1 energy-barrier path"]


@pytest.mark.parametrize(
    ("host_spins", "note"),
    [
        (None, "Paths use the crystal symmetry."),
        # The body-centre translation swaps the two Si; with equal and opposite
        # spins that is a global flip, so the crystal symmetry still holds.
        ([1.0, -1.0], "Paths use the crystal symmetry."),
        # Unequal moments: the swap maps the spins onto neither pattern.
        (
            [2.0, -1.0],
            "Paths use the magnetic order's symmetry, which is lower than the crystal symmetry.",
        ),
    ],
)
def test_energy_barriers_controller_refresh_view_states_the_path_symmetry(
    tmp_path: Path, host_spins: list[float] | None, note: str
) -> None:
    service = ProjectService()
    document, _definition, _source, output_root = _seed_energy_barriers_document(service, tmp_path)
    set_show_every_relaxed_site(document, ENERGY_BARRIERS_SCOPE, True)
    host = document.structures[document.project.host_structure_id]
    if host_spins is not None:
        host.properties["atomic_spins"] = host_spins
    view = _FakeEnergyBarriersView()
    controller = _neb_controller(service, document, output_root, view_getter=lambda: view)

    controller.refresh_view()

    assert view.path_symmetry_notes[-1] == note
    assert controller.path_symmetry_note("") == ""
    assert controller.path_symmetry_note("not-a-site") == ""


def test_energy_barriers_controller_path_symmetry_note_follows_host_spin_edits(
    tmp_path: Path,
) -> None:
    service = ProjectService()
    document, _definition, source, output_root = _seed_energy_barriers_document(service, tmp_path)
    controller = _neb_controller(service, document, output_root)
    host = document.structures[document.project.host_structure_id]
    reactant = source["reactant_site_id"]

    assert controller.path_symmetry_note(reactant) == "Paths use the crystal symmetry."
    host.properties["atomic_spins"] = [2.0, -1.0]
    assert controller.path_symmetry_note(reactant).startswith(
        "Paths use the magnetic order's symmetry"
    )


def test_energy_barriers_controller_build_result_ts_payload(tmp_path: Path) -> None:
    """build_result parses the completed ``.ts`` file and contributes the
    transition-state payload — the fields the former inline result block assigned.
    Uses the real ``neb_path.ts`` fixture so the science path matches the inline
    guard's parse."""

    service = ProjectService()
    document = service.create_project(tmp_path / "eb.mufinder", "EB")
    job = _neb_job(service, document, "barrier_neb", NUDGED_ELASTIC_BAND_CALC_TYPE)
    run = CalculationRun(job_id=job.id)

    output_dir = tmp_path / "job_out"
    output_dir.mkdir()
    ts_path = output_dir / "barrier.ts"
    ts_path.write_text(_NEB_TS_FIXTURE.read_text(encoding="utf-8"), encoding="utf-8")

    deps = _stub_energy_barriers_deps()
    controller = EnergyBarriersController(
        make_context(
            document=document,
            project_service=service,
            job_output_directory=lambda _job: output_dir,
            job_seed_name=lambda _job: "barrier",
        ),
        deps,
        lambda: None,  # view never created: result dispatch must still work
    )

    artifacts = collect_job_artifacts(output_dir, "barrier", want_ts=True)
    result = controller.build_result(job, completed_castep_result(), run, artifacts)

    payload = result.payload
    assert payload["transition_state_file"] == str(ts_path)
    assert payload["num_images"] == 7
    assert payload["image_labels"] == ["REA", "TST", "TST", "TST", "TST", "TST", "PRO"]
    assert payload["barrier_height_eV"] == pytest.approx(0.1214, abs=2e-3)
    assert len(payload["reaction_coordinates"]) == 7
    assert len(payload["image_energies_eV"]) == 7
    # build_result contributes no output files or derived structures.
    assert result.output_files == []
    assert result.derived_structure_ids == []


def test_energy_barriers_controller_band_structures_are_in_angstrom(
    tmp_path: Path,
) -> None:
    """show_path hands the view one ``Structure`` per image, with the
    ``.ts`` geometry already converted from Bohr to Å: the fixture's 6.8431966 Bohr
    fcc Cu cell must reach the viewer as ~3.6213 Å, not 1.89 times too large."""

    service = ProjectService()
    document = service.create_project(tmp_path / "eb.mufinder", "EB")
    job = _neb_job(service, document, "barrier_neb", NUDGED_ELASTIC_BAND_CALC_TYPE)
    job.status = JobStatus.COMPLETED
    ts_path = tmp_path / "barrier.ts"
    ts_path.write_text(_NEB_TS_FIXTURE.read_text(encoding="utf-8"), encoding="utf-8")
    run = CalculationRun(job_id=job.id, status=JobStatus.COMPLETED)
    result = _Result(
        calculation_run_id=run.id,
        result_type=NUDGED_ELASTIC_BAND_CALC_TYPE,
        data={"num_images": 7, "transition_state_file": str(ts_path)},
    )
    run.result_id = result.id
    document.runs[run.id] = run
    document.results[result.id] = result

    view = _FakeEnergyBarriersView()
    controller = EnergyBarriersController(
        make_context(document=document, project_service=service),
        _stub_energy_barriers_deps(),
        lambda: view,
    )

    controller.show_path(str(result.id))

    assert view.cleared_previews == []
    preview = view.neb_previews[-1]
    assert preview["title"] == "barrier_neb  ·  7 images"
    structures = preview["structures"]
    assert [structure.label for structure in structures] == [
        f"barrier_neb {label}" for label in ("REA", "TST", "TST", "TST", "TST", "TST", "PRO")
    ]
    reactant = structures[0]
    assert reactant.lattice_vectors[0] == pytest.approx([3.6213, 0.0, 0.0], abs=1e-4)
    assert reactant.lattice_vectors[1] == pytest.approx([0.0, 3.6213, 0.0], abs=1e-4)
    assert reactant.lattice_vectors[2] == pytest.approx([0.0, 0.0, 3.6213], abs=1e-4)
    assert reactant.species == ["Cu", "Cu", "Cu", "Cu", "H:mu"]
    # Fractional coordinates are unit-free, so they only come out right when the
    # lattice and the Cartesian positions were converted together.
    assert reactant.fractional_positions[1] == pytest.approx([0.5, 0.5, 0.0])
    assert reactant.fractional_positions[4] == pytest.approx([0.5, 0.5, 0.5])
    assert structures[-1].fractional_positions[4] == pytest.approx([0.25, 0.25, 0.25])


def test_energy_barriers_controller_build_result_missing_dir_is_empty(tmp_path: Path) -> None:
    """If the job's output directory can't be resolved, build_result yields an
    empty result rather than crashing (validate_artifacts fails such jobs
    first)."""

    service = ProjectService()
    document = service.create_project(tmp_path / "eb.mufinder", "EB")
    job = _neb_job(service, document, "barrier_neb", NUDGED_ELASTIC_BAND_CALC_TYPE)
    run = CalculationRun(job_id=job.id)
    deps = _stub_energy_barriers_deps()
    controller = EnergyBarriersController(
        make_context(
            document=document,
            project_service=service,
            job_output_directory=lambda _job: None,
        ),
        deps,
        lambda: None,
    )
    assert (
        controller.build_result(job, completed_castep_result(), run, ParsedJobArtifacts()).payload
        == {}
    )


def test_energy_barriers_controller_pre_submit_check_blocks_on_structure_mismatch(
    tmp_path: Path,
) -> None:
    """An unresolved structure host mismatch refuses the submission: the guard
    returns False, so no submission plan is built and nothing is dispatched."""

    service = ProjectService()
    document, _definition, _source, output_root = _seed_energy_barriers_document(service, tmp_path)
    other_host = _Structure(
        label="other host",
        lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
        species=["Si"],
        fractional_positions=[[0.0, 0.0, 0.0]],
    )
    document.structures[other_host.id] = other_host
    document.project.host_structure_id = other_host.id
    mismatches: list[object] = []
    local = RecordingBackend()
    infos: list[tuple[str, str]] = []
    controller = _neb_controller(
        service,
        document,
        output_root,
        deps=_stub_energy_barriers_deps(
            handle_structure_host_mismatch=lambda mismatch: mismatches.append(mismatch) or False
        ),
        local_backend=local,
        infos=infos,
    )

    assert controller.pre_submit_check(["source-key"]) is False
    controller.submit(["source-key"], target="local")
    assert len(mismatches) == 2  # once per check
    assert local.calls == []  # nothing dispatched
    assert infos == []  # silent refusal


def test_energy_barriers_controller_pre_submit_check_passes_without_document() -> None:
    controller = EnergyBarriersController(
        make_context(document=None), _stub_energy_barriers_deps(), lambda: None
    )
    assert controller.pre_submit_check(["source-key"]) is True


def _neb_controller(
    service: ProjectService,
    document,
    output_root,
    *,
    deps=None,
    view_getter=lambda: None,
    **context_kwargs,
):
    import dataclasses

    persisted = context_kwargs.pop("persisted", None)
    context = make_context(
        document=document,
        project_service=service,
        definition_output_directory=lambda _definition: output_root,
        **context_kwargs,
    )
    if persisted is not None:
        context = dataclasses.replace(
            context, persist_ui_state=lambda **_: persisted.append("persist")
        )
    return EnergyBarriersController(context, deps or _stub_energy_barriers_deps(), view_getter)


def test_energy_barriers_controller_materialize_source_key_provenance(tmp_path: Path) -> None:
    """materialize writes ``job_ids_by_label`` keyed by SOURCE KEY and stamps each
    spec with ``provenance={"source_key": key}`` — the NEB provenance contract.

    Uses the real science stack (``prepare_transition_state_structures`` /
    ``idpp_intermediate_structure`` / ``expand_nudged_elastic_band_jobs``)."""

    service = ProjectService()
    document, definition, _source, output_root = _seed_energy_barriers_document(service, tmp_path)
    persisted: list[str] = []
    controller = _neb_controller(service, document, output_root, persisted=persisted)

    jobs = controller.materialize(["source-key"])

    assert len(jobs) == 1
    created = jobs[0]
    assert created.calc_type == NUDGED_ELASTIC_BAND_CALC_TYPE
    # job_ids_by_label is keyed by the SOURCE KEY, mapping to the new job id.
    assert definition.parameters["job_ids_by_label"] == {"source-key": str(created.id)}
    assert persisted == ["persist"]
    param_text = (output_root / created.label / f"{created.label}.param").read_text(
        encoding="utf-8"
    )
    # An unconfigured path runs the default (odd) image count.
    assert "TSSEARCH_MAX_PATH_POINTS : 11" in param_text


def test_energy_barriers_controller_materialize_saves_only_what_is_not_saved_yet(
    tmp_path: Path,
) -> None:
    """Returning an ended row's job, left as it was, writes nothing; a change is saved."""

    from tests.support.jobs import set_job_state

    service = ProjectService()
    document, _definition, _source, output_root = _seed_energy_barriers_document(service, tmp_path)
    persisted: list[str] = []
    controller = _neb_controller(service, document, output_root, persisted=persisted)
    (job,) = controller.materialize(["source-key"])
    set_job_state(job, "failed")
    service.save_project(document)
    service.settle_ui_state(document)
    persisted.clear()

    assert controller.materialize(["source-key"]) == [job]
    assert persisted == []

    job.label = f"{job.label} (renamed)"
    assert controller.materialize(["source-key"]) == [job]
    assert persisted == ["persist"]


def test_energy_barriers_controller_submit_local_reaches_local_backend(tmp_path: Path) -> None:
    """The full submit path (pre_submit_check → plan → materialize → backend)
    dispatches the newly-created NEB job to the LOCAL backend — the flow the
    lazy-view submit lambda invokes."""

    service = ProjectService()
    document, _definition, _source, output_root = _seed_energy_barriers_document(service, tmp_path)
    local = RecordingBackend()
    cluster = RecordingBackend()
    controller = _neb_controller(
        service, document, output_root, local_backend=local, cluster_backend=cluster
    )

    controller.submit(["source-key"], target="local")

    assert cluster.calls == []
    assert len(local.calls) == 1
    assert len(local.calls[0][0]) == 1
    assert local.calls[0][0][0].calc_type == NUDGED_ELASTIC_BAND_CALC_TYPE


def test_energy_barriers_controller_submit_cluster_reaches_cluster_backend(tmp_path: Path) -> None:
    service = ProjectService()
    document, _definition, _source, output_root = _seed_energy_barriers_document(service, tmp_path)
    local = RecordingBackend()
    cluster = RecordingBackend()
    controller = _neb_controller(
        service, document, output_root, local_backend=local, cluster_backend=cluster
    )

    controller.submit(["source-key"], target="cluster")

    assert local.calls == []
    assert len(cluster.calls) == 1
    assert cluster.calls[0][0][0].calc_type == NUDGED_ELASTIC_BAND_CALC_TYPE


def _materialized_neb_param(tmp_path: Path, row_settings) -> str:
    service = ProjectService()
    document, _definition, _source, output_root = _seed_energy_barriers_document(
        service, tmp_path, row_settings=row_settings
    )
    jobs = _neb_controller(service, document, output_root).materialize(["source-key"])
    assert len(jobs) == 1
    return (output_root / jobs[0].label / f"{jobs[0].label}.param").read_text(encoding="utf-8")


def test_energy_barriers_controller_materialize_writes_num_farms(tmp_path: Path) -> None:
    """The per-row task-farm count reaches the generated ``.param`` as NUM_FARMS.

    The farm count is stored in the row's configuration extras by the NEB
    configure dialog (it is not a CASTEP keyword row), so it has to be read from
    extras at materialize time -- the point at which the job directory is
    written."""

    assert "NUM_FARMS : 3" in _materialized_neb_param(tmp_path, {"num_farms": 3})


def test_a_saved_farm_count_above_the_most_castep_accepts_writes_that_most(
    tmp_path: Path,
) -> None:
    # A value the Farms box can no longer hold: CASTEP 26.11 rejects NUM_FARMS above 999.
    assert "NUM_FARMS : 999" in _materialized_neb_param(tmp_path, {"num_farms": 5000})


def test_energy_barriers_controller_materialize_omits_num_farms_when_off(
    tmp_path: Path,
) -> None:
    assert "NUM_FARMS" not in _materialized_neb_param(tmp_path, None)


def test_energy_barriers_controller_materialize_ignores_num_farms_parameter_row(
    tmp_path: Path,
) -> None:
    """A persisted ``num_farms`` keyword row must not override the row's extras.

    The extras value is what ``_task_farming_for_job`` reports to the runners
    (deciding whether to read ``<seed>_farm001.*``) and what submission
    validates the rank count against. If a keyword row could win in the rendered
    .param, CASTEP would farm one way while MuFinder assumed another -- so the
    dedicated control stays authoritative and the keyword row is dropped."""

    param_text = _materialized_neb_param(
        tmp_path, {"parameter_values": {"num_farms": 7}, "num_farms": 3}
    )

    assert "NUM_FARMS : 3" in param_text
    assert "NUM_FARMS : 7" not in param_text


def test_energy_barriers_controller_generate_paths_validates_its_inputs(tmp_path: Path) -> None:
    service = ProjectService()
    document, _definition, source, output_root = _seed_energy_barriers_document(service, tmp_path)
    infos: list[tuple[str, str]] = []
    warnings: list[tuple[str, str]] = []
    controller = _neb_controller(
        service,
        document,
        output_root,
        deps=_stub_energy_barriers_deps(
            show_warning=lambda title, text: warnings.append((title, text))
        ),
        infos=infos,
    )
    reactant, product = source["reactant_site_id"], source["product_site_id"]

    controller.generate_paths(reactant, "")
    assert infos[-1][0] == "Select endpoints"
    controller.generate_paths(reactant, product, "-1")
    assert warnings == [("Invalid path length", "Maximum path length must be greater than zero.")]
    document.jobs[UUID(source["product_job_id"])].calc_type = "castep_muonium_relaxation"
    controller.generate_paths(reactant, product)
    assert infos[-1][0] == "Charge-state mismatch"
    assert document.ui_state["energy_barriers_form"]["generated_sources"] == [source]


def test_energy_barriers_controller_generates_and_removes_paths(tmp_path: Path) -> None:
    service = ProjectService()
    document, definition, source, output_root = _seed_energy_barriers_document(service, tmp_path)
    persisted: list[str] = []
    view = _FakeEnergyBarriersView()
    controller = _neb_controller(
        service, document, output_root, view_getter=lambda: view, persisted=persisted
    )
    reactant, product = source["reactant_site_id"], source["product_site_id"]

    controller.select_endpoints(product, reactant)
    state = document.ui_state["energy_barriers_form"]
    assert (state["selected_reactant_key"], state["selected_product_key"]) == (product, reactant)

    controller.generate_paths(reactant, product, "4.0")

    state = document.ui_state["energy_barriers_form"]
    assert (state["selected_reactant_key"], state["selected_product_key"]) == (reactant, product)
    assert state["max_path_length_ang"] == 4.0
    keys = [generated["key"] for generated in state["generated_sources"]]
    # The stored path is generated again and keeps its key; the new paths are
    # numbered after it.
    assert keys[0] == "source-key"
    assert keys[1:] == [f"{reactant}:{product}:{index}" for index in range(2, len(keys) + 1)]
    assert persisted == ["persist"]
    assert view.endpoint_calls[-1][1]["max_path_length_text"] == "4"

    # Removing the original path drops it from the form state and from the
    # definition, which is deleted once it holds no path.
    assert controller.remove_rows(["source-key"]) == (definition.id,)
    assert "source-key" not in [generated["key"] for generated in state["generated_sources"]]
    assert definition.id not in document.calculations


def test_energy_barriers_controller_regeneration_keeps_paths_with_jobs(tmp_path: Path) -> None:
    # A stored path this pass no longer generates keeps its row when an NEB job
    # is bound to it, and no new path takes its key.
    service = ProjectService()
    document, definition, source, output_root = _seed_energy_barriers_document(service, tmp_path)
    stored = document.ui_state["energy_barriers_form"]["generated_sources"][0]
    stored["key"] = f"{source['reactant_site_id']}:{source['product_site_id']}:1"
    stored["path_end_fractional"] = [0.6, 0.25, 0.25]
    job = _neb_job(service, document, "barrier_neb", NUDGED_ELASTIC_BAND_CALC_TYPE)
    definition.parameters["job_ids_by_label"][stored["key"]] = str(job.id)
    controller = _neb_controller(service, document, output_root)
    reactant, product = source["reactant_site_id"], source["product_site_id"]

    controller.generate_paths(reactant, product, "4.0")

    generated = document.ui_state["energy_barriers_form"]["generated_sources"]
    assert generated[0] == stored
    assert [entry["path_index"] for entry in generated] == list(range(1, len(generated) + 1))
    assert len({entry["key"] for entry in generated}) == len(generated)

    # Without the job the stale path is replaced.
    del definition.parameters["job_ids_by_label"][stored["key"]]
    controller.generate_paths(reactant, product, "4.0")

    generated = document.ui_state["energy_barriers_form"]["generated_sources"]
    assert stored["path_end_fractional"] not in [
        entry["path_end_fractional"] for entry in generated
    ]


@pytest.mark.parametrize(
    ("name", "stored", "shown"),
    [
        (
            "tssearch_neb_spring_constant",
            {"value": 3.5, "unit": "eV/ang**2"},
            ValueWithUnit(3.5, "eV/ang**2"),
        ),
        ("tssearch_neb_tangent_mode", "SPLINE", "SPLINE"),
        ("tssearch_neb_method", "FIRE", "FIRE"),
        ("tssearch_neb_max_iter", 24, 24),
        ("tssearch_neb_normed", False, False),
    ],
)
def test_neb_value_stored_earlier_stays_as_an_added_parameter(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, stored: object, shown: object
) -> None:
    service = ProjectService()
    document, _definition, _source, output_root = _seed_energy_barriers_document(
        service, tmp_path, row_settings={"parameter_values": {name: stored}}
    )
    controller = _neb_controller(service, document, output_root)

    request = controller.configure_request(["source-key"])

    assert request is not None
    monkeypatch.setattr(
        NudgedElasticBandConfigDialog, "exec", lambda _dialog: QDialog.DialogCode.Accepted
    )
    result = run_source_configure_dialog(
        partial(NudgedElasticBandConfigDialog, specs=controller.parameter_specs()), request
    )

    assert result is not None
    assert result.values[name] == shown
    assert name in result.advanced_names


def test_neb_keyword_differing_between_paths_is_shown_as_mixed(qapp, tmp_path: Path) -> None:
    service = ProjectService()
    document, _definition, _source, output_root = _seed_energy_barriers_document(
        service,
        tmp_path,
        row_settings={"parameter_values": {"tssearch_neb_max_iter": 24}},
    )
    controller = _neb_controller(service, document, output_root)

    request = controller.configure_request(["source-key"])
    assert request is not None
    other_row = {
        name: value
        for name, value in request.row_values[0].items()
        if name != "tssearch_neb_max_iter"
    }
    mixed = mixed_parameter_names((request.row_values[0], other_row))

    dialog = NudgedElasticBandConfigDialog(
        specs=controller.parameter_specs(),
        values=other_row,
        advanced_names=request.advanced_names,
        mixed_names=mixed,
    )

    assert "tssearch_neb_max_iter" in dialog.untouched_mixed_names()
    assert "tssearch_neb_max_iter" in dialog._rows
    dialog.close()


def test_neb_configure_spin_polarized_reset_follows_path_spin_default(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mufinder.app.workflow_parameters import with_parameter_defaults

    service = ProjectService()
    document, _definition, source, output_root = _seed_energy_barriers_document(service, tmp_path)
    controller = _neb_controller(service, document, output_root)

    def _reset_and_accept(dialog: NudgedElasticBandConfigDialog) -> int:
        dialog._rows["spin_polarized"].editor.set_value(False)  # type: ignore[union-attr]
        dialog._reset_parameter("spin_polarized")
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(NudgedElasticBandConfigDialog, "exec", _reset_and_accept)

    # Seeded reactant structure has nonzero atomic spins: defaults to True and resets to True.
    spin_request = controller.configure_request(["source-key"])
    assert spin_request is not None
    assert spin_request.default_overrides == {"spin_polarized": True}
    assert spin_request.row_values[0]["spin_polarized"] is True

    spin_result = run_source_configure_dialog(
        partial(
            NudgedElasticBandConfigDialog,
            specs=with_parameter_defaults(
                controller.parameter_specs(), spin_request.default_overrides
            ),
        ),
        spin_request,
    )
    assert spin_result is not None
    assert spin_result.values["spin_polarized"] is True

    # Clearing the reactant's atomic spins makes it a spinless path: defaults and resets to Unspecified.
    reactant_structure = document.structures[UUID(source["reactant_structure_id"])]
    reactant_structure.properties["atomic_spins"] = [0.0] * len(reactant_structure.species)
    spinless_request = controller.configure_request(["source-key"])
    assert spinless_request is not None
    assert spinless_request.default_overrides == {}
    assert "spin_polarized" not in spinless_request.row_values[0]

    spinless_result = run_source_configure_dialog(
        partial(
            NudgedElasticBandConfigDialog,
            specs=with_parameter_defaults(
                controller.parameter_specs(), spinless_request.default_overrides
            ),
        ),
        spinless_request,
    )
    assert spinless_result is not None
    assert "spin_polarized" not in spinless_result.values


def test_neb_dialog_heading_falls_back_when_the_endpoints_no_longer_resolve(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = ProjectService()
    document, _definition, source, output_root = _seed_energy_barriers_document(service, tmp_path)
    controller = _neb_controller(service, document, output_root)
    monkeypatch.setattr(controller, "candidates", lambda: [])

    # No eligible endpoint any more: the stored sites still name the hop.
    request = controller.configure_request(["source-key"])
    assert request is not None
    assert request.intro_text == "Included paths: 'siteA → siteB' · 2.5 Å"

    # Without its sites the heading says so, and never shows the internal key.
    del document.sites[UUID(source["reactant_site_id"])]
    request = controller.configure_request(["source-key"])
    assert request is not None
    assert request.intro_text == "Included paths: Unnamed path · 2.5 Å"


def test_energy_barriers_controller_configure_request_and_apply(tmp_path: Path) -> None:
    from mufinder.app.workflow_config_codecs import workflow_row_configuration

    service = ProjectService()
    document, definition, _source, output_root = _seed_energy_barriers_document(
        service, tmp_path, row_settings={"num_farms": 2}
    )
    controller = _neb_controller(service, document, output_root)

    request = controller.configure_request(["source-key", "missing"])

    assert request is not None
    assert request.keys == ("source-key",)
    assert request.title == "Configure NEB parameters"
    assert request.intro_text == "Included paths: 'siteA → siteB' · 2.5 Å"
    assert request.read_only is False
    assert request.num_farms == 2
    assert request.species_options == ("Si", "H:mu")
    assert request.row_values[0]["tssearch_max_path_points"] == 11

    controller.apply_configuration(
        request.keys,
        configure_result({"tssearch_max_path_points": 8, "spin_polarized": True}),
        {"num_farms": 4},
    )

    params, _advanced, extras = workflow_row_configuration(definition, "source-key")
    assert extras == {"num_farms": 4}
    assert params == {"tssearch_max_path_points": 8, "spin_polarized": True}
    # An even image count is rounded up for climbing-image NEB.
    assert (
        controller.row_configuration(definition, "source-key")[0]["tssearch_max_path_points"] == 9
    )

    job = _neb_job(service, document, "barrier_neb", NUDGED_ELASTIC_BAND_CALC_TYPE)
    job.status = JobStatus.ACTIVE
    job.activity = JobActivity.RUNNING
    definition.parameters["job_ids_by_label"]["source-key"] = str(job.id)
    inspected = controller.configure_request(["source-key"])
    assert inspected is not None
    assert (inspected.title, inspected.read_only) == ("Inspect NEB parameters", True)
    assert controller.configure_request(["missing"]) is None


@pytest.mark.parametrize("status", ["failed", "stopped", "cancelled"])
def test_energy_barriers_farm_count_edit_on_an_ended_row_takes_effect_on_the_rerun(
    tmp_path: Path, status: str
) -> None:
    """An ended NEB row is editable, and running it again writes the new ``NUM_FARMS``.

    The farm count in the row extras decides which files the runners read, and
    the ``.param`` decides what CASTEP does. Every run of an ended row rebuilds
    the ``.param`` from the row, so an edit on an ended row keeps the two in step.
    """

    from mufinder.app.workflow_config_codecs import workflow_row_configuration
    from tests.support.jobs import set_job_state

    service = ProjectService()
    document, definition, _source, output_root = _seed_energy_barriers_document(
        service, tmp_path, row_settings={"num_farms": 2}
    )

    _reset = start_again_by_reset(service)

    local = RecordingBackend()
    controller = _neb_controller(
        service, document, output_root, local_backend=local, prepare_jobs_for_resubmission=_reset
    )
    (job,) = controller.materialize(["source-key"])
    param_path = output_root / job.label / f"{job.label}.param"
    assert "NUM_FARMS : 2" in param_path.read_text(encoding="utf-8")
    set_job_state(job, status)

    request = controller.configure_request(["source-key"])
    assert request is not None
    assert (request.title, request.read_only) == ("Configure NEB parameters", False)

    controller.apply_configuration(request.keys, configure_result(), {"num_farms": 4})
    controller.submit(["source-key"], target="local")

    assert local.calls[0][0] == [job]
    assert job.status == JobStatus.DEFINED
    assert workflow_row_configuration(definition, "source-key")[2] == {"num_farms": 4}
    assert "NUM_FARMS : 4" in param_path.read_text(encoding="utf-8")


@pytest.mark.parametrize(("entered", "effective"), [(40, 41), (41, 41), (7, 7)])
def test_energy_barriers_row_configuration_stores_the_image_count_castep_runs(
    tmp_path: Path, entered: int, effective: int
) -> None:
    """``TSSEARCH_MAX_PATH_POINTS`` counts intermediate images; climbing is locked on.

    With climbing on, CASTEP adds one image to an even count, so the effective
    count is the next odd number and an odd count is kept as entered.
    """

    service = ProjectService()
    document, definition, _source, output_root = _seed_energy_barriers_document(service, tmp_path)
    controller = _neb_controller(service, document, output_root)
    request = controller.configure_request(["source-key"])
    assert request is not None

    controller.apply_configuration(
        request.keys, configure_result({"tssearch_max_path_points": entered}), {}
    )

    values = controller.row_configuration(definition, "source-key")[0]
    assert values["tssearch_max_path_points"] == effective


def test_energy_barriers_controller_path_preview(tmp_path: Path) -> None:
    service = ProjectService()
    document, _definition, source, output_root = _seed_energy_barriers_document(service, tmp_path)
    controller = _neb_controller(service, document, output_root)

    preview = controller.path_preview("source-key")

    assert preview is not None
    assert preview.title == "siteA → siteB"
    assert preview.structure.origin == "energy_barriers_path_preview"
    assert preview.start_fractional == tuple(source["path_start_fractional"])
    assert preview.end_fractional == tuple(source["path_end_fractional"])
    assert controller.path_preview("missing") is None
    document.project.host_structure_id = None
    with pytest.raises(ValueError, match="pristine host structure is required"):
        controller.path_preview("source-key")


@pytest.mark.parametrize(
    "calc_type", [NUDGED_ELASTIC_BAND_CALC_TYPE, TRANSITION_STATE_SEARCH_CALC_TYPE]
)
def test_energy_barriers_controller_validate_artifacts_checks_ts(
    tmp_path: Path, calc_type: str
) -> None:
    service = ProjectService()
    document = service.create_project(tmp_path / "e.mufinder", "E")
    controller = EnergyBarriersController(
        make_context(document=document), _stub_energy_barriers_deps(), lambda: None
    )
    job = _neb_job(service, document, "neb_path", calc_type)
    run = CalculationRun(job_id=job.id)
    parsed = CastepResult(completed=True, total_energy=-1.0)

    assert (
        controller.validate_artifacts(job, parsed, run, ParsedJobArtifacts(ts_missing=True))
        == "Expected CASTEP path output was not found: neb_path.ts"
    )
    # Under task farming the collector looked for the farmed name; report that.
    assert (
        controller.validate_artifacts(
            job,
            parsed,
            run,
            ParsedJobArtifacts(ts_missing=True, ts_path=tmp_path / "neb_path_farm001.ts"),
        )
        == "Expected CASTEP path output was not found: neb_path_farm001.ts"
    )
    assert (
        controller.validate_artifacts(
            job, parsed, run, ParsedJobArtifacts(ts_error="truncated band")
        )
        == "Failed to parse CASTEP path output: truncated band"
    )
    assert controller.validate_artifacts(job, parsed, run, no_artifacts()) is None


def test_energy_barriers_controller_materialize_gives_a_path_its_own_folder(
    tmp_path: Path,
) -> None:
    """A path whose job name another job has gets a free one, and keeps it when written again."""

    service = ProjectService()
    document, _definition, _source, output_root = _seed_energy_barriers_document(service, tmp_path)
    (first,) = _neb_controller(service, document, output_root).materialize(["source-key"])
    name = first.label
    document.jobs.pop(first.id)
    _definition.parameters["job_ids_by_label"].clear()
    other = service.add_job(
        document,
        label=name,
        workflow_stage=WorkflowStage.ENERGY_BARRIERS,
        calc_type=NUDGED_ELASTIC_BAND_CALC_TYPE,
    )
    cell = output_root / name / f"{name}.cell"
    before = cell.read_text(encoding="utf-8")
    cell.write_text("another job's cell", encoding="utf-8")
    controller = _neb_controller(
        service,
        document,
        output_root,
        job_output_directory=lambda job: output_root / job.label,
    )

    (job,) = controller.materialize(["source-key"])
    (again,) = controller.materialize(["source-key"])

    assert other.id != job.id == again.id
    assert job.label == f"{name}_2"
    assert (output_root / job.label / f"{job.label}.cell").read_text(encoding="utf-8") == before
    assert cell.read_text(encoding="utf-8") == "another job's cell"


def test_neb_dialog_names_the_paths_it_opens_for(
    tmp_path: Path, qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = ProjectService()
    document, _definition, source, output_root = _seed_energy_barriers_document(service, tmp_path)
    document.ui_state[ENERGY_BARRIERS_FORM_STATE_KEY]["generated_sources"] = [
        {
            **source,
            "path_start_fractional": [0.0, 0.0, 0.0],
            "path_end_fractional": [0.0, 0.0, 0.25],
        },
        {
            **source,
            "key": "source-key-2",
            "path_index": 2,
            "path_start_fractional": [0.0, 0.0, 0.0],
            "path_end_fractional": [0.25, 0.25, 0.0],
        },
    ]
    controller = _neb_controller(service, document, output_root)

    one = controller.configure_request(["source-key"])
    several = controller.configure_request(["source-key", "source-key-2"])

    assert one is not None and several is not None
    assert one.intro_text == "Included paths: 'siteA → siteB along c' · 2.5 Å"
    assert several.intro_text.startswith(
        "Included paths: 'siteA → siteB along c' · 2.5 Å, 'siteA → siteB along "
    )
    opened = record_parameter_dialog_intros(monkeypatch)
    controller.configure_paths(["source-key", "source-key-2"])
    assert several.intro_full_text == several.intro_text
    assert opened[0].accessible_name == several.intro_full_text


def test_neb_dialog_names_a_finished_path_without_its_sites_as_the_table_does(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = ProjectService()
    document, definition, source, output_root = _seed_energy_barriers_document(service, tmp_path)
    job, _result = _add_band(service, document)
    definition.parameters["job_ids_by_label"]["source-key"] = str(job.id)
    del document.sites[UUID(source["reactant_site_id"])]
    view = _FakeEnergyBarriersView()
    controller = _neb_controller(service, document, output_root, view_getter=lambda: view)
    monkeypatch.setattr(controller, "candidates", lambda: [])

    controller.refresh_view()
    request = controller.configure_request(["source-key"])

    (row,) = view.sources[-1]
    assert row.hop.startswith("barrier_neb")
    assert request is not None
    assert request.intro_text == f"Included paths: '{row.hop}' · {row.path_length}"


def test_neb_dialog_gives_each_path_its_length_as_the_table_does(tmp_path: Path) -> None:
    service = ProjectService()
    document, _definition, source, output_root = _seed_energy_barriers_document(service, tmp_path)
    document.ui_state[ENERGY_BARRIERS_FORM_STATE_KEY]["generated_sources"] = [
        {**source, "path_length_ang": 2.501},
        {**source, "key": "source-key-2", "path_index": 2, "path_length_ang": 2.502},
    ]
    view = _FakeEnergyBarriersView()
    controller = _neb_controller(service, document, output_root, view_getter=lambda: view)

    controller.refresh_view()
    request = controller.configure_request(["source-key", "source-key-2"])

    lengths = [row.path_length for row in view.sources[-1]]
    assert lengths == ["2.501 Å", "2.502 Å"]
    assert request is not None
    assert all(f"· {length}" in request.intro_text for length in lengths)


def test_neb_explicit_unspecified_overrides_reactant_param_and_omits_spin_polarized(
    tmp_path: Path, qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PySide6.QtWidgets import QDialog

    from mufinder.app.workflow_config_codecs import workflow_row_configuration
    from mufinder.app.workflow_dialogs import NudgedElasticBandConfigDialog
    from mufinder.services.source_candidates import job_seed_name

    service = ProjectService()
    document, definition, _source, output_root = _seed_energy_barriers_document(service, tmp_path)
    reactant_dir = tmp_path / "reactant_run"
    reactant_dir.mkdir(parents=True, exist_ok=True)
    controller = _neb_controller(
        service,
        document,
        output_root,
        job_output_directory=lambda _job: reactant_dir,
    )
    (candidate,) = controller.candidates()
    seed = job_seed_name(candidate.reactant.job, lambda _job: reactant_dir)
    (reactant_dir / f"{seed}.param").write_text(
        "TASK : GEOMETRYOPTIMIZATION\nSPIN_POLARIZED : TRUE\n",
        encoding="utf-8",
    )

    def _choose_unspecified(dialog: NudgedElasticBandConfigDialog) -> int:
        editor = dialog._rows["spin_polarized"].editor
        assert editor is not None
        assert editor.value() is True
        editor._combo.setCurrentIndex(0)
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(NudgedElasticBandConfigDialog, "exec", _choose_unspecified)
    controller.configure_paths(["source-key"])

    params, _advanced, _extras = workflow_row_configuration(definition, "source-key")
    assert params["spin_polarized"] is None
    reopened = controller.configure_request(["source-key"])
    assert reopened is not None
    assert "spin_polarized" not in reopened.row_values[0]

    # Reopening the dialog displays Unspecified rather than reverting to True.
    seen_reopened: list[object] = []

    def _inspect_reopened(dialog: NudgedElasticBandConfigDialog) -> int:
        editor = dialog._rows["spin_polarized"].editor
        assert editor is not None
        seen_reopened.append(editor.value())
        return QDialog.DialogCode.Rejected

    monkeypatch.setattr(NudgedElasticBandConfigDialog, "exec", _inspect_reopened)
    controller.configure_paths(["source-key"])
    assert seen_reopened == [None]

    (job,) = controller.materialize(["source-key"])
    (param_path,) = output_root.rglob("*.param")
    param_text = param_path.read_text(encoding="utf-8")
    assert "SPIN_POLARIZED" not in param_text
    assert job.label


def test_neb_spin_polarized_reset_prefers_reactant_param_over_structural_spins(
    tmp_path: Path, qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PySide6.QtWidgets import QDialog

    from mufinder.app.workflow_config_codecs import workflow_row_configuration
    from mufinder.app.workflow_dialogs import NudgedElasticBandConfigDialog
    from mufinder.services.source_candidates import job_seed_name

    service = ProjectService()
    document, definition, _source, output_root = _seed_energy_barriers_document(service, tmp_path)
    reactant_dir = tmp_path / "reactant_run"
    reactant_dir.mkdir(parents=True, exist_ok=True)
    controller = _neb_controller(
        service,
        document,
        output_root,
        job_output_directory=lambda _job: reactant_dir,
    )
    (candidate,) = controller.candidates()
    # Confirm the reactant structure carries nonzero spins, yet its .param ran SPIN_POLARIZED : FALSE.
    assert controller._structure_has_spins(candidate.reactant.structure)
    seed = job_seed_name(candidate.reactant.job, lambda _job: reactant_dir)
    (reactant_dir / f"{seed}.param").write_text(
        "TASK : GEOMETRYOPTIMIZATION\nSPIN_POLARIZED : FALSE\n",
        encoding="utf-8",
    )

    request = controller.configure_request(["source-key"])
    assert request is not None
    assert request.default_overrides == {"spin_polarized": False}

    def _reset_and_accept(dialog: NudgedElasticBandConfigDialog) -> int:
        dialog._rows["spin_polarized"].editor.set_value(True)  # type: ignore[union-attr]
        dialog._reset_parameter("spin_polarized")
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(NudgedElasticBandConfigDialog, "exec", _reset_and_accept)
    controller.configure_paths(["source-key"])
    params, _advanced, _extras = workflow_row_configuration(definition, "source-key")
    assert params["spin_polarized"] is False


def test_neb_dialog_accepted_after_its_job_completes_stores_without_asking(
    tmp_path: Path, qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mufinder.app.workflow_config_codecs import workflow_row_configuration
    from mufinder.app.workflow_dialogs import NudgedElasticBandConfigDialog

    service = ProjectService()
    document, definition, _source, output_root = _seed_energy_barriers_document(service, tmp_path)
    controller = _neb_controller(service, document, output_root)
    (job,) = controller.materialize(["source-key"])
    set_job_state(job, "failed")
    asked: list[object] = []
    monkeypatch.setattr(
        "mufinder.app.workflow_table_utils.confirm_destructive",
        lambda *args, **kwargs: asked.append(args) or False,
    )

    def _complete_then_accept(dialog: NudgedElasticBandConfigDialog) -> int:
        # A check of the job finds its output while the editable dialog is open.
        set_job_state(job, "completed")
        dialog.set_values({"tssearch_max_path_points": 13})
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(NudgedElasticBandConfigDialog, "exec", _complete_then_accept)
    controller.configure_paths(["source-key"])

    params, _advanced, _extras = workflow_row_configuration(definition, "source-key")
    assert params["tssearch_max_path_points"] == 13
    assert asked == []
    assert controller.build_states()["source-key"].status == "completed"


def test_neb_batch_reset_restores_each_paths_own_spin_default(
    tmp_path: Path, qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PySide6.QtWidgets import QDialog

    from mufinder.app.workflow_config_codecs import workflow_row_configuration
    from mufinder.app.workflow_dialogs import NudgedElasticBandConfigDialog
    from mufinder.services.source_candidates import job_seed_name

    service = ProjectService()
    document, definition, source, output_root = _seed_energy_barriers_document(service, tmp_path)
    reverse_source = {
        **source,
        "key": "source-key-2",
        "path_index": 2,
        "reactant_site_id": source["product_site_id"],
        "product_site_id": source["reactant_site_id"],
        "reactant_structure_id": source["product_structure_id"],
        "product_structure_id": source["reactant_structure_id"],
        "reactant_run_id": source["product_run_id"],
        "product_run_id": source["reactant_run_id"],
        "reactant_job_id": source["product_job_id"],
        "product_job_id": source["reactant_job_id"],
    }
    document.ui_state[ENERGY_BARRIERS_FORM_STATE_KEY]["generated_sources"] = [
        source,
        reverse_source,
    ]
    definition.parameters["configuration"]["sources"] = [source, reverse_source]

    job_dirs: dict[object, Path] = {}
    controller = _neb_controller(
        service,
        document,
        output_root,
        job_output_directory=lambda job: job_dirs.get(job.id),
    )
    candidates_by_key = {candidate.key: candidate for candidate in controller.candidates()}
    assert set(candidates_by_key) == {"source-key", "source-key-2"}
    for key, spin_text in (("source-key", "TRUE"), ("source-key-2", "FALSE")):
        reactant_job = candidates_by_key[key].reactant.job
        run_dir = tmp_path / f"reactant_{key}"
        run_dir.mkdir(parents=True, exist_ok=True)
        job_dirs[reactant_job.id] = run_dir
        seed = job_seed_name(reactant_job, lambda job: job_dirs.get(job.id))
        (run_dir / f"{seed}.param").write_text(
            f"TASK : GEOMETRYOPTIMIZATION\nSPIN_POLARIZED : {spin_text}\n",
            encoding="utf-8",
        )

    # First set both paths to Unspecified in one batch.
    def _choose_unspecified(dialog: NudgedElasticBandConfigDialog) -> int:
        dialog._rows["spin_polarized"].editor._combo.setCurrentIndex(0)  # type: ignore[union-attr]
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(NudgedElasticBandConfigDialog, "exec", _choose_unspecified)
    controller.configure_paths(["source-key", "source-key-2"])
    assert workflow_row_configuration(definition, "source-key")[0]["spin_polarized"] is None
    assert workflow_row_configuration(definition, "source-key-2")[0]["spin_polarized"] is None

    # Batch Reset restores each path's own reactant spin default (True vs False).
    def _reset_spin(dialog: NudgedElasticBandConfigDialog) -> int:
        dialog._reset_parameter("spin_polarized")
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(NudgedElasticBandConfigDialog, "exec", _reset_spin)
    controller.configure_paths(["source-key", "source-key-2"])
    assert workflow_row_configuration(definition, "source-key")[0]["spin_polarized"] is True
    assert workflow_row_configuration(definition, "source-key-2")[0]["spin_polarized"] is False


def test_neb_magnetic_path_without_endpoint_job_seeds_true_and_keeps_spin_polarized_untouched(
    tmp_path: Path, qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PySide6.QtWidgets import QDialog

    from mufinder.app.workflow_config_codecs import workflow_row_configuration
    from mufinder.app.workflow_dialogs import NudgedElasticBandConfigDialog

    service = ProjectService()
    document, definition, _source, output_root = _seed_energy_barriers_document(service, tmp_path)
    controller = _neb_controller(service, document, output_root)
    # Simulate a saved path whose endpoint structures carry spins while the endpoint job record is missing.
    monkeypatch.setattr(controller, "candidates", lambda: [])

    request = controller.configure_request(["source-key"])
    assert request is not None
    assert request.row_values[0]["spin_polarized"] is True
    assert request.default_overrides == {"spin_polarized": True}

    seen_initial: list[object] = []

    def _accept_untouched(dialog: NudgedElasticBandConfigDialog) -> int:
        editor = dialog._rows["spin_polarized"].editor
        assert editor is not None
        seen_initial.append(editor.value())
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(NudgedElasticBandConfigDialog, "exec", _accept_untouched)
    controller.configure_paths(["source-key"])

    assert seen_initial == [True]
    params, _advanced, _extras = workflow_row_configuration(definition, "source-key")
    assert params["spin_polarized"] is True
    (job,) = controller.materialize(["source-key"])
    (param_path,) = output_root.rglob("*.param")
    assert "SPIN_POLARIZED : TRUE" in param_path.read_text(encoding="utf-8")
    assert job.label


def test_neb_missing_product_job_still_inherits_reactant_param_spin_false(
    tmp_path: Path, qapp
) -> None:
    from mufinder.services.source_candidates import job_seed_name

    service = ProjectService()
    document, _definition, source, output_root = _seed_energy_barriers_document(service, tmp_path)
    reactant_job = document.jobs[UUID(source["reactant_job_id"])]
    reactant_dir = tmp_path / "reactant_run"
    reactant_dir.mkdir(parents=True, exist_ok=True)
    seed = job_seed_name(reactant_job, lambda _job: reactant_dir)
    (reactant_dir / f"{seed}.param").write_text(
        "TASK : GEOMETRYOPTIMIZATION\nSPIN_POLARIZED : FALSE\n",
        encoding="utf-8",
    )
    # Remove only the product job so self.candidates() drops the path while reactant stays readable.
    del document.jobs[UUID(source["product_job_id"])]

    controller = _neb_controller(
        service,
        document,
        output_root,
        job_output_directory=lambda job: reactant_dir if job.id == reactant_job.id else None,
    )
    assert controller.candidates() == []

    request = controller.configure_request(["source-key"])
    assert request is not None
    assert request.row_values[0]["spin_polarized"] is False
    assert request.default_overrides == {"spin_polarized": False}

    (job,) = controller.materialize(["source-key"])
    (param_path,) = output_root.rglob("*.param")
    assert "SPIN_POLARIZED : FALSE" in param_path.read_text(encoding="utf-8")
    assert job.label
