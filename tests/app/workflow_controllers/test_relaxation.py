"""Tests for the shared :class:`RelaxationController` machinery.

Covers the behaviour shared by :class:`PristineRelaxationController` and
:class:`MuonRelaxationController`: configuring definitions, form-state
persistence and re-entrancy protection, row-state projection (including
active-job preservation across form/definition signature divergence), in-place
row parameter mirroring, continuation preview and execution, imported-job
refusal, ``active_row_key_for_job``, and ``validate_artifacts``.
"""

from __future__ import annotations

import copy
from pathlib import Path
from uuid import uuid4

import pytest

from mufinder.castep_io.output_parser import CastepResult
from mufinder.domain.constants import IMPORTED_JOB_TAG
from mufinder.domain.enums import JobStatus, WorkflowStage
from mufinder.domain.models import CalculationRun
from mufinder.services.job_artifacts import collect_job_artifacts
from mufinder.services.project_service import ProjectDocument, ProjectService
from mufinder.workflow import StructureBridgeError

from mufinder.app.relaxation_types import (
    MuonRelaxationConfig,
    MuonRelaxationRow,
    PristineRelaxationConfig,
    PristineRelaxationRow,
)
from mufinder.app.workflow_config_codecs import (
    deserialize_pristine_relaxation_config,
    muon_relaxation_row_key,
    serialize_muon_relaxation_config,
    serialize_pristine_relaxation_config,
)
from mufinder.app.workflow_controllers import (
    MuonRelaxationController,
    PristineRelaxationController,
    RelaxationController,
    RelaxationDeps,
)

from tests.support.controllers import (
    FakeRelaxationView,
    RecordingSweepWindow,
    make_context,
    muon_host_document,
    stub_muon_deps,
    stub_relaxation_deps,
)
from tests.support.jobs import set_job_state


_PRISTINE_OUT_CELL = """
%BLOCK LATTICE_CART
ang
4.1 0.0 0.0
0.0 4.1 0.0
0.0 0.0 4.1
%ENDBLOCK LATTICE_CART

%BLOCK POSITIONS_FRAC
Si 0.0 0.0 0.0
%ENDBLOCK POSITIONS_FRAC
"""


def _pristine_config(*labels: str) -> PristineRelaxationConfig:
    return PristineRelaxationConfig(
        name_prefix="pristine_relax",
        rows=tuple(PristineRelaxationRow(label=label, parameter_values={}) for label in labels),
    )


def _muon_config(*labels: str) -> MuonRelaxationConfig:
    return MuonRelaxationConfig(
        rows=tuple(
            MuonRelaxationRow(
                site_id=uuid4(),
                label=label,
                initial_fractional_position=(0.25, 0.25, 0.25),
                charge_state="positive_muon",
                parameter_values={},
            )
            for label in labels
        )
    )


def _make_controller(
    kind: str,
    *,
    document: ProjectDocument | None = None,
    service: ProjectService | None = None,
    view: FakeRelaxationView | None = None,
    window: RecordingSweepWindow | None = None,
    infos: list[tuple[str, str]] | None = None,
    statuses: list[str] | None = None,
    persisted: list[str] | None = None,
    kpoint_notes: list[object] | None = None,
    journal_refreshes: list[str] | None = None,
    analysis_refreshes: list[str] | None = None,
    shutting_down: bool = False,
    **context_kwargs,
) -> RelaxationController:
    context = make_context(
        document=document,
        project_service=service,
        window=window,
        infos=infos,
        statuses=statuses,
        persisted=persisted,
        **context_kwargs,
    )
    shared = dict(
        note_kpoint_adjustments=(
            kpoint_notes.append if kpoint_notes is not None else (lambda _exp: None)
        ),
        refresh_journal_view=(
            (lambda: journal_refreshes.append("journal"))
            if journal_refreshes is not None
            else (lambda: None)
        ),
        shutting_down=lambda: shutting_down,
    )
    widget = view if view is not None else FakeRelaxationView()
    if kind == "pristine":
        return PristineRelaxationController(context, RelaxationDeps(**shared), widget)
    muon_extra = dict(shared)
    if analysis_refreshes is not None:
        muon_extra["refresh_relaxation_analysis"] = lambda: analysis_refreshes.append("analysis")
    return MuonRelaxationController(context, stub_muon_deps(**muon_extra), widget)


# --------------------------------------------------------------------------- #
# Abstract base contract
# --------------------------------------------------------------------------- #


def test_relaxation_controller_base_declares_no_workflow_calc_types() -> None:
    assert RelaxationController.stage is None
    assert RelaxationController.calc_types == frozenset()
    assert RelaxationController.planned_calc_type == ""
    assert RelaxationController.definition_calc_type is None
    assert issubclass(PristineRelaxationController, RelaxationController)
    assert issubclass(MuonRelaxationController, RelaxationController)


# --------------------------------------------------------------------------- #
# configure
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("kind", ["pristine", "muon"])
def test_configure_without_project_shows_no_project_info(kind: str) -> None:
    infos: list[tuple[str, str]] = []
    controller = _make_controller(kind, document=None, infos=infos)
    config = _pristine_config("row1") if kind == "pristine" else _muon_config("site1")

    controller.configure(config)

    assert infos == [("No project", "Create or open a project first.")]


@pytest.mark.parametrize(
    ("kind", "expected_message"),
    [
        ("pristine", "Load a host structure before generating pristine-relaxation jobs."),
        ("muon", "Load a host structure before generating muon-relaxation jobs."),
    ],
)
def test_configure_without_host_warns(tmp_path: Path, kind: str, expected_message: str) -> None:
    service = ProjectService()
    document = service.create_project(tmp_path / "p.mufinder", "P")
    window = RecordingSweepWindow()
    controller = _make_controller(kind, document=document, service=service, window=window)
    config = _pristine_config("row1") if kind == "pristine" else _muon_config("site1")

    controller.configure(config)

    assert window.warnings == [("No host structure", expected_message)]
    assert document.calculations == {}


@pytest.mark.parametrize(
    ("kind", "expected_title"),
    [
        ("pristine", "Pristine relaxation setup invalid"),
        ("muon", "Muon relaxation setup invalid"),
    ],
)
@pytest.mark.parametrize("exc_cls", [ValueError, StructureBridgeError])
def test_configure_warns_and_stores_nothing_on_expansion_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    expected_title: str,
    exc_cls: type[Exception],
) -> None:
    service = ProjectService()
    document, _host = muon_host_document(service, tmp_path)
    window = RecordingSweepWindow()
    controller = _make_controller(kind, document=document, service=service, window=window)
    monkeypatch.setattr(
        controller,
        "_expand_for_host",
        lambda _doc, _host, _cfg: (_ for _ in ()).throw(exc_cls("bad setup")),
    )
    config = _pristine_config("row1") if kind == "pristine" else _muon_config("site1")

    controller.configure(config)

    assert window.warnings == [(expected_title, "bad setup")]
    assert document.calculations == {}


@pytest.mark.parametrize(
    ("kind", "expected_folder", "singular_status", "plural_status"),
    [
        (
            "pristine",
            "pristine_relaxation",
            "Configured 1 pristine relaxation job; input files will be generated on submission",
            "Configured 2 pristine relaxation jobs; input files will be generated on submission",
        ),
        (
            "muon",
            "muon_relaxation",
            "Configured 1 muon relaxation job; input files will be generated on submission",
            "Configured 2 muon relaxation jobs; input files will be generated on submission",
        ),
    ],
)
def test_configure_stores_definition_notes_kpoints_refreshes_and_reports_status(
    tmp_path: Path,
    kind: str,
    expected_folder: str,
    singular_status: str,
    plural_status: str,
) -> None:
    service = ProjectService()
    document, host = muon_host_document(service, tmp_path)
    view = FakeRelaxationView()
    kpoint_notes: list[object] = []
    journals: list[str] = []
    statuses: list[str] = []
    controller = _make_controller(
        kind,
        document=document,
        service=service,
        view=view,
        statuses=statuses,
        kpoint_notes=kpoint_notes,
        journal_refreshes=journals,
    )

    one = _pristine_config("row1") if kind == "pristine" else _muon_config("site1")
    controller.configure(one)

    definition = controller.active_definition()
    assert definition is not None
    assert definition.input_structure_ids == [host.id]
    assert Path(str(definition.parameters["output_directory"])).name == expected_folder
    assert document.ui_state[controller.active_key] == str(definition.id)
    assert len(kpoint_notes) == 1
    assert journals == ["journal"]
    assert len(view.runtime_states) == 1
    assert statuses[-1] == singular_status

    # Configuring the same configuration again does not register a duplicate definition.
    count_before = len(document.calculations)
    controller.configure(one)
    assert len(document.calculations) == count_before

    two = _pristine_config("row1", "row2") if kind == "pristine" else _muon_config("site1", "site2")
    controller.configure(two)
    assert statuses[-1] == plural_status
    assert len(document.calculations) == count_before + 1


# --------------------------------------------------------------------------- #
# store_form_state & form_config
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("kind", ["pristine", "muon"])
def test_store_form_state_persists_refreshes_and_respects_shutdown(
    tmp_path: Path, kind: str
) -> None:
    service = ProjectService()
    document, _host = muon_host_document(service, tmp_path)
    view = FakeRelaxationView()
    controller = _make_controller(kind, document=document, service=service, view=view)

    state = {"rows": [{"label": "row1"}]}
    controller.store_form_state(state)

    assert document.ui_state[controller.form_state_key] == state
    assert len(view.runtime_states) == 1

    # While shutting down, form-state changes are ignored.
    closing_view = FakeRelaxationView()
    closing = _make_controller(
        kind, document=document, service=service, view=closing_view, shutting_down=True
    )
    closing.store_form_state({"rows": [{"label": "ignored"}]})
    assert document.ui_state[controller.form_state_key] == state
    assert closing_view.runtime_states == []


def test_store_form_state_guards_against_reentrancy(tmp_path: Path) -> None:
    service = ProjectService()
    document, _host = muon_host_document(service, tmp_path)
    calls: list[str] = []

    class _ReentrantView(FakeRelaxationView):
        def set_runtime_states(self, states) -> None:
            super().set_runtime_states(states)
            calls.append("refresh")
            if len(calls) == 1:
                controller.store_form_state({"rows": [{"label": "nested"}]})

    view = _ReentrantView()
    controller = _make_controller("pristine", document=document, service=service, view=view)

    controller.store_form_state({"rows": [{"label": "outer"}]})

    # Re-entrant refresh_view did not recurse, and the latest state was persisted.
    assert calls == ["refresh"]
    assert document.ui_state[controller.form_state_key] == {"rows": [{"label": "nested"}]}


def test_form_config_prefers_live_view_over_persisted_state(tmp_path: Path) -> None:
    service = ProjectService()
    document, _host = muon_host_document(service, tmp_path)
    document.ui_state["pristine_relaxation_form"] = {
        "name_prefix": "pristine_relax",
        "rows": [{"label": "from_ui_state", "fix_all_cell": False, "params": {}}],
    }
    empty_view = FakeRelaxationView(form_state={"rows": []})
    controller = _make_controller("pristine", document=document, service=service, view=empty_view)
    assert [row.label for row in controller.form_config().rows] == ["from_ui_state"]

    empty_view.form_state = {
        "name_prefix": "pristine_relax",
        "rows": [{"label": "from_live_view", "fix_all_cell": False, "params": {}}],
    }
    assert [row.label for row in controller.form_config().rows] == ["from_live_view"]


# --------------------------------------------------------------------------- #
# build_states: active-job preservation on signature divergence (#176)
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("kind", ["pristine", "muon"])
def test_build_states_preserves_active_job_when_form_signature_diverges(
    tmp_path: Path, kind: str
) -> None:
    service = ProjectService()
    document, host = muon_host_document(service, tmp_path)

    if kind == "pristine":
        row = PristineRelaxationRow(label="row1", parameter_values={"geom_max_iter": 100})
        definition = service.register_pristine_relaxation_definition(
            document,
            input_structure_id=host.id,
            parameters=serialize_pristine_relaxation_config(
                PristineRelaxationConfig(name_prefix="pristine_relax", rows=(row,))
            ),
            output_directory=document.project_root / "files" / "pristine_relaxation",
        )
        job = service.add_job(
            document,
            label="pristine_relax_row1",
            workflow_stage=WorkflowStage.PRISTINE_RELAXATION,
            calc_type="castep_pristine_relaxation",
        )
        key = "row1"
        diverged_form = {
            "name_prefix": "pristine_relax",
            "rows": [
                {
                    "label": "row1",
                    "fix_all_cell": False,
                    "params": {"geom_max_iter": 999},
                    "added_advanced": [],
                }
            ],
        }
    else:
        row = MuonRelaxationRow(
            site_id=uuid4(),
            label="Site 1",
            initial_fractional_position=(0.25, 0.25, 0.25),
            charge_state="positive_muon",
            parameter_values={"geom_max_iter": 100},
        )
        definition = service.register_muon_relaxation_definition(
            document,
            input_structure_id=host.id,
            parameters=serialize_muon_relaxation_config(MuonRelaxationConfig(rows=(row,))),
            output_directory=document.project_root / "files" / "muon_relaxation",
        )
        job = service.add_job(
            document,
            label="Site 1",
            workflow_stage=WorkflowStage.MUON_RELAXATION,
            calc_type="castep_positivemuon_relaxation",
        )
        key = muon_relaxation_row_key(row)
        diverged_form = {
            "rows": [
                {
                    "site_id": str(row.site_id),
                    "label": "Site 1",
                    "initial_fractional_position": [0.25, 0.25, 0.25],
                    "charge_state": "positive_muon",
                    "parameter_values": {"geom_max_iter": 999},
                    "added_advanced": [],
                }
            ]
        }

    definition.parameters["job_ids_by_label"] = {key: str(job.id)}
    set_job_state(job, "running")
    view = FakeRelaxationView(form_state=diverged_form)
    controller = _make_controller(kind, document=document, service=service, view=view)

    # Active job is preserved even though the form parameters diverged.
    states = controller.build_states()
    assert states[key].status == "running"
    assert states[key].job_id == job.id

    # Once the job is no longer active, diverged form parameters revert the row to ready.
    set_job_state(job, "failed")
    states_after = controller.build_states()
    assert states_after[key].status == "ready"
    assert states_after[key].job_id is None


# --------------------------------------------------------------------------- #
# update_row_parameters & mirroring
# --------------------------------------------------------------------------- #


def test_update_row_parameters_mirrors_normalized_values_without_new_definition(
    tmp_path: Path,
) -> None:
    service = ProjectService()
    document, host = muon_host_document(service, tmp_path)
    row = PristineRelaxationRow(label="row1", parameter_values={"geom_max_iter": 100})
    definition = service.register_pristine_relaxation_definition(
        document,
        input_structure_id=host.id,
        parameters=serialize_pristine_relaxation_config(
            PristineRelaxationConfig(name_prefix="pristine_relax", rows=(row,))
        ),
        output_directory=document.project_root / "files" / "pristine_relaxation",
    )
    job = service.add_job(
        document,
        label="pristine_relax_row1",
        workflow_stage=WorkflowStage.PRISTINE_RELAXATION,
        calc_type="castep_pristine_relaxation",
    )
    definition.parameters["job_ids_by_label"] = {"row1": str(job.id)}

    class _NormalizingView(FakeRelaxationView):
        def row_values_to_store(self, key: object, values) -> dict:
            del key
            # Simulate widget stripping implicit project default keys.
            return {k: v for k, v in values.items() if k != "cut_off_energy"}

    view = _NormalizingView(
        form_state={
            "name_prefix": "pristine_relax",
            "rows": [
                {
                    "label": "row1",
                    "fix_all_cell": False,
                    "params": {"geom_max_iter": 100},
                    "added_advanced": [],
                }
            ],
        }
    )
    persisted: list[str] = []
    controller = _make_controller(
        "pristine", document=document, service=service, view=view, persisted=persisted
    )

    assert (
        controller.update_row_parameters(
            "row1",
            {"geom_max_iter": 250, "cut_off_energy": 500},
            added_advanced=["elec_energy_tol"],
        )
        is True
    )

    assert len(document.calculations) == 1
    assert definition.parameters["job_ids_by_label"] == {"row1": str(job.id)}
    stored = deserialize_pristine_relaxation_config(definition.parameters["configuration"])
    assert stored is not None
    assert stored.rows[0].parameter_values == {"geom_max_iter": 250}
    assert stored.rows[0].added_advanced == ("elec_energy_tol",)
    assert document.ui_state["pristine_relaxation_form"]["rows"][0]["params"] == {
        "geom_max_iter": 250
    }
    assert persisted == ["Pristine relaxation parameters were updated, but autosave failed."]


# --------------------------------------------------------------------------- #
# Continuation preview, execution, and imported-job refusal
# --------------------------------------------------------------------------- #


def test_muon_configure_and_store_form_state_refresh_relaxation_analysis(tmp_path: Path) -> None:
    service = ProjectService()
    document, _host = muon_host_document(service, tmp_path)
    analysis_refreshes: list[str] = []
    controller = _make_controller(
        "muon",
        document=document,
        service=service,
        analysis_refreshes=analysis_refreshes,
    )

    controller.configure(_muon_config("site1"))
    assert analysis_refreshes == ["analysis"]

    controller.store_form_state({"rows": [{"label": "site1"}]})
    assert analysis_refreshes == ["analysis", "analysis"]


def test_muon_imported_job_is_refused_for_continuation_while_pristine_preserves_eligibility(
    tmp_path: Path,
) -> None:
    service = ProjectService()
    document, host = muon_host_document(service, tmp_path)

    # Muon refuses imported completed jobs for continuation.
    muon_row = MuonRelaxationRow(
        site_id=uuid4(),
        label="Site 1",
        initial_fractional_position=(0.25, 0.25, 0.25),
        charge_state="positive_muon",
        parameter_values={"geom_max_iter": 100},
    )
    muon_def = service.register_muon_relaxation_definition(
        document,
        input_structure_id=host.id,
        parameters=serialize_muon_relaxation_config(MuonRelaxationConfig(rows=(muon_row,))),
        output_directory=document.project_root / "files" / "muon_relaxation",
    )
    muon_job = service.add_job(
        document,
        label="Site 1",
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        calc_type="castep_positivemuon_relaxation",
    )
    muon_key = muon_relaxation_row_key(muon_row)
    muon_job.tags = [IMPORTED_JOB_TAG]
    set_job_state(muon_job, "completed")
    muon_def.parameters["job_ids_by_label"] = {muon_key: str(muon_job.id)}
    before_muon_config = copy.deepcopy(muon_def.parameters["configuration"])

    muon_controller = _make_controller("muon", document=document, service=service)
    assert muon_controller.row_is_continuable(muon_key) is False
    assert muon_controller.continue_job(muon_key, {"geom_max_iter": 500}) is None
    assert muon_def.parameters["configuration"] == before_muon_config

    # Pristine preserves status-only continuation eligibility (refuse_imported_continuation=False).
    pristine_row = PristineRelaxationRow(label="row1", parameter_values={"geom_max_iter": 100})
    pristine_def = service.register_pristine_relaxation_definition(
        document,
        input_structure_id=host.id,
        parameters=serialize_pristine_relaxation_config(
            PristineRelaxationConfig(name_prefix="pristine_relax", rows=(pristine_row,))
        ),
        output_directory=document.project_root / "files" / "pristine_relaxation",
    )
    pristine_job = service.add_job(
        document,
        label="pristine_relax_row1",
        workflow_stage=WorkflowStage.PRISTINE_RELAXATION,
        calc_type="castep_pristine_relaxation",
    )
    pristine_job.tags = [IMPORTED_JOB_TAG]
    set_job_state(pristine_job, "completed")
    pristine_def.parameters["job_ids_by_label"] = {"row1": str(pristine_job.id)}

    pristine_controller = _make_controller("pristine", document=document, service=service)
    assert pristine_controller.refuse_imported_continuation is False
    assert pristine_controller.row_is_continuable("row1") is True


def test_render_row_inputs_previews_edits_and_continue_job_rewrites_disk(tmp_path: Path) -> None:
    service = ProjectService()
    document, host = muon_host_document(service, tmp_path)
    output_root = document.project_root / "files" / "pristine_relaxation"
    row = PristineRelaxationRow(label="row1", parameter_values={"geom_max_iter": 100})
    service.register_pristine_relaxation_definition(
        document,
        input_structure_id=host.id,
        parameters=serialize_pristine_relaxation_config(
            PristineRelaxationConfig(name_prefix="pristine_relax", rows=(row,))
        ),
        output_directory=output_root,
    )
    view = FakeRelaxationView(
        form_state={
            "name_prefix": "pristine_relax",
            "rows": [
                {
                    "label": "row1",
                    "fix_all_cell": False,
                    "params": {"geom_max_iter": 100},
                    "added_advanced": [],
                }
            ],
        }
    )
    view.dialog_seeds = {"row1": {"label": "row1"}}
    controller = PristineRelaxationController(
        make_context(
            document=document,
            project_service=service,
            definition_output_directory=lambda _d: output_root,
        ),
        stub_relaxation_deps(),
        view,
    )
    job = controller.materialize(["row1"])[0]
    job.remote_directory = "/remote/run"
    set_job_state(job, "failed")

    assert controller.continue_relaxation_dialog_seed("row1") == {"label": "row1"}
    assert controller.row_settings("row1") == ({"geom_max_iter": 100}, ())
    assert controller.active_row_key_for_job(job) == "row1"

    preview = controller.render_row_inputs("row1", {"geom_max_iter": 333}, [])
    assert preview is not None
    assert "GEOM_MAX_ITER : 333" in preview.param
    # Preview must not mutate stored configuration.
    assert controller.row_settings("row1") == ({"geom_max_iter": 100}, ())

    continued = controller.continue_job("row1", {"geom_max_iter": 333})
    assert continued is job
    assert job.status == JobStatus.DEFINED
    assert job.remote_directory == "/remote/run"
    param_path = output_root / job.label / f"{job.label}.param"
    assert "GEOM_MAX_ITER : 333" in param_path.read_text(encoding="utf-8")
    assert any(
        rec.action == "job_continuation" and rec.job_id == job.id for rec in document.provenance
    )


# --------------------------------------------------------------------------- #
# validate_artifacts & active_row_key_for_job
# --------------------------------------------------------------------------- #


def test_validate_artifacts_accepts_converged_fresh_cell_and_fails_unconverged(
    tmp_path: Path,
) -> None:
    service = ProjectService()
    document, _host = muon_host_document(service, tmp_path)
    job = service.add_job(
        document,
        label="relax_row1",
        workflow_stage=WorkflowStage.PRISTINE_RELAXATION,
        calc_type="castep_pristine_relaxation",
    )
    run = CalculationRun(job_id=job.id)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (out_dir / f"{job.label}-out.cell").write_text(_PRISTINE_OUT_CELL, encoding="utf-8")
    artifacts = collect_job_artifacts(out_dir, job.label, want_out_cell=True)

    pristine = _make_controller("pristine", document=document, service=service)
    assert (
        pristine.validate_artifacts(
            job,
            CastepResult(completed=True, geom_converged=True),
            run,
            artifacts,
        )
        is None
    )
    unconverged_error = pristine.validate_artifacts(
        job,
        CastepResult(completed=True, geom_converged=False),
        run,
        artifacts,
    )
    assert unconverged_error is not None
    assert "converge" in unconverged_error.casefold()

    # Muon extends the shared check to require H:mu in the relaxed cell.
    muon = _make_controller("muon", document=document, service=service)
    muon_error = muon.validate_artifacts(
        job,
        CastepResult(completed=True, geom_converged=True),
        run,
        artifacts,
    )
    assert muon_error == f"Expected H:mu muon position was not found in {job.label}-out.cell."


def test_active_row_key_for_job_resolves_muon_charge_qualified_key(tmp_path: Path) -> None:
    service = ProjectService()
    document, host = muon_host_document(service, tmp_path)
    row = MuonRelaxationRow(
        site_id=uuid4(),
        label="Site 1",
        initial_fractional_position=(0.25, 0.25, 0.25),
        charge_state="muonium",
        parameter_values={},
    )
    definition = service.register_muon_relaxation_definition(
        document,
        input_structure_id=host.id,
        parameters=serialize_muon_relaxation_config(MuonRelaxationConfig(rows=(row,))),
        output_directory=document.project_root / "files" / "muon_relaxation",
    )
    job = service.add_job(
        document,
        label="Site 1",
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        calc_type="castep_muonium_relaxation",
    )
    definition.parameters["job_ids_by_label"] = {muon_relaxation_row_key(row): str(job.id)}
    other = service.add_job(
        document,
        label="Other",
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        calc_type="castep_muonium_relaxation",
    )

    controller = _make_controller("muon", document=document, service=service)
    assert controller.active_row_key_for_job(job) == "muonium:Site 1"
    assert controller.active_row_key_for_job(other) is None


# --------------------------------------------------------------------------- #
# Issue #190: ran_parameters, active-row configure preservation, folder isolation
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("kind", ["pristine", "muon"])
def test_build_states_populates_ran_parameters_from_disk_and_fallback(
    tmp_path: Path, kind: str
) -> None:
    from mufinder.castep_io.types import ValueWithUnit

    service = ProjectService()
    document, host = muon_host_document(service, tmp_path)
    document.project.recommended_cutoff_energy = 420.0
    document.project.recommended_xc_functional = "PBE"
    output_root = (
        document.project_root
        / "files"
        / ("pristine_relaxation" if kind == "pristine" else "muon_relaxation")
    )

    if kind == "pristine":
        row = PristineRelaxationRow(
            label="row1",
            supercell_matrix=((2, 0, 0), (0, 2, 0), (0, 0, 2)),
            parameter_values={"geom_max_iter": 120},
            added_advanced=("max_scf_cycles",),
        )
        definition = service.register_pristine_relaxation_definition(
            document,
            input_structure_id=host.id,
            parameters=serialize_pristine_relaxation_config(
                PristineRelaxationConfig(name_prefix="pristine_relax", rows=(row,))
            ),
            output_directory=output_root,
        )
        key = "row1"
        job = service.add_job(
            document,
            label="pristine_relax_row1",
            workflow_stage=WorkflowStage.PRISTINE_RELAXATION,
            calc_type="castep_pristine_relaxation",
        )
        form_state = {
            "name_prefix": "pristine_relax",
            "rows": [
                {
                    "label": "row1",
                    "fix_all_cell": False,
                    "supercell_matrix": [[2, 0, 0], [0, 2, 0], [0, 0, 2]],
                    "params": {"geom_max_iter": 120},
                    "added_advanced": ["max_scf_cycles"],
                }
            ],
        }
    else:
        row = MuonRelaxationRow(
            site_id=uuid4(),
            label="Site 1",
            initial_fractional_position=(0.25, 0.25, 0.25),
            charge_state="muonium",
            supercell_matrix=((2, 0, 0), (0, 2, 0), (0, 0, 2)),
            parameter_values={"geom_max_iter": 120},
            added_advanced=("max_scf_cycles",),
        )
        definition = service.register_muon_relaxation_definition(
            document,
            input_structure_id=host.id,
            parameters=serialize_muon_relaxation_config(MuonRelaxationConfig(rows=(row,))),
            output_directory=output_root,
        )
        key = muon_relaxation_row_key(row)
        job = service.add_job(
            document,
            label="Site 1",
            workflow_stage=WorkflowStage.MUON_RELAXATION,
            calc_type="castep_muonium_relaxation",
        )
        form_state = {
            "rows": [
                {
                    "site_id": str(row.site_id),
                    "label": "Site 1",
                    "initial_fractional_position": [0.25, 0.25, 0.25],
                    "charge_state": "muonium",
                    "supercell_matrix": [[2, 0, 0], [0, 2, 0], [0, 0, 2]],
                    "parameter_values": {"geom_max_iter": 120},
                    "added_advanced": ["max_scf_cycles"],
                }
            ]
        }

    definition.parameters["job_ids_by_label"] = {key: str(job.id)}
    set_job_state(job, "completed")
    job_dir = tmp_path / "job_files"
    job_dir.mkdir()
    seed = "run_seed"
    (job_dir / f"{seed}.param").write_text(
        "TASK : GEOMETRYOPTIMIZATION\n"
        "CUT_OFF_ENERGY : 420 eV\n"
        "XC_FUNCTIONAL : PBE\n"
        "GEOM_MAX_ITER : 120\n"
        "MAX_SCF_CYCLES : 75\n",
        encoding="utf-8",
    )
    (job_dir / f"{seed}.cell").write_text(
        "%BLOCK LATTICE_CART\nang\n4 0 0\n0 4 0\n0 0 4\n%ENDBLOCK LATTICE_CART\n"
        "%BLOCK POSITIONS_FRAC\nSi 0 0 0\n%ENDBLOCK POSITIONS_FRAC\n"
        "KPOINT_MP_GRID : 2 2 2\n",
        encoding="utf-8",
    )

    view = FakeRelaxationView(form_state=form_state)
    controller = _make_controller(
        kind,
        document=document,
        service=service,
        view=view,
        job_output_directory=lambda _job: job_dir,
        job_seed_name=lambda _job: seed,
    )

    # Change project defaults after completion: disk inputs must still win.
    document.project.recommended_cutoff_energy = 700.0
    document.project.recommended_xc_functional = "PBESOL"
    states = controller.build_states()
    state = states[key]
    assert state.status == "completed"
    assert state.ran_supercell_matrix == ((2, 0, 0), (0, 2, 0), (0, 0, 2))
    assert state.ran_added_advanced == ("max_scf_cycles",)
    assert state.ran_parameters is not None
    assert state.ran_parameters["cut_off_energy"] == ValueWithUnit(420.0, "eV")
    assert state.ran_parameters["xc_functional"] == "PBE"
    assert state.ran_parameters["geom_max_iter"] == 120
    assert state.ran_parameters["max_scf_cycles"] == 75
    assert state.ran_parameters["kpoint_mp_grid"] == (2, 2, 2)

    # Without disk files, build_states falls back ONLY to the definition row's
    # explicitly stored parameters (plus fix_all_cell on pristine) and never
    # fabricates later-adopted project defaults (700 eV / PBESOL).
    (job_dir / f"{seed}.param").unlink()
    (job_dir / f"{seed}.cell").unlink()
    fallback_state = controller.build_states()[key]
    assert fallback_state.ran_parameters is not None
    assert fallback_state.ran_parameters["geom_max_iter"] == 120
    assert "cut_off_energy" not in fallback_state.ran_parameters
    assert "xc_functional" not in fallback_state.ran_parameters
    assert "kpoint_mp_grid" not in fallback_state.ran_parameters
    assert "kpoint_mp_spacing" not in fallback_state.ran_parameters
    if kind == "pristine":
        assert fallback_state.ran_parameters["fix_all_cell"] is False


@pytest.mark.parametrize("kind", ["pristine", "muon"])
def test_configure_preserves_active_row_binding_when_draft_diverged(
    tmp_path: Path, kind: str
) -> None:
    service = ProjectService()
    document, host = muon_host_document(service, tmp_path)
    output_root = (
        document.project_root
        / "files"
        / ("pristine_relaxation" if kind == "pristine" else "muon_relaxation")
    )

    if kind == "pristine":
        row1 = PristineRelaxationRow(label="row1", parameter_values={"geom_max_iter": 100})
        row2 = PristineRelaxationRow(label="row2", parameter_values={})
        definition = service.register_pristine_relaxation_definition(
            document,
            input_structure_id=host.id,
            parameters=serialize_pristine_relaxation_config(
                PristineRelaxationConfig(name_prefix="pristine_relax", rows=(row1,))
            ),
            output_directory=output_root,
        )
        job1 = service.add_job(
            document,
            label="pristine_relax_row1",
            workflow_stage=WorkflowStage.PRISTINE_RELAXATION,
            calc_type="castep_pristine_relaxation",
        )
        key1 = "row1"
        diverged_config = PristineRelaxationConfig(
            name_prefix="pristine_relax",
            rows=(
                PristineRelaxationRow(label="row1", parameter_values={"geom_max_iter": 999}),
                row2,
            ),
        )
    else:
        site1 = uuid4()
        row1 = MuonRelaxationRow(
            site_id=site1,
            label="Site 1",
            initial_fractional_position=(0.25, 0.25, 0.25),
            charge_state="positive_muon",
            parameter_values={"geom_max_iter": 100},
        )
        row2 = MuonRelaxationRow(
            site_id=uuid4(),
            label="Site 2",
            initial_fractional_position=(0.5, 0.5, 0.5),
            charge_state="positive_muon",
            parameter_values={},
        )
        definition = service.register_muon_relaxation_definition(
            document,
            input_structure_id=host.id,
            parameters=serialize_muon_relaxation_config(MuonRelaxationConfig(rows=(row1,))),
            output_directory=output_root,
        )
        job1 = service.add_job(
            document,
            label="Site 1",
            workflow_stage=WorkflowStage.MUON_RELAXATION,
            calc_type="castep_positivemuon_relaxation",
        )
        key1 = muon_relaxation_row_key(row1)
        diverged_config = MuonRelaxationConfig(
            rows=(
                MuonRelaxationRow(
                    site_id=site1,
                    label="Site 1",
                    initial_fractional_position=(0.25, 0.25, 0.25),
                    charge_state="positive_muon",
                    parameter_values={"geom_max_iter": 999},
                ),
                row2,
            )
        )

    definition.parameters["job_ids_by_label"] = {key1: str(job1.id)}
    if kind == "muon":
        definition.parameters["job_seed_names_by_label"] = {key1: "positivemuon_Site_1"}
    set_job_state(job1, "running")
    controller = _make_controller(kind, document=document, service=service)

    controller.configure(diverged_config)

    active_def = controller.active_definition()
    assert active_def is not None
    assert active_def.parameters["job_ids_by_label"].get(key1) == str(job1.id)
    assert controller.jobs_for_keys([key1]) == [job1]
    stored_config = controller.deserialize_config(active_def.parameters["configuration"])
    assert stored_config is not None
    stored_row1 = next(r for r in stored_config.rows if controller.config_row_key(r) == key1)
    assert stored_row1.parameter_values == {"geom_max_iter": 100}
    if kind == "muon":
        assert active_def.parameters["job_seed_names_by_label"].get(key1) == "positivemuon_Site_1"


@pytest.mark.parametrize("kind", ["pristine", "muon"])
def test_folder_sharing_isolates_same_label_across_two_hosts(tmp_path: Path, kind: str) -> None:
    from mufinder.services.job_paths import job_output_directory
    from tests.support.structures import host_structure

    service = ProjectService()
    document, host_a = muon_host_document(service, tmp_path)
    host_b = host_structure(label="Host B")
    service.add_structure(document, host_b)
    output_root = (
        document.project_root
        / "files"
        / ("pristine_relaxation" if kind == "pristine" else "muon_relaxation")
    )

    controller = _make_controller(
        kind,
        document=document,
        service=service,
        definition_output_directory=lambda _d: output_root,
        job_output_directory=lambda job: job_output_directory(
            document, job, quantum_seed_name=lambda _j: ""
        ),
    )

    # Configure and materialize on Host A.
    document.project.host_structure_id = host_a.id
    if kind == "pristine":
        config_a = _pristine_config("relax_1")
        key = "relax_1"
    else:
        config_a = _muon_config("Site 1")
        key = muon_relaxation_row_key(config_a.rows[0])
    controller.configure(config_a)
    job_a = controller.materialize([key])[0]
    dir_a = controller._context.job_output_directory(job_a)
    assert dir_a is not None
    marker = dir_a / "host_a_marker.txt"
    marker.write_text("from host A", encoding="utf-8")

    # Switch to Host B and submit a same-labelled row: must get a distinct _2 folder.
    document.project.host_structure_id = host_b.id
    config_b = _pristine_config("relax_1") if kind == "pristine" else _muon_config("Site 1")
    controller.configure(config_b)
    job_b = controller.materialize([key])[0]
    dir_b = controller._context.job_output_directory(job_b)
    assert dir_b is not None
    assert dir_b != dir_a
    assert dir_b.name.endswith("_2")
    assert marker.read_text(encoding="utf-8") == "from host A"


def test_muon_build_states_omits_injected_species_mass_and_keeps_imported_unknowns(
    tmp_path: Path,
) -> None:
    from mufinder.services.job_paths import job_output_directory

    service = ProjectService()
    document, host = muon_host_document(service, tmp_path)
    output_root = document.project_root / "files" / "muon_relaxation"
    native_row = MuonRelaxationRow(
        site_id=uuid4(),
        label="Site 1",
        initial_fractional_position=(0.25, 0.25, 0.25),
        charge_state="positive_muon",
        parameter_values={},
    )
    imported_row = MuonRelaxationRow(
        site_id=uuid4(),
        label="Imported 1",
        initial_fractional_position=(0.5, 0.5, 0.5),
        charge_state="positive_muon",
        parameter_values={"custom_third_party_key": "keep_me", "geom_max_iter": 77},
        imported=True,
    )
    controller = _make_controller(
        "muon",
        document=document,
        service=service,
        definition_output_directory=lambda _d: output_root,
        job_output_directory=lambda job: job_output_directory(
            document, job, quantum_seed_name=lambda _j: ""
        ),
    )
    controller.configure(MuonRelaxationConfig(rows=(native_row, imported_row)))
    native_key = muon_relaxation_row_key(native_row)
    imported_key = muon_relaxation_row_key(imported_row)
    native_job = controller.materialize([native_key])[0]
    set_job_state(native_job, "completed")

    imported_job = service.add_job(
        document,
        label="Imported 1",
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        calc_type="castep_positivemuon_relaxation",
    )
    imported_job.tags = [IMPORTED_JOB_TAG]
    set_job_state(imported_job, "completed")
    definition = controller.active_definition()
    assert definition is not None
    definition.parameters["job_ids_by_label"][imported_key] = str(imported_job.id)

    states = controller.build_states()
    assert states[native_key].ran_parameters is not None
    assert "species_mass" not in states[native_key].ran_parameters
    assert states[imported_key].ran_parameters == {
        "custom_third_party_key": "keep_me",
        "geom_max_iter": 77,
    }


def test_recorded_parameters_do_not_attribute_newer_jobs_shared_folder_to_older_job(
    tmp_path: Path,
) -> None:
    from mufinder.castep_io.types import ValueWithUnit

    service = ProjectService()
    document, host = muon_host_document(service, tmp_path)
    output_root = document.project_root / "files" / "pristine_relaxation"
    shared_dir = output_root / "pristine_relax_row1"
    shared_dir.mkdir(parents=True)

    row_500 = PristineRelaxationRow(
        label="row1",
        parameter_values={"cut_off_energy": ValueWithUnit(500.0, "eV")},
    )
    def_500 = service.register_pristine_relaxation_definition(
        document,
        input_structure_id=host.id,
        parameters=serialize_pristine_relaxation_config(
            PristineRelaxationConfig(name_prefix="pristine_relax", rows=(row_500,))
        ),
        output_directory=output_root,
    )
    job_500 = service.add_job(
        document,
        label="pristine_relax_row1",
        workflow_stage=WorkflowStage.PRISTINE_RELAXATION,
        calc_type="castep_pristine_relaxation",
    )
    set_job_state(job_500, "completed")
    def_500.parameters["job_ids_by_label"] = {"row1": str(job_500.id)}

    # A later 600 eV job overwrote the same folder with 600 eV inputs.
    row_600 = PristineRelaxationRow(
        label="row1",
        parameter_values={"cut_off_energy": ValueWithUnit(600.0, "eV")},
    )
    def_600 = service.register_pristine_relaxation_definition(
        document,
        input_structure_id=host.id,
        parameters=serialize_pristine_relaxation_config(
            PristineRelaxationConfig(name_prefix="pristine_relax", rows=(row_600,))
        ),
        output_directory=output_root,
    )
    job_600 = service.add_job(
        document,
        label="pristine_relax_row1",
        workflow_stage=WorkflowStage.PRISTINE_RELAXATION,
        calc_type="castep_pristine_relaxation",
    )
    set_job_state(job_600, "completed")
    # A late check of the older submission cannot transfer input ownership.
    from mufinder.domain.models import utc_now

    job_500.started_at = job_500.completed_at = utc_now()
    def_600.parameters["job_ids_by_label"] = {"row1": str(job_600.id)}
    (shared_dir / "pristine_relax_row1.param").write_text(
        "TASK : GEOMETRYOPTIMIZATION\nCUT_OFF_ENERGY : 600 eV\nXC_FUNCTIONAL : PBE\n",
        encoding="utf-8",
    )
    (shared_dir / "pristine_relax_row1.cell").write_text(
        "%BLOCK LATTICE_CART\nang\n4 0 0\n0 4 0\n0 0 4\n%ENDBLOCK LATTICE_CART\n"
        "%BLOCK POSITIONS_FRAC\nSi 0 0 0\n%ENDBLOCK POSITIONS_FRAC\n",
        encoding="utf-8",
    )

    # Point active definition back at the 500 eV definition: must NOT read the 600 eV files.
    document.ui_state["active_pristine_relaxation_definition_id"] = str(def_500.id)
    view = FakeRelaxationView(
        form_state={
            "name_prefix": "pristine_relax",
            "rows": [
                {
                    "label": "row1",
                    "fix_all_cell": False,
                    "params": {"cut_off_energy": ValueWithUnit(500.0, "eV")},
                }
            ],
        }
    )
    controller = _make_controller(
        "pristine",
        document=document,
        service=service,
        view=view,
        job_output_directory=lambda _job: shared_dir,
        job_seed_name=lambda _job: "pristine_relax_row1",
    )
    state_500 = controller.build_states()["row1"]
    assert state_500.ran_parameters is not None
    assert state_500.ran_parameters["cut_off_energy"] == ValueWithUnit(500.0, "eV")

    # Pointing at the newer 600 eV definition reads the 600 eV disk inputs.
    document.ui_state["active_pristine_relaxation_definition_id"] = str(def_600.id)
    view.form_state["rows"][0]["params"] = {"cut_off_energy": ValueWithUnit(600.0, "eV")}
    state_600 = controller.build_states()["row1"]
    assert state_600.ran_parameters is not None
    assert state_600.ran_parameters["xc_functional"] == "PBE"
    assert state_600.ran_parameters["cut_off_energy"] == ValueWithUnit(600.0, "eV")


def test_recorded_parameters_fallback_per_file_cache_and_guard_permission_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import mufinder.app.workflow_controllers.relaxation as relaxation_module
    from mufinder.castep_io.schema import refresh_keyword_catalog
    from mufinder.castep_io.types import ValueWithUnit

    service = ProjectService()
    document, host = muon_host_document(service, tmp_path)
    document.project.recommended_cutoff_energy = 700.0
    document.project.recommended_kpoint_grid = (5, 5, 5)
    document.project.recommended_kpoint_lattice = [list(v) for v in host.lattice_vectors]
    document.project.recommended_xc_functional = "PBESOL"
    output_root = document.project_root / "files" / "pristine_relaxation"
    job_dir = tmp_path / "job_io"
    job_dir.mkdir()
    seed = "seed1"

    explicit_params: dict[str, object] = {
        "geom_max_iter": 140,
        "cut_off_energy": ValueWithUnit(410.0, "eV"),
        "kpoint_mp_grid": (2, 2, 2),
    }
    row = PristineRelaxationRow(label="row1", fix_all_cell=True, parameter_values=explicit_params)
    definition = service.register_pristine_relaxation_definition(
        document,
        input_structure_id=host.id,
        parameters=serialize_pristine_relaxation_config(
            PristineRelaxationConfig(name_prefix="pristine_relax", rows=(row,))
        ),
        output_directory=output_root,
    )
    job = service.add_job(
        document,
        label="pristine_relax_row1",
        workflow_stage=WorkflowStage.PRISTINE_RELAXATION,
        calc_type="castep_pristine_relaxation",
    )
    set_job_state(job, "completed")
    definition.parameters["job_ids_by_label"] = {"row1": str(job.id)}
    view = FakeRelaxationView(
        form_state={
            "name_prefix": "pristine_relax",
            "rows": [
                {
                    "label": "row1",
                    "fix_all_cell": True,
                    "params": dict(explicit_params),
                }
            ],
        }
    )
    controller = _make_controller(
        "pristine",
        document=document,
        service=service,
        view=view,
        job_output_directory=lambda _job: job_dir,
        job_seed_name=lambda _job: seed,
    )

    param_path = job_dir / f"{seed}.param"
    cell_path = job_dir / f"{seed}.cell"

    # Case 1: Only .param on disk (.cell missing) -> parsed .param + explicit cell-side fallback
    # (never fabricating current project defaults such as PBESOL or 5x5x5).
    param_path.write_text(
        "TASK : GEOMETRYOPTIMIZATION\nCUT_OFF_ENERGY : 380 eV\nGEOM_MAX_ITER : 140\n",
        encoding="utf-8",
    )
    only_param = controller.build_states()["row1"].ran_parameters
    assert only_param is not None
    assert only_param["cut_off_energy"] == ValueWithUnit(380.0, "eV")
    assert only_param["kpoint_mp_grid"] == (2, 2, 2)
    assert only_param["fix_all_cell"] is True
    assert "xc_functional" not in only_param

    # Case 2: Only .cell on disk without k-point or fix_all_cell keywords (.param missing) ->
    # parsed .cell (deliberate omissions preserved!) + explicit param-side fallback.
    param_path.unlink()
    cell_path.write_text(
        "%BLOCK LATTICE_CART\nang\n4 0 0\n0 4 0\n0 0 4\n%ENDBLOCK LATTICE_CART\n"
        "%BLOCK POSITIONS_FRAC\nSi 0 0 0\n%ENDBLOCK POSITIONS_FRAC\n",
        encoding="utf-8",
    )
    only_cell = controller.build_states()["row1"].ran_parameters
    assert only_cell is not None
    assert only_cell["cut_off_energy"] == ValueWithUnit(410.0, "eV")
    assert only_cell["geom_max_iter"] == 140
    assert only_cell["symmetry_generate"] is False
    assert "fix_all_cell" not in only_cell
    assert "xc_functional" not in only_cell
    assert "kpoint_mp_grid" not in only_cell
    assert "kpoint_mp_spacing" not in only_cell

    # Case 3: Stat- and catalog-keyed cache avoids reparsing unchanged files,
    # invalidates on rewrite, and invalidates on CASTEP catalog refresh.
    param_path.write_text(
        "TASK : GEOMETRYOPTIMIZATION\nCUT_OFF_ENERGY : 390 eV\n",
        encoding="utf-8",
    )
    parse_calls = {"param": 0, "cell": 0}
    real_parse_param = relaxation_module._parse_param_input_file
    real_parse_cell = relaxation_module._parse_cell_input_file

    def _counted_param(path: Path):
        parse_calls["param"] += 1
        return real_parse_param(path)

    def _counted_cell(path: Path, **kwargs):
        parse_calls["cell"] += 1
        return real_parse_cell(path, **kwargs)

    monkeypatch.setattr(relaxation_module, "_parse_param_input_file", _counted_param)
    monkeypatch.setattr(relaxation_module, "_parse_cell_input_file", _counted_cell)

    first = controller.build_states()["row1"].ran_parameters
    second = controller.build_states()["row1"].ran_parameters
    assert first is not None and second is not None
    assert first["cut_off_energy"] == ValueWithUnit(390.0, "eV")
    assert parse_calls == {"param": 1, "cell": 0}  # cell was already cached from Case 2

    param_path.write_text(
        "TASK : GEOMETRYOPTIMIZATION\nCUT_OFF_ENERGY : 510.5 eV\n",
        encoding="utf-8",
    )
    third = controller.build_states()["row1"].ran_parameters
    assert third is not None
    assert third["cut_off_energy"] == ValueWithUnit(510.5, "eV")
    assert parse_calls == {"param": 2, "cell": 0}

    # Rebuilding the CASTEP keyword catalog invalidates both input caches immediately.
    refresh_keyword_catalog(allow_fallback=True)
    fourth = controller.build_states()["row1"].ran_parameters
    assert fourth is not None
    assert fourth["cut_off_energy"] == ValueWithUnit(510.5, "eV")
    assert parse_calls == {"param": 3, "cell": 1}

    # Case 4: PermissionError from stat() on the job inputs falls back cleanly without raising.
    real_stat = Path.stat
    guarded_paths = {param_path, cell_path}

    def _deny_stat(path: Path, *args, **kwargs):
        if path in guarded_paths:
            raise PermissionError("unsearchable directory")
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", _deny_stat)
    denied = controller.build_states()["row1"].ran_parameters
    assert denied is not None
    assert denied["cut_off_energy"] == ValueWithUnit(410.0, "eV")
    assert denied["kpoint_mp_grid"] == (2, 2, 2)
    assert denied["fix_all_cell"] is True
    assert "xc_functional" not in denied


def test_recorded_parameters_fallback_malformed_param_observation_only(tmp_path: Path) -> None:
    """Malformed .param lines fall back to the definition row while deliberate omissions stay omitted."""

    from mufinder.castep_io.types import ValueWithUnit

    service = ProjectService()
    document, host = muon_host_document(service, tmp_path)
    output_root = document.project_root / "files" / "pristine_relaxation"
    job_dir = tmp_path / "malformed_job"
    job_dir.mkdir()
    seed = "seed_bad"

    row = PristineRelaxationRow(
        label="row1",
        parameter_values={
            "cut_off_energy": ValueWithUnit(500.0, "eV"),
            "geom_max_iter": 120,
            "xc_functional": "PBE",
        },
    )
    definition = service.register_pristine_relaxation_definition(
        document,
        input_structure_id=host.id,
        parameters=serialize_pristine_relaxation_config(
            PristineRelaxationConfig(name_prefix="pristine_relax", rows=(row,))
        ),
        output_directory=output_root,
    )
    job = service.add_job(
        document,
        label="pristine_relax_row1",
        workflow_stage=WorkflowStage.PRISTINE_RELAXATION,
        calc_type="castep_pristine_relaxation",
    )
    set_job_state(job, "completed")
    definition.parameters["job_ids_by_label"] = {"row1": str(job.id)}

    (job_dir / f"{seed}.param").write_text(
        "TASK : GEOMETRYOPTIMIZATION\nCUT_OFF_ENERGY : invalid\nGEOM_MAX_ITER : 160\n",
        encoding="utf-8",
    )
    (job_dir / f"{seed}.cell").write_text(
        "%BLOCK LATTICE_CART\nang\n4 0 0\n0 4 0\n0 0 4\n%ENDBLOCK LATTICE_CART\n"
        "%BLOCK POSITIONS_FRAC\nSi 0 0 0\n%ENDBLOCK POSITIONS_FRAC\n",
        encoding="utf-8",
    )

    view = FakeRelaxationView(
        form_state={
            "name_prefix": "pristine_relax",
            "rows": [
                {
                    "label": "row1",
                    "fix_all_cell": False,
                    "params": dict(row.parameter_values),
                }
            ],
        }
    )
    controller = _make_controller(
        "pristine",
        document=document,
        service=service,
        view=view,
        job_output_directory=lambda _job: job_dir,
        job_seed_name=lambda _job: seed,
    )

    ran = controller.build_states()["row1"].ran_parameters
    assert ran is not None
    # Malformed CUT_OFF_ENERGY fell back to the stored definition row; valid disk
    # GEOM_MAX_ITER won; omitted XC_FUNCTIONAL stayed omitted.
    assert ran["cut_off_energy"] == ValueWithUnit(500.0, "eV")
    assert ran["geom_max_iter"] == 160
    assert "xc_functional" not in ran


def test_parse_cell_input_file_records_explicit_kpoints_list(tmp_path: Path) -> None:
    from mufinder.app.workflow_controllers.relaxation import _parse_cell_input_file
    from mufinder.castep_io.types import BlockSection

    cell_path = tmp_path / "run.cell"
    cell_path.write_text(
        "%BLOCK LATTICE_CART\nang\n4 0 0\n0 4 0\n0 0 4\n%ENDBLOCK LATTICE_CART\n"
        "%BLOCK POSITIONS_FRAC\nSi 0 0 0\n%ENDBLOCK POSITIONS_FRAC\n"
        "%BLOCK KPOINTS_LIST\n0.0 0.0 0.0 0.5\n0.5 0.5 0.5 0.5\n%ENDBLOCK KPOINTS_LIST\n",
        encoding="utf-8",
    )

    parsed = _parse_cell_input_file(cell_path)

    assert parsed is not None
    assert parsed["kpoints_list"] == BlockSection(
        "kpoints_list",
        ((0.0, 0.0, 0.0, 0.5), (0.5, 0.5, 0.5, 0.5)),
    )
    assert "kpoint_mp_grid" not in parsed
    assert "kpoint_mp_spacing" not in parsed
