"""Tests for :class:`MuonRelaxationController`.

Covers the charge-state-qualified row keys, the pre-submit site check, the
per-charge-state submission groups, ``build_result`` on a real ``-out.cell``,
row parameter edits, continuation, ``validate_artifacts`` and definition
maintenance.
"""

from __future__ import annotations

from mufinder.services.job_monitoring import job_status_word
import copy
import dataclasses
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest

from mufinder.app.relaxation_adapter import FIXED_MUON_CONSTRAINT_NORMALS
from mufinder.castep_io.output_parser import CastepResult
from mufinder.domain.enums import EndReason, JobActivity, JobStatus, WorkflowStage
from mufinder.domain.models import CalculationRun, Job, Structure
from mufinder.services.job_artifacts import ParsedJobArtifacts, collect_job_artifacts
from mufinder.services.project_service import ProjectDocument, ProjectService

from mufinder.app.workflow_controllers.muon_relaxation import (
    MuonRelaxationController,
)
from mufinder.app.workflow_config_codecs import (
    deserialize_muon_relaxation_config,
    muon_relaxation_row_key,
    serialize_muon_relaxation_config,
)

from tests.support.jobs import set_job_state
from tests.support.controllers import (
    ORTHORHOMBIC_LATTICE,
    FakeRelaxationView,
    FakeRowState,
    RecordingBackend,
    RecordingSweepWindow,
    job_with_status,
    make_context,
    muon_host_document,
    stub_muon_deps,
)


# --------------------------------------------------------------------------- #
# MuonRelaxationController
# --------------------------------------------------------------------------- #
#
# The first migration exercising the two base hooks beyond their defaults:
# ``pre_submit_check`` (staged-site/host validation runs BEFORE any submission
# plan is built) and ``submission_groups`` (a mixed job list is split into
# per-charge-state groups, each dispatched separately through the base template
# loop). ``build_result`` carries the richest result logic so far — muon
# position payload (supercell + folded host coordinates), derived structure,
# and the sanctioned source-site mutation — driven below with a REAL
# ``-out.cell`` fixture containing an ``H:mu`` muon.


class _FakeMuonRelaxationView:
    """Minimal MuonRelaxationWidget stand-in for controller tests.

    ``collect_state``/``set_form_state`` store the form state verbatim; see
    :class:`FakeRelaxationView`.
    """

    def __init__(self, form_state: dict | None = None) -> None:
        self.runtime_states: list[dict] = []
        self.form_state: dict = form_state if form_state is not None else {"rows": []}
        self.removed_keys: list[list[str]] = []

    def set_runtime_states(self, states) -> None:
        self.runtime_states.append(dict(states))

    def collect_state(self) -> dict:
        return copy.deepcopy(self.form_state)

    def set_form_state(self, state: dict) -> None:
        self.form_state = copy.deepcopy(state)

    def row_values_to_store(self, key: object, values) -> dict:
        del key
        return dict(values)

    def remove_rows_for_keys(self, keys) -> None:
        self.removed_keys.append(list(keys))

    def shown_config_row(self, key: object):
        """The row as the page would run it: ``shown_rows[key]``, else not listed."""

        return getattr(self, "shown_rows", {}).get(str(key))


_MUON_OUT_CELL_TEXT = """
%BLOCK LATTICE_CART
ang
8.0 0.0 0.0
0.0 8.0 0.0
0.0 0.0 4.0
%ENDBLOCK LATTICE_CART

%BLOCK POSITIONS_FRAC
Si 0.0 0.0 0.0
H:mu 0.3 0.4 0.5
%ENDBLOCK POSITIONS_FRAC
"""


_stub_muon_deps = stub_muon_deps


def _bind_rows(definition, job_by_row) -> None:
    """Store ``job_by_row``'s rows as ``definition``'s configuration, each bound to its job."""

    from mufinder.app.relaxation_types import MuonRelaxationConfig

    rows = tuple(row for row, _job in job_by_row)
    definition.parameters["configuration"] = serialize_muon_relaxation_config(
        MuonRelaxationConfig(rows=rows)
    )
    definition.parameters["job_ids_by_label"] = {
        muon_relaxation_row_key(row): str(job.id) for row, job in job_by_row
    }


def _muon_job(
    service: ProjectService, document: ProjectDocument, label: str, calc_type: str
) -> Job:
    return service.add_job(
        document,
        label=label,
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        calc_type=calc_type,
    )


def _muon_two_row_submission_fixture(service: ProjectService, tmp_path: Path):
    """Document + config with one positive-muon and one muonium row, wired for
    real materialization through expand_muon_relaxation_jobs."""

    from mufinder.app.relaxation_types import MuonRelaxationConfig, MuonRelaxationRow
    from mufinder.domain.models import MuonSite

    document, host = muon_host_document(service, tmp_path)
    site1 = MuonSite(
        label="Site 1",
        status="staged",
        initial_fractional_position=[0.1, 0.2, 0.3],
        source_structure_id=host.id,
    )
    site2 = MuonSite(
        label="Site 2",
        status="staged",
        initial_fractional_position=[0.4, 0.1, 0.2],
        source_structure_id=host.id,
    )
    document.sites[site1.id] = site1
    document.sites[site2.id] = site2

    config = MuonRelaxationConfig(
        rows=(
            MuonRelaxationRow(
                site_id=site1.id,
                label="Site 1",
                initial_fractional_position=(0.1, 0.2, 0.3),
                charge_state="positive_muon",
            ),
            MuonRelaxationRow(
                site_id=site2.id,
                label="Site 2",
                initial_fractional_position=(0.4, 0.1, 0.2),
                charge_state="muonium",
            ),
        )
    )
    output_root = document.project_root / "files" / "muon_relaxation"
    definition = service.register_muon_relaxation_definition(
        document,
        input_structure_id=host.id,
        parameters=serialize_muon_relaxation_config(config),
        output_directory=output_root,
    )
    # The page's saved form holds the same rows.
    document.ui_state["muon_relaxation_form"] = serialize_muon_relaxation_config(config)

    return document, definition, _stub_muon_deps(), output_root


def _muon_parameter_edit_fixture(service: ProjectService, tmp_path: Path):
    """One site staged in BOTH charge states under the same label.

    The two rows share a label, so only the charge-qualified key distinguishes
    them; this is the fixture that proves an edit reaches exactly one row.
    """

    from mufinder.app.relaxation_types import MuonRelaxationConfig, MuonRelaxationRow
    from mufinder.domain.models import MuonSite

    document, host = muon_host_document(service, tmp_path)
    site = MuonSite(
        label="Site 1",
        status="staged",
        initial_fractional_position=[0.1, 0.2, 0.3],
        source_structure_id=host.id,
    )
    document.sites[site.id] = site

    config = MuonRelaxationConfig(
        rows=(
            MuonRelaxationRow(
                site_id=site.id,
                label="Site 1",
                initial_fractional_position=(0.1, 0.2, 0.3),
                charge_state="positive_muon",
                parameter_values={"geom_max_iter": 120},
            ),
            MuonRelaxationRow(
                site_id=site.id,
                label="Site 1",
                initial_fractional_position=(0.1, 0.2, 0.3),
                charge_state="muonium",
                parameter_values={"geom_max_iter": 400},
            ),
        )
    )
    output_root = document.project_root / "files" / "muon_relaxation"
    definition = service.register_muon_relaxation_definition(
        document,
        input_structure_id=host.id,
        parameters=serialize_muon_relaxation_config(config),
        output_directory=output_root,
    )
    job = _muon_job(service, document, "Site 1", "castep_positivemuon_relaxation")
    definition.parameters["job_ids_by_label"] = {"positivemuon:Site 1": str(job.id)}

    view = _FakeMuonRelaxationView(serialize_muon_relaxation_config(config))

    return document, definition, job, _stub_muon_deps(), view, output_root


def _muon_edit_controller(service, document, deps, view, output_root, persists):
    import dataclasses

    context = dataclasses.replace(
        make_context(
            document=document,
            project_service=service,
            definition_output_directory=lambda _defn: output_root,
        ),
        persist_ui_state=lambda **kwargs: persists.append(dict(kwargs)),
    )
    return MuonRelaxationController(context, deps, view)


class TestMuonRelaxationSubmissionEditingAndContinue:
    def test_muon_controller_job_for_label_checks_charge_state_calc_types(
        self, tmp_path: Path
    ) -> None:
        service = ProjectService()
        document, host = muon_host_document(service, tmp_path)
        definition = service.register_muon_relaxation_definition(
            document,
            input_structure_id=host.id,
            parameters={"rows": []},
            output_directory=document.project_root / "files" / "muon_relaxation",
        )
        positive = _muon_job(service, document, "Site 1", "castep_positivemuon_relaxation")
        muonium = _muon_job(service, document, "Site 2", "castep_muonium_relaxation")
        pristine = _muon_job(service, document, "Site 3", "castep_pristine_relaxation")
        definition.parameters["job_ids_by_label"] = {
            "positivemuon:Site 1": str(positive.id),
            # A charge-qualified key bound to the wrong charge state's job.
            "muonium:Site 1": str(positive.id),
            # A bare legacy key accepts any muon-relaxation calc type.
            "Site 2": str(muonium.id),
            "Site 3": str(pristine.id),
        }
        controller = MuonRelaxationController(
            make_context(document=document), _stub_muon_deps(), _FakeMuonRelaxationView()
        )

        assert controller.active_definition() is definition
        assert controller.job_for_label(definition, "Site 1", "positive_muon") is positive
        assert controller.job_for_label(definition, "Site 1", "muonium") is None
        assert controller.job_for_label(definition, "Site 2", "positive_muon") is muonium
        assert controller.job_for_label(definition, "Site 2") is muonium
        assert controller.job_for_label(definition, "Site 3") is None

    def test_muon_controller_handles_both_charge_state_calc_types(self, tmp_path: Path) -> None:
        service = ProjectService()
        document, _host = muon_host_document(service, tmp_path)
        controller = MuonRelaxationController(
            make_context(document=document), _stub_muon_deps(), _FakeMuonRelaxationView()
        )
        positive = _muon_job(service, document, "s1", "castep_positivemuon_relaxation")
        muonium = _muon_job(service, document, "s2", "castep_muonium_relaxation")
        pristine = service.add_job(
            document,
            label="p",
            workflow_stage=WorkflowStage.PRISTINE_RELAXATION,
            calc_type="castep_pristine_relaxation",
        )
        assert controller.handles_job(positive) is True
        assert controller.handles_job(muonium) is True
        # Pristine relaxation is owned by its own controller, not this one.
        assert controller.handles_job(pristine) is False

    def test_muon_controller_ready_predicate_matches_bare_and_qualified_labels(self) -> None:
        controller = MuonRelaxationController(
            make_context(), _stub_muon_deps(), _FakeMuonRelaxationView()
        )
        states = {
            "muonium:Site 1": FakeRowState("ready"),
            "positivemuon:Site 2": FakeRowState("running"),
        }
        # Charge-qualified keys match their own state only.
        assert controller.is_ready(states, "muonium:Site 1") is True
        assert controller.is_ready(states, "positivemuon:Site 2") is False
        # A bare label matches any charge-qualified key ending in ":{label}".
        assert controller.is_ready(states, "Site 1") is True
        assert controller.is_ready(states, "Site 2") is False
        # The shared ready set: unsubmitted rows and rows whose job ended.
        for status in ("defined", "not generated", "failed", "stopped", "cancelled"):
            assert controller.is_ready({"s": FakeRowState(status)}, "s") is True
        assert controller.is_ready({"s": FakeRowState("completed")}, "s") is False

    def test_muon_controller_refresh_view_without_document_clears_rows(self) -> None:
        view = _FakeMuonRelaxationView()
        controller = MuonRelaxationController(make_context(document=None), _stub_muon_deps(), view)
        controller.refresh_view()
        assert view.runtime_states == [{}]

    def test_muon_controller_pre_submit_check_blocks_submission(self, tmp_path: Path) -> None:
        """An unresolved staged-site/host mismatch silently refuses the submission:
        no submission plan is built, no jobs are materialized or dispatched, and no
        'no ready jobs' dialog appears."""

        from mufinder.domain.models import CalculationDefinition, MuonSite, Structure

        service = ProjectService()
        document, host = muon_host_document(service, tmp_path)
        other = Structure(
            label="Other",
            lattice_vectors=[[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]],
            species=["Si"],
            fractional_positions=[[0.0, 0.0, 0.0]],
        )
        service.add_structure(document, other)
        # The staged site was generated for a different host than the active one.
        site = MuonSite(
            label="Site 1",
            status="staged",
            initial_fractional_position=[0.1, 0.2, 0.3],
            source_structure_id=other.id,
        )
        document.sites[site.id] = site
        definition = CalculationDefinition(
            workflow_stage=WorkflowStage.MUON_RELAXATION,
            calc_type="castep_muon_relaxation",
            parameters={},
            input_structure_ids=[host.id],
            input_site_ids=[site.id],
        )
        document.calculations[definition.id] = definition

        mismatches: list[object] = []
        form_config_calls: list[bool] = []

        class _CountingView(_FakeMuonRelaxationView):
            def collect_state(self) -> dict:
                form_config_calls.append(True)
                return super().collect_state()

        deps = _stub_muon_deps(
            handle_site_host_mismatch=lambda mismatch: (mismatches.append(mismatch), False)[1],
        )
        local = RecordingBackend()
        infos: list[tuple[str, str]] = []
        context = make_context(
            document=document, project_service=service, local_backend=local, infos=infos
        )
        controller = MuonRelaxationController(context, deps, _CountingView())

        controller.submit(["positivemuon:Site 1"], target="local")

        assert len(mismatches) == 1  # the host check ran and surfaced the mismatch
        assert local.calls == []  # nothing dispatched
        assert infos == []  # the refusal is silent (no "no ready jobs" dialog)
        assert form_config_calls == []  # no submission plan was even built
        assert document.jobs == {}  # nothing materialized

    def test_muon_controller_pre_submit_check_passes_when_sites_match_host(
        self,
        tmp_path: Path,
    ) -> None:
        from mufinder.domain.models import CalculationDefinition, MuonSite

        service = ProjectService()
        document, host = muon_host_document(service, tmp_path)
        site = MuonSite(
            label="Site 1",
            status="staged",
            initial_fractional_position=[0.1, 0.2, 0.3],
            source_structure_id=host.id,
        )
        document.sites[site.id] = site
        definition = CalculationDefinition(
            workflow_stage=WorkflowStage.MUON_RELAXATION,
            calc_type="castep_muon_relaxation",
            parameters={},
            input_structure_ids=[host.id],
            input_site_ids=[site.id],
        )
        document.calculations[definition.id] = definition

        mismatches: list[object] = []
        deps = _stub_muon_deps(
            handle_site_host_mismatch=lambda mismatch: (mismatches.append(mismatch), False)[1],
        )
        local = RecordingBackend()
        infos: list[tuple[str, str]] = []
        context = make_context(
            document=document, project_service=service, local_backend=local, infos=infos
        )
        controller = MuonRelaxationController(context, deps, _FakeMuonRelaxationView())

        controller.submit(["positivemuon:Site 1"], target="local")

        # No mismatch dialog; the check passed and the plan ran (and found no
        # configured rows, hence the standard no-ready dialog).
        assert mismatches == []
        assert infos == [("No ready jobs", MuonRelaxationController.no_ready_message)]
        assert local.calls == []

    def test_muon_controller_submission_groups_split_by_charge_state(self, tmp_path: Path) -> None:
        service = ProjectService()
        document, _host = muon_host_document(service, tmp_path)
        controller = MuonRelaxationController(
            make_context(document=document), _stub_muon_deps(), _FakeMuonRelaxationView()
        )
        pos_a = _muon_job(service, document, "a", "castep_positivemuon_relaxation")
        mu_b = _muon_job(service, document, "b", "castep_muonium_relaxation")
        pos_c = _muon_job(service, document, "c", "castep_positivemuon_relaxation")

        # Mixed list splits into positive-muon group first, then muonium, no extra
        # kwargs. ``submission_groups`` no longer dedupes by id — the submission
        # coordinator's plan already does that before this hook runs — so a duplicate
        # job id passed straight to this hook is preserved within its charge-state
        # group rather than collapsed.
        groups = controller.submission_groups([pos_a, mu_b, pos_c, pos_a])
        assert groups == [([pos_a, pos_c, pos_a], {}), ([mu_b], {})]

        # A single-charge-state list yields one group (no empty groups).
        assert controller.submission_groups([mu_b]) == [([mu_b], {})]

    def test_muon_controller_materialize_writes_charge_prefixed_mappings_and_persists(
        self,
        tmp_path: Path,
    ) -> None:
        import dataclasses

        service = ProjectService()
        document, definition, deps, output_root = _muon_two_row_submission_fixture(
            service, tmp_path
        )
        persists: list[dict] = []
        context = dataclasses.replace(
            make_context(
                document=document,
                project_service=service,
                definition_output_directory=lambda _defn: output_root,
            ),
            persist_ui_state=lambda **kwargs: persists.append(dict(kwargs)),
        )
        controller = MuonRelaxationController(context, deps, _FakeMuonRelaxationView())

        jobs = controller.materialize(["muonium:Site 2"])

        assert [job.calc_type for job in jobs] == ["castep_muonium_relaxation"]
        assert [job.label for job in jobs] == ["Site 2"]
        mapping = definition.parameters["job_ids_by_label"]
        seed_mapping = definition.parameters["job_seed_names_by_label"]
        assert mapping == {"muonium:Site 2": str(jobs[0].id)}
        assert set(seed_mapping) == {"muonium:Site 2"}
        # Rendered inputs were written under the charge-state root.
        seed = seed_mapping["muonium:Site 2"]
        job_dir = output_root / "muonium" / seed
        assert (job_dir / f"{seed}.cell").exists()
        assert (job_dir / f"{seed}.param").exists()
        # The document was persisted with the muon-specific failure message.
        assert persists == [
            {"failure_message": "Muon relaxation jobs were generated, but autosave failed."}
        ]

    def test_muon_controller_submit_local_splits_groups_across_backend_calls(
        self,
        tmp_path: Path,
    ) -> None:
        service = ProjectService()
        document, definition, deps, output_root = _muon_two_row_submission_fixture(
            service, tmp_path
        )
        local = RecordingBackend()
        cluster = RecordingBackend()
        context = make_context(
            document=document,
            project_service=service,
            local_backend=local,
            cluster_backend=cluster,
            definition_output_directory=lambda _defn: output_root,
        )
        controller = MuonRelaxationController(context, deps, _FakeMuonRelaxationView())

        controller.submit(["positivemuon:Site 1", "muonium:Site 2"], target="local")

        assert cluster.calls == []
        # One backend call per charge-state group: positive muon first, then muonium.
        assert len(local.calls) == 2
        first_group, first_extras = local.calls[0]
        second_group, second_extras = local.calls[1]
        # Each group creates its jobs only once its own submission is accepted.
        assert list(first_extras) == list(second_extras) == ["on_accepted"]
        assert [job.calc_type for job in first_group] == ["castep_positivemuon_relaxation"]
        assert [job.label for job in first_group] == ["Site 1"]
        assert [job.calc_type for job in second_group] == ["castep_muonium_relaxation"]
        assert [job.label for job in second_group] == ["Site 2"]
        # Both jobs were recorded under charge-prefixed mapping keys.
        mapping = definition.parameters["job_ids_by_label"]
        assert set(mapping) == {"positivemuon:Site 1", "muonium:Site 2"}

    def test_muon_controller_update_row_parameters_touches_only_the_charge_state_row(
        self,
        tmp_path: Path,
    ) -> None:
        service = ProjectService()
        document, definition, job, deps, view, output_root = _muon_parameter_edit_fixture(
            service, tmp_path
        )
        definitions_before = set(document.calculations)
        persists: list[dict] = []
        controller = _muon_edit_controller(service, document, deps, view, output_root, persists)

        assert (
            controller.update_row_parameters("positivemuon:Site 1", {"geom_max_iter": 500}) is True
        )

        assert set(document.calculations) == definitions_before
        assert document.calculations[definition.id] is definition
        assert definition.parameters["job_ids_by_label"] == {"positivemuon:Site 1": str(job.id)}
        assert controller.jobs_for_keys(["positivemuon:Site 1"]) == [job]

        config = deserialize_muon_relaxation_config(definition.parameters["configuration"])
        by_charge = {row.charge_state: row for row in config.rows}
        assert by_charge["positive_muon"].parameter_values == {"geom_max_iter": 500}
        # The muonium row shares the label and is left untouched.
        assert by_charge["muonium"].parameter_values == {"geom_max_iter": 400}

        form_by_charge = {row["charge_state"]: row for row in view.form_state["rows"]}
        assert form_by_charge["positive_muon"]["parameter_values"] == {"geom_max_iter": 500}
        assert form_by_charge["muonium"]["parameter_values"] == {"geom_max_iter": 400}
        assert document.ui_state["muon_relaxation_form"] == view.form_state
        assert persists == [
            {"failure_message": ("Muon relaxation parameters were updated, but autosave failed.")}
        ]

    def test_muon_controller_update_row_parameters_rejects_bare_label(
        self,
        tmp_path: Path,
    ) -> None:
        """A bare label is ambiguous when two charge states share it, so it is
        refused rather than applied to whichever row matches first."""

        service = ProjectService()
        document, definition, _job, deps, view, output_root = _muon_parameter_edit_fixture(
            service, tmp_path
        )
        before = copy.deepcopy(definition.parameters["configuration"])
        persists: list[dict] = []
        controller = _muon_edit_controller(service, document, deps, view, output_root, persists)

        assert controller.update_row_parameters("Site 1", {"geom_max_iter": 500}) is False

        assert definition.parameters["configuration"] == before
        assert persists == []

    def test_muon_controller_update_row_parameters_edits_the_second_charge_state_row(
        self,
        tmp_path: Path,
    ) -> None:
        """The mirror reaches the muonium row (second in both the definition and the
        form) without disturbing the bound positive-muon row."""

        service = ProjectService()
        document, definition, job, deps, view, output_root = _muon_parameter_edit_fixture(
            service, tmp_path
        )
        persists: list[dict] = []
        controller = _muon_edit_controller(service, document, deps, view, output_root, persists)

        assert controller.update_row_parameters("muonium:Site 1", {"geom_max_iter": 700}) is True

        config = deserialize_muon_relaxation_config(definition.parameters["configuration"])
        by_charge = {row.charge_state: row for row in config.rows}
        assert by_charge["positive_muon"].parameter_values == {"geom_max_iter": 120}
        assert by_charge["muonium"].parameter_values == {"geom_max_iter": 700}
        assert definition.parameters["job_ids_by_label"] == {"positivemuon:Site 1": str(job.id)}
        form_by_charge = {row["charge_state"]: row for row in view.form_state["rows"]}
        assert form_by_charge["positive_muon"]["parameter_values"] == {"geom_max_iter": 120}
        assert form_by_charge["muonium"]["parameter_values"] == {"geom_max_iter": 700}

    def test_muon_controller_update_row_parameters_without_definition_or_config(
        self,
        tmp_path: Path,
    ) -> None:
        service = ProjectService()
        document, definition, _job, deps, view, output_root = _muon_parameter_edit_fixture(
            service, tmp_path
        )
        persists: list[dict] = []

        controller = _muon_edit_controller(service, document, deps, view, output_root, persists)

        del document.calculations[definition.id]
        assert (
            controller.update_row_parameters("positivemuon:Site 1", {"geom_max_iter": 500}) is False
        )

        document.calculations[definition.id] = definition
        definition.parameters["configuration"] = None
        assert (
            controller.update_row_parameters("positivemuon:Site 1", {"geom_max_iter": 500}) is False
        )
        assert persists == []

    def test_muon_controller_update_row_parameters_without_the_row_in_the_form(
        self,
        tmp_path: Path,
    ) -> None:
        """With no form row to mirror into, the caller's own values are stored; see
        the pristine equivalent."""

        service = ProjectService()
        document, definition, job, deps, view, output_root = _muon_parameter_edit_fixture(
            service, tmp_path
        )
        view.form_state = {"rows": []}
        persists: list[dict] = []
        controller = _muon_edit_controller(service, document, deps, view, output_root, persists)

        assert (
            controller.update_row_parameters("positivemuon:Site 1", {"geom_max_iter": 500}) is True
        )

        config = deserialize_muon_relaxation_config(definition.parameters["configuration"])
        by_charge = {row.charge_state: row for row in config.rows}
        assert by_charge["positive_muon"].parameter_values == {"geom_max_iter": 500}
        assert by_charge["muonium"].parameter_values == {"geom_max_iter": 400}
        assert definition.parameters["job_ids_by_label"] == {"positivemuon:Site 1": str(job.id)}
        assert view.form_state["rows"] == []
        assert "muon_relaxation_form" not in document.ui_state

    def test_muon_controller_materialize_after_edit_rewrites_same_directory(
        self,
        tmp_path: Path,
    ) -> None:
        service = ProjectService()
        document, definition, job, deps, view, output_root = _muon_parameter_edit_fixture(
            service, tmp_path
        )
        persists: list[dict] = []
        controller = _muon_edit_controller(service, document, deps, view, output_root, persists)

        assert controller.materialize(["positivemuon:Site 1"]) == [job]
        seed_mapping_before = dict(definition.parameters["job_seed_names_by_label"])
        seed = seed_mapping_before["positivemuon:Site 1"]
        param_path = output_root / "positivemuon" / seed / f"{seed}.param"
        assert "GEOM_MAX_ITER : 120" in param_path.read_text(encoding="utf-8")

        job.status = JobStatus.ENDED
        job.end_reason = EndReason.UNKNOWN
        assert (
            controller.update_row_parameters("positivemuon:Site 1", {"geom_max_iter": 500}) is True
        )
        job.status = JobStatus.DEFINED

        assert controller.materialize(["positivemuon:Site 1"]) == [job]

        assert list(document.jobs) == [job.id]
        assert definition.parameters["job_ids_by_label"] == {"positivemuon:Site 1": str(job.id)}
        # A changed seed name would relocate the directory and orphan the preserved
        # remote directory.
        assert definition.parameters["job_seed_names_by_label"] == seed_mapping_before
        rendered = param_path.read_text(encoding="utf-8")
        assert "GEOM_MAX_ITER : 500" in rendered
        assert "GEOM_MAX_ITER : 120" not in rendered

    def test_muon_controller_build_states_keeps_job_after_parameter_edit(
        self,
        tmp_path: Path,
    ) -> None:
        service = ProjectService()
        document, _definition, job, deps, view, output_root = _muon_parameter_edit_fixture(
            service, tmp_path
        )
        job.status = JobStatus.COMPLETED
        persists: list[dict] = []
        controller = _muon_edit_controller(service, document, deps, view, output_root, persists)
        before = controller.build_states()
        assert before["positivemuon:Site 1"].job_id == job.id

        assert (
            controller.update_row_parameters("positivemuon:Site 1", {"geom_max_iter": 500}) is True
        )

        after = controller.build_states()
        assert after["positivemuon:Site 1"].job_id == job.id
        assert after["positivemuon:Site 1"].status == JobStatus.COMPLETED.value

    def test_muon_controller_row_is_continuable_uses_charge_qualified_key(
        self,
        tmp_path: Path,
    ) -> None:
        """Finding 8: gating reads the job's real status, never displayed text —
        a dismissed FAILED job (which *displays* "ready") is still continuable.
        The charge-qualified key (finding 7) is what actually resolves to the
        right row's job here; see ``test_muon_controller_continue_job_rejects_bare_label``
        for the strict charge-qualification check ``continue_job`` performs (a
        bare label happens to still resolve to *a* job through the pre-existing
        ``jobs_for_keys`` label-matching fallback, so ``row_is_continuable`` alone
        is not that safety net)."""

        from mufinder.domain.models import utc_now

        service = ProjectService()
        document, _definition, job, deps, view, output_root = _muon_parameter_edit_fixture(
            service, tmp_path
        )
        persists: list[dict] = []
        controller = _muon_edit_controller(service, document, deps, view, output_root, persists)

        job.status = JobStatus.ACTIVE
        job.activity = JobActivity.RUNNING
        assert controller.row_is_continuable("positivemuon:Site 1") is False

        for status in (
            JobStatus.COMPLETED,
            "failed",
            "stopped",
            "cancelled",
        ):
            set_job_state(job, status)
            assert controller.row_is_continuable("positivemuon:Site 1") is True

        job.status = JobStatus.ENDED
        job.end_reason = EndReason.UNKNOWN
        job.dismissed_at = utc_now()
        assert controller.row_is_continuable("positivemuon:Site 1") is True

        # The muonium row shares the label but has no bound job of its own.
        assert controller.row_is_continuable("muonium:Site 1") is False

    def test_muon_controller_render_row_inputs_previews_without_persisting(
        self,
        tmp_path: Path,
    ) -> None:
        service = ProjectService()
        document, definition, _job, deps, view, output_root = _muon_parameter_edit_fixture(
            service, tmp_path
        )
        persists: list[dict] = []
        controller = _muon_edit_controller(service, document, deps, view, output_root, persists)
        before = copy.deepcopy(definition.parameters["configuration"])

        inputs = controller.render_row_inputs(
            "positivemuon:Site 1", {"geom_max_iter": 777, "kpoint_mp_grid": (3, 3, 3)}, ()
        )

        assert inputs is not None
        assert "GEOM_MAX_ITER : 777" in inputs.param
        assert "KPOINT_MP_GRID 3 3 3" in inputs.cell
        assert definition.parameters["configuration"] == before
        assert controller.render_row_inputs("unknown:Site 1", {}, ()) is None

    def test_muon_controller_continue_job_returns_to_defined_and_rewrites_directory(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from mufinder.app.workflow_controllers import relaxation as relaxation_module
        from mufinder.domain.models import utc_now

        reconciled: list[list] = []
        monkeypatch.setattr(
            relaxation_module,
            "release_and_reconcile_relaxations",
            lambda _document, jobs: reconciled.append(list(jobs)) or (),
        )

        service = ProjectService()
        document, definition, job, deps, view, output_root = _muon_parameter_edit_fixture(
            service, tmp_path
        )
        persists: list[dict] = []
        controller = _muon_edit_controller(service, document, deps, view, output_root, persists)
        controller.materialize(["positivemuon:Site 1"])
        seed_mapping_before = dict(definition.parameters["job_seed_names_by_label"])
        seed = seed_mapping_before["positivemuon:Site 1"]
        param_path = output_root / "positivemuon" / seed / f"{seed}.param"
        assert "GEOM_MAX_ITER : 120" in param_path.read_text(encoding="utf-8")

        job.status = JobStatus.ENDED
        job.end_reason = EndReason.UNKNOWN
        job.execution_target = "myhpc"
        job.remote_directory = "/scratch/user/site1"
        job.remote_job_id = "999"
        job.error_message = "boom"
        job.dismissed_at = utc_now()

        continued = controller.continue_job("positivemuon:Site 1", {"geom_max_iter": 500})

        assert continued is job
        assert job.status == JobStatus.DEFINED
        # The stopping sites follow the relaxation that is no longer complete.
        assert reconciled == [[job]]
        assert job.remote_directory == "/scratch/user/site1"
        assert job.remote_job_id is None
        assert job.error_message is None
        assert job.dismissed_at is None

        assert list(document.jobs) == [job.id]
        assert definition.parameters["job_ids_by_label"] == {"positivemuon:Site 1": str(job.id)}
        # A changed seed name would relocate the directory and orphan the
        # preserved remote directory.
        assert definition.parameters["job_seed_names_by_label"] == seed_mapping_before
        rendered = param_path.read_text(encoding="utf-8")
        assert "GEOM_MAX_ITER : 500" in rendered
        assert "GEOM_MAX_ITER : 120" not in rendered

        continuation = next(
            record for record in document.provenance if record.action == "job_continuation"
        )
        assert continuation.job_id == job.id
        assert continuation.parameters["remote_directory"] == "/scratch/user/site1"

    def test_muon_controller_continue_job_rejects_non_continuable_job_without_mutating(
        self,
        tmp_path: Path,
    ) -> None:
        service = ProjectService()
        document, definition, job, deps, view, output_root = _muon_parameter_edit_fixture(
            service, tmp_path
        )
        persists: list[dict] = []
        controller = _muon_edit_controller(service, document, deps, view, output_root, persists)
        before = copy.deepcopy(definition.parameters["configuration"])

        job.status = JobStatus.ACTIVE
        job.activity = JobActivity.RUNNING
        assert controller.continue_job("positivemuon:Site 1", {"geom_max_iter": 500}) is None

        assert job_status_word(job) == "running"
        assert definition.parameters["configuration"] == before
        assert not any(record.action == "job_continuation" for record in document.provenance)

    def test_muon_controller_continue_job_rejects_imported_job_without_mutating(
        self,
        tmp_path: Path,
    ) -> None:
        from mufinder.domain.constants import IMPORTED_JOB_TAG

        service = ProjectService()
        document, definition, job, deps, view, output_root = _muon_parameter_edit_fixture(
            service, tmp_path
        )
        persists: list[dict] = []
        controller = _muon_edit_controller(service, document, deps, view, output_root, persists)
        before_config = copy.deepcopy(definition.parameters["configuration"])
        before_form = copy.deepcopy(view.form_state)

        job.status = JobStatus.COMPLETED
        job.tags = [*job.tags, IMPORTED_JOB_TAG]
        assert controller.row_is_continuable("positivemuon:Site 1") is False

        assert controller.continue_job("positivemuon:Site 1", {"geom_max_iter": 500}) is None

        assert job.status == JobStatus.COMPLETED
        assert definition.parameters["configuration"] == before_config
        assert view.form_state == before_form
        assert persists == []
        assert not any(record.action == "job_continuation" for record in document.provenance)

    def test_muon_controller_continue_job_rejects_bare_label(self, tmp_path: Path) -> None:
        service = ProjectService()
        document, definition, job, deps, view, output_root = _muon_parameter_edit_fixture(
            service, tmp_path
        )
        persists: list[dict] = []
        controller = _muon_edit_controller(service, document, deps, view, output_root, persists)
        before = copy.deepcopy(definition.parameters["configuration"])

        job.status = JobStatus.ENDED
        job.end_reason = EndReason.UNKNOWN
        assert controller.continue_job("Site 1", {"geom_max_iter": 500}) is None

        assert job_status_word(job) == "failed"
        assert definition.parameters["configuration"] == before

    def test_muon_controller_continue_job_returns_none_when_materialize_fails(
        self,
        tmp_path: Path,
    ) -> None:
        """Muon counterpart of the pristine "materialize can fail silently" check
        above (audit finding 1)."""

        service = ProjectService()
        document, definition, job, deps, view, output_root = _muon_parameter_edit_fixture(
            service, tmp_path
        )
        persists: list[dict] = []
        controller = _muon_edit_controller(service, document, deps, view, output_root, persists)
        controller.materialize(["positivemuon:Site 1"])
        seed_mapping_before = dict(definition.parameters["job_seed_names_by_label"])
        seed = seed_mapping_before["positivemuon:Site 1"]
        param_path = output_root / "positivemuon" / seed / f"{seed}.param"
        original_rendered = param_path.read_text(encoding="utf-8")

        job.status = JobStatus.ENDED
        job.end_reason = EndReason.UNKNOWN
        job.remote_directory = "/scratch/user/site1"
        controller.materialize = lambda *_args, **_kwargs: []

        result = controller.continue_job("positivemuon:Site 1", {"geom_max_iter": 500})

        assert result is None
        config = deserialize_muon_relaxation_config(definition.parameters["configuration"])
        by_charge = {row.charge_state: row for row in config.rows}
        assert by_charge["positive_muon"].parameter_values == {"geom_max_iter": 500}
        assert job.status == JobStatus.ENDED
        assert job.end_reason == EndReason.UNKNOWN
        assert job.remote_directory == "/scratch/user/site1"
        assert param_path.read_text(encoding="utf-8") == original_rendered
        assert not any(record.action == "job_continuation" for record in document.provenance)

    def test_muon_controller_continue_job_clears_grouped_analysis_and_unpins(
        self, tmp_path: Path
    ) -> None:
        from mufinder.domain.charge_states import POSITIVE_MUON_CHARGE_STATE
        from mufinder.domain.models import CalculationDefinition
        from mufinder.services.analysis_grouping import has_applied_grouping
        from mufinder.services.analysis_workspaces import (
            find_analysis_workspace,
            pin_analysis_workspace,
            set_analysis_workspaces,
        )
        from mufinder.services.muon_sites_summary import muon_sites_summary_snapshots
        from mufinder.services.stopping_sites import STALE_RELAXATION_REASON, stopping_sites
        from mufinder.workflow.hyperfine import HYPERFINE_SET_CALC_TYPE
        from tests.support.muon_sites import (
            ClusterSpec,
            attach_completed_relaxation_result,
            clustered_workspace,
        )

        service = ProjectService()
        document, _definition, job, deps, view, output_root = _muon_parameter_edit_fixture(
            service, tmp_path
        )
        persists: list[dict] = []
        controller = _muon_edit_controller(service, document, deps, view, output_root, persists)
        controller.materialize(["positivemuon:Site 1"])

        host = document.structures[document.project.host_structure_id]
        site = next(iter(document.sites.values()))
        attach_completed_relaxation_result(document, host, site, job)
        workspace = clustered_workspace(
            host,
            [ClusterSpec(1, job.id, (0.25, 0.25, 0.25), 0.0, "8c")],
        )
        workspace["clustering"]["tolerance_scan"] = [{"tolerance": 0.5, "clusters": 1}]
        set_analysis_workspaces(document, [workspace])
        pin_analysis_workspace(document, workspace["id"])
        assert POSITIVE_MUON_CHARGE_STATE in muon_sites_summary_snapshots(document)
        record = next(
            item for item in stopping_sites(document) if item.representative_job_id == job.id
        )
        assert record.pinned
        assert record.source_key
        document.calculations[uuid4()] = CalculationDefinition(
            workflow_stage=WorkflowStage.HYPERFINE_COUPLING,
            calc_type=HYPERFINE_SET_CALC_TYPE,
            parameters={
                "configuration": {
                    "sources": [{"key": record.source_key, "label": "Site 1"}],
                    "selected_sources": [record.source_key],
                }
            },
        )

        continued = controller.continue_job("positivemuon:Site 1", {"geom_max_iter": 400})

        assert continued is job
        assert job.status == JobStatus.DEFINED
        updated = find_analysis_workspace(document, workspace["id"])
        assert updated is not None
        assert updated["job_ids"] == []
        assert not has_applied_grouping(updated["clustering"])
        assert updated["clustering"]["tolerance_scan"] == []
        assert muon_sites_summary_snapshots(document) == {}
        kept = document.stopping_sites[record.id]
        assert kept.stale_reason == STALE_RELAXATION_REASON
        assert not kept.pinned
        assert not any(item.pinned for item in document.stopping_sites.values())

    def test_muon_controller_continue_job_keeps_grouping_when_materialize_or_write_fails(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        from mufinder.app.workflow_controllers.relaxation import ContinuationInputWriteError
        from mufinder.domain.charge_states import POSITIVE_MUON_CHARGE_STATE
        from mufinder.services.analysis_grouping import has_applied_grouping
        from mufinder.services.analysis_workspaces import (
            find_analysis_workspace,
            pin_analysis_workspace,
            set_analysis_workspaces,
        )
        from mufinder.services.muon_sites_summary import muon_sites_summary_snapshots
        from tests.support.muon_sites import ClusterSpec, clustered_workspace

        service = ProjectService()
        document, _definition, job, deps, view, output_root = _muon_parameter_edit_fixture(
            service, tmp_path
        )
        persists: list[dict] = []
        controller = _muon_edit_controller(service, document, deps, view, output_root, persists)
        controller.materialize(["positivemuon:Site 1"])

        host = document.structures[document.project.host_structure_id]
        job.status = JobStatus.COMPLETED
        workspace = clustered_workspace(
            host,
            [ClusterSpec(1, job.id, (0.25, 0.25, 0.25), 0.0, "8c")],
        )
        set_analysis_workspaces(document, [workspace])
        pin_analysis_workspace(document, workspace["id"])
        service.save_project(document)
        persists.clear()

        # 1. Materialize returns empty -> job stays COMPLETED; workspace/grouping/pin stay intact.
        real_materialize = controller.materialize
        controller.materialize = lambda *_args, **_kwargs: []
        assert controller.continue_job("positivemuon:Site 1", {"geom_max_iter": 400}) is None
        assert job.status == JobStatus.COMPLETED
        ws = find_analysis_workspace(document, workspace["id"])
        assert ws is not None and ws["job_ids"] == [str(job.id)]
        assert has_applied_grouping(ws["clustering"])
        assert POSITIVE_MUON_CHARGE_STATE in muon_sites_summary_snapshots(document)

        # 2. Materialize raises OSError -> job is restored to COMPLETED; workspace/grouping/pin stay intact.
        controller.materialize = lambda *_args, **_kwargs: (_ for _ in ()).throw(
            OSError("no space")
        )
        with pytest.raises(OSError, match="no space"):
            controller.continue_job("positivemuon:Site 1", {"geom_max_iter": 425})
        assert job.status == JobStatus.COMPLETED
        ws = find_analysis_workspace(document, workspace["id"])
        assert ws is not None and ws["job_ids"] == [str(job.id)]
        assert has_applied_grouping(ws["clustering"])
        assert POSITIVE_MUON_CHARGE_STATE in muon_sites_summary_snapshots(document)

        # 3. write_continuation_inputs raises OSError -> job stays COMPLETED, no materialize autosave
        # ran, and reloading from disk keeps the job COMPLETED inside its grouped, pinned analysis.
        controller.materialize = real_materialize
        persists.clear()
        with pytest.raises(ContinuationInputWriteError, match="read-only"):
            controller.continue_job(
                "positivemuon:Site 1",
                {"geom_max_iter": 450},
                write_continuation_inputs=lambda _j: (_ for _ in ()).throw(OSError("read-only")),
            )
        assert job.status == JobStatus.COMPLETED
        assert len(persists) == 1  # only update_row_parameters autosaved, not materialize
        ws = find_analysis_workspace(document, workspace["id"])
        assert ws is not None and ws["job_ids"] == [str(job.id)]
        assert has_applied_grouping(ws["clustering"])
        assert POSITIVE_MUON_CHARGE_STATE in muon_sites_summary_snapshots(document)
        reloaded = service.load_project(document.project_root)
        assert reloaded.jobs[job.id].status == JobStatus.COMPLETED
        reloaded_ws = find_analysis_workspace(reloaded, workspace["id"])
        assert reloaded_ws is not None and reloaded_ws["job_ids"] == [str(job.id)]
        assert has_applied_grouping(reloaded_ws["clustering"])
        assert POSITIVE_MUON_CHARGE_STATE in muon_sites_summary_snapshots(reloaded)

        # 4. record_job_continuation raises OSError -> error is logged, job stays DEFINED,
        # workspace/grouping/pin ARE cleared, and continuation autosave runs.
        def fail_record(*_args, **_kwargs) -> None:
            raise OSError("disk full")

        service.record_job_continuation = fail_record  # type: ignore[method-assign]
        with caplog.at_level("ERROR"):
            continued = controller.continue_job("positivemuon:Site 1", {"geom_max_iter": 500})
        assert continued is job
        assert job.status == JobStatus.DEFINED
        assert "Could not record continuation of job" in caplog.text
        ws = find_analysis_workspace(document, workspace["id"])
        assert ws is not None and ws["job_ids"] == []
        assert not has_applied_grouping(ws["clustering"])
        assert muon_sites_summary_snapshots(document) == {}

    def test_muon_controller_submit_cluster_reaches_cluster_backend(self, tmp_path: Path) -> None:
        service = ProjectService()
        document, _definition, deps, output_root = _muon_two_row_submission_fixture(
            service, tmp_path
        )
        local = RecordingBackend()
        cluster = RecordingBackend()
        context = make_context(
            document=document,
            project_service=service,
            local_backend=local,
            cluster_backend=cluster,
            definition_output_directory=lambda _defn: output_root,
        )
        controller = MuonRelaxationController(context, deps, _FakeMuonRelaxationView())

        controller.submit(["positivemuon:Site 1", "muonium:Site 2"], target="cluster")

        assert local.calls == []
        assert [[job.calc_type for job in group] for group, _extras in cluster.calls] == [
            ["castep_positivemuon_relaxation"],
            ["castep_muonium_relaxation"],
        ]

    def test_muon_controller_build_result_records_position_structure_and_site_mutation(
        self,
        tmp_path: Path,
    ) -> None:
        """build_result with a REAL -out.cell containing an H:mu muon contributes
        the lattice + folded-position payload, creates the derived structure, and
        mutates the source site (the sanctioned document side effect)."""

        from mufinder.app.relaxation_types import MuonRelaxationRow
        from mufinder.domain.models import CalculationDefinition, MuonSite

        service = ProjectService()
        document, host = muon_host_document(service, tmp_path)
        site = MuonSite(
            label="Shared Site",
            status="staged",
            initial_fractional_position=[0.1, 0.2, 0.3],
            source_structure_id=host.id,
        )
        document.sites[site.id] = site

        row = MuonRelaxationRow(
            site_id=site.id,
            label="Shared Site",
            initial_fractional_position=(0.1, 0.2, 0.3),
            charge_state="muonium",
            supercell_matrix=((2, 0, 0), (0, 2, 0), (0, 0, 1)),
        )
        definition = CalculationDefinition(
            workflow_stage=WorkflowStage.MUON_RELAXATION,
            calc_type="castep_muon_relaxation",
            parameters={},
            input_structure_ids=[host.id],
            input_site_ids=[site.id],
        )
        document.calculations[definition.id] = definition

        job = _muon_job(service, document, "Shared Site", "castep_muonium_relaxation")
        run = CalculationRun(job_id=job.id)
        document.runs[run.id] = run

        # A REAL -out.cell fixture (2x2x1 supercell of the 4 A host) on disk, fed
        # through the controller's parse + position-extraction helpers. As a
        # spin-polarised muonium run, it echoes its SPIN= values.
        output_dir = tmp_path / "job_out"
        output_dir.mkdir()
        spin_cell_text = _MUON_OUT_CELL_TEXT.replace(
            "Si 0.0 0.0 0.0", "Si 0.0 0.0 0.0 SPIN= 1.5"
        ).replace("H:mu 0.3 0.4 0.5", "H:mu 0.3 0.4 0.5 SPIN= 1.0")
        (output_dir / f"{job.label}-out.cell").write_text(spin_cell_text, encoding="utf-8")

        _bind_rows(definition, [(row, job)])
        context = make_context(
            document=document,
            project_service=service,
            job_output_directory=lambda _job: output_dir,
        )
        controller = MuonRelaxationController(context, _stub_muon_deps(), _FakeMuonRelaxationView())

        parsed = CastepResult(completed=True, total_energy=-12.0, warnings=())
        artifacts = collect_job_artifacts(output_dir, job.label, want_out_cell=True)
        result = controller.build_result(job, parsed, run, artifacts)

        # Relaxed supercell lattice payload.
        assert result.payload["lattice_a"] == pytest.approx(8.0)
        assert result.payload["lattice_b"] == pytest.approx(8.0)
        assert result.payload["lattice_c"] == pytest.approx(4.0)
        # Muon position: raw supercell fraction, and folded back to host coordinates
        # through the row's 2x2x1 supercell matrix.
        assert result.payload["muon_final_fractional_position_supercell"] == pytest.approx(
            [0.3, 0.4, 0.5]
        )
        assert result.payload["muon_final_fractional_position_host"] == pytest.approx(
            [0.6, 0.8, 0.5]
        )
        # No output_files contributed — the call site already passes them generically.
        assert result.output_files == []

        # Exactly one derived structure created on the document, with the right
        # origin, parentage, and the muon present.
        assert len(result.derived_structure_ids) == 1
        derived = document.structures[result.derived_structure_ids[0]]
        assert derived.origin == "muon_relaxation"
        assert derived.parent_structure_id == host.id
        assert derived.label == "Shared Site relaxed"
        assert derived.properties["source_job_id"] == str(job.id)
        assert derived.properties["source_workflow_stage"] == WorkflowStage.MUON_RELAXATION.value
        assert any(str(s).strip().casefold() == "h:mu" for s in derived.species)
        # The run's spins, the muonium seed included, stay on the relaxed structure.
        assert derived.properties["atomic_spins"] == [1.5, 1.0]

        # Sanctioned document side effect: the source site is marked relaxed and
        # linked to this run with the job's total energy and host-cell final
        # position; its initial position is left alone.
        assert site.status == "relaxed"
        assert site.relaxation_run_id == run.id
        assert site.total_energy_eV == pytest.approx(-12.0)
        assert site.relaxed_fractional_position == pytest.approx([0.6, 0.8, 0.5])
        assert site.initial_fractional_position == pytest.approx([0.1, 0.2, 0.3])


_MUON_OUT_CELL_TEXT_CONTINUED = """
%BLOCK LATTICE_CART
ang
8.2 0.0 0.0
0.0 8.2 0.0
0.0 0.0 4.1
%ENDBLOCK LATTICE_CART

%BLOCK POSITIONS_FRAC
Si 0.0 0.0 0.0
H:mu 0.35 0.45 0.55
%ENDBLOCK POSITIONS_FRAC
"""


def _muon_row_and_definition(document, host, site, charge_state: str):
    from mufinder.app.relaxation_types import MuonRelaxationRow
    from mufinder.domain.models import CalculationDefinition

    row = MuonRelaxationRow(
        site_id=site.id,
        label=site.label,
        initial_fractional_position=(0.1, 0.2, 0.3),
        charge_state=charge_state,
        supercell_matrix=((2, 0, 0), (0, 2, 0), (0, 0, 1)),
    )
    definition = CalculationDefinition(
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        calc_type="castep_muon_relaxation",
        parameters={},
        input_structure_ids=[host.id],
        input_site_ids=[site.id],
    )
    document.calculations[definition.id] = definition
    return row, definition


# --------------------------------------------------------------------------- #
# Definition maintenance: sync_mappings and remove_rows
# --------------------------------------------------------------------------- #
#
# Every controller syncs and removes rows through
# ``mufinder.services.definition_mappings``; these tests pin what each workflow
# hands it: row keys and their legacy spellings, row signatures, the priority
# order, seed names and the active-definition key.


def _muon_sync_rows(site_id: UUID) -> dict[str, object]:
    from mufinder.app.relaxation_types import MuonRelaxationConfig, MuonRelaxationRow

    rows = tuple(
        MuonRelaxationRow(
            site_id=site_id,
            label=label,
            initial_fractional_position=(0.25, 0.25, 0.25),
            charge_state=charge_state,
        )
        for label, charge_state in (("Site 1", "positive_muon"), ("Site 2", "muonium"))
    )
    return serialize_muon_relaxation_config(MuonRelaxationConfig(rows=rows))


def _muon_sync_controller(document: ProjectDocument) -> MuonRelaxationController:
    return MuonRelaxationController(
        make_context(document=document),
        _stub_muon_deps(),
        _FakeMuonRelaxationView(),
    )


# --------------------------------------------------------------------------- #
# One site relaxed in both charge states reaches every downstream stage
# --------------------------------------------------------------------------- #


def _host_cell_with_muon(position: tuple[float, float, float]) -> str:
    x, y, z = position
    return f"""
%BLOCK LATTICE_CART
ang
4.0 0.0 0.0
0.0 4.0 0.0
0.0 0.0 4.0
%ENDBLOCK LATTICE_CART

%BLOCK POSITIONS_FRAC
Si 0.0 0.0 0.0
H:mu {x} {y} {z}
%ENDBLOCK POSITIONS_FRAC
"""


# --------------------------------------------------------------------------- #
# The page's form and rows: staging, row removal, dashboard sync
# --------------------------------------------------------------------------- #


class _StagingView(_FakeMuonRelaxationView):
    """Records the rows staged onto the page."""

    def __init__(self) -> None:
        super().__init__()
        self.staged: list[tuple[list[dict], tuple[str, ...]]] = []

    def add_staged_sites(self, rows, *, charge_states) -> None:
        self.staged.append((list(rows), tuple(charge_states)))


class _ChargeDialog:
    """Stands in for the charge-state dialog, answering ``accepted`` with ``charge_states``."""

    accepted = True
    charge_states: tuple[str, ...] = ("positive_muon",)
    opened: list[int] = []

    def __init__(self, *, site_count: int, parent=None) -> None:
        del parent
        _ChargeDialog.opened.append(site_count)

    def exec(self):
        from PySide6.QtWidgets import QDialog

        return QDialog.DialogCode.Accepted if self.accepted else QDialog.DialogCode.Rejected

    def selected_charge_states(self) -> tuple[str, ...]:
        return self.charge_states


@pytest.fixture
def charge_dialog(monkeypatch):
    """Replace the charge-state dialog and record the information messages instead of showing them."""

    import mufinder.app.workflow_controllers.muon_relaxation as module

    _ChargeDialog.accepted = True
    _ChargeDialog.charge_states = ("positive_muon",)
    _ChargeDialog.opened = []
    monkeypatch.setattr(module, "MuonChargeStateDialog", _ChargeDialog)
    messages: list[tuple[str, str]] = []
    monkeypatch.setattr(
        module.QMessageBox,
        "information",
        lambda _parent, title, text: messages.append((title, text)),
    )
    return messages


def _generated_site(document, host, label: str = "Site 1", status: str = "generated"):
    from mufinder.domain.models import MuonSite

    site = MuonSite(
        label=label,
        status=status,
        initial_fractional_position=[0.1, 0.2, 0.3],
        source_structure_id=host.id,
        generation_method="random",
    )
    document.sites[site.id] = site
    return site


def _grouped_member_rows(tmp_path: Path):
    """A pinned, grouped analysis of two relaxations, each bound to a Muon Relaxations row."""

    from mufinder.services.analysis_workspaces import pin_analysis_workspace
    from tests.support.muon_sites import (
        bind_muon_relaxation_row,
        host_project,
        relaxation_job_id,
        two_site_project,
    )

    service, document, host = host_project(tmp_path)
    low_a, _low_b, high, workspace = two_site_project(document, host)
    for site in (low_a, high):
        bind_muon_relaxation_row(
            document, site, document.jobs[relaxation_job_id(document, site)], "positive_muon"
        )
    assert pin_analysis_workspace(document, workspace["id"]).charge_state == "positive_muon"
    return service, document, workspace


class TestMuonRelaxationResultsSyncAndStaging:
    def test_muon_controller_recompletion_updates_structure_and_site_to_new_run(
        self,
        tmp_path: Path,
    ) -> None:
        """A continued muon job's re-completion refreshes the same derived structure
        and re-points the site's ``relaxation_run_id``/``total_energy_eV`` at the
        new run, so the site and the structure never describe different runs."""

        from mufinder.domain.models import MuonSite, Result

        service = ProjectService()
        document, host = muon_host_document(service, tmp_path)
        site = MuonSite(
            label="Shared Site",
            status="staged",
            initial_fractional_position=[0.1, 0.2, 0.3],
            source_structure_id=host.id,
        )
        document.sites[site.id] = site
        row, definition = _muon_row_and_definition(document, host, site, "muonium")

        job = _muon_job(service, document, "Shared Site", "castep_muonium_relaxation")
        output_dir = tmp_path / "job_out"
        output_dir.mkdir()
        out_cell = output_dir / f"{job.label}-out.cell"

        _bind_rows(definition, [(row, job)])
        context = make_context(
            document=document,
            project_service=service,
            job_output_directory=lambda _job: output_dir,
        )
        controller = MuonRelaxationController(context, _stub_muon_deps(), _FakeMuonRelaxationView())

        def complete(run_index: int, cell_text: str, total_energy: float):
            run = CalculationRun(job_id=job.id, run_index=run_index)
            document.runs[run.id] = run
            out_cell.write_text(cell_text, encoding="utf-8")
            artifacts = collect_job_artifacts(output_dir, job.label, want_out_cell=True)
            parsed = CastepResult(completed=True, total_energy=total_energy, warnings=())
            controller_result = controller.build_result(job, parsed, run, artifacts)
            result = Result(
                calculation_run_id=run.id,
                result_type=job.calc_type,
                derived_structure_ids=list(controller_result.derived_structure_ids),
            )
            document.results[result.id] = result
            run.result_id = result.id
            return run, result, controller_result

        run_one, first_result, _first = complete(1, _MUON_OUT_CELL_TEXT, -12.0)
        first_id = first_result.derived_structure_ids[0]
        structure_count = len(document.structures)
        assert site.relaxation_run_id == run_one.id

        run_two, second_result, second = complete(2, _MUON_OUT_CELL_TEXT_CONTINUED, -12.5)

        # Stable structure id, no duplicate, both Results converge on it.
        assert second_result.derived_structure_ids == [first_id]
        assert len(document.structures) == structure_count
        assert first_result.derived_structure_ids == second_result.derived_structure_ids

        derived = document.structures[first_id]
        assert derived.lattice_vectors == [[8.2, 0.0, 0.0], [0.0, 8.2, 0.0], [0.0, 0.0, 4.1]]
        assert derived.fractional_positions[-1] == pytest.approx([0.35, 0.45, 0.55])
        assert derived.parent_structure_id == host.id
        # The refresh replaces the geometry as a set: species and positions must not
        # be able to drift out of step with each other.
        assert len(derived.species) == len(derived.fractional_positions)
        assert derived.species[-1].strip().casefold() == "h:mu"

        # Payload follows the new run, and so do the site fields.
        assert second.payload["muon_final_fractional_position_supercell"] == pytest.approx(
            [0.35, 0.45, 0.55]
        )
        assert site.status == "relaxed"
        assert site.relaxation_run_id == run_two.id
        assert site.relaxation_run_id != run_one.id
        assert site.total_energy_eV == pytest.approx(-12.5)
        assert site.relaxed_fractional_position == pytest.approx([0.7, 0.9, 0.55])
        assert service.validate_document(document) == []

    def test_muon_controller_recompletion_keeps_charge_states_separate(
        self,
        tmp_path: Path,
    ) -> None:
        """One site's two charge states are two jobs with the SAME ``job.label`` and
        two derived structures with the same ``"{label} relaxed"`` label. Each job's
        re-completion must refresh its own structure — the reason the lookup keys on
        the job id and never on the label."""

        from mufinder.domain.models import MuonSite

        service = ProjectService()
        document, host = muon_host_document(service, tmp_path)
        site = MuonSite(
            label="Shared Site",
            status="staged",
            initial_fractional_position=[0.1, 0.2, 0.3],
            source_structure_id=host.id,
        )
        document.sites[site.id] = site

        positive_row, positive_definition = _muon_row_and_definition(
            document, host, site, "positive_muon"
        )
        muonium_row, muonium_definition = _muon_row_and_definition(document, host, site, "muonium")

        positive_job = _muon_job(service, document, "Shared Site", "castep_positivemuon_relaxation")
        muonium_job = _muon_job(service, document, "Shared Site", "castep_muonium_relaxation")
        assert positive_job.label == muonium_job.label
        _bind_rows(positive_definition, [(positive_row, positive_job)])
        _bind_rows(muonium_definition, [(muonium_row, muonium_job)])

        output_dir = tmp_path / "job_out"
        output_dir.mkdir()
        out_cell = output_dir / f"{positive_job.label}-out.cell"
        context = make_context(
            document=document,
            project_service=service,
            job_output_directory=lambda _job: output_dir,
        )

        def controller_for(row):
            return MuonRelaxationController(context, _stub_muon_deps(), _FakeMuonRelaxationView())

        def complete(controller, job, run_index: int, cell_text: str):
            run = CalculationRun(job_id=job.id, run_index=run_index)
            document.runs[run.id] = run
            out_cell.write_text(cell_text, encoding="utf-8")
            artifacts = collect_job_artifacts(output_dir, job.label, want_out_cell=True)
            parsed = CastepResult(completed=True, total_energy=-12.0, warnings=())
            return controller.build_result(job, parsed, run, artifacts)

        positive_controller = controller_for(positive_row)
        muonium_controller = controller_for(muonium_row)

        positive_id = complete(
            positive_controller, positive_job, 1, _MUON_OUT_CELL_TEXT
        ).derived_structure_ids[0]
        muonium_id = complete(
            muonium_controller, muonium_job, 1, _MUON_OUT_CELL_TEXT
        ).derived_structure_ids[0]
        assert positive_id != muonium_id
        assert document.structures[positive_id].label == document.structures[muonium_id].label

        # Continue only the positive-muon job: its structure moves, the muonium
        # structure is untouched.
        second_positive = complete(
            positive_controller, positive_job, 2, _MUON_OUT_CELL_TEXT_CONTINUED
        )
        assert second_positive.derived_structure_ids == [positive_id]
        assert document.structures[positive_id].lattice_vectors == [
            [8.2, 0.0, 0.0],
            [0.0, 8.2, 0.0],
            [0.0, 0.0, 4.1],
        ]
        assert document.structures[muonium_id].lattice_vectors == [
            [8.0, 0.0, 0.0],
            [0.0, 8.0, 0.0],
            [0.0, 0.0, 4.0],
        ]

    def test_muon_controller_build_result_fails_loudly_on_muonless_cell(
        self, tmp_path: Path
    ) -> None:
        """The success-path invariant is self-contained: if build_result is ever
        reached with a relaxed cell that lacks the muon (validate_artifacts' job to
        prevent), it raises a descriptive error instead of a deep TypeError."""

        from mufinder.app.relaxation_types import MuonRelaxationRow
        from mufinder.domain.models import CalculationDefinition, MuonSite

        service = ProjectService()
        document, host = muon_host_document(service, tmp_path)
        site = MuonSite(
            label="Shared Site",
            status="staged",
            initial_fractional_position=[0.1, 0.2, 0.3],
            source_structure_id=host.id,
        )
        document.sites[site.id] = site
        row = MuonRelaxationRow(
            site_id=site.id,
            label="Shared Site",
            initial_fractional_position=(0.1, 0.2, 0.3),
            charge_state="muonium",
            supercell_matrix=((2, 0, 0), (0, 2, 0), (0, 0, 1)),
        )
        definition = CalculationDefinition(
            workflow_stage=WorkflowStage.MUON_RELAXATION,
            calc_type="castep_muon_relaxation",
            parameters={},
            input_structure_ids=[host.id],
            input_site_ids=[site.id],
        )
        document.calculations[definition.id] = definition
        job = _muon_job(service, document, "Shared Site", "castep_muonium_relaxation")
        run = CalculationRun(job_id=job.id)
        document.runs[run.id] = run

        # Same fixture with the muon line removed: extraction returns None.
        muonless_text = "\n".join(
            line for line in _MUON_OUT_CELL_TEXT.splitlines() if "h:mu" not in line.casefold()
        )
        output_dir = tmp_path / "job_out"
        output_dir.mkdir()
        (output_dir / f"{job.label}-out.cell").write_text(muonless_text, encoding="utf-8")

        _bind_rows(definition, [(row, job)])
        context = make_context(
            document=document,
            project_service=service,
            job_output_directory=lambda _job: output_dir,
        )
        controller = MuonRelaxationController(context, _stub_muon_deps(), _FakeMuonRelaxationView())

        parsed = CastepResult(completed=True, total_energy=-12.0, warnings=())
        # The muonless cell still parses (lattice + Si present), so the carrier's
        # ``relaxed_cell``/``lattice_abc`` are populated — build_result proceeds past
        # the empty-carrier guard and only then raises on the missing H:mu position.
        artifacts = collect_job_artifacts(output_dir, job.label, want_out_cell=True)
        with pytest.raises(ValueError, match="relaxed cell containing"):
            controller.build_result(job, parsed, run, artifacts)
        # No partial side effects: site untouched, no derived structure added.
        assert site.status == "staged"
        assert site.relaxation_run_id is None

    def test_muon_controller_validate_artifacts_requires_the_muon(self, tmp_path: Path) -> None:
        service = ProjectService()
        document, _host = muon_host_document(service, tmp_path)
        job = _muon_job(service, document, "Site 1", "castep_muonium_relaxation")
        run = CalculationRun(job_id=job.id)
        controller = MuonRelaxationController(
            make_context(document=document), _stub_muon_deps(), _FakeMuonRelaxationView()
        )
        parsed = CastepResult(completed=True, total_energy=-1.0, geom_converged=True)

        muonated_dir = tmp_path / "muonated"
        muonated_dir.mkdir()
        (muonated_dir / f"{job.label}-out.cell").write_text(_MUON_OUT_CELL_TEXT, encoding="utf-8")
        muonless_dir = tmp_path / "muonless"
        muonless_dir.mkdir()
        (muonless_dir / f"{job.label}-out.cell").write_text(
            "\n".join(
                line for line in _MUON_OUT_CELL_TEXT.splitlines() if "h:mu" not in line.casefold()
            ),
            encoding="utf-8",
        )

        assert (
            controller.validate_artifacts(
                job, parsed, run, collect_job_artifacts(muonated_dir, job.label, want_out_cell=True)
            )
            is None
        )
        assert (
            controller.validate_artifacts(
                job, parsed, run, collect_job_artifacts(muonless_dir, job.label, want_out_cell=True)
            )
            == "Expected H:mu muon position was not found in Site 1-out.cell."
        )
        # The shared relaxation checks run first.
        assert (
            controller.validate_artifacts(job, parsed, run, ParsedJobArtifacts(cell_missing=True))
            == "Expected relaxed structure output was not found: Site 1-out.cell"
        )
        assert (
            controller.validate_artifacts(
                job, CastepResult(completed=True, geom_converged=False), run, ParsedJobArtifacts()
            )
            == "Geometry optimisation did not satisfy CASTEP convergence criteria."
        )

    def test_muon_controller_sync_mappings_reads_legacy_keys_and_carries_seed_names(
        self,
        tmp_path: Path,
    ) -> None:
        service = ProjectService()
        document, host = muon_host_document(service, tmp_path)
        site_id = uuid4()
        output = document.project_root / "files" / "muon_relaxation"
        source, other_source, target = (
            service.register_muon_relaxation_definition(
                document,
                input_structure_id=host.id,
                parameters=_muon_sync_rows(site_id),
                output_directory=output,
            )
            for _ in range(3)
        )

        def job(status: JobStatus, calc_type: str) -> str:
            return job_with_status(
                service, document, status, stage=WorkflowStage.MUON_RELAXATION, calc_type=calc_type
            )

        completed = job(JobStatus.COMPLETED, "castep_positivemuon_relaxation")
        defined = job(JobStatus.DEFINED, "castep_muonium_relaxation")
        wrong_charge = job(JobStatus.COMPLETED, "castep_positivemuon_relaxation")
        source.parameters["job_ids_by_label"] = {
            # A bare key from before rows were charge-qualified.
            "Site 1": completed,
            # A job of the other charge state is not carried over...
            "muonium:Site 2": wrong_charge,
        }
        # ...but a job still ``defined`` is, with its seed: a row run again keeps its job.
        other_source.parameters["job_ids_by_label"] = {"muonium:Site 2": defined}
        other_source.parameters["job_seed_names_by_label"] = {"muonium:Site 2": "site2_seed_2"}
        source.parameters["job_seed_names_by_label"] = {"Site 1": "  site1_seed  "}

        _muon_sync_controller(document).sync_mappings(target)

        assert target.parameters["job_ids_by_label"] == {
            "positivemuon:Site 1": completed,
            "muonium:Site 2": defined,
        }
        assert target.parameters["job_seed_names_by_label"] == {
            "positivemuon:Site 1": "site1_seed",
            "muonium:Site 2": "site2_seed_2",
        }

    def test_muon_controller_row_key_matcher_crosses_key_spellings(self) -> None:
        controller = MuonRelaxationController(
            make_context(), _stub_muon_deps(), _FakeMuonRelaxationView()
        )

        matches = controller.row_key_matcher({"Site 1", "muonium:Site 2"})

        assert matches("positivemuon:Site 1")
        assert matches("Site 1")
        assert matches("Site 2")
        assert matches("muonium:Site 2")
        assert not matches("positivemuon:Site 2")
        assert not matches(3)

    def test_muon_controller_remove_rows_drops_job_and_seed_bindings(self, tmp_path: Path) -> None:
        service = ProjectService()
        document, host = muon_host_document(service, tmp_path)
        definition = service.register_muon_relaxation_definition(
            document,
            input_structure_id=host.id,
            parameters=_muon_sync_rows(uuid4()),
            output_directory=document.project_root / "files" / "muon_relaxation",
            job_ids_by_label={"positivemuon:Site 1": "1", "muonium:Site 2": "2"},
        )
        definition.parameters["job_seed_names_by_label"] = {
            "Site 1": "seed",
            "muonium:Site 2": "seed2",
        }

        assert _muon_sync_controller(document).remove_rows(["Site 1"]) == ()

        rows = definition.parameters["configuration"]["rows"]
        assert [(row["label"], row["charge_state"]) for row in rows] == [("Site 2", "muonium")]
        assert definition.parameters["job_ids_by_label"] == {"muonium:Site 2": "2"}
        assert definition.parameters["job_seed_names_by_label"] == {"muonium:Site 2": "seed2"}

    def test_site_relaxed_in_both_charge_states_reaches_downstream_stages_in_both(
        self,
        tmp_path: Path,
    ) -> None:
        """Choosing Both charge states relaxes each start twice. The last relaxation
        to finish must not hide the other one: Quantum Corrections, Energy Barriers
        and the pinned Muon Sites summary see each site in both charge states."""

        from mufinder.app.relaxation_types import MuonRelaxationConfig, MuonRelaxationRow
        from mufinder.domain.charge_states import MUONIUM_CHARGE_STATE, POSITIVE_MUON_CHARGE_STATE
        from mufinder.domain.models import MuonSite, Result
        from mufinder.services.muon_sites_summary import (
            build_muon_sites_summary_snapshot,
            pinned_source_selection,
            store_muon_sites_summary_snapshot,
        )
        from mufinder.services.source_candidates import (
            charge_state_for_job,
            eligible_quantum_source_candidates,
            enumerate_energy_barrier_source_candidates,
            serialize_quantum_sources,
        )

        from tests.support.muon_sites import ClusterSpec, clustered_workspace, store_workspaces

        service = ProjectService()
        document, host = muon_host_document(service, tmp_path)
        muon_positions = {"Site A": (0.5, 0.5, 0.5), "Site B": (0.25, 0.25, 0.25)}
        sites = {
            label: MuonSite(
                label=label,
                status="staged",
                initial_fractional_position=list(position),
                source_structure_id=host.id,
            )
            for label, position in muon_positions.items()
        }
        for site in sites.values():
            document.sites[site.id] = site
        charge_states = (POSITIVE_MUON_CHARGE_STATE, MUONIUM_CHARGE_STATE)
        rows = tuple(
            MuonRelaxationRow(
                site_id=site.id,
                label=label,
                initial_fractional_position=tuple(muon_positions[label]),
                charge_state=charge_state,
            )
            for charge_state in charge_states
            for label, site in sites.items()
        )
        definition = service.register_muon_relaxation_definition(
            document,
            input_structure_id=host.id,
            parameters=serialize_muon_relaxation_config(MuonRelaxationConfig(rows=rows)),
            output_directory=document.project_root / "files" / "muon_relaxation",
        )
        calc_types = {
            POSITIVE_MUON_CHARGE_STATE: "castep_positivemuon_relaxation",
            MUONIUM_CHARGE_STATE: "castep_muonium_relaxation",
        }
        prefixes = {POSITIVE_MUON_CHARGE_STATE: "positivemuon", MUONIUM_CHARGE_STATE: "muonium"}
        jobs_by_row: dict[tuple[str, str], Job] = {}
        for row in rows:
            job = _muon_job(service, document, row.label, calc_types[row.charge_state])
            jobs_by_row[(row.label, row.charge_state)] = job
        definition.parameters["job_ids_by_label"] = {
            f"{prefixes[charge_state]}:{label}": str(job.id)
            for (label, charge_state), job in jobs_by_row.items()
        }

        output_dir = tmp_path / "job_out"
        output_dir.mkdir()
        deps = _stub_muon_deps()
        context = make_context(
            document=document,
            project_service=service,
            job_output_directory=lambda _job: output_dir,
        )
        controller = MuonRelaxationController(context, deps, _FakeMuonRelaxationView())

        # Positive-muon relaxations finish first, then the muonium ones.
        for row in rows:
            job = jobs_by_row[(row.label, row.charge_state)]
            run = CalculationRun(job_id=job.id, run_index=1)
            document.runs[run.id] = run
            (output_dir / f"{job.label}-out.cell").write_text(
                _host_cell_with_muon(muon_positions[row.label]), encoding="utf-8"
            )
            artifacts = collect_job_artifacts(output_dir, job.label, want_out_cell=True)
            energy = -12.0 if row.charge_state == POSITIVE_MUON_CHARGE_STATE else -13.0
            parsed = CastepResult(completed=True, total_energy=energy, warnings=())
            controller_result = controller.build_result(job, parsed, run, artifacts)
            result = Result(
                calculation_run_id=run.id,
                result_type=job.calc_type,
                data={"total_energy": energy},
                derived_structure_ids=list(controller_result.derived_structure_ids),
            )
            document.results[result.id] = result
            run.result_id = result.id
            run.status = JobStatus.COMPLETED
            run.convergence_achieved = True
            job.status = JobStatus.COMPLETED

        candidates = eligible_quantum_source_candidates(document)
        eligible = {
            (candidate.site.id, charge_state_for_job(candidate.job)) for candidate in candidates
        }
        assert eligible == {(site.id, state) for site in sites.values() for state in charge_states}
        assert len({candidate.key for candidate in candidates}) == 4
        muonium = [c for c in candidates if charge_state_for_job(c.job) == MUONIUM_CHARGE_STATE]
        assert {c.total_energy_eV for c in muonium} == {-13.0}

        # Pin one clustered analysis per charge state, as "Pin to Summary" does.
        workspaces = [
            clustered_workspace(
                host,
                [
                    ClusterSpec(index, jobs_by_row[(label, charge_state)].id)
                    for index, label in enumerate(sites, start=1)
                ],
                charge_state=charge_state,
            )
            for charge_state in charge_states
        ]
        store_workspaces(document, *workspaces)
        for charge_state, workspace in zip(charge_states, workspaces, strict=True):
            store_muon_sites_summary_snapshot(
                document, charge_state, build_muon_sites_summary_snapshot(workspace)
            )

        selection = pinned_source_selection(document)
        assert selection.unresolved == ()
        assert {
            (source.candidate.site.id, charge_state_for_job(source.candidate.job))
            for source in selection.sources
        } == eligible

        # Quantum Corrections stores one source per (site, charge state).
        stored = serialize_quantum_sources(document, [candidate.key for candidate in candidates])
        assert {(entry["site_id"], entry["charge_state"]) for entry in stored} == {
            (str(site.id), state) for site in sites.values() for state in charge_states
        }

        # Energy Barriers enumerates paths between the two sites in each charge state.
        for charge_state in charge_states:
            endpoints = [c for c in candidates if charge_state_for_job(c.job) == charge_state]
            paths = enumerate_energy_barrier_source_candidates(
                document, endpoints[0].key, endpoints[1].key
            )
            assert paths
            assert all(charge_state_for_job(path.reactant.job) == charge_state for path in paths)
        keys = [
            path.key
            for charge_state in charge_states
            for path in enumerate_energy_barrier_source_candidates(
                document,
                *[c.key for c in candidates if charge_state_for_job(c.job) == charge_state],
            )
        ]
        assert len(keys) == len(set(keys))

    def test_staging_adds_the_sites_in_the_chosen_charge_states(
        self, tmp_path: Path, charge_dialog
    ) -> None:
        service = ProjectService()
        document, host = muon_host_document(service, tmp_path)
        site = _generated_site(document, host)
        view = _StagingView()
        shown: list[bool] = []
        persisted: list[str] = []
        statuses: list[str] = []
        _ChargeDialog.charge_states = ("positive_muon", "muonium")
        controller = MuonRelaxationController(
            make_context(
                document=document, project_service=service, persisted=persisted, statuses=statuses
            ),
            _stub_muon_deps(show_staged_sites=lambda: shown.append(True)),
            view,
        )

        controller.stage_sites(["not-a-uuid", str(site.id)])

        assert _ChargeDialog.opened == [1]
        assert site.status == "staged"
        assert view.staged == [
            (
                [
                    {
                        "id": str(site.id),
                        "label": "Site 1",
                        "fractional_position": [0.1, 0.2, 0.3],
                        "method": "random",
                    }
                ],
                ("positive_muon", "muonium"),
            )
        ]
        assert persisted == ["Muon sites were staged, but autosave failed."]
        assert shown == [True]
        assert statuses == ["Staged 1 muon relaxation position for positive muon and muonium"]
        assert charge_dialog == []

    def test_staging_stops_without_a_project_sites_or_a_charge_state(
        self, tmp_path: Path, charge_dialog
    ) -> None:
        service = ProjectService()
        view = _StagingView()
        no_project = MuonRelaxationController(make_context(), _stub_muon_deps(), view)
        no_project.stage_sites([str(uuid4())])
        assert charge_dialog == [("No project", "Create or open a project first.")]

        document, host = muon_host_document(service, tmp_path)
        site = _generated_site(document, host)
        controller = MuonRelaxationController(
            make_context(document=document, project_service=service), _stub_muon_deps(), view
        )
        controller.stage_sites(["not-a-uuid"])
        assert _ChargeDialog.opened == []

        _ChargeDialog.accepted = False
        controller.stage_sites(str(site.id))
        assert _ChargeDialog.opened == [1]
        assert site.status == "generated"
        assert view.staged == []

    def test_staging_refuses_sites_already_staged_or_for_another_host(
        self, tmp_path: Path, charge_dialog
    ) -> None:
        from mufinder.domain.models import Structure

        service = ProjectService()
        document, host = muon_host_document(service, tmp_path)
        relaxed = _generated_site(document, host, status="relaxed")
        view = _StagingView()
        mismatches: list[object] = []
        controller = MuonRelaxationController(
            make_context(document=document, project_service=service),
            _stub_muon_deps(handle_site_host_mismatch=lambda m: (mismatches.append(m), False)[1]),
            view,
        )

        controller.stage_sites([str(relaxed.id)])
        assert charge_dialog == [
            (
                "No generated sites",
                "Select one or more generated muon sites that have not already been staged.",
            )
        ]

        other = Structure(
            label="Other",
            lattice_vectors=[[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]],
            species=["Si"],
            fractional_positions=[[0.0, 0.0, 0.0]],
        )
        service.add_structure(document, other)
        foreign = _generated_site(document, other, label="Foreign")
        _ChargeDialog.opened = []
        controller.stage_sites([str(foreign.id)])
        assert len(mismatches) == 1
        assert _ChargeDialog.opened == []
        assert foreign.status == "generated"
        assert view.staged == []

    def test_removed_rows_name_their_sites_and_leave_the_saved_form(self, tmp_path: Path) -> None:
        service = ProjectService()
        document, host = muon_host_document(service, tmp_path)
        site_a, site_b, site_d = uuid4(), uuid4(), uuid4()
        document.ui_state["muon_relaxation_form"] = {
            "rows": [
                {"site_id": str(site_a), "label": "A", "charge_state": "positive_muon"},
                {"site_id": str(site_b), "label": "B", "charge_state": "muonium"},
                {"site_id": "not-a-uuid", "label": "C", "charge_state": "muonium"},
                "not a row",
            ]
        }
        definition = service.register_muon_relaxation_definition(
            document,
            input_structure_id=host.id,
            parameters={"rows": [{"site_id": str(site_d), "label": "A"}]},
            output_directory=document.project_root / "files" / "muon_relaxation",
        )
        controller = MuonRelaxationController(
            make_context(document=document, project_service=service),
            _stub_muon_deps(),
            _FakeMuonRelaxationView(),
        )

        # A definition row saved without a charge state answers to its bare label.
        assert controller.site_ids_for_removed_rows([definition], {"positivemuon:A"}) == {
            site_a,
            site_d,
        }
        assert controller.listed_site_ids() == {site_a, site_b, site_d}

        controller.remove_labels_from_form_state({"positivemuon:A", "muonium:C"})

        assert document.ui_state["muon_relaxation_form"]["rows"] == [
            {"site_id": str(site_b), "label": "B", "charge_state": "muonium"},
            "not a row",
        ]

    def test_sites_no_row_lists_go_back_to_generated(self, tmp_path: Path) -> None:
        service = ProjectService()
        document, host = muon_host_document(service, tmp_path)
        kept = _generated_site(document, host, label="Kept", status="staged")
        freed = _generated_site(document, host, label="Freed", status="staged")
        document.ui_state["muon_relaxation_form"] = {
            "rows": [{"site_id": str(kept.id), "label": "Kept", "charge_state": "muonium"}]
        }
        controller = MuonRelaxationController(
            make_context(document=document, project_service=service),
            _stub_muon_deps(),
            _FakeMuonRelaxationView(),
        )

        assert controller.unstage_unlisted_sites({kept.id, freed.id}) is True
        assert (kept.status, freed.status) == ("staged", "generated")
        assert [record.action for record in document.provenance] == [
            "unstage_muon_relaxation_sites"
        ]
        assert document.provenance[0].parameters == {"site_labels": ["Freed"]}
        assert controller.unstage_unlisted_sites({kept.id, freed.id}) is False
        assert len(document.provenance) == 1

    def test_removal_refreshes_the_generation_page_for_charge_state_and_unstage_changes(
        self,
        tmp_path: Path,
    ) -> None:
        service = ProjectService()
        document, host = muon_host_document(service, tmp_path)
        site = _generated_site(document, host, label="Shared", status="staged")
        document.ui_state["muon_relaxation_form"] = {
            "rows": [
                {"site_id": str(site.id), "label": "Shared", "charge_state": charge_state}
                for charge_state in ("positive_muon", "muonium")
            ]
        }
        refreshes: list[str] = []
        view = FakeRelaxationView()
        controller = MuonRelaxationController(
            make_context(document=document, project_service=service, window=RecordingSweepWindow()),
            _stub_muon_deps(refresh_generation_table=lambda: refreshes.append(site.status)),
            view,
        )

        controller.remove_keys(["positivemuon:Shared"])
        assert (site.status, refreshes) == ("staged", ["staged"])
        assert document.provenance == []

        controller.remove_keys(["muonium:Shared"])
        assert (site.status, refreshes) == ("generated", ["staged", "generated"])
        assert [record.action for record in document.provenance] == [
            "unstage_muon_relaxation_sites"
        ]
        assert view.dropped == [["positivemuon:Shared"], ["muonium:Shared"]]

    def test_removing_a_member_row_clears_its_analysis_grouping_and_pin(
        self, tmp_path: Path
    ) -> None:
        from mufinder.services.analysis_workspaces import find_analysis_workspace
        from mufinder.services.muon_sites_summary import muon_sites_summary_snapshots
        from mufinder.services.stopping_sites import stopping_sites

        service, document, workspace = _grouped_member_rows(tmp_path)
        refreshes: list[str] = []
        controller = MuonRelaxationController(
            make_context(document=document, project_service=service, window=RecordingSweepWindow()),
            _stub_muon_deps(refresh_relaxation_analysis=lambda: refreshes.append("analysis")),
            FakeRelaxationView(),
        )

        assert controller.removal_note(["positivemuon:high"]) == (
            "The grouping of analysis 'Analysis' will be cleared and its sites unpinned from "
            "the Muon Sites summary."
        )
        controller.remove_keys(["positivemuon:high"])

        updated = find_analysis_workspace(document, workspace["id"])
        assert updated is not None
        assert len(updated["job_ids"]) == 1
        assert updated["clustering"]["result"] is None
        assert muon_sites_summary_snapshots(document) == {}
        assert not any(record.pinned for record in stopping_sites(document))
        assert refreshes == ["analysis"]
        # The other member's row now reads as it does for a relaxation in no grouped analysis.
        assert controller.removal_note(["positivemuon:low_a"]) == ""

    def test_removing_a_row_in_no_grouped_analysis_leaves_the_pinned_sites(
        self, tmp_path: Path
    ) -> None:
        from mufinder.services.analysis_workspaces import find_analysis_workspace
        from mufinder.services.muon_sites_summary import muon_sites_summary_snapshots
        from tests.support.muon_sites import (
            add_relaxed_muon_site,
            bind_muon_relaxation_row,
            relaxation_job_id,
        )

        service, document, workspace = _grouped_member_rows(tmp_path)
        loose = add_relaxed_muon_site(document, label="loose", total_energy=-98.0)
        bind_muon_relaxation_row(
            document, loose, document.jobs[relaxation_job_id(document, loose)], "positive_muon"
        )
        pins_before = muon_sites_summary_snapshots(document)
        clustering_before = find_analysis_workspace(document, workspace["id"])["clustering"]
        controller = MuonRelaxationController(
            make_context(document=document, project_service=service, window=RecordingSweepWindow()),
            _stub_muon_deps(),
            FakeRelaxationView(),
        )

        loose_job = relaxation_job_id(document, loose)
        assert controller.removal_note(["positivemuon:loose"]) == ""
        controller.remove_keys(["positivemuon:loose"])

        assert loose_job not in document.jobs
        assert muon_sites_summary_snapshots(document) == pins_before
        assert find_analysis_workspace(document, workspace["id"])["clustering"] == clustering_before

    def test_staging_into_other_charge_state_succeeds_without_duplicate_prompt(
        self, tmp_path: Path, charge_dialog, monkeypatch
    ) -> None:
        from mufinder.app import workflow_table_utils

        service = ProjectService()
        document, host = muon_host_document(service, tmp_path)
        site = _generated_site(document, host, label="Site 1", status="staged")
        view = _StagingView()
        view.form_state = {
            "rows": [
                {
                    "site_id": str(site.id),
                    "label": "Site 1",
                    "fractional_position": [0.1, 0.2, 0.3],
                    "charge_state": "positive_muon",
                }
            ]
        }
        document.ui_state["muon_relaxation_form"] = copy.deepcopy(view.form_state)
        prompts: list[dict] = []
        monkeypatch.setattr(
            workflow_table_utils,
            "confirm_choice",
            lambda *args, **kwargs: prompts.append({"args": args, "kwargs": kwargs}) or "skip",
        )
        _ChargeDialog.charge_states = ("muonium",)
        controller = MuonRelaxationController(
            make_context(document=document, project_service=service),
            _stub_muon_deps(),
            view,
        )

        controller.stage_sites([str(site.id)])

        assert prompts == []
        assert view.staged == [
            (
                [
                    {
                        "id": str(site.id),
                        "label": "Site 1",
                        "fractional_position": [0.1, 0.2, 0.3],
                        "method": "random",
                    }
                ],
                ("muonium",),
            )
        ]

    def test_staging_duplicate_prompt_skip_existing_vs_create_duplicate_rows(
        self, tmp_path: Path, charge_dialog, monkeypatch
    ) -> None:
        from mufinder.app import workflow_table_utils

        service = ProjectService()
        document, host = muon_host_document(service, tmp_path)
        site1 = _generated_site(document, host, label="Site 1", status="staged")
        site2 = _generated_site(document, host, label="Site 2", status="generated")
        existing_form = {
            "rows": [
                {
                    "site_id": str(site1.id),
                    "label": "Site 1",
                    "fractional_position": [0.1, 0.2, 0.3],
                    "charge_state": "positive_muon",
                }
            ]
        }
        prompts: list[dict] = []
        next_answer = ["skip"]

        def fake_confirm_choice(parent, title, text, choices, *, default, escape, **kwargs):
            prompts.append(
                {
                    "title": title,
                    "text": text,
                    "choices": tuple(choices),
                    "default": default,
                    "escape": escape,
                    "detail": kwargs.get("detail", ""),
                }
            )
            return next_answer[0]

        monkeypatch.setattr(workflow_table_utils, "confirm_choice", fake_confirm_choice)

        # 1. All requested pairs already exist + Skip existing -> no rows added, no provenance, clear status.
        view = _StagingView()
        view.form_state = copy.deepcopy(existing_form)
        document.ui_state["muon_relaxation_form"] = copy.deepcopy(existing_form)
        statuses: list[str] = []
        _ChargeDialog.charge_states = ("positive_muon",)
        controller = MuonRelaxationController(
            make_context(document=document, project_service=service, statuses=statuses),
            _stub_muon_deps(),
            view,
        )
        controller.stage_sites([str(site1.id)])

        assert len(prompts) == 1
        assert prompts[0]["title"] == "Already staged"
        assert prompts[0]["choices"] == (
            ("skip", "Skip existing"),
            ("duplicate", "Create duplicate rows"),
        )
        assert prompts[0]["default"] == "skip"
        assert prompts[0]["escape"] == "skip"
        assert view.staged == []
        assert document.provenance == []
        assert statuses == ["Skipped 1 existing relaxation row; nothing new to stage"]

        # 2. Mixed set (site1 already in positive_muon, site2 new; user picks Both) + Skip existing:
        #    stages only (site2, positive_muon) and (site1, muonium) + (site2, muonium).
        _ChargeDialog.charge_states = ("positive_muon", "muonium")
        controller.stage_sites([str(site1.id), str(site2.id)])
        assert view.staged == [
            (
                [
                    {
                        "id": str(site2.id),
                        "label": "Site 2",
                        "fractional_position": [0.1, 0.2, 0.3],
                        "method": "random",
                    }
                ],
                ("positive_muon",),
            ),
            (
                [
                    {
                        "id": str(site1.id),
                        "label": "Site 1",
                        "fractional_position": [0.1, 0.2, 0.3],
                        "method": "random",
                    },
                    {
                        "id": str(site2.id),
                        "label": "Site 2",
                        "fractional_position": [0.1, 0.2, 0.3],
                        "method": "random",
                    },
                ],
                ("muonium",),
            ),
        ]
        assert statuses[-1] == "Staged 3 muon relaxation rows; skipped 1 existing row"

        # 3. Create duplicate rows opt-in stages all requested pairs, including duplicates.
        view.staged.clear()
        next_answer[0] = "duplicate"
        _ChargeDialog.charge_states = ("positive_muon",)
        controller.stage_sites([str(site1.id)])
        assert view.staged == [
            (
                [
                    {
                        "id": str(site1.id),
                        "label": "Site 1",
                        "fractional_position": [0.1, 0.2, 0.3],
                        "method": "random",
                    }
                ],
                ("positive_muon",),
            )
        ]

    def test_staging_preserves_exact_pairs_when_a_site_becomes_unstageable_during_prompt(
        self, tmp_path: Path, charge_dialog, monkeypatch
    ) -> None:
        from mufinder.app import workflow_table_utils

        service = ProjectService()
        document, host = muon_host_document(service, tmp_path)
        site_a = _generated_site(document, host, label="Site A", status="staged")
        site_b = _generated_site(document, host, label="Site B", status="staged")
        existing_form = {
            "rows": [
                {
                    "site_id": str(site_a.id),
                    "label": "Site A",
                    "fractional_position": [0.1, 0.2, 0.3],
                    "charge_state": "positive_muon",
                },
                {
                    "site_id": str(site_b.id),
                    "label": "Site B",
                    "fractional_position": [0.4, 0.5, 0.6],
                    "charge_state": "muonium",
                },
            ]
        }
        view = _StagingView()
        view.form_state = copy.deepcopy(existing_form)
        document.ui_state["muon_relaxation_form"] = copy.deepcopy(existing_form)

        def skip_while_b_relaxes(*_args, **_kwargs) -> str:
            # Site B completes/becomes unstageable while the duplicate prompt is open.
            site_b.status = "relaxed"
            return "skip"

        monkeypatch.setattr(workflow_table_utils, "confirm_choice", skip_while_b_relaxes)
        statuses: list[str] = []
        _ChargeDialog.charge_states = ("positive_muon", "muonium")
        controller = MuonRelaxationController(
            make_context(document=document, project_service=service, statuses=statuses),
            _stub_muon_deps(),
            view,
        )

        controller.stage_sites([str(site_a.id), str(site_b.id)])

        # Only (Site A, muonium) is staged; (Site A, positive_muon) is NOT duplicated.
        assert view.staged == [
            (
                [
                    {
                        "id": str(site_a.id),
                        "label": "Site A",
                        "fractional_position": [0.1, 0.2, 0.3],
                        "method": "random",
                    }
                ],
                ("muonium",),
            )
        ]
        assert statuses == ["Staged 1 muon relaxation row; skipped 2 existing rows"]

    def test_staging_detects_duplicates_present_in_non_active_definitions(
        self, tmp_path: Path, charge_dialog, monkeypatch
    ) -> None:
        from mufinder.app import workflow_table_utils
        from mufinder.domain.models import CalculationDefinition
        from mufinder.domain.workflows import MUON_RELAXATION_DEFINITION_CALC_TYPE
        from mufinder.workflow.muon_site import ACTIVE_MUON_RELAXATION_DEFINITION_KEY

        service = ProjectService()
        document, host = muon_host_document(service, tmp_path)
        site = _generated_site(document, host, label="Site 1", status="staged")

        older = CalculationDefinition(
            workflow_stage=WorkflowStage.MUON_RELAXATION,
            calc_type=MUON_RELAXATION_DEFINITION_CALC_TYPE,
            input_structure_ids=[host.id],
            parameters={
                "configuration": {
                    "rows": [
                        {
                            "site_id": str(site.id),
                            "label": "Site 1",
                            "initial_fractional_position": [0.1, 0.2, 0.3],
                            "charge_state": "positive_muon",
                        }
                    ]
                }
            },
        )
        active = CalculationDefinition(
            workflow_stage=WorkflowStage.MUON_RELAXATION,
            calc_type=MUON_RELAXATION_DEFINITION_CALC_TYPE,
            input_structure_ids=[host.id],
            parameters={"configuration": {"rows": []}},
        )
        document.calculations[older.id] = older
        document.calculations[active.id] = active
        document.ui_state[ACTIVE_MUON_RELAXATION_DEFINITION_KEY] = str(active.id)

        prompts: list[str] = []
        monkeypatch.setattr(
            workflow_table_utils,
            "confirm_choice",
            lambda _p, title, *_a, **_kw: prompts.append(title) or "skip",
        )
        view = _StagingView()
        _ChargeDialog.charge_states = ("positive_muon",)
        controller = MuonRelaxationController(
            make_context(document=document, project_service=service),
            _stub_muon_deps(),
            view,
        )

        controller.stage_sites([str(site.id)])

        assert prompts == ["Already staged"]
        assert view.staged == []

    def test_removal_finishes_generation_refresh_and_save_when_journal_write_fails(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        service = ProjectService()
        document, host = muon_host_document(service, tmp_path)
        site = _generated_site(document, host, label="Site 1", status="staged")
        service.save_project(document)
        document.ui_state["muon_relaxation_form"] = {
            "rows": [{"site_id": str(site.id), "label": "Site 1", "charge_state": "positive_muon"}]
        }

        def fail_append(_doc, _record) -> None:
            raise OSError("permission denied")

        monkeypatch.setattr(service, "append_provenance", fail_append)

        refreshes: list[str] = []
        persisted: list[str] = []
        window = RecordingSweepWindow()
        view = FakeRelaxationView()
        controller = MuonRelaxationController(
            make_context(
                document=document,
                project_service=service,
                window=window,
                persisted=persisted,
            ),
            _stub_muon_deps(refresh_generation_table=lambda: refreshes.append(site.status)),
            view,
        )

        controller.remove_keys(["positivemuon:Site 1"])

        assert site.status == "generated"
        assert refreshes == ["generated"]
        assert view.dropped == [["positivemuon:Site 1"]]
        assert persisted == ["Muon relaxation rows were removed, but autosave failed."]
        assert len(window.warnings) == 1
        assert window.warnings[0][0] == "Journal update failed"
        assert "permission denied" in window.warnings[0][1]

    def test_form_config_reads_the_live_form_then_the_saved_one(self, tmp_path: Path) -> None:
        from mufinder.app.relaxation_types import MuonRelaxationConfig, MuonRelaxationRow

        def config(label: str) -> MuonRelaxationConfig:
            return MuonRelaxationConfig(
                rows=(
                    MuonRelaxationRow(
                        site_id=uuid4(),
                        label=label,
                        initial_fractional_position=(0.1, 0.2, 0.3),
                        charge_state="positive_muon",
                    ),
                )
            )

        service = ProjectService()
        document, _host = muon_host_document(service, tmp_path)
        live, saved = config("Live"), config("Saved")
        view = _FakeMuonRelaxationView()
        controller = MuonRelaxationController(
            make_context(document=document, project_service=service), _stub_muon_deps(), view
        )
        assert controller.form_config() is None

        document.ui_state["muon_relaxation_form"] = serialize_muon_relaxation_config(saved)
        assert controller.form_config() == saved

        view.form_state = serialize_muon_relaxation_config(live)
        assert controller.form_config() == live
        no_project = MuonRelaxationController(make_context(), _stub_muon_deps(), view)
        assert no_project.form_config() is None


class TestMuonRelaxationRenamingAndKeyCollisions:
    @pytest.mark.parametrize(
        "elsewhere", [False, True], ids=["this-definition", "older-definition"]
    )
    def test_dashboard_sync_leaves_a_renamed_rows_job_off_the_row_that_took_its_old_label(
        self, tmp_path: Path, elsewhere: bool
    ) -> None:
        from mufinder.app.relaxation_types import MuonRelaxationConfig, MuonRelaxationRow

        service = ProjectService()
        document, host = muon_host_document(service, tmp_path)
        rows = tuple(
            MuonRelaxationRow(
                site_id=uuid4(),
                label=label,
                initial_fractional_position=(0.1, 0.2, 0.3),
                charge_state="positive_muon",
            )
            for label in ("renamed", "Site 1")
        )
        # The job ran as "Site 1"; that row was renamed, and a new row took the label.
        # With ``elsewhere`` the renamed row's binding is in an older definition only.
        job = _muon_job(service, document, "Site 1", "castep_positivemuon_relaxation")
        set_job_state(job, JobStatus.ACTIVE)
        binding = {"positivemuon:renamed": str(job.id)}
        definitions = [
            service.register_muon_relaxation_definition(
                document,
                input_structure_id=host.id,
                parameters=serialize_muon_relaxation_config(MuonRelaxationConfig(rows=rows)),
                output_directory=document.project_root / "files" / "muon_relaxation",
                job_ids_by_label=dict(binding) if bound else {},
            )
            for bound in ((True, False) if elsewhere else (True,))
        ]
        controller = MuonRelaxationController(
            make_context(document=document, project_service=service),
            _stub_muon_deps(),
            _FakeMuonRelaxationView(),
        )

        controller.sync_active_dashboard_jobs(definitions[-1])

        assert definitions[-1].parameters["job_ids_by_label"] == ({} if elsewhere else binding)

    def test_renaming_a_row_to_a_label_left_unbound_drops_that_row_and_its_site(
        self,
        tmp_path: Path,
    ) -> None:
        from mufinder.app.relaxation_types import MuonRelaxationConfig, MuonRelaxationRow

        service = ProjectService()
        document, host = muon_host_document(service, tmp_path)
        sites = {label: uuid4() for label in ("A", "B")}
        rows = tuple(
            MuonRelaxationRow(
                site_id=site_id,
                label=label,
                initial_fractional_position=(0.1, 0.2, 0.3),
                charge_state="positive_muon",
            )
            for label, site_id in sites.items()
        )
        job = _muon_job(service, document, "A", "castep_positivemuon_relaxation")
        set_job_state(job, "failed")
        # Row B never ran and has since been renamed on the page: it binds nothing.
        definition = service.register_muon_relaxation_definition(
            document,
            input_structure_id=host.id,
            parameters=serialize_muon_relaxation_config(MuonRelaxationConfig(rows=rows)),
            output_directory=document.project_root / "files" / "muon_relaxation",
            job_ids_by_label={"positivemuon:A": str(job.id)},
        )
        controller = MuonRelaxationController(
            make_context(document=document, project_service=service),
            _stub_muon_deps(),
            _FakeMuonRelaxationView(),
        )

        controller.rename_row("positivemuon:A", "positivemuon:B", rows[0])

        assert definition.parameters["job_ids_by_label"] == {"positivemuon:B": str(job.id)}
        assert [
            (row["label"], row["site_id"]) for row in definition.parameters["configuration"]["rows"]
        ] == [("B", str(sites["A"]))]
        assert definition.input_site_ids == [sites["A"]]

    def test_colliding_bound_label_checks_normalised_seeds_within_charge_state_and_legacy_keys(
        self,
        tmp_path: Path,
    ) -> None:
        from mufinder.app.relaxation_types import MuonRelaxationConfig, MuonRelaxationRow

        service = ProjectService()
        document, host = muon_host_document(service, tmp_path)
        pos_job = _muon_job(service, document, "Site_2", "castep_positivemuon_relaxation")
        legacy_muonium_job = _muon_job(service, document, "Legacy_1", "castep_muonium_relaxation")
        rows = (
            MuonRelaxationRow(
                site_id=uuid4(),
                label="Site_2",
                initial_fractional_position=(0.1, 0.2, 0.3),
                charge_state="positive_muon",
            ),
            MuonRelaxationRow(
                site_id=uuid4(),
                label="Legacy_1",
                initial_fractional_position=(0.4, 0.5, 0.6),
                charge_state="muonium",
            ),
        )
        service.register_muon_relaxation_definition(
            document,
            input_structure_id=host.id,
            parameters=serialize_muon_relaxation_config(MuonRelaxationConfig(rows=rows)),
            output_directory=document.project_root / "files" / "muon_relaxation",
            job_ids_by_label={
                "positivemuon:Site_2": str(pos_job.id),
                # Bare legacy key bound to a muonium job.
                "Legacy_1": str(legacy_muonium_job.id),
            },
        )
        controller = MuonRelaxationController(
            make_context(document=document, project_service=service),
            _stub_muon_deps(),
            _FakeMuonRelaxationView(),
        )

        assert controller.colliding_bound_label("positivemuon:Site 2") == "Site_2"
        assert controller.colliding_bound_label("positivemuon:Site/2") == "Site_2"
        assert (
            controller.colliding_bound_label(
                "positivemuon:Site 2", ignore_key="positivemuon:Site_2"
            )
            is None
        )
        assert controller.colliding_bound_label("muonium:Site 2") is None
        assert controller.colliding_bound_label("positivemuon:site_2") is None
        # Bare legacy key: exact reuse is blocked across charge states because
        # job_for_label and row removal still match the bare key, while normalised
        # variants only collide in the legacy job's own charge state.
        assert controller.colliding_bound_label("positivemuon:Legacy_1") == "Legacy_1"
        assert controller.colliding_bound_label("muonium:Legacy_1") == "Legacy_1"
        assert controller.colliding_bound_label("muonium:Legacy 1") == "Legacy_1"
        assert controller.colliding_bound_label("positivemuon:Legacy 1") is None

    def test_colon_bearing_bare_legacy_key_and_empty_qualified_key(self, tmp_path: Path) -> None:
        from mufinder.app.relaxation_types import MuonRelaxationConfig, MuonRelaxationRow

        service = ProjectService()
        document, host = muon_host_document(service, tmp_path)
        pos_job = _muon_job(service, document, "Site:2", "castep_positivemuon_relaxation")
        row = MuonRelaxationRow(
            site_id=uuid4(),
            label="Site:2",
            initial_fractional_position=(0.1, 0.2, 0.3),
            charge_state="positive_muon",
        )
        definition = service.register_muon_relaxation_definition(
            document,
            input_structure_id=host.id,
            parameters=serialize_muon_relaxation_config(MuonRelaxationConfig(rows=(row,))),
            output_directory=document.project_root / "files" / "muon_relaxation",
            job_ids_by_label={"Site:2": str(pos_job.id)},
        )
        controller = MuonRelaxationController(
            make_context(document=document, project_service=service),
            _stub_muon_deps(),
            _FakeMuonRelaxationView(),
        )

        assert controller.label_for_key("Site:2") == "Site:2"
        assert controller.label_for_key("positivemuon:Site:2") == "Site:2"
        assert controller.label_for_key("positivemuon:") == ""
        assert controller.colliding_bound_label("positivemuon:Site 2") == "Site:2"
        assert controller.colliding_bound_label("muonium:Site:2") == "Site:2"
        assert controller.colliding_bound_label("muonium:Site 2") is None

        # A qualified key with an empty label moves nothing.
        controller.rename_row("positivemuon:Site:2", "positivemuon:", row)
        assert definition.parameters["job_ids_by_label"] == {"Site:2": str(pos_job.id)}

    def test_renaming_to_own_seed_variant_refuses_when_alias_binds_a_different_job(
        self,
        tmp_path: Path,
    ) -> None:
        from mufinder.app.relaxation_types import MuonRelaxationConfig, MuonRelaxationRow

        service = ProjectService()
        document, host = muon_host_document(service, tmp_path)
        row = MuonRelaxationRow(
            site_id=uuid4(),
            label="Site_2",
            initial_fractional_position=(0.1, 0.2, 0.3),
            charge_state="positive_muon",
        )
        job_a = _muon_job(service, document, "Site_2", "castep_positivemuon_relaxation")
        job_b = _muon_job(service, document, "Site_2_other", "castep_positivemuon_relaxation")
        definition = service.register_muon_relaxation_definition(
            document,
            input_structure_id=host.id,
            parameters=serialize_muon_relaxation_config(MuonRelaxationConfig(rows=(row,))),
            output_directory=document.project_root / "files" / "muon_relaxation",
            job_ids_by_label={
                "positivemuon:Site_2": str(job_a.id),
                "Site_2": str(job_b.id),
            },
        )
        controller = MuonRelaxationController(
            make_context(document=document, project_service=service),
            _stub_muon_deps(),
            _FakeMuonRelaxationView(),
        )

        # Bare "Site_2" points to a different job and would stay behind, so renaming
        # "positivemuon:Site_2" -> "positivemuon:Site 2" is refused.
        assert (
            controller.colliding_bound_label(
                "positivemuon:Site 2", moving_from=("positivemuon:Site_2", row, ())
            )
            == "Site_2"
        )
        controller.rename_row("positivemuon:Site_2", "positivemuon:Site 2", row)
        assert definition.parameters["job_ids_by_label"] == {
            "positivemuon:Site_2": str(job_a.id),
            "Site_2": str(job_b.id),
        }

        # When both bindings point to the same job, both move together and the rename succeeds.
        definition.parameters["job_ids_by_label"]["Site_2"] = str(job_a.id)
        assert (
            controller.colliding_bound_label(
                "positivemuon:Site 2", moving_from=("positivemuon:Site_2", row, ())
            )
            is None
        )
        controller.rename_row("positivemuon:Site_2", "positivemuon:Site 2", row)
        assert definition.parameters["job_ids_by_label"] == {"positivemuon:Site 2": str(job_a.id)}

    def test_renaming_a_row_to_a_seed_variant_drops_stale_unbound_colliding_row_and_blocks_bound(
        self,
        tmp_path: Path,
    ) -> None:
        from mufinder.app.relaxation_types import MuonRelaxationConfig, MuonRelaxationRow

        service = ProjectService()
        document, host = muon_host_document(service, tmp_path)
        sites = {label: uuid4() for label in ("Site_1", "Site_2", "Site_3")}
        rows = tuple(
            MuonRelaxationRow(
                site_id=site_id,
                label=label,
                initial_fractional_position=(0.1, 0.2, 0.3),
                charge_state="positive_muon",
            )
            for label, site_id in sites.items()
        )
        job_1 = _muon_job(service, document, "Site_1", "castep_positivemuon_relaxation")
        job_3 = _muon_job(service, document, "Site_3", "castep_positivemuon_relaxation")
        set_job_state(job_1, "failed")
        set_job_state(job_3, "failed")
        definition = service.register_muon_relaxation_definition(
            document,
            input_structure_id=host.id,
            parameters=serialize_muon_relaxation_config(MuonRelaxationConfig(rows=rows)),
            output_directory=document.project_root / "files" / "muon_relaxation",
            job_ids_by_label={
                "positivemuon:Site_1": str(job_1.id),
                "positivemuon:Site_3": str(job_3.id),
            },
        )
        controller = MuonRelaxationController(
            make_context(document=document, project_service=service),
            _stub_muon_deps(),
            _FakeMuonRelaxationView(),
        )

        # Renaming onto a punctuation variant of a bound job ('Site_3') moves nothing.
        controller.rename_row("positivemuon:Site_1", "positivemuon:Site 3", rows[0])
        assert definition.parameters["job_ids_by_label"]["positivemuon:Site_1"] == str(job_1.id)

        # Renaming onto a punctuation variant of an unbound stale row ('Site_2') drops
        # that stale row so expansion of the definition stays collision-free.
        controller.rename_row("positivemuon:Site_1", "positivemuon:Site 2", rows[0])
        assert definition.parameters["job_ids_by_label"] == {
            "positivemuon:Site_3": str(job_3.id),
            "positivemuon:Site 2": str(job_1.id),
        }
        assert [row["label"] for row in definition.parameters["configuration"]["rows"]] == [
            "Site 2",
            "Site_3",
        ]
        assert set(definition.input_site_ids) == {sites["Site_1"], sites["Site_3"]}

    def test_dashboard_sync_binds_an_unmapped_row_to_its_latest_active_job(
        self, tmp_path: Path
    ) -> None:
        from datetime import UTC, datetime

        from mufinder.app.relaxation_types import MuonRelaxationConfig, MuonRelaxationRow

        service = ProjectService()
        document, host = muon_host_document(service, tmp_path)
        row = MuonRelaxationRow(
            site_id=uuid4(),
            label="Site 1",
            initial_fractional_position=(0.1, 0.2, 0.3),
            charge_state="muonium",
        )
        definition = service.register_muon_relaxation_definition(
            document,
            input_structure_id=host.id,
            parameters=serialize_muon_relaxation_config(MuonRelaxationConfig(rows=(row,))),
            output_directory=document.project_root / "files" / "muon_relaxation",
        )
        older = _muon_job(service, document, "Site 1", "castep_muonium_relaxation")
        newer = _muon_job(service, document, "Site 1", "castep_muonium_relaxation")
        other_charge = _muon_job(service, document, "Site 1", "castep_positivemuon_relaxation")
        for job, stamp in ((older, 1), (newer, 2), (other_charge, 3)):
            set_job_state(job, JobStatus.ACTIVE)
            job.submitted_at = datetime.fromtimestamp(stamp, tz=UTC)
        controller = MuonRelaxationController(
            make_context(document=document, project_service=service),
            _stub_muon_deps(),
            _FakeMuonRelaxationView(),
        )

        controller.sync_active_dashboard_jobs(definition)

        assert definition.parameters["job_ids_by_label"] == {"muonium:Site 1": str(newer.id)}
        # A row whose job still fits its key keeps it.
        definition.parameters["job_ids_by_label"] = {"muonium:Site 1": str(older.id)}
        controller.sync_active_dashboard_jobs(definition)
        assert definition.parameters["job_ids_by_label"] == {"muonium:Site 1": str(older.id)}
        assert controller.definition_and_row_for_job(older) == (definition, row)
        assert controller.definition_and_row_for_job(other_charge) == (None, None)

    def test_removing_muonium_row_does_not_collect_or_clear_bare_legacy_positive_muon_binding(
        self,
        tmp_path: Path,
    ) -> None:
        from mufinder.app.relaxation_types import MuonRelaxationConfig, MuonRelaxationRow

        service = ProjectService()
        document, host = muon_host_document(service, tmp_path)
        pos_site_id = uuid4()
        mu_site_id = uuid4()
        pos_row = MuonRelaxationRow(
            site_id=pos_site_id,
            label="Site:2",
            initial_fractional_position=(0.1, 0.2, 0.3),
            charge_state="positive_muon",
        )
        mu_row = MuonRelaxationRow(
            site_id=mu_site_id,
            label="Site:2",
            initial_fractional_position=(0.4, 0.5, 0.6),
            charge_state="muonium",
        )
        pos_job = _muon_job(service, document, "Site:2", "castep_positivemuon_relaxation")
        set_job_state(pos_job, JobStatus.COMPLETED)
        definition = service.register_muon_relaxation_definition(
            document,
            input_structure_id=host.id,
            parameters=serialize_muon_relaxation_config(
                MuonRelaxationConfig(rows=(pos_row, mu_row))
            ),
            output_directory=document.project_root / "files" / "muon_relaxation",
            job_ids_by_label={"Site:2": str(pos_job.id)},
        )
        definition.parameters["job_seed_names_by_label"] = {"Site:2": "positivemuon_Site_2"}
        view = _FakeMuonRelaxationView()
        controller = MuonRelaxationController(
            make_context(document=document, project_service=service),
            _stub_muon_deps(),
            view,
        )

        # New-row reservation still blocks reusing the exact bare legacy key across tabs.
        assert controller.colliding_bound_label("muonium:Site:2") == "Site:2"
        # Removal is charge-scoped: removing muonium:Site:2 must not touch pos_job or its binding.
        assert controller.jobs_for_removed_rows({"muonium:Site:2"}) == []
        assert controller.jobs_for_removed_rows({"positivemuon:Site:2"}) == [pos_job]

        controller.remove_keys(["muonium:Site:2"])

        assert pos_job.id in document.jobs
        assert definition.id in document.calculations
        assert definition.parameters["job_ids_by_label"] == {"Site:2": str(pos_job.id)}
        assert definition.parameters["job_seed_names_by_label"] == {"Site:2": "positivemuon_Site_2"}
        assert [
            (row["label"], row["charge_state"])
            for row in definition.parameters["configuration"]["rows"]
        ] == [("Site:2", "positive_muon")]

        # Removing the positive-muon row itself cleans up pos_job and clears the bare legacy bindings.
        controller.remove_keys(["positivemuon:Site:2"])

        assert pos_job.id not in document.jobs
        assert definition.id not in document.calculations

    def test_folder_sharers_includes_historical_jobs_bound_under_colon_bearing_bare_legacy_key(
        self,
        tmp_path: Path,
    ) -> None:
        from mufinder.app.relaxation_types import MuonRelaxationConfig, MuonRelaxationRow

        service = ProjectService()
        document, host = muon_host_document(service, tmp_path)
        row = MuonRelaxationRow(
            site_id=uuid4(),
            label="Site:2",
            initial_fractional_position=(0.1, 0.2, 0.3),
            charge_state="positive_muon",
        )
        earlier = _muon_job(service, document, "Site:2", "castep_positivemuon_relaxation")
        later = _muon_job(service, document, "Site:2", "castep_positivemuon_relaxation")
        set_job_state(earlier, JobStatus.COMPLETED)
        set_job_state(later, JobStatus.COMPLETED)
        for job in (earlier, later):
            service.register_muon_relaxation_definition(
                document,
                input_structure_id=host.id,
                parameters=serialize_muon_relaxation_config(MuonRelaxationConfig(rows=(row,))),
                output_directory=document.project_root / "files" / "muon_relaxation",
                job_ids_by_label={"Site:2": str(job.id)},
            )
        controller = MuonRelaxationController(
            make_context(document=document, project_service=service),
            _stub_muon_deps(),
            _FakeMuonRelaxationView(),
        )

        assert controller.binding_fits("Site:2", str(earlier.id))
        assert controller.folder_sharers(later) == {earlier.id, later.id}


def _row_keyed_controller(tmp_path: Path):
    """A controller on a real page with one unrelaxed transition state on its host."""

    from mufinder.app.muon_relaxation_widget import MuonRelaxationWidget
    from mufinder.services.stopping_sites import create_transition_state_site

    service = ProjectService()
    document, host = muon_host_document(service, tmp_path, lattice_vectors=ORTHORHOMBIC_LATTICE)
    record = create_transition_state_site(
        document, (0.5, 0.5, 0.5), charge_state="positive_muon", label="ts"
    )
    site = document.sites[record.representative_site_id]
    widget = MuonRelaxationWidget()
    persisted: list[str] = []
    window = SimpleNamespace(cancelled=[])
    window.cancel_jobs = lambda jobs, **_kw: window.cancelled.append(list(jobs))
    context = make_context(
        window=window, document=document, project_service=service, persisted=persisted
    )
    controller = MuonRelaxationController(context, _stub_muon_deps(), widget)
    return service, document, host, site, widget, controller, persisted, window


class TestMuonRelaxationConstraintsAndTransitionStates:
    def test_drop_recorded_cell_blocks_preserves_user_ionic_constraints_on_free_and_drops_owned(
        self,
        tmp_path: Path,
    ) -> None:
        from mufinder.app.relaxation_types import MuonRelaxationRow
        from mufinder.castep_io.types import BlockSection

        service = ProjectService()
        document, host = muon_host_document(service, tmp_path)

        cell_dir = tmp_path / "run_inputs"
        cell_dir.mkdir()
        cell_text = """\
%BLOCK LATTICE_CART
ang
4.0 0.0 0.0
0.0 4.0 0.0
0.0 0.0 4.0
%ENDBLOCK LATTICE_CART

%BLOCK POSITIONS_FRAC
Si 0.0 0.0 0.0
H:mu 0.5 0.23 0.17
%ENDBLOCK POSITIONS_FRAC

FIX_ALL_CELL : TRUE
FIX_COM : FALSE

%BLOCK SPECIES_MASS
AMU
H:mu 0.1134289257
%ENDBLOCK SPECIES_MASS

%BLOCK IONIC_CONSTRAINTS
1 H:mu 1 1.0 0.0 0.0
%ENDBLOCK IONIC_CONSTRAINTS
"""
        (cell_dir / "positivemuon_site.cell").write_text(cell_text, encoding="utf-8")
        (cell_dir / "positivemuon_site.param").write_text(
            "TASK : GEOMETRYOPTIMIZATION\nCHARGE : 1\n", encoding="utf-8"
        )

        job = _muon_job(service, document, "site", "castep_positivemuon_relaxation")
        set_job_state(job, JobStatus.COMPLETED)
        controller = MuonRelaxationController(
            make_context(
                document=document,
                project_service=service,
                job_output_directory=lambda _job: cell_dir,
                job_seed_name=lambda _job: "positivemuon_site",
            ),
            _stub_muon_deps(),
            _FakeMuonRelaxationView(),
        )

        # Free row (workflow_owns_ionic_constraints=False): preserves user IONIC_CONSTRAINTS & FIX_COM.
        free_row = MuonRelaxationRow(
            site_id=uuid4(),
            label="site",
            initial_fractional_position=(0.5, 0.23, 0.17),
            muon_constraint="free",
            workflow_owns_ionic_constraints=False,
        )
        free_recorded = controller._recorded_row_parameters(document, free_row, job)
        assert "ionic_constraints" in free_recorded
        assert free_recorded["fix_com"] is False
        assert "species_mass" not in free_recorded

        # Constrained row (workflow_owns_ionic_constraints=True): drops workflow-owned constraints & FIX_COM.
        owned_row = MuonRelaxationRow(
            site_id=uuid4(),
            label="site",
            initial_fractional_position=(0.5, 0.23, 0.17),
            muon_constraint="symmetry",
            constraint_normals_cartesian=((1.0, 0.0, 0.0),),
            workflow_owns_ionic_constraints=True,
        )
        owned_recorded = controller._recorded_row_parameters(document, owned_row, job)
        assert "ionic_constraints" not in owned_recorded
        assert "fix_com" not in owned_recorded
        assert "species_mass" not in owned_recorded

        # Imported row preserves its stored user IONIC_CONSTRAINTS untouched.
        custom_ic = BlockSection("ionic_constraints", ((1, "Si", 1, 1, 0, 0),))
        imported_row = MuonRelaxationRow(
            site_id=uuid4(),
            label="site",
            initial_fractional_position=(0.5, 0.23, 0.17),
            parameter_values={"ionic_constraints": custom_ic},
            imported=True,
            workflow_owns_ionic_constraints=False,
        )
        assert controller._recorded_row_parameters(document, imported_row, job) == {
            "ionic_constraints": custom_ic
        }

    def test_muon_controller_configure_resolves_constraints_and_continue_locks_them(
        self,
        tmp_path: Path,
    ) -> None:
        from mufinder.app.relaxation_types import MuonRelaxationConfig, MuonRelaxationRow
        from mufinder.domain.models import MuonSite

        service = ProjectService()
        document, host = muon_host_document(service, tmp_path)
        site = MuonSite(
            label="Mirror",
            status="staged",
            initial_fractional_position=[0.5, 0.23, 0.17],
            source_structure_id=host.id,
        )
        document.sites[site.id] = site

        draft_row = MuonRelaxationRow(
            site_id=site.id,
            label="Mirror",
            initial_fractional_position=(0.5, 0.23, 0.17),
            charge_state="positive_muon",
            muon_constraint="symmetry",
        )
        view = _FakeMuonRelaxationView(
            form_state={
                "rows": [
                    {
                        "site_id": str(site.id),
                        "label": "Mirror",
                        "fractional_position": [0.5, 0.23, 0.17],
                        "charge_state": "positive_muon",
                        "supercell_matrix": None,
                        "parameter_values": {},
                        "added_advanced": [],
                        "imported": False,
                        "import_batch_id": None,
                        "muon_constraint": "symmetry",
                    }
                ]
            }
        )
        view.continue_relaxation_dialog_seed = lambda key: {  # type: ignore[attr-defined]
            "specs": [],
            "workflow_stage": "muon_relaxation",
            "parameter_values": {"geom_max_iter": 300, "fix_com": False},
            "added_advanced": (),
            "locked_values": {"task": "GEOMETRYOPTIMIZATION", "charge": "+1 (positive muon)"},
            "species_options": (),
        }

        controller = MuonRelaxationController(
            make_context(document=document, project_service=service),
            _stub_muon_deps(),
            view,
        )
        controller.configure(MuonRelaxationConfig(rows=(draft_row,)))

        definition = controller.active_definition()
        assert definition is not None
        stored_config = deserialize_muon_relaxation_config(definition.parameters["configuration"])
        assert stored_config is not None
        stored_row = stored_config.rows[0]
        assert stored_row.muon_constraint == "symmetry"
        assert stored_row.workflow_owns_ionic_constraints is True
        assert stored_row.constraint_normals_cartesian == ((1.0, 0.0, 0.0),)
        assert "2D plane" in stored_row.constraint_locus_summary
        assert stored_row.constraint_anchor_fingerprint is not None

        # Resolved constraint metadata is mirrored back into form state so signatures match.
        form_config = controller.form_config()
        assert form_config is not None
        assert controller.row_signature(form_config.rows[0]) == controller.row_signature(stored_row)

        # Continue seed locks Muon constraint, fix_com, and ionic_constraints.
        seed = controller.continue_relaxation_dialog_seed("positivemuon:Mirror")
        assert seed is not None
        assert "Constrain to symmetry element" in str(seed["constraint_note"])
        assert "configure a fresh run" in str(seed["constraint_note"])
        assert "fix_com" in seed["locked_values"]
        assert "ionic_constraints" in seed["locked_values"]
        assert "fix_com" not in seed["parameter_values"]

        # Updating parameters in place for Continue keeps stored normals and fingerprint intact.
        assert controller.update_row_parameters("positivemuon:Mirror", {"geom_max_iter": 500}, ())
        updated_config = deserialize_muon_relaxation_config(definition.parameters["configuration"])
        assert updated_config is not None
        assert (
            updated_config.rows[0].constraint_normals_cartesian
            == stored_row.constraint_normals_cartesian
        )
        assert (
            updated_config.rows[0].constraint_anchor_fingerprint
            == stored_row.constraint_anchor_fingerprint
        )
        assert updated_config.rows[0].workflow_owns_ionic_constraints is True

        rendered = controller.render_row_inputs("positivemuon:Mirror", {"geom_max_iter": 500}, ())
        assert rendered is not None
        assert "FIX_COM : FALSE" in rendered.cell
        assert "%BLOCK IONIC_CONSTRAINTS" in rendered.cell
        assert "GEOM_MAX_ITER : 500" in rendered.param

    def test_muon_controller_build_result_records_pre_constraint_force_and_host_frame_excursion(
        self,
        tmp_path: Path,
    ) -> None:
        from mufinder.app.relaxation_types import MuonRelaxationRow
        from mufinder.domain.models import CalculationDefinition, MuonSite, Result

        service = ProjectService()
        document, host = muon_host_document(service, tmp_path)
        # 4x4x4 cubic cell with 1 Si at (0,0,0). In a 2x1x1 supercell (8x4x4), host atoms sit at
        # supercell frac (0.0, 0, 0) and (0.5, 0, 0).
        site = MuonSite(
            label="Drifted",
            status="staged",
            initial_fractional_position=[0.5, 0.25, 0.25],
            source_structure_id=host.id,
        )
        document.sites[site.id] = site

        row = MuonRelaxationRow(
            site_id=site.id,
            label="Drifted",
            initial_fractional_position=(0.5, 0.25, 0.25),
            charge_state="positive_muon",
            supercell_matrix=((2, 0, 0), (0, 1, 0), (0, 0, 1)),
            muon_constraint="symmetry",
            constraint_normals_cartesian=((1.0, 0.0, 0.0),),
            constraint_locus_summary="2D plane (6f · m, 1 constraint)",
            workflow_owns_ionic_constraints=True,
        )
        definition = CalculationDefinition(
            workflow_stage=WorkflowStage.MUON_RELAXATION,
            calc_type="castep_muon_relaxation",
            parameters={},
            input_structure_ids=[host.id],
            input_site_ids=[site.id],
        )
        document.calculations[definition.id] = definition
        job = _muon_job(service, document, "Drifted", "castep_positivemuon_relaxation")
        run = CalculationRun(job_id=job.id)
        document.runs[run.id] = run
        _bind_rows(definition, [(row, job)])

        # Rigid cell drift of +0.10 host frac along a (+0.40 Å; = +0.05 supercell frac along a),
        # plus physical muon motion of +0.0375 host frac along b (+0.15 Å),
        # plus balanced host relaxation of +-0.015 along c (+-0.06 Å, zero mean shift).
        output_dir = tmp_path / "drifted_out"
        output_dir.mkdir()
        (output_dir / f"{job.label}.param").write_text(
            "TASK : GEOMETRYOPTIMIZATION\nGEOM_FORCE_TOL : 0.02 eV/ang\n",
            encoding="utf-8",
        )
        (output_dir / f"{job.label}-out.cell").write_text(
            """\
%BLOCK LATTICE_CART
ang
8.0 0.0 0.0
0.0 4.0 0.0
0.0 0.0 4.0
%ENDBLOCK LATTICE_CART

%BLOCK POSITIONS_FRAC
Si 0.05 0.0 0.015
Si 0.55 0.0 0.985
H:mu 0.30 0.2875 0.25
%ENDBLOCK POSITIONS_FRAC
""",
            encoding="utf-8",
        )

        controller = MuonRelaxationController(
            make_context(
                document=document,
                project_service=service,
                job_output_directory=lambda _job: output_dir,
            ),
            _stub_muon_deps(),
            _FakeMuonRelaxationView(),
        )

        parsed = CastepResult(
            completed=True,
            total_energy=-15.0,
            unconstrained_muon_force_eV_per_A=0.032,
            unconstrained_muon_force_vector_eV_per_A=(0.032, 0.0, 0.0),
            warnings=(),
        )
        artifacts = collect_job_artifacts(output_dir, job.label, want_out_cell=True)
        result = controller.build_result(job, parsed, run, artifacts)

        assert result.payload["unconstrained_muon_force_eV_per_A"] == pytest.approx(0.032)
        assert result.payload["unconstrained_muon_force_vector_eV_per_A"] == [0.032, 0.0, 0.0]
        assert result.payload["geom_force_tol_eV_per_A"] == pytest.approx(0.02)
        assert result.payload["host_centroid_shift_ang"] == pytest.approx(0.40, abs=1e-4)
        assert result.payload["muon_excursion_ang"] == pytest.approx(0.15, abs=1e-4)
        assert result.payload["max_host_displacement_ang"] == pytest.approx(0.06, abs=1e-4)
        assert result.payload["muon_final_fractional_position_host_frame"] == pytest.approx(
            [0.5, 0.2875, 0.25], abs=1e-6
        )
        assert site.relaxed_fractional_position == pytest.approx([0.5, 0.2875, 0.25], abs=1e-6)

        # When CASTEP prints only (cons'd) forces, unconstrained_muon_force_eV_per_A stays None (never 0.0).
        parsed_consd = CastepResult(
            completed=True,
            total_energy=-15.0,
            unconstrained_muon_force_eV_per_A=None,
            warnings=(),
        )
        res_consd = controller.build_result(job, parsed_consd, run, artifacts)
        assert res_consd.payload["unconstrained_muon_force_eV_per_A"] is None

        # build_states exposes pre-constraint force, excursion, and ran constraint on RelaxationRunState.
        stored_result = Result(
            calculation_run_id=run.id,
            result_type="muon_relaxation",
            data=dict(res_consd.payload),
        )
        document.results[stored_result.id] = stored_result
        run.result_id = stored_result.id
        set_job_state(job, JobStatus.COMPLETED)
        document.ui_state[controller.active_key] = str(definition.id)
        controller._context = make_context(
            document=document,
            project_service=service,
            job_output_directory=lambda _job: output_dir,
            run_for_job=lambda jid: run if jid == job.id else None,
        )
        states = controller.build_states()
        state = states["positivemuon:Drifted"]
        assert state.unconstrained_muon_force_eV_per_A is None
        assert state.geom_force_tol_eV_per_A == pytest.approx(0.02)
        assert state.muon_excursion_ang == pytest.approx(0.15, abs=1e-4)
        assert state.host_centroid_shift_ang == pytest.approx(0.40, abs=1e-4)
        assert state.ran_muon_constraint == "symmetry"

    @pytest.mark.parametrize("edited_constraint", ["fixed", "free"])
    def test_build_result_records_the_constraint_of_the_row_that_wrote_the_job(
        self, tmp_path: Path, edited_constraint: str
    ) -> None:
        """A row edited after its job was written does not change what the job's result records.

        The edited row is stored as a new definition (as Run stores it); its signature
        differs, so the job's binding stays with the row that wrote it, and a later
        collection of the job's output (``Check now`` on an ended cluster job) still
        records that row's constraint.
        """

        from dataclasses import replace

        from mufinder.app.relaxation_types import MuonRelaxationConfig, MuonRelaxationRow
        from mufinder.domain.models import CalculationDefinition, MuonSite

        service = ProjectService()
        document, host = muon_host_document(service, tmp_path)
        site = MuonSite(
            label="Held",
            status="staged",
            initial_fractional_position=[0.5, 0.25, 0.25],
            source_structure_id=host.id,
        )
        document.sites[site.id] = site
        written = MuonRelaxationRow(
            site_id=site.id,
            label="Held",
            initial_fractional_position=(0.5, 0.25, 0.25),
            charge_state="positive_muon",
            supercell_matrix=((2, 0, 0), (0, 1, 0), (0, 0, 1)),
            muon_constraint="symmetry",
            constraint_normals_cartesian=((1.0, 0.0, 0.0),),
            constraint_locus_summary="2D plane (6f · m, 1 constraint)",
            workflow_owns_ionic_constraints=True,
        )
        definition = CalculationDefinition(
            workflow_stage=WorkflowStage.MUON_RELAXATION,
            calc_type="castep_muon_relaxation",
            parameters={},
            input_structure_ids=[host.id],
            input_site_ids=[site.id],
        )
        document.calculations[definition.id] = definition
        job = _muon_job(service, document, "Held", "castep_positivemuon_relaxation")
        run = CalculationRun(job_id=job.id)
        document.runs[run.id] = run
        _bind_rows(definition, [(written, job)])
        set_job_state(job, "failed")

        output_dir = tmp_path / "held_out"
        output_dir.mkdir()
        (output_dir / f"{job.label}-out.cell").write_text(
            """\
%BLOCK LATTICE_CART
ang
8.0 0.0 0.0
0.0 4.0 0.0
0.0 0.0 4.0
%ENDBLOCK LATTICE_CART

%BLOCK POSITIONS_FRAC
Si 0.0 0.0 0.0
Si 0.5 0.0 0.0
H:mu 0.25 0.25 0.25
%ENDBLOCK POSITIONS_FRAC
""",
            encoding="utf-8",
        )
        controller = MuonRelaxationController(
            make_context(
                document=document,
                project_service=service,
                job_output_directory=lambda _job: output_dir,
            ),
            _stub_muon_deps(),
            _FakeMuonRelaxationView(),
        )
        document.ui_state[controller.active_key] = str(definition.id)

        # The row is edited and Run stores the page's configuration again.
        edited = (
            replace(
                written,
                muon_constraint="fixed",
                constraint_normals_cartesian=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
                constraint_locus_summary="",
            )
            if edited_constraint == "fixed"
            else replace(
                written,
                muon_constraint="free",
                constraint_normals_cartesian=(),
                constraint_locus_summary="",
                workflow_owns_ionic_constraints=False,
            )
        )
        stored = controller.store_configuration(
            serialize_muon_relaxation_config(MuonRelaxationConfig(rows=(edited,))),
            input_structure_id=host.id,
            output_directory=tmp_path / "files" / "muon_relaxation",
            register=service.register_muon_relaxation_definition,
        )
        assert stored.id != definition.id
        assert controller.job_for_label(stored, "Held", "positive_muon") is None

        found_definition, found_row = controller.definition_and_row_for_job(job)
        assert found_definition is definition
        assert found_row is not None and found_row.muon_constraint == "symmetry"

        parsed = CastepResult(completed=True, total_energy=-15.0, warnings=())
        artifacts = collect_job_artifacts(output_dir, job.label, want_out_cell=True)
        result = controller.build_result(job, parsed, run, artifacts)

        assert result.payload["muon_constraint"] == "symmetry"
        assert result.payload["workflow_owns_ionic_constraints"] is True

    def test_muon_controller_stage_transition_state_prefills_symmetry_and_fixed_rows(
        self, qapp, tmp_path: Path
    ) -> None:
        from mufinder.app.muon_relaxation_widget import MuonRelaxationWidget
        from mufinder.castep_io.types import ValueWithUnit
        from mufinder.services.stopping_sites import create_transition_state_site

        service = ProjectService()
        document, host = muon_host_document(service, tmp_path)
        document.project.recommended_xc_functional = "PBE"
        document.project.recommended_cutoff_energy = 500.0
        document.project.recommended_kpoint_grid = [4, 4, 4]
        document.project.recommended_kpoint_lattice = [list(vec) for vec in host.lattice_vectors]

        # 1. 2D mirror-plane transition state in Muonium with 2x2x2 supercell -> auto "symmetry".
        ts_mirror_record = create_transition_state_site(
            document,
            (0.5, 0.23, 0.17),
            charge_state="muonium",
            label="ts_mirror",
            origin="symmetry_locus",
            supercell_matrix=((2, 0, 0), (0, 2, 0), (0, 0, 2)),
        )
        ts_mirror_site = document.sites[ts_mirror_record.representative_site_id]

        # 2. General 3D transition state in Positive muon -> auto "fixed".
        ts_3d_record = create_transition_state_site(
            document,
            (0.13, 0.29, 0.41),
            charge_state="positive_muon",
            label="ts_3d",
            origin="neb_peak",
        )
        ts_3d_site = document.sites[ts_3d_record.representative_site_id]

        widget = MuonRelaxationWidget()
        shown_calls: list[bool] = []
        deps = _stub_muon_deps(show_staged_sites=lambda: shown_calls.append(True))
        controller = MuonRelaxationController(
            make_context(document=document, project_service=service),
            deps,
            widget,
        )
        try:
            key_mirror = controller.stage_transition_state(
                ts_mirror_site,
                parameter_values={"geom_force_tol": ValueWithUnit(0.02, "eV/ang")},
            )
            assert key_mirror == "muonium:ts_mirror"
            assert len(shown_calls) == 1
            assert widget._charge_tabs.currentWidget() is widget._tables_by_charge_state["muonium"]

            key_3d = controller.stage_transition_state(ts_3d_site, show_page=False)
            assert key_3d == "positivemuon:ts_3d"
            assert len(shown_calls) == 1  # show_page=False respected

            # Explicit override on a 2D site to "fixed" with explicit unit cell stays unit cell.
            from mufinder.app.adapter_common import IDENTITY_SUPERCELL

            ts_override_record = create_transition_state_site(
                document,
                (0.5, 0.5, 0.5),
                charge_state="positive_muon",
                label="ts_override",
            )
            ts_override_site = document.sites[ts_override_record.representative_site_id]
            key_override = controller.stage_transition_state(
                ts_override_site,
                supercell_matrix=IDENTITY_SUPERCELL,
                muon_constraint="fixed",
                show_page=False,
            )
            assert key_override == "positivemuon:ts_override"

            config = widget.build_config_for_rows(list(widget._row_entries()), use_recorded=False)
            by_key = {muon_relaxation_row_key(row): row for row in config.rows}

            mirror_row = by_key["muonium:ts_mirror"]
            assert mirror_row.charge_state == "muonium"
            assert mirror_row.supercell_matrix == ((2, 0, 0), (0, 2, 0), (0, 0, 2))
            assert mirror_row.muon_constraint == "symmetry"
            assert mirror_row.workflow_owns_ionic_constraints is True
            assert mirror_row.constraint_normals_cartesian == ((1.0, 0.0, 0.0),)
            # Implicit project defaults are NOT frozen as explicit row overrides (matching stage_sites),
            # while explicit caller overrides (geom_force_tol) are preserved.
            assert "xc_functional" not in mirror_row.parameter_values
            assert "cut_off_energy" not in mirror_row.parameter_values
            assert "kpoint_mp_grid" not in mirror_row.parameter_values
            assert mirror_row.parameter_values["geom_force_tol"] == ValueWithUnit(0.02, "eV/ang")
            mirror_loc = widget._row_location_for_key("muonium:ts_mirror")
            assert mirror_loc is not None
            mirror_eff = widget._effective_params_for_row(
                widget._row_id_at(mirror_loc[1], table=mirror_loc[0])
            )
            assert mirror_eff["xc_functional"] == "PBE"
            assert mirror_eff["cut_off_energy"] == ValueWithUnit(500.0, "eV")
            assert mirror_eff["kpoint_mp_grid"] == (2, 2, 2)
            assert mirror_eff["geom_force_tol"] == ValueWithUnit(0.02, "eV/ang")

            # Unspecified supercell inherits default_supercell_matrix() (2x2x2) consistently across
            # effective k-point rescaling, constraint preview, and the staged row.
            general_row = by_key["positivemuon:ts_3d"]
            assert general_row.supercell_matrix == ((2, 0, 0), (0, 2, 0), (0, 0, 2))
            assert general_row.muon_constraint == "fixed"
            assert general_row.workflow_owns_ionic_constraints is True
            assert general_row.parameter_values == {}
            general_loc = widget._row_location_for_key("positivemuon:ts_3d")
            assert general_loc is not None
            assert widget._effective_params_for_row(
                widget._row_id_at(general_loc[1], table=general_loc[0])
            )["kpoint_mp_grid"] == (2, 2, 2)

            # Explicit identity supercell stays unit cell with unscaled (4, 4, 4) effective k-points.
            override_row = by_key["positivemuon:ts_override"]
            assert override_row.supercell_matrix is None
            assert override_row.muon_constraint == "fixed"
            assert override_row.parameter_values == {}
            override_loc = widget._row_location_for_key("positivemuon:ts_override")
            assert override_loc is not None
            assert widget._effective_params_for_row(
                widget._row_id_at(override_loc[1], table=override_loc[0])
            )["kpoint_mp_grid"] == (4, 4, 4)
        finally:
            widget.close()

    def test_muon_controller_continue_locks_spin_polarized_when_symmetry_locus_depends_on_it(
        self,
        tmp_path: Path,
    ) -> None:
        from mufinder.app.relaxation_types import MuonRelaxationConfig, MuonRelaxationRow
        from mufinder.domain.models import MuonSite, Structure

        service = ProjectService()
        document = service.create_project(tmp_path, "afm_continue")
        host = Structure(
            label="afm_fe",
            origin="test",
            lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 8.0]],
            species=["Fe", "Fe"],
            fractional_positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.5]],
            properties={"atomic_spins": [2.0, -2.0]},
        )
        document.structures[host.id] = host
        document.project.host_structure_id = host.id

        site = MuonSite(
            label="AFM Line",
            status="staged",
            initial_fractional_position=[0.5, 0.29, 0.25],
            source_structure_id=host.id,
        )
        document.sites[site.id] = site

        draft_row = MuonRelaxationRow(
            site_id=site.id,
            label="AFM Line",
            initial_fractional_position=(0.5, 0.29, 0.25),
            charge_state="muonium",
            parameter_values={"spin_polarized": False},
            muon_constraint="symmetry",
        )
        view = _FakeMuonRelaxationView(
            form_state={
                "rows": [
                    {
                        "site_id": str(site.id),
                        "label": "AFM Line",
                        "fractional_position": [0.5, 0.29, 0.25],
                        "charge_state": "muonium",
                        "supercell_matrix": None,
                        "parameter_values": {"spin_polarized": False},
                        "added_advanced": [],
                        "imported": False,
                        "import_batch_id": None,
                        "muon_constraint": "symmetry",
                    }
                ]
            }
        )
        view.continue_relaxation_dialog_seed = lambda key: {  # type: ignore[attr-defined]
            "specs": [],
            "workflow_stage": "muon_relaxation",
            "parameter_values": {"geom_max_iter": 200, "spin_polarized": False},
            "added_advanced": (),
            "locked_values": {"task": "GEOMETRYOPTIMIZATION", "charge": "+0 (muonium)"},
            "species_options": (),
        }

        controller = MuonRelaxationController(
            make_context(document=document, project_service=service),
            _stub_muon_deps(),
            view,
        )
        controller.configure(MuonRelaxationConfig(rows=(draft_row,)))

        definition = controller.active_definition()
        assert definition is not None
        stored_row = deserialize_muon_relaxation_config(
            definition.parameters["configuration"]
        ).rows[0]
        assert len(stored_row.constraint_normals_cartesian) == 2

        # Continue seed locks spin_polarized=FALSE and keeps False in parameter_values.
        seed = controller.continue_relaxation_dialog_seed("muonium:AFM Line")
        assert seed is not None
        assert seed["locked_values"]["spin_polarized"] == "FALSE (locked by 'Muon constraint')"
        assert seed["parameter_values"]["spin_polarized"] is False

        # Flipping spin_polarized to True is rejected by both render_row_inputs and update_row_parameters.
        assert (
            controller.render_row_inputs(
                "muonium:AFM Line", {"spin_polarized": True, "geom_max_iter": 400}, ()
            )
            is None
        )
        assert (
            controller.update_row_parameters(
                "muonium:AFM Line", {"spin_polarized": True, "geom_max_iter": 400}, ()
            )
            is False
        )
        # Active definition remains unchanged after refusal.
        unchanged = deserialize_muon_relaxation_config(definition.parameters["configuration"]).rows[
            0
        ]
        assert unchanged.parameter_values.get("spin_polarized") is False
        assert unchanged.constraint_normals_cartesian == stored_row.constraint_normals_cartesian

        # Benign edit keeping spin_polarized=False succeeds with exact stored normals.
        assert (
            controller.update_row_parameters(
                "muonium:AFM Line", {"spin_polarized": False, "geom_max_iter": 400}, ()
            )
            is True
        )
        rendered = controller.render_row_inputs(
            "muonium:AFM Line", {"spin_polarized": False, "geom_max_iter": 400}, ()
        )
        assert rendered is not None
        assert "SPIN_POLARIZED : FALSE" in rendered.param
        assert "GEOM_MAX_ITER : 400" in rendered.param

        # Continuing the row as the page shows it: the page's row lacks the anchor
        # fingerprint configure resolved; storing it resolves it again, as Run does.
        resolved = deserialize_muon_relaxation_config(definition.parameters["configuration"]).rows[
            0
        ]
        assert resolved.constraint_anchor_fingerprint is not None
        view.shown_rows = {  # type: ignore[attr-defined]
            "muonium:AFM Line": dataclasses.replace(resolved, constraint_anchor_fingerprint=None)
        }
        assert controller.update_row_parameters(
            "muonium:AFM Line",
            {"spin_polarized": False, "geom_max_iter": 500},
            (),
            as_shown=True,
        )
        after = deserialize_muon_relaxation_config(definition.parameters["configuration"]).rows[0]
        assert after.constraint_anchor_fingerprint == resolved.constraint_anchor_fingerprint
        assert after.constraint_normals_cartesian == resolved.constraint_normals_cartesian
        assert after.parameter_values["geom_max_iter"] == 500

        # A constraint changed on the page and not run since is the one the dialog describes.
        view.shown_rows = {  # type: ignore[attr-defined]
            "muonium:AFM Line": dataclasses.replace(
                resolved,
                muon_constraint="fixed",
                constraint_normals_cartesian=FIXED_MUON_CONSTRAINT_NORMALS,
                constraint_locus_summary="fixed",
                constraint_anchor_fingerprint=None,
            )
        }
        seed = controller.continue_relaxation_dialog_seed("muonium:AFM Line")
        assert seed is not None
        # It is the one a continuation writes, so the note does not call it locked.
        assert seed["constraint_note"] == "Muon constraint: Fix muon position — fixed."
        assert "spin_polarized" not in seed["locked_values"]

    def test_muon_controller_build_result_measures_supercell_excursion_and_feeds_drift_corrected_analysis(
        self,
        tmp_path: Path,
    ) -> None:
        from mufinder.app.relaxation_types import MuonRelaxationRow
        from mufinder.domain.models import CalculationDefinition, MuonSite, Result
        from mufinder.services.source_candidates import completed_muon_relaxation_sources

        service = ProjectService()
        document, host = muon_host_document(service, tmp_path)

        # 1. Supercell hop by 1 full host lattice vector (0.25 -> 0.75 in 2x1x1 supercell):
        # folds to identical host frac (0.5, 0.25, 0.25) yet moved 4.0 Å in the supercell!
        hop_site = MuonSite(
            label="Hop",
            status="staged",
            initial_fractional_position=[0.5, 0.25, 0.25],
            source_structure_id=host.id,
        )
        # 2. Pre-submission symmetry snap: row.initial=(0.501, 0.25, 0.25) snapped to 0.25 in
        # submitted <seed>.cell, then rigidly drifted with zero physical motion -> excursion == 0.0 Å!
        snapped_site = MuonSite(
            label="Snapped",
            status="staged",
            initial_fractional_position=[0.501, 0.25, 0.25],
            source_structure_id=host.id,
        )
        document.sites[hop_site.id] = hop_site
        document.sites[snapped_site.id] = snapped_site

        hop_row = MuonRelaxationRow(
            site_id=hop_site.id,
            label="Hop",
            initial_fractional_position=(0.5, 0.25, 0.25),
            charge_state="positive_muon",
            supercell_matrix=((2, 0, 0), (0, 1, 0), (0, 0, 1)),
        )
        snapped_row = MuonRelaxationRow(
            site_id=snapped_site.id,
            label="Snapped",
            initial_fractional_position=(0.501, 0.25, 0.25),
            charge_state="positive_muon",
            supercell_matrix=((2, 0, 0), (0, 1, 0), (0, 0, 1)),
            muon_constraint="symmetry",
            constraint_normals_cartesian=((1.0, 0.0, 0.0),),
            workflow_owns_ionic_constraints=True,
        )
        definition = CalculationDefinition(
            workflow_stage=WorkflowStage.MUON_RELAXATION,
            calc_type="castep_muon_relaxation",
            parameters={},
            input_structure_ids=[host.id],
            input_site_ids=[hop_site.id, snapped_site.id],
        )
        document.calculations[definition.id] = definition
        hop_job = _muon_job(service, document, "Hop", "castep_positivemuon_relaxation")
        snapped_job = _muon_job(service, document, "Snapped", "castep_positivemuon_relaxation")
        hop_run = CalculationRun(job_id=hop_job.id)
        snapped_run = CalculationRun(job_id=snapped_job.id)
        document.runs[hop_run.id] = hop_run
        document.runs[snapped_run.id] = snapped_run
        _bind_rows(definition, [(hop_row, hop_job), (snapped_row, snapped_job)])

        out_dir = tmp_path / "excursion_jobs"
        out_dir.mkdir()
        # Hop: started at supercell x=0.25, ended at x=0.75 + rigid drift 0.05 = 0.80.
        (out_dir / "Hop.cell").write_text(
            """\
%BLOCK LATTICE_CART
ang
8.0 0.0 0.0
0.0 4.0 0.0
0.0 0.0 4.0
%ENDBLOCK LATTICE_CART

%BLOCK POSITIONS_FRAC
Si 0.00 0.0 0.0
Si 0.50 0.0 0.0
H:mu 0.25 0.25 0.25
%ENDBLOCK POSITIONS_FRAC
""",
            encoding="utf-8",
        )
        (out_dir / "Hop-out.cell").write_text(
            """\
%BLOCK LATTICE_CART
ang
8.0 0.0 0.0
0.0 4.0 0.0
0.0 0.0 4.0
%ENDBLOCK LATTICE_CART

%BLOCK POSITIONS_FRAC
Si 0.05 0.0 0.0
Si 0.55 0.0 0.0
H:mu 0.80 0.25 0.25
%ENDBLOCK POSITIONS_FRAC
""",
            encoding="utf-8",
        )
        # Snapped: submitted seed snapped to 0.25, relaxed with rigid drift +0.125 (0.5 Å).
        (out_dir / "Snapped.cell").write_text(
            """\
%BLOCK LATTICE_CART
ang
8.0 0.0 0.0
0.0 4.0 0.0
0.0 0.0 4.0
%ENDBLOCK LATTICE_CART

%BLOCK POSITIONS_FRAC
Si 0.00 0.0 0.0
Si 0.50 0.0 0.0
H:mu 0.25 0.25 0.25
%ENDBLOCK POSITIONS_FRAC
""",
            encoding="utf-8",
        )
        (out_dir / "Snapped-out.cell").write_text(
            """\
%BLOCK LATTICE_CART
ang
8.0 0.0 0.0
0.0 4.0 0.0
0.0 0.0 4.0
%ENDBLOCK LATTICE_CART

%BLOCK POSITIONS_FRAC
Si 0.125 0.0 0.0
Si 0.625 0.0 0.0
H:mu 0.375 0.25 0.25
%ENDBLOCK POSITIONS_FRAC
""",
            encoding="utf-8",
        )

        controller = MuonRelaxationController(
            make_context(
                document=document,
                project_service=service,
                job_output_directory=lambda _job: out_dir,
            ),
            _stub_muon_deps(),
            _FakeMuonRelaxationView(),
        )
        parsed = CastepResult(completed=True, total_energy=-15.0, warnings=())

        hop_res = controller.build_result(
            hop_job, parsed, hop_run, collect_job_artifacts(out_dir, "Hop", want_out_cell=True)
        )
        snapped_res = controller.build_result(
            snapped_job,
            parsed,
            snapped_run,
            collect_job_artifacts(out_dir, "Snapped", want_out_cell=True),
        )

        assert hop_res.payload["muon_excursion_ang"] == pytest.approx(4.0, abs=1e-5)
        assert snapped_res.payload["muon_excursion_ang"] == pytest.approx(0.0, abs=1e-6)
        # Raw folded host positions differ because of different rigid drifts (+0.10 vs +0.25 host frac),
        # while drift-corrected host-frame positions match identically at (0.5, 0.25, 0.25)!
        assert hop_res.payload["muon_final_fractional_position_host"] == pytest.approx(
            [0.6, 0.25, 0.25], abs=1e-6
        )
        assert snapped_res.payload["muon_final_fractional_position_host"] == pytest.approx(
            [0.75, 0.25, 0.25], abs=1e-6
        )

        # Downstream Relaxation Analysis prefers drift-corrected muon_final_fractional_position_host_frame.
        for job, run, res in ((hop_job, hop_run, hop_res), (snapped_job, snapped_run, snapped_res)):
            stored = Result(
                calculation_run_id=run.id,
                result_type="muon_relaxation",
                data=res.payload,
                derived_structure_ids=list(res.derived_structure_ids),
            )
            document.results[stored.id] = stored
            run.result_id = stored.id
            set_job_state(job, JobStatus.COMPLETED)

        sources = completed_muon_relaxation_sources(
            document,
            [
                ("Hop", "positive_muon", hop_site.id, hop_job),
                ("Snapped", "positive_muon", snapped_site.id, snapped_job),
            ],
            run_for_job=lambda jid: hop_run if jid == hop_job.id else snapped_run,
            total_energy_for_job=lambda _jid: -15.0,
        )
        assert len(sources) == 2
        assert sources[0].folded_fractional_position == pytest.approx((0.5, 0.25, 0.25), abs=1e-6)
        assert sources[1].folded_fractional_position == pytest.approx((0.5, 0.25, 0.25), abs=1e-6)

        # Legacy result without host_frame falls back to muon_final_fractional_position_host.
        legacy_result = document.results[hop_run.result_id]
        legacy_result.data.pop("muon_final_fractional_position_host_frame")
        legacy_sources = completed_muon_relaxation_sources(
            document,
            [("Hop", "positive_muon", hop_site.id, hop_job)],
            run_for_job=lambda _jid: hop_run,
            total_energy_for_job=lambda _jid: -15.0,
        )
        assert legacy_sources[0].folded_fractional_position == pytest.approx(
            (0.6, 0.25, 0.25), abs=1e-6
        )

    def test_muon_controller_failed_configure_blocks_stale_free_submission(
        self, qapp, tmp_path: Path, monkeypatch
    ) -> None:
        from dataclasses import replace

        from mufinder.app.muon_relaxation_widget import MuonRelaxationWidget
        from mufinder.domain.models import MuonSite

        service = ProjectService()
        document, host = muon_host_document(service, tmp_path)
        site = MuonSite(
            label="General",
            status="staged",
            initial_fractional_position=[0.13, 0.29, 0.41],
            source_structure_id=host.id,
        )
        document.sites[site.id] = site

        widget = MuonRelaxationWidget()
        warnings: list[tuple[str, str]] = []
        submitted_plans: list[object] = []
        controller = MuonRelaxationController(
            replace(
                make_context(document=document, project_service=service),
                show_warning=lambda title, text: warnings.append((title, text)),
            ),
            _stub_muon_deps(),
            widget,
        )
        widget.configure_requested.connect(controller.configure)
        widget.submit_local_requested.connect(lambda keys: controller.submit(keys, target="local"))
        monkeypatch.setattr(
            controller,
            "plan_jobs",
            lambda keys: (submitted_plans.append(list(keys)), [])[1],
        )
        try:
            # 1. Configure a valid Free row first so an active Free definition exists.
            widget.add_staged_sites(
                [
                    {
                        "id": str(site.id),
                        "label": "General",
                        "fractional_position": [0.13, 0.29, 0.41],
                    }
                ]
            )
            free_cfg = widget.build_config_for_rows(list(widget._row_entries()), use_recorded=False)
            assert controller.configure(free_cfg) is True
            assert controller.active_definition() is not None

            # 2. Mutate the row to an invalid conflicting parameter (controller-only error, bypassing
            # widget-side host preview) and click Run locally.
            row_id = widget._row_id_at(0)
            assert row_id is not None
            widget._store_row_constraint_fields(row_id, mode="fixed", owns=True)
            widget._row_parameter_values[row_id] = {"fix_com": True}
            widget._table.selectRow(0)
            widget._run_local_button.click()

            assert len(warnings) == 1
            assert warnings[0][0] == "Muon relaxation setup invalid"
            # Stale Free definition must NOT be submitted!
            assert submitted_plans == []
        finally:
            widget.close()

    def test_stage_transition_state_uses_charge_specific_seed_and_expands_nudged_structure(
        self, qapp, tmp_path: Path
    ) -> None:
        from mufinder.app.muon_relaxation_widget import MuonRelaxationWidget
        from mufinder.domain.models import CalculationRun, Structure
        from mufinder.services.stopping_sites import create_transition_state_site

        service = ProjectService()
        document, host = muon_host_document(service, tmp_path)

        # Create a dual-charge TS site at (0.5, 0.5, 0.5), mark positive_muon relaxed so
        # site.relaxation_run_id is populated and site.initial_fractional_position stays [0.5, 0.5, 0.5].
        ts_rec = create_transition_state_site(
            document,
            (0.5, 0.5, 0.5),
            charge_state="positive_muon",
            label="dual_ts",
        )
        site = document.sites[ts_rec.representative_site_id]
        pos_job = _muon_job(service, document, "dual_ts", "castep_positivemuon_relaxation")
        pos_run = CalculationRun(job_id=pos_job.id)
        document.runs[pos_run.id] = pos_run
        site.relaxation_run_id = pos_run.id

        # Attach an off-ridge nudged 2x1x1 seed structure ONLY for muonium via by_charge["muonium"],
        # carrying both a distorted host Si ion (x=0.01) and a nudged off-ridge H:mu (0.28, 0.31, 0.37).
        nudged_structure = Structure(
            label="dual_ts_muonium_nudged",
            origin="ridge_nudge",
            lattice_vectors=[[8.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
            species=["Si", "Si", "H:mu"],
            fractional_positions=[
                [0.01, 0.0, 0.0],
                [0.49, 0.0, 0.0],
                [0.28, 0.31, 0.37],
            ],
            parent_structure_id=host.id,
        )
        document.structures[nudged_structure.id] = nudged_structure
        site.properties["transition_state"] = {
            "origin": "symmetry_locus",
            "by_charge": {
                "muonium": {
                    "origin": "ridge_nudge",
                    "seed_structure_id": str(nudged_structure.id),
                    "seed_site_fractional": [0.56, 0.31, 0.37],
                    "supercell_matrix": [[2, 0, 0], [0, 1, 0], [0, 0, 1]],
                }
            },
        }

        widget = MuonRelaxationWidget()
        controller = MuonRelaxationController(
            make_context(document=document, project_service=service),
            _stub_muon_deps(),
            widget,
        )
        try:
            key = controller.stage_transition_state(site, charge_state="muonium", show_page=False)
            assert key == "muonium:dual_ts"
            config = widget.build_config_for_rows(list(widget._row_entries()), use_recorded=False)
            assert len(config.rows) == 1
            staged = config.rows[0]
            assert staged.charge_state == "muonium"
            assert staged.supercell_matrix == ((2, 0, 0), (0, 1, 0), (0, 0, 1))
            assert staged.initial_fractional_position == pytest.approx((0.56, 0.31, 0.37), abs=1e-6)
            assert staged.seed_structure_id == nudged_structure.id
            # Off-ridge nudged general 3D position auto-selects "fixed".
            assert staged.muon_constraint == "fixed"

            # Job expansion uses the nudged seed structure (both distorted host Si and nudged H:mu).
            expansion = controller._expand_for_host(document, host, config)
            positions = expansion.jobs[0].cell_file.positions_frac.positions
            si_coords = [pos.coordinates for pos in positions if pos.species == "Si"]
            mu_coords = [pos.coordinates for pos in positions if pos.species.lower() == "h:mu"]
            assert si_coords[0] == pytest.approx((0.01, 0.0, 0.0), abs=1e-8)
            assert si_coords[1] == pytest.approx((0.49, 0.0, 0.0), abs=1e-8)
            assert mu_coords == [pytest.approx((0.28, 0.31, 0.37), abs=1e-8)]
            assert expansion.jobs[0].provenance["seed_structure_id"] == str(nudged_structure.id)

            # Changing the row's supercell clears the incompatible seed_structure_id.
            mu_table = widget._tables_by_charge_state["muonium"]
            row_id = widget._row_id_at(0, table=mu_table)
            assert row_id is not None
            widget.set_row_supercell(row_id, ((2, 0, 0), (0, 2, 0), (0, 0, 2)))
            changed_config = widget.build_config_for_rows(
                list(widget._row_entries()), use_recorded=False
            )
            assert changed_config.rows[0].seed_structure_id is None
        finally:
            widget.close()

    def test_stage_transition_state_rescales_kpoints_without_reference_lattice_and_rejects_foreign_sites(
        self, qapp, tmp_path: Path
    ) -> None:
        from mufinder.app.adapter_common import IDENTITY_SUPERCELL
        from mufinder.app.muon_relaxation_widget import MuonRelaxationWidget
        from mufinder.domain.models import MuonSite
        from mufinder.services.stopping_sites import create_transition_state_site

        service = ProjectService()
        document, host = muon_host_document(service, tmp_path, lattice_vectors=ORTHORHOMBIC_LATTICE)
        # Recommended k-point grid WITHOUT stored recommended_kpoint_lattice.
        document.project.recommended_kpoint_grid = [4, 4, 4]
        document.project.recommended_kpoint_lattice = None

        ts_rec = create_transition_state_site(
            document,
            (0.5, 0.23, 0.17),
            charge_state="positive_muon",
            label="ts_no_ref",
            supercell_matrix=((2, 0, 0), (0, 2, 0), (0, 0, 2)),
        )
        ts_site = document.sites[ts_rec.representative_site_id]

        widget = MuonRelaxationWidget()
        controller = MuonRelaxationController(
            make_context(document=document, project_service=service),
            _stub_muon_deps(),
            widget,
        )
        try:
            # 2x2x2 TS supercell rescales 4x4x4 host grid -> 2x2x2 using active host lattice fallback.
            assert controller.stage_transition_state(ts_site, show_page=False) == (
                "positivemuon:ts_no_ref"
            )
            # Explicit unit cell keeps 4x4x4.
            ts_unit_rec = create_transition_state_site(
                document,
                (0.5, 0.5, 0.5),
                charge_state="positive_muon",
                label="ts_unit",
            )
            ts_unit_site = document.sites[ts_unit_rec.representative_site_id]
            assert (
                controller.stage_transition_state(
                    ts_unit_site, supercell_matrix=IDENTITY_SUPERCELL, show_page=False
                )
                == "positivemuon:ts_unit"
            )

            config = widget.build_config_for_rows(list(widget._row_entries()), use_recorded=False)
            by_key = {muon_relaxation_row_key(row): row for row in config.rows}
            # Project defaults stay inherited (not stored as explicit row overrides) and rescale
            # identically in both widget effective params and job expansion!
            assert by_key["positivemuon:ts_no_ref"].parameter_values == {}
            assert by_key["positivemuon:ts_unit"].parameter_values == {}
            loc_sc = widget._row_location_for_key("positivemuon:ts_no_ref")
            loc_unit = widget._row_location_for_key("positivemuon:ts_unit")
            assert loc_sc is not None and loc_unit is not None
            assert widget._effective_params_for_row(widget._row_id_at(loc_sc[1], table=loc_sc[0]))[
                "kpoint_mp_grid"
            ] == (2, 2, 2)
            assert widget._effective_params_for_row(
                widget._row_id_at(loc_unit[1], table=loc_unit[0])
            )["kpoint_mp_grid"] == (4, 4, 4)
            expansion = controller._expand_for_host(document, host, config)
            grids_by_label = {
                spec.provenance["label"]: spec.cell_file.kpoint_mp_grid for spec in expansion.jobs
            }
            assert grids_by_label == {"ts_no_ref": (2, 2, 2), "ts_unit": (4, 4, 4)}

            # Foreign or deleted MuonSite objects AND unknown UUIDs raise descriptive ValueError.
            foreign_site = MuonSite(
                label="foreign_ts",
                status="generated",
                initial_fractional_position=[0.5, 0.5, 0.5],
                source_structure_id=host.id,
            )
            with pytest.raises(ValueError, match="not in the active project"):
                controller.stage_transition_state(foreign_site, show_page=False)
            with pytest.raises(ValueError, match="not in the active project"):
                controller.stage_transition_state(uuid4(), show_page=False)
        finally:
            widget.close()

    def test_build_result_pairs_host_once_and_guards_force_tol_disk_ownership(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        from datetime import datetime, timedelta, timezone

        import mufinder.science.muon_distortion as md
        from mufinder.app.relaxation_types import MuonRelaxationRow
        from mufinder.castep_io.types import ValueWithUnit
        from mufinder.domain.models import CalculationDefinition, MuonSite

        service = ProjectService()
        document, host = muon_host_document(service, tmp_path)
        site = MuonSite(
            label="Owned",
            status="staged",
            initial_fractional_position=[0.5, 0.25, 0.25],
            source_structure_id=host.id,
        )
        document.sites[site.id] = site
        row = MuonRelaxationRow(
            site_id=site.id,
            label="Owned",
            initial_fractional_position=(0.5, 0.25, 0.25),
            charge_state="positive_muon",
            supercell_matrix=((2, 0, 0), (0, 1, 0), (0, 0, 1)),
            parameter_values={"geom_force_tol": ValueWithUnit(0.03, "eV/ang")},
        )
        definition = CalculationDefinition(
            workflow_stage=WorkflowStage.MUON_RELAXATION,
            calc_type="castep_muon_relaxation",
            parameters={},
            input_structure_ids=[host.id],
            input_site_ids=[site.id],
        )
        document.calculations[definition.id] = definition

        old_job = _muon_job(service, document, "Owned", "castep_positivemuon_relaxation")
        newer_job = _muon_job(service, document, "Owned", "castep_positivemuon_relaxation")
        now = datetime.now(timezone.utc)
        old_job.created_at = now - timedelta(minutes=10)
        newer_job.created_at = now

        out_dir = tmp_path / "shared_seed"
        out_dir.mkdir()
        # Disk .param belongs to newer_job (0.005 eV/ang), NOT old_job (0.03 eV/ang).
        (out_dir / "Owned.param").write_text(
            "TASK : GEOMETRYOPTIMIZATION\nGEOM_FORCE_TOL : 0.005 eV/ang\n",
            encoding="utf-8",
        )
        (out_dir / "Owned-out.cell").write_text(
            """\
%BLOCK LATTICE_CART
ang
8.0 0.0 0.0
0.0 4.0 0.0
0.0 0.0 4.0
%ENDBLOCK LATTICE_CART

%BLOCK POSITIONS_FRAC
Si 0.05 0.0 0.015
Si 0.55 0.0 0.985
H:mu 0.30 0.2875 0.25
%ENDBLOCK POSITIONS_FRAC
""",
            encoding="utf-8",
        )

        old_run = CalculationRun(job_id=old_job.id)
        document.runs[old_run.id] = old_run
        _bind_rows(definition, [(row, old_job)])

        pair_calls = 0
        real_pair = md._pair_host_only

        def _counting_pair(*args, **kwargs):
            nonlocal pair_calls
            pair_calls += 1
            return real_pair(*args, **kwargs)

        monkeypatch.setattr(md, "_pair_host_only", _counting_pair)

        controller = MuonRelaxationController(
            make_context(
                document=document,
                project_service=service,
                job_output_directory=lambda _job: out_dir,
                job_seed_name=lambda _job: "Owned",
            ),
            _stub_muon_deps(),
            _FakeMuonRelaxationView(),
        )
        parsed = CastepResult(completed=True, total_energy=-15.0, warnings=())
        artifacts = collect_job_artifacts(out_dir, "Owned", want_out_cell=True)
        result = controller.build_result(old_job, parsed, old_run, artifacts)

        # Host pairing ran ONCE for the completed geometry (not 3 times).
        assert pair_calls == 1
        # Disk .param owned by newer_job was ignored -> fell back to old_job's row tolerance 0.03 eV/Å.
        assert result.payload["geom_force_tol_eV_per_A"] == pytest.approx(0.03)
        assert result.payload["max_host_displacement_ang"] == pytest.approx(0.06, abs=1e-4)

    def test_staged_transition_state_is_comparable_with_staged_stopping_site(
        self, qapp, tmp_path: Path
    ) -> None:
        from mufinder.app.muon_relaxation_widget import MuonRelaxationWidget
        from mufinder.castep_io.types import ValueWithUnit
        from mufinder.domain.models import MuonSite, Result
        from mufinder.services.source_candidates import (
            compare_relaxation_comparability,
            eligible_quantum_source_candidates,
        )
        from mufinder.services.stopping_sites import create_transition_state_site

        service = ProjectService()
        document, host = muon_host_document(service, tmp_path)
        document.project.recommended_xc_functional = "PBE"
        document.project.recommended_cutoff_energy = 500.0
        document.project.recommended_kpoint_grid = [4, 4, 4]
        document.project.recommended_kpoint_lattice = [list(vec) for vec in host.lattice_vectors]

        # Stage an equilibrium stopping site identically to stage_sites + a TS via stage_transition_state
        # (even when the caller passes project-default cut_off_energy/xc_functional/kpoint_mp_grid).
        eq_site = MuonSite(
            label="Eq Site",
            status="staged",
            initial_fractional_position=[0.25, 0.25, 0.25],
            source_structure_id=host.id,
        )
        document.sites[eq_site.id] = eq_site
        ts_rec = create_transition_state_site(
            document,
            (0.5, 0.25, 0.25),
            charge_state="positive_muon",
            label="TS Mirror",
            supercell_matrix=((2, 0, 0), (0, 2, 0), (0, 0, 2)),
        )
        ts_site = document.sites[ts_rec.representative_site_id]

        widget = MuonRelaxationWidget()
        controller = MuonRelaxationController(
            make_context(document=document, project_service=service),
            _stub_muon_deps(),
            widget,
        )
        try:
            widget.set_host_lattice(host.lattice_vectors)
            widget.set_project_defaults(
                cutoff_energy=500.0,
                kpoint_grid=(4, 4, 4),
                kpoint_reference_lattice=host.lattice_vectors,
                xc_functional="PBE",
            )
            widget.add_staged_sites(
                [
                    {
                        "id": str(eq_site.id),
                        "label": "Eq Site",
                        "fractional_position": [0.25, 0.25, 0.25],
                        "supercell_matrix": [[2, 0, 0], [0, 2, 0], [0, 0, 2]],
                    }
                ]
            )
            assert (
                controller.stage_transition_state(
                    ts_site,
                    parameter_values={
                        "xc_functional": "PBE",
                        "cut_off_energy": ValueWithUnit(500.0, "eV"),
                        "kpoint_mp_grid": (2, 2, 2),
                    },
                    show_page=False,
                )
                == "positivemuon:TS Mirror"
            )
            config = widget.build_config_for_rows(list(widget._row_entries()), use_recorded=False)
            assert controller.configure(config) is True
            definition = controller.active_definition()
            assert definition is not None
            eq_job = _muon_job(service, document, "Eq Site", "castep_positivemuon_relaxation")
            ts_job = _muon_job(service, document, "TS Mirror", "castep_positivemuon_relaxation")
            definition.parameters["job_ids_by_label"] = {
                "positivemuon:Eq Site": str(eq_job.id),
                "positivemuon:TS Mirror": str(ts_job.id),
            }
            expansion = controller._expand_for_host(document, host, config)
            spec_by_label = {spec.provenance["label"]: spec for spec in expansion.jobs}
            for label, job, site in (
                ("Eq Site", eq_job, eq_site),
                ("TS Mirror", ts_job, ts_site),
            ):
                spec = spec_by_label[label]
                relaxed_struct = Structure(
                    label=f"{label}_relaxed",
                    origin="muon_relaxation",
                    lattice_vectors=[list(vec) for vec in spec.structure.lattice_cart.vectors],
                    species=[pos.species for pos in spec.cell_file.positions_frac.positions],
                    fractional_positions=[
                        list(pos.coordinates) for pos in spec.cell_file.positions_frac.positions
                    ],
                    parent_structure_id=host.id,
                    properties={"source_workflow_stage": WorkflowStage.MUON_RELAXATION.value},
                )
                document.structures[relaxed_struct.id] = relaxed_struct
                run = CalculationRun(
                    job_id=job.id,
                    status=JobStatus.COMPLETED,
                    convergence_achieved=True,
                )
                res = Result(
                    calculation_run_id=run.id,
                    result_type=job.calc_type,
                    data={"total_energy": -20.0},
                    derived_structure_ids=[relaxed_struct.id],
                )
                document.results[res.id] = res
                run.result_id = res.id
                document.runs[run.id] = run
                site.status = "relaxed"
                site.relaxation_run_id = run.id
                site.total_energy_eV = -20.0
                set_job_state(job, JobStatus.COMPLETED)

            candidates = eligible_quantum_source_candidates(document)
            by_label = {cand.site.label: cand for cand in candidates}
            assert "Eq Site" in by_label and "TS Mirror" in by_label
            comp = compare_relaxation_comparability(
                document, (by_label["Eq Site"], by_label["TS Mirror"])
            )
            assert comp.comparable is True, comp.reasons
        finally:
            widget.close()

    def test_stage_transition_state_aligns_drifted_seed_and_falls_back_to_fixed_on_asymmetric_seed(
        self, qapp, tmp_path: Path
    ) -> None:
        from mufinder.app.muon_relaxation_widget import MuonRelaxationWidget
        from mufinder.domain.models import Structure
        from mufinder.services.stopping_sites import create_transition_state_site

        service = ProjectService()
        document, host = muon_host_document(service, tmp_path)

        # 1. Pure rigid drift (+0.05 Å along x) on an exact mirror-plane seed must resolve as "symmetry".
        drifted_seed = Structure(
            label="drifted_mirror_seed",
            origin="neb_peak",
            lattice_vectors=[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
            species=["Si", "H:mu"],
            fractional_positions=[[0.0125, 0.0, 0.0], [0.5125, 0.23, 0.17]],
            parent_structure_id=host.id,
        )
        document.structures[drifted_seed.id] = drifted_seed
        ts_drifted_rec = create_transition_state_site(
            document,
            (0.5, 0.23, 0.17),
            charge_state="positive_muon",
            label="ts_drifted",
            seed_structure_id=drifted_seed.id,
        )
        ts_drifted = document.sites[ts_drifted_rec.representative_site_id]

        # 2. Genuinely asymmetrically distorted 2x1x1 seed (Si atoms severely displaced so orbit
        # mapping fails) falls back cleanly to "fixed" when muon_constraint is auto-selected.
        asym_seed = Structure(
            label="asym_seed",
            origin="neb_peak",
            lattice_vectors=[[8.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
            species=["Si", "Si", "H:mu"],
            fractional_positions=[[0.0, 0.0, 0.0], [0.25, 0.45, 0.45], [0.25, 0.23, 0.17]],
            parent_structure_id=host.id,
        )
        document.structures[asym_seed.id] = asym_seed
        ts_asym_rec = create_transition_state_site(
            document,
            (0.5, 0.23, 0.17),
            charge_state="positive_muon",
            label="ts_asym",
            supercell_matrix=((2, 0, 0), (0, 1, 0), (0, 0, 1)),
            seed_structure_id=asym_seed.id,
        )
        ts_asym = document.sites[ts_asym_rec.representative_site_id]

        widget = MuonRelaxationWidget()
        controller = MuonRelaxationController(
            make_context(document=document, project_service=service),
            _stub_muon_deps(),
            widget,
        )
        try:
            assert controller.stage_transition_state(ts_drifted, show_page=False) == (
                "positivemuon:ts_drifted"
            )
            assert controller.stage_transition_state(ts_asym, show_page=False) == (
                "positivemuon:ts_asym"
            )
            config = widget.build_config_for_rows(list(widget._row_entries()), use_recorded=False)
            by_key = {muon_relaxation_row_key(row): row for row in config.rows}
            assert by_key["positivemuon:ts_drifted"].muon_constraint == "symmetry"
            assert by_key["positivemuon:ts_drifted"].constraint_normals_cartesian == (
                (1.0, 0.0, 0.0),
            )
            assert by_key["positivemuon:ts_asym"].muon_constraint == "fixed"
        finally:
            widget.close()

    def test_build_result_excursion_does_not_alias_when_supercell_drift_exceeds_half_host_cell(
        self,
        tmp_path: Path,
    ) -> None:
        from mufinder.app.relaxation_types import MuonRelaxationRow
        from mufinder.domain.models import CalculationDefinition, MuonSite

        service = ProjectService()
        document, host = muon_host_document(service, tmp_path)
        site = MuonSite(
            label="LargeDrift",
            status="staged",
            initial_fractional_position=[0.5, 0.25, 0.25],
            source_structure_id=host.id,
        )
        document.sites[site.id] = site
        row = MuonRelaxationRow(
            site_id=site.id,
            label="LargeDrift",
            initial_fractional_position=(0.5, 0.25, 0.25),
            charge_state="positive_muon",
            supercell_matrix=((2, 0, 0), (0, 1, 0), (0, 0, 1)),
        )
        definition = CalculationDefinition(
            workflow_stage=WorkflowStage.MUON_RELAXATION,
            calc_type="castep_muon_relaxation",
            parameters={},
            input_structure_ids=[host.id],
            input_site_ids=[site.id],
        )
        document.calculations[definition.id] = definition
        job = _muon_job(service, document, "LargeDrift", "castep_positivemuon_relaxation")
        run = CalculationRun(job_id=job.id)
        document.runs[run.id] = run
        _bind_rows(definition, [(row, job)])

        out_dir = tmp_path / "large_drift"
        out_dir.mkdir()
        # Rigid supercell drift of +0.30 along a (+0.60 a_host = +2.4 Å > 0.5 a_host) with ZERO
        # internal motion: must report muon_excursion_ang == 0.0 Å (NOT aliased to 4.0 Å!).
        (out_dir / "LargeDrift.cell").write_text(
            """\
%BLOCK LATTICE_CART
ang
8.0 0.0 0.0
0.0 4.0 0.0
0.0 0.0 4.0
%ENDBLOCK LATTICE_CART

%BLOCK POSITIONS_FRAC
Si 0.00 0.0 0.0
Si 0.50 0.0 0.0
H:mu 0.25 0.25 0.25
%ENDBLOCK POSITIONS_FRAC
""",
            encoding="utf-8",
        )
        (out_dir / "LargeDrift-out.cell").write_text(
            """\
%BLOCK LATTICE_CART
ang
8.0 0.0 0.0
0.0 4.0 0.0
0.0 0.0 4.0
%ENDBLOCK LATTICE_CART

%BLOCK POSITIONS_FRAC
Si 0.30 0.0 0.0
Si 0.80 0.0 0.0
H:mu 0.55 0.25 0.25
%ENDBLOCK POSITIONS_FRAC
""",
            encoding="utf-8",
        )

        controller = MuonRelaxationController(
            make_context(
                document=document,
                project_service=service,
                job_output_directory=lambda _job: out_dir,
            ),
            _stub_muon_deps(),
            _FakeMuonRelaxationView(),
        )
        parsed = CastepResult(completed=True, total_energy=-15.0, warnings=())
        artifacts = collect_job_artifacts(out_dir, "LargeDrift", want_out_cell=True)
        result = controller.build_result(job, parsed, run, artifacts)
        assert result.payload["muon_excursion_ang"] == pytest.approx(0.0, abs=1e-6)

    def test_staging_a_transition_state_row_reuses_the_row_it_has(
        self, qapp, tmp_path: Path
    ) -> None:
        _service, _document, _host, site, widget, controller, _persisted, _window = (
            _row_keyed_controller(tmp_path)
        )
        try:
            key = controller.stage_transition_state_row(site, charge_state="positive_muon")
            assert key == "positivemuon:ts"
            assert widget.has_row(key)
            # Asked again, with other settings: the row it has, unchanged.
            again = controller.stage_transition_state_row(
                site.id,
                charge_state="positive_muon",
                supercell_matrix=((2, 0, 0), (0, 2, 0), (0, 0, 2)),
            )
            assert again == key
            rows = widget.collect_state()["rows"]
            assert len(rows) == 1
            assert rows[0]["supercell_matrix"] in (None, [[1, 0, 0], [0, 1, 0], [0, 0, 1]])
            # Another charge state gets its own row.
            assert (
                controller.stage_transition_state_row(site, charge_state="muonium") == "muonium:ts"
            )
            assert len(widget.collect_state()["rows"]) == 2
            with pytest.raises(ValueError):
                controller.stage_transition_state_row("not-a-site", charge_state="positive_muon")
        finally:
            widget.close()

    def test_a_rows_run_settings_are_what_submitting_it_would_resolve(
        self, qapp, tmp_path: Path
    ) -> None:
        _service, document, _host, site, widget, controller, _persisted, _window = (
            _row_keyed_controller(tmp_path)
        )
        try:
            document.project.recommended_cutoff_energy = 1000.0
            key = controller.stage_transition_state_row(
                site, charge_state="positive_muon", parameter_values={"kpoint_mp_grid": (3, 3, 3)}
            )
            assert key is not None
            # The row stores only its own grid; the cut-off it inherits is resolved too.
            settings = controller.row_run_settings(key)
            assert settings is not None
            assert settings["kpoint_mp_grid"] == (3, 3, 3)
            cut_off = settings["cut_off_energy"]
            assert (float(cut_off.value), cut_off.unit.casefold()) == (1000.0, "ev")
            assert controller.row_run_settings("positivemuon:absent") is None
        finally:
            widget.close()

    def test_a_row_the_page_does_not_list_is_not_configured_run_or_removed(
        self, qapp, tmp_path: Path
    ) -> None:
        _service, _document, _host, _site, widget, controller, persisted, _window = (
            _row_keyed_controller(tmp_path)
        )
        try:
            assert controller.configure_row("positivemuon:absent") is False
            assert controller.remove_row("positivemuon:absent") is False
            assert controller.show_row("positivemuon:absent") is False
            assert persisted == []
        finally:
            widget.close()

    def test_a_rows_job_is_cancelled_or_inspected_only_while_the_row_holds_it(
        self, qapp, tmp_path: Path
    ) -> None:
        from mufinder.app.relaxation_types import MuonRelaxationRow
        from mufinder.workflow.muon_site import ACTIVE_MUON_RELAXATION_DEFINITION_KEY

        service, document, host, site, widget, controller, _persisted, window = (
            _row_keyed_controller(tmp_path)
        )
        cancelled = window.cancelled
        inspected: list[list[str]] = []
        widget.inspect_failed_requested.connect(lambda keys: inspected.append(list(keys)))
        try:
            definition = service.register_muon_relaxation_definition(
                document,
                input_structure_id=host.id,
                parameters={"rows": []},
                output_directory=document.project_root / "files" / "muon_relaxation",
            )
            row = MuonRelaxationRow(
                site_id=site.id,
                label="ts",
                initial_fractional_position=(0.5, 0.5, 0.5),
                charge_state="positive_muon",
            )
            job = _muon_job(service, document, "ts", "castep_positivemuon_relaxation")
            _bind_rows(definition, [(row, job)])
            document.ui_state[ACTIVE_MUON_RELAXATION_DEFINITION_KEY] = str(definition.id)
            other = _muon_job(service, document, "other", "castep_positivemuon_relaxation")

            job.status = JobStatus.ACTIVE
            assert controller.inspect_row_failure("positivemuon:ts", job.id) is False
            assert controller.cancel_row_job("positivemuon:ts", other.id) is False
            assert controller.cancel_row_job("positivemuon:other", job.id) is False
            assert controller.cancel_row_job("positivemuon:ts", job.id) is True
            assert cancelled == [[job]]

            job.status = JobStatus.ENDED
            assert controller.cancel_row_job("positivemuon:ts", job.id) is False
            assert controller.inspect_row_failure("positivemuon:ts", job.id) is True
            assert inspected == [["positivemuon:ts"]]
            assert cancelled == [[job]]
        finally:
            widget.close()

    def test_unstaging_a_row_whose_key_holds_another_sites_job_is_refused(
        self, qapp, tmp_path: Path
    ) -> None:
        from mufinder.app.relaxation_types import MuonRelaxationRow

        service, document, host, site, widget, controller, _persisted, _window = (
            _row_keyed_controller(tmp_path)
        )
        try:
            key = controller.stage_transition_state_row(site, charge_state="positive_muon")
            assert key == "positivemuon:ts"
            # An older definition binds the same key to another site's job.
            older = service.register_muon_relaxation_definition(
                document,
                input_structure_id=host.id,
                parameters={"rows": []},
                output_directory=document.project_root / "files" / "muon_relaxation_old",
            )
            other = MuonRelaxationRow(
                site_id=uuid4(),
                label="ts",
                initial_fractional_position=(0.1, 0.1, 0.1),
                charge_state="positive_muon",
            )
            _bind_rows(
                older,
                [(other, _muon_job(service, document, "ts", "castep_positivemuon_relaxation"))],
            )

            assert controller.remove_row(key) is False
            assert widget.has_row(key)
        finally:
            widget.close()
