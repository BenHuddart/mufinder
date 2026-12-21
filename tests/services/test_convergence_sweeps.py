"""The convergence sweep list each stage keeps, settled when a project opens.

Each project is built through ``ProjectService`` (or, for a definition written
before job mappings, by writing that saved form), with a job file on disk, and
saved without the list. The tests then open it, which settles the list, and check
what every settled project must hold (:func:`_open`): the project's files, every
definition among them, are byte-identical and ``ui_state`` gained only the list;
settling again changes nothing; saving and reopening round-trips with nothing
left to write. Each test then checks the list itself.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import pytest

from mufinder.domain.enums import WorkflowStage
from mufinder.domain.models import CalculationDefinition, CalculationRun, Job, Result
from mufinder.persistence.codec import to_jsonable
from mufinder.services.convergence_sweeps import (
    CONVERGENCE_SWEEPS_KEY,
    add_convergence_sweep,
    delete_convergence_sweep,
    differing_sweep_parameters,
    drop_convergence_sweep,
    next_sweep_name,
    rename_convergence_sweep,
    sweep_name_problem,
    sweep_names,
    unique_sweep_name,
    update_convergence_sweep,
    convergence_sweep_ids,
    cutoff_job_by_label,
    kpoint_job_by_label,
    settle_convergence_sweeps,
)
from mufinder.services.definition_mappings import REMOVED_SWEEP_KEYS
from mufinder.services.project_service import (
    ProjectDocument,
    ProjectService,
    UnsavedChanges,
)
from tests.support.jobs import set_job_state
from tests.support.structures import host_structure, silicon_oxide_host
from tests.support.submission_snapshot import document_model, project_files

CUTOFF = WorkflowStage.CONVERGENCE_CUTOFF
KPOINT = WorkflowStage.CONVERGENCE_KPOINT

_STAGE = {
    CUTOFF: {
        "calc_type": "castep_convergence_cutoff",
        "mapping": "job_ids_by_cutoff",
        "active_key": "active_convergence_cutoff_definition_id",
        "parameter": "cut_off_energy",
        "folder": "convergence_cutoff",
    },
    KPOINT: {
        "calc_type": "castep_convergence_kpoint",
        "mapping": "job_ids_by_grid",
        "active_key": "active_convergence_kpoint_definition_id",
        "parameter": "kpoint_mp_grid",
        "folder": "convergence_kpoint",
    },
}


def _mapping_key(value: Any) -> str:
    if isinstance(value, tuple):
        return "x".join(str(axis) for axis in value)
    return f"{float(value):.12g}"


def _job_label(prefix: str, value: Any) -> str:
    if isinstance(value, tuple):
        return f"{prefix}_kgrid_{_mapping_key(value)}"
    return f"{prefix}_ecut_{int(value)}"


@dataclass
class _Project:
    """A project under construction: its service, document and host."""

    service: ProjectService
    document: ProjectDocument
    host: Any

    def job(self, stage: WorkflowStage, label: str, state: str = "completed") -> Job:
        """Add a job in ``state`` with a run, a result and a file in its folder."""

        job = self.service.add_job(
            self.document,
            label=label,
            workflow_stage=stage,
            calc_type=_STAGE[stage]["calc_type"],
        )
        set_job_state(job, state)
        run = CalculationRun(job_id=job.id, status=job.status, run_index=1)
        result = Result(
            calculation_run_id=run.id,
            result_type="castep_singlepoint",
            data={"total_energy": -100.0},
        )
        run.result_id = result.id
        self.document.runs[run.id] = run
        self.document.results[result.id] = result
        folder = self.document.project_root / "files" / _STAGE[stage]["folder"] / label
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{label}.castep").write_text(f"output of {job.id}\n", encoding="utf-8")
        return job

    def sweep(
        self,
        stage: WorkflowStage,
        values: list[Any],
        *,
        prefix: str = "sweep",
        jobs: dict[Any, str | Job] | None = None,
        cell: UUID | None = None,
        shared: dict[str, object] | None = None,
        active: bool = True,
        legacy: bool = False,
    ) -> CalculationDefinition:
        """Register a sweep definition; ``jobs`` gives a value a new job in a state, or a job.

        A ``legacy`` definition is the saved form from before job mappings: no
        mapping, and for a cutoff sweep a ``job_labels`` list parallel to its values.
        """

        parameters = {
            "name_prefix": prefix,
            "sweep_parameter": _STAGE[stage]["parameter"],
            "sweep_values": [
                list(value) if isinstance(value, tuple) else value for value in values
            ],
            "shared_params": {"task": "SINGLEPOINT", **(shared or {"xc_functional": "PBE"})},
            "overrides": [],
        }
        register = (
            self.service.register_convergence_cutoff_definition
            if stage == CUTOFF
            else self.service.register_convergence_kpoint_definition
        )
        definition = register(
            self.document,
            input_structure_id=cell or self.host.id,
            parameters=parameters,
            output_directory=self.document.project_root / "files" / _STAGE[stage]["folder"],
            simulation_cell_mode="unit_cell" if cell is None else "saved_supercell",
        )
        mapping = definition.parameters[_STAGE[stage]["mapping"]]
        for value, job in (jobs or {}).items():
            if isinstance(job, str):
                job = self.job(stage, _job_label(prefix, value), job)
            mapping[_mapping_key(value)] = str(job.id)
        if legacy:
            del definition.parameters[_STAGE[stage]["mapping"]]
            if stage == CUTOFF:
                definition.parameters["job_labels"] = [_job_label(prefix, v) for v in values]
        if active:
            self.document.ui_state[_STAGE[stage]["active_key"]] = str(definition.id)
        return definition


@pytest.fixture
def project(tmp_path: Path) -> _Project:
    service = ProjectService()
    document = service.create_project(tmp_path / "sweeps.mufinder", "Sweeps")
    host = silicon_oxide_host(origin="imported")
    service.add_structure(document, host)
    document.project.host_structure_id = host.id
    return _Project(service=service, document=document, host=host)


def _model(document: ProjectDocument) -> dict[str, Any]:
    """The whole in-memory project, as the shared snapshot spells it."""

    return json.loads(document_model(document))


def _without_list(state: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in state.items() if key != CONVERGENCE_SWEEPS_KEY}


def _open(
    project: _Project,
    *,
    carried: dict[UUID, dict[str, Job]] | None = None,
    renamed: dict[UUID, str] | None = None,
) -> ProjectDocument:
    """Save ``project`` as built, reopen it, and check what every settled project holds.

    Opening changes nothing in memory but ``ui_state["convergence_sweeps"]`` and
    exactly what ``carried`` and ``renamed`` say: the bindings the sweep on show
    gains (its page used to copy them in on every read) and the further sweeps
    renamed. Nothing is written by the load itself. The next save rewrites no file
    but ``state.json``, which gains only the list, the manifest's save time and the
    definitions changed: every other definition, job, run, result and structure
    file, the Journal and the job files are byte-identical. Settling again changes
    nothing, and saving and reopening round-trips with nothing left to write.
    """

    service, document = project.service, project.document
    service.save_project(document)
    root = document.project_root
    on_disk = project_files(root)
    saved = copy.deepcopy(_model(document))
    expected = copy.deepcopy(saved)
    changed = set(carried or {}) | set(renamed or {})
    for definition_id, bindings in (carried or {}).items():
        definition = expected["calculations"][str(definition_id)]
        mapping = _STAGE[WorkflowStage(definition["workflow_stage"])]["mapping"]
        added = {key: str(job.id) for key, job in bindings.items()}
        assert not set(added) & set(definition["parameters"][mapping]), "only adds"
        definition["parameters"][mapping].update(added)
    for definition_id, name in (renamed or {}).items():
        expected["calculations"][str(definition_id)]["parameters"]["configuration"][
            "name_prefix"
        ] = name

    loaded = service.load_project(root)

    assert project_files(root) == on_disk
    model = _model(loaded)
    assert _without_list(model["ui_state"]) == _without_list(expected["ui_state"])
    assert {k: v for k, v in model.items() if k != "ui_state"} == {
        k: v for k, v in expected.items() if k != "ui_state"
    }
    if CONVERGENCE_SWEEPS_KEY in saved["ui_state"]:
        assert CONVERGENCE_SWEEPS_KEY in model["ui_state"]

    service.save_project(loaded)
    written = project_files(root)
    assert written.keys() == on_disk.keys()
    changed_files = {f"entities/calculations/{definition_id}.json" for definition_id in changed}
    for path, data in on_disk.items():
        if path == "state.json":
            assert _without_list(json.loads(written[path])) == _without_list(json.loads(data))
        elif path == "project.json":
            before, after = json.loads(data), json.loads(written[path])
            before.pop("modified_at", None)
            after.pop("modified_at", None)
            assert after == before
        elif path not in changed_files:
            assert written[path] == data, path

    settled = copy.deepcopy(_model(loaded))
    assert settle_convergence_sweeps(loaded) == set()
    assert _model(loaded) == settled

    reopened = service.load_project(root)
    assert _model(reopened) == settled
    assert service.unsaved_changes(reopened) == UnsavedChanges.NONE
    service.save_project(reopened)
    assert project_files(root) == written or {
        path for path, data in project_files(root).items() if written.get(path) != data
    } <= {"project.json"}
    return reopened


def _page(document: ProjectDocument, stage: WorkflowStage) -> dict[str, UUID]:
    """The job each row of the sweep on show shows, by mapping key, as its page reads it."""

    definition_id = UUID(str(document.ui_state[_STAGE[stage]["active_key"]]))
    mapping = document.calculations[definition_id].parameters.get(_STAGE[stage]["mapping"], {})
    return {key: UUID(job_id) for key, job_id in mapping.items() if UUID(job_id) in document.jobs}


def _sweeps(document: ProjectDocument, stage: WorkflowStage) -> list[UUID]:
    return convergence_sweep_ids(document, stage)


# --- the migration decision table, one test per row --------------------------


def test_a_project_with_no_convergence_definition_keeps_a_stale_list_as_it_was(
    project: _Project,
) -> None:
    project.document.ui_state[CONVERGENCE_SWEEPS_KEY] = {"convergence_cutoff": [str(uuid4())]}
    project.service.save_project(project.document)
    root = project.document.project_root
    on_disk = project_files(root)

    loaded = project.service.load_project(root)

    assert project.service.unsaved_changes(loaded) == UnsavedChanges.NONE
    assert settle_convergence_sweeps(loaded) == set()
    project.service.save_project(loaded)
    after = project_files(root)
    assert json.loads(after["state.json"]) == json.loads(on_disk["state.json"])


def test_a_definition_saved_without_parameters_does_not_stop_a_project_opening(
    project: _Project,
) -> None:
    older = project.sweep(CUTOFF, [300.0], prefix="old", jobs={300.0: "completed"})
    active = project.sweep(CUTOFF, [300.0], jobs={300.0: "completed"})
    project.service.save_project(project.document)
    path = project.document.project_root / "entities" / "calculations" / f"{older.id}.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["parameters"] = None
    path.write_text(json.dumps(payload), encoding="utf-8")
    saved = path.read_bytes()

    loaded = project.service.load_project(project.document.project_root)

    assert _sweeps(loaded, CUTOFF) == [active.id]
    assert path.read_bytes() == saved


def test_a_project_with_no_convergence_definition_is_left_exactly_as_it_was(
    project: _Project,
) -> None:
    project.document.ui_state["convergence_form"] = {
        "name_prefix": "cutoff_convergence",
        "cutoff_energies": [300.0, 400.0],
    }
    project.service.save_project(project.document)
    root = project.document.project_root
    on_disk = project_files(root)

    loaded = project.service.load_project(root)

    assert CONVERGENCE_SWEEPS_KEY not in loaded.ui_state
    assert project.service.unsaved_changes(loaded) == UnsavedChanges.NONE
    assert settle_convergence_sweeps(loaded) == set()
    assert project_files(root) == on_disk
    assert _sweeps(_open(project), CUTOFF) == []


def test_a_stage_with_no_definition_has_its_stale_entry_dropped(project: _Project) -> None:
    kpoint = project.sweep(KPOINT, [(2, 2, 2)], jobs={(2, 2, 2): "completed"})
    project.document.ui_state[CONVERGENCE_SWEEPS_KEY] = {
        "convergence_cutoff": [str(uuid4())],
        "convergence_kpoint": [str(kpoint.id)],
    }

    loaded = _open(project)

    assert loaded.ui_state[CONVERGENCE_SWEEPS_KEY] == {"convergence_kpoint": [str(kpoint.id)]}
    assert _sweeps(loaded, CUTOFF) == []


@pytest.mark.parametrize("stage", [CUTOFF, KPOINT])
@pytest.mark.parametrize("active_key_set", [True, False])
def test_one_definition_is_the_one_sweep(
    project: _Project, stage: WorkflowStage, active_key_set: bool
) -> None:
    values = [300.0, 400.0] if stage == CUTOFF else [(2, 2, 2), (4, 4, 4)]
    definition = project.sweep(stage, values, jobs={values[0]: "completed"}, active=active_key_set)

    loaded = _open(project)

    assert _sweeps(loaded, stage) == [definition.id]
    assert loaded.ui_state[CONVERGENCE_SWEEPS_KEY] == {stage.value: [str(definition.id)]}
    assert (_STAGE[stage]["active_key"] in loaded.ui_state) is active_key_set


def test_opening_a_project_with_sweeps_leaves_only_tidying_to_save(project: _Project) -> None:
    project.sweep(CUTOFF, [300.0], jobs={300.0: "completed"})
    project.service.save_project(project.document)

    loaded = project.service.load_project(project.document.project_root)

    assert CONVERGENCE_SWEEPS_KEY in loaded.ui_state
    assert project.service.unsaved_changes(loaded) == UnsavedChanges.TIDYING


def test_older_jobless_definitions_stay_unlisted(project: _Project) -> None:
    # A binding to a job the project no longer holds.
    deleted = Job(
        label="gone_ecut_300", workflow_stage=CUTOFF, calc_type="castep_convergence_cutoff"
    )
    shared = project.job(CUTOFF, "sweep_ecut_400")
    project.sweep(CUTOFF, [300.0, 400.0], prefix="none_bound")
    project.sweep(CUTOFF, [400.0], prefix="only_shared", jobs={400.0: shared})
    project.sweep(CUTOFF, [300.0], prefix="gone", jobs={300.0: deleted})
    defined = project.job(CUTOFF, "defined_ecut_500", "defined")
    project.sweep(CUTOFF, [500.0], prefix="defined", jobs={500.0: defined})
    active = project.sweep(CUTOFF, [400.0, 500.0], jobs={400.0: shared})

    # The page copied the equivalent defined job into its 500 eV row; it is now bound.
    loaded = _open(project, carried={active.id: {"500": defined}})

    assert _sweeps(loaded, CUTOFF) == [active.id]
    assert _page(loaded, CUTOFF) == {"400": shared.id, "500": defined.id}


@pytest.mark.parametrize("state", ["completed", "running", "queued"])
def test_an_older_definition_with_its_own_result_under_another_prefix_is_a_further_sweep(
    project: _Project, state: str
) -> None:
    # The value the older sweep ran is not on the page, so the page shows its job nowhere.
    older = project.sweep(CUTOFF, [300.0, 400.0], prefix="first_try", jobs={300.0: state})
    active = project.sweep(CUTOFF, [400.0], prefix="cutoff_convergence")

    loaded = _open(project)

    assert _sweeps(loaded, CUTOFF) == [active.id, older.id]
    assert loaded.ui_state[_STAGE[CUTOFF]["active_key"]] == str(active.id)


@pytest.mark.parametrize("stage", [CUTOFF, KPOINT])
def test_a_result_the_page_on_show_copies_in_under_another_prefix_is_its_own(
    project: _Project, stage: WorkflowStage
) -> None:
    # The page fills a row with no job from an equivalent definition under any
    # prefix, so the older definition's result is shown there, and only there.
    value = 300.0 if stage == CUTOFF else (2, 2, 2)
    job = project.job(stage, _job_label("first_try", value))
    project.sweep(stage, [value], prefix="first_try", jobs={value: job})
    active = project.sweep(stage, [value], prefix="renamed")

    loaded = _open(project, carried={active.id: {_mapping_key(value): job}})

    assert _sweeps(loaded, stage) == [active.id]
    assert _page(loaded, stage) == {_mapping_key(value): job.id}


def test_a_row_the_sweep_on_show_binds_keeps_its_job_over_a_higher_ranked_one(
    project: _Project,
) -> None:
    # An older build's page showed the completed job in place of the failed one
    # under the same prefix. Opening the project replaces no binding, so the row
    # shows its own failed job and the older sweep, holding a result of its own,
    # is listed.
    older = project.sweep(CUTOFF, [300.0], prefix="sweep", jobs={300.0: "completed"})
    failed = project.job(CUTOFF, "sweep_ecut_300_2", "failed")
    active = project.sweep(CUTOFF, [300.0], prefix="sweep", jobs={300.0: failed})

    loaded = _open(project, renamed={older.id: "sweep 2"})

    assert _sweeps(loaded, CUTOFF) == [active.id, older.id]
    assert _page(loaded, CUTOFF) == {"300": failed.id}


def test_a_row_the_saved_form_leaves_out_still_gains_the_binding_its_page_copied(
    project: _Project,
) -> None:
    # The old page copied bindings for every row the definition sweeps, whatever
    # the form showed; a row added back to the form shows the job.
    job = project.job(CUTOFF, "first_try_ecut_300")
    project.sweep(CUTOFF, [300.0], prefix="first_try", jobs={300.0: job})
    active = project.sweep(CUTOFF, [300.0, 400.0], prefix="renamed")
    project.document.ui_state["convergence_form"] = {
        "name_prefix": "renamed",
        "cutoff_energies": [400.0],
    }

    loaded = _open(project, carried={active.id: {"300": job}})

    assert _sweeps(loaded, CUTOFF) == [active.id]


def test_creation_times_that_cannot_be_ordered_do_not_stop_a_project_opening(
    project: _Project,
) -> None:
    older = project.sweep(CUTOFF, [300.0], prefix="old", jobs={300.0: "completed"})
    project.sweep(CUTOFF, [300.0], jobs={300.0: "completed"})
    kpoint = project.sweep(KPOINT, [(2, 2, 2)])
    project.service.save_project(project.document)
    path = project.document.project_root / "entities" / "calculations" / f"{older.id}.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["created_at"] = "2026-01-01T00:00:00"
    path.write_text(json.dumps(payload), encoding="utf-8")
    saved = path.read_bytes()

    loaded = project.service.load_project(project.document.project_root)

    # The whole step gives way: no stage's list is written.
    assert CONVERGENCE_SWEEPS_KEY not in loaded.ui_state
    assert kpoint.id in loaded.calculations
    assert path.read_bytes() == saved


def test_a_result_under_another_prefix_does_not_displace_a_row_with_a_job(
    project: _Project,
) -> None:
    older = project.sweep(CUTOFF, [300.0], prefix="first_try", jobs={300.0: "completed"})
    active = project.sweep(CUTOFF, [300.0], prefix="renamed", jobs={300.0: "failed"})

    loaded = _open(project)

    assert _sweeps(loaded, CUTOFF) == [active.id, older.id]


def test_an_older_definition_with_its_own_result_on_another_cell_is_a_further_sweep(
    project: _Project,
) -> None:
    supercell = host_structure(label="2x2x2 supercell", lattice=10.0, origin="supercell")
    project.service.add_structure(project.document, supercell)
    older = project.sweep(
        KPOINT, [(2, 2, 2)], prefix="kpoint_convergence", jobs={(2, 2, 2): "completed"}
    )
    active = project.sweep(KPOINT, [(2, 2, 2)], prefix="kpoint_convergence", cell=supercell.id)

    # Another cell: nothing is copied; the older sweep's name is taken, so it is numbered.
    loaded = _open(project, renamed={older.id: "kpoint_convergence 2"})

    assert _sweeps(loaded, KPOINT) == [active.id, older.id]
    assert _page(loaded, KPOINT) == {}


def test_an_older_definition_with_its_own_result_and_other_parameters_is_numbered(
    project: _Project,
) -> None:
    older = project.sweep(
        CUTOFF,
        [300.0, 400.0],
        prefix="cutoff_convergence",
        jobs={300.0: "completed"},
        shared={"xc_functional": "LDA"},
    )
    active = project.sweep(CUTOFF, [300.0, 400.0], prefix="cutoff_convergence")

    loaded = _open(project, renamed={older.id: "cutoff_convergence 2"})

    assert _sweeps(loaded, CUTOFF) == [active.id, older.id]
    # Other parameters: the page copied nothing. The older sweep's job keeps its label.
    assert _page(loaded, CUTOFF) == {}
    assert [job.label for job in loaded.jobs.values()] == ["cutoff_convergence_ecut_300"]


def test_further_sweeps_follow_the_first_oldest_first(project: _Project) -> None:
    oldest = project.sweep(CUTOFF, [300.0], prefix="a", jobs={300.0: "completed"})
    middle = project.sweep(CUTOFF, [300.0], prefix="b", jobs={300.0: "completed"})
    newest = project.sweep(CUTOFF, [300.0], prefix="c", jobs={300.0: "completed"})
    project.document.ui_state[_STAGE[CUTOFF]["active_key"]] = str(middle.id)

    loaded = _open(project)

    assert _sweeps(loaded, CUTOFF) == [middle.id, oldest.id, newest.id]


@pytest.mark.parametrize("state", ["failed", "stopped", "cancelled", "defined"])
def test_an_older_definition_whose_own_jobs_did_not_finish_stays_unlisted(
    project: _Project, state: str
) -> None:
    job = project.job(CUTOFF, "first_try_ecut_300", state)
    project.sweep(CUTOFF, [300.0], prefix="first_try", jobs={300.0: job})
    active = project.sweep(CUTOFF, [300.0], prefix="cutoff_convergence")

    # The page showed the job in the equivalent row, so the row keeps showing it.
    loaded = _open(project, carried={active.id: {"300": job}})

    assert _sweeps(loaded, CUTOFF) == [active.id]
    assert _page(loaded, CUTOFF) == {"300": job.id}


def test_a_job_two_older_configurations_share_counts_for_the_newer_only(
    project: _Project,
) -> None:
    shared = project.job(CUTOFF, "first_ecut_300")
    project.sweep(CUTOFF, [300.0], prefix="first", jobs={300.0: shared})
    newer = project.sweep(CUTOFF, [300.0, 400.0], prefix="first", jobs={300.0: shared})
    active = project.sweep(CUTOFF, [500.0], prefix="second", jobs={500.0: "completed"})

    loaded = _open(project)

    assert _sweeps(loaded, CUTOFF) == [active.id, newer.id]


def test_the_sweep_on_show_keeps_every_job_it_binds(project: _Project) -> None:
    # A job the shown sweep binds is its own, however new another holder is.
    shared = project.job(CUTOFF, "a_ecut_300")
    active = project.sweep(CUTOFF, [300.0], prefix="a", jobs={300.0: shared})
    project.sweep(CUTOFF, [300.0], prefix="b", jobs={300.0: shared}, active=False)

    loaded = _open(project)

    assert _sweeps(loaded, CUTOFF) == [active.id]


@pytest.mark.parametrize("active_text", ["deleted", "other_stage", "not a uuid"])
def test_an_active_key_naming_no_definition_of_the_stage_makes_the_newest_the_first(
    project: _Project, active_text: str
) -> None:
    older = project.sweep(CUTOFF, [300.0], prefix="a", jobs={300.0: "completed"})
    newest = project.sweep(CUTOFF, [300.0], prefix="b", jobs={300.0: "completed"})
    kpoint = project.sweep(KPOINT, [(2, 2, 2)])
    project.document.ui_state[_STAGE[CUTOFF]["active_key"]] = {
        "deleted": str(uuid4()),
        "other_stage": str(kpoint.id),
        "not a uuid": "not a uuid",
    }[active_text]

    loaded = _open(project)

    assert _sweeps(loaded, CUTOFF) == [newest.id, older.id]
    assert _sweeps(loaded, KPOINT) == [kpoint.id]


def test_a_configuration_that_does_not_read_is_listed_only_when_on_show(
    project: _Project,
) -> None:
    broken_older = project.sweep(CUTOFF, [300.0], prefix="old", jobs={300.0: "completed"})
    broken_older.parameters["configuration"]["sweep_values"] = ["not a cutoff"]
    active = project.sweep(CUTOFF, [300.0], jobs={300.0: "completed"})
    active.parameters["configuration"]["shared_params"] = "not a mapping"

    loaded = _open(project)

    assert _sweeps(loaded, CUTOFF) == [active.id]


@pytest.mark.parametrize(
    ("stage", "raw"),
    [(KPOINT, [1e309, 2, 2]), (CUTOFF, 10**400), (CUTOFF, 1e309)],
)
def test_a_value_too_large_for_a_number_does_not_stop_a_project_opening(
    project: _Project, stage: WorkflowStage, raw: object
) -> None:
    value = 300.0 if stage == CUTOFF else (2, 2, 2)
    older = project.sweep(stage, [value], prefix="old", jobs={value: "completed"})
    older.parameters["configuration"]["sweep_values"].append(raw)
    active = project.sweep(stage, [value], jobs={value: "completed"})

    loaded = _open(project)

    assert _sweeps(loaded, stage)[0] == active.id


def test_legacy_definitions_find_their_own_jobs_by_label_and_stay_as_saved(
    project: _Project,
) -> None:
    # An older legacy sweep under another prefix: its completed job, found by its
    # label alone, makes it a further sweep; nothing binds it.
    older_cutoff = project.sweep(
        CUTOFF, [300.0, 400.0], prefix="old", jobs={300.0: "completed"}, legacy=True
    )
    project.job(CUTOFF, "old_ecut_400", "failed")
    active_cutoff = project.sweep(CUTOFF, [300.0], prefix="cutoff", jobs={300.0: "completed"})
    older_grid = project.sweep(
        KPOINT, [(2, 2, 2)], prefix="old", jobs={(2, 2, 2): "running"}, legacy=True
    )
    active_grid = project.sweep(KPOINT, [(2, 2, 2)], prefix="kpoint")

    loaded = _open(project)

    assert _sweeps(loaded, CUTOFF) == [active_cutoff.id, older_cutoff.id]
    assert _sweeps(loaded, KPOINT) == [active_grid.id, older_grid.id]
    for definition in (older_cutoff, older_grid):
        parameters = loaded.calculations[definition.id].parameters
        assert _STAGE[definition.workflow_stage]["mapping"] not in parameters


def test_a_legacy_definition_whose_label_finds_only_a_failed_job_stays_unlisted(
    project: _Project,
) -> None:
    project.sweep(CUTOFF, [300.0], prefix="old", jobs={300.0: "failed"}, legacy=True)
    active = project.sweep(CUTOFF, [300.0], jobs={300.0: "completed"})

    loaded = _open(project)

    assert _sweeps(loaded, CUTOFF) == [active.id]


def test_a_legacy_label_counts_the_newest_job_with_it(project: _Project) -> None:
    project.job(CUTOFF, "old_ecut_300", "completed")
    project.sweep(CUTOFF, [300.0], prefix="old", jobs={300.0: "failed"}, legacy=True)
    active = project.sweep(CUTOFF, [300.0], jobs={300.0: "completed"})

    loaded = _open(project)

    # The newest "old_ecut_300" failed, so the older definition has no result of its own.
    assert _sweeps(loaded, CUTOFF) == [active.id]


def test_duplicate_names_are_numbered_ignoring_case(project: _Project) -> None:
    older = project.sweep(CUTOFF, [300.0], prefix="sweep", jobs={300.0: "completed"})
    active = project.sweep(CUTOFF, [300.0], prefix="Sweep", jobs={300.0: "completed"})

    loaded = _open(project, renamed={older.id: "sweep 2"})

    assert _sweeps(loaded, CUTOFF) == [active.id, older.id]


def test_a_number_already_taken_as_a_job_name_is_skipped(project: _Project) -> None:
    # "Sweep_2" and "Sweep 2" name the same jobs, so the duplicate becomes "Sweep 3".
    taken = project.sweep(CUTOFF, [300.0], prefix="Sweep_2", jobs={300.0: "completed"})
    older = project.sweep(CUTOFF, [300.0], prefix="Sweep", jobs={300.0: "completed"})
    active = project.sweep(CUTOFF, [300.0], prefix="Sweep", jobs={300.0: "completed"})

    loaded = _open(project, renamed={older.id: "Sweep 3"})

    assert _sweeps(loaded, CUTOFF) == [active.id, taken.id, older.id]


def test_a_legacy_duplicate_keeps_the_name_its_jobs_are_found_by(project: _Project) -> None:
    older = project.sweep(
        KPOINT, [(2, 2, 2)], prefix="kpoint", jobs={(2, 2, 2): "completed"}, legacy=True
    )
    active = project.sweep(KPOINT, [(2, 2, 2)], prefix="Kpoint", jobs={(2, 2, 2): "completed"})

    loaded = _open(project)

    assert _sweeps(loaded, KPOINT) == [active.id, older.id]


def test_examiner_states_and_overview_snapshots_are_untouched(project: _Project) -> None:
    project.sweep(CUTOFF, [300.0], prefix="a", jobs={300.0: "completed"})
    project.sweep(CUTOFF, [300.0], prefix="b", jobs={300.0: "completed"})
    state = project.document.ui_state
    state["convergence_examiner_state"] = {"plot_data": {"x": [300.0], "y": [-1.0]}}
    state["kpoint_examiner_state"] = {"plot_data": {"x": [8.0], "y": [-1.0]}}
    state["convergence_overview_snapshots"] = {
        "cutoff": {"host_structure_id": str(project.host.id), "default_value": 300.0},
        "kpoint": {"point_labels": ["2x2x2"]},
    }
    saved = copy.deepcopy(state)

    loaded = _open(project)

    for key in (
        "convergence_examiner_state",
        "kpoint_examiner_state",
        "convergence_overview_snapshots",
    ):
        assert loaded.ui_state[key] == saved[key]


def test_kpoint_form_generation_fields_are_untouched(project: _Project) -> None:
    project.sweep(KPOINT, [(2, 2, 2)], jobs={(2, 2, 2): "completed"})
    project.document.ui_state["kpoint_convergence_form"] = {
        "name_prefix": "edited_prefix",
        "kpoint_grids": [[2, 2, 2], [3, 3, 3]],
        "generated_for_cell_id": str(project.host.id),
        "generated_for_lattice": [[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
    }
    saved = copy.deepcopy(project.document.ui_state["kpoint_convergence_form"])

    loaded = _open(project)

    assert loaded.ui_state["kpoint_convergence_form"] == saved


# --- a stored list -------------------------------------------------------------


def test_a_stored_list_naming_the_sweep_on_show_keeps_its_order(project: _Project) -> None:
    job = project.job(CUTOFF, "a_ecut_300")
    first = project.sweep(CUTOFF, [300.0], prefix="a", jobs={300.0: job})
    jobless = project.sweep(CUTOFF, [300.0], prefix="b")
    shown = project.sweep(CUTOFF, [300.0], prefix="c")
    project.document.ui_state[CONVERGENCE_SWEEPS_KEY] = {
        "convergence_cutoff": [
            str(jobless.id),
            str(uuid4()),
            str(shown.id),
            str(shown.id),
            str(first.id),
        ]
    }

    # The list was kept by a build that binds its own jobs: its sweeps lend none.
    loaded = _open(project)

    assert _page(loaded, CUTOFF) == {}
    assert loaded.ui_state[CONVERGENCE_SWEEPS_KEY]["convergence_cutoff"] == [
        str(jobless.id),
        str(shown.id),
        str(first.id),
    ]


def test_a_list_an_older_build_left_behind_is_derived_again(project: _Project) -> None:
    first = project.sweep(CUTOFF, [300.0], prefix="a", jobs={300.0: "completed"})
    second = project.sweep(CUTOFF, [300.0], prefix="b", jobs={300.0: "completed"})
    _open(project)
    # An older build ignores the list: its Run registers a new definition and shows it.
    project.document = project.service.load_project(project.document.project_root)
    rerun = project.job(CUTOFF, "b_ecut_300_2")
    newer = project.sweep(CUTOFF, [300.0], prefix="b", jobs={300.0: rerun})
    assert project.document.ui_state[CONVERGENCE_SWEEPS_KEY]["convergence_cutoff"] == [
        str(second.id),
        str(first.id),
    ]

    loaded = _open(project, renamed={second.id: "b 2"})

    assert _sweeps(loaded, CUTOFF) == [newer.id, first.id, second.id]


def test_a_project_saved_after_settling_reads_as_an_older_build_reads_it(
    project: _Project,
) -> None:
    legacy = project.sweep(CUTOFF, [300.0], prefix="cutoff", jobs={300.0: "completed"}, legacy=True)
    project.document.ui_state["convergence_form"] = {
        "name_prefix": "cutoff",
        "cutoff_energies": [300.0],
    }

    _open(project)
    root = project.document.project_root
    state = json.loads((root / "state.json").read_text(encoding="utf-8"))
    payload = json.loads(
        (root / "entities" / "calculations" / f"{legacy.id}.json").read_text(encoding="utf-8")
    )

    # The keys an older build reads are there and say what they said.
    assert state["active_convergence_cutoff_definition_id"] == str(legacy.id)
    assert state["convergence_form"] == {"name_prefix": "cutoff", "cutoff_energies": [300.0]}
    assert state[CONVERGENCE_SWEEPS_KEY] == {"convergence_cutoff": [str(legacy.id)]}
    parameters = payload["parameters"]
    assert parameters["configuration"]["sweep_values"] == [300.0]
    assert parameters["job_labels"] == ["cutoff_ecut_300"]
    assert "job_ids_by_cutoff" not in parameters


# --- the label lookups the sweep pages share -------------------------------------


def test_the_label_lookups_find_the_newest_job_with_the_label(project: _Project) -> None:
    project.job(CUTOFF, "c_ecut_300")
    newest = project.job(CUTOFF, "c_ecut_300", "failed")
    grid = project.job(KPOINT, "k_kgrid_2x2x2")
    cutoff = project.sweep(CUTOFF, [300.0, 400.0], prefix="c", legacy=True)
    kpoint = project.sweep(KPOINT, [(2, 2, 2)], prefix="k", legacy=True)
    document = project.document

    assert cutoff_job_by_label(document, cutoff, 300.0) is newest
    assert cutoff_job_by_label(document, cutoff, 400.0) is None
    assert cutoff_job_by_label(document, cutoff, 500.0) is None
    # Given the sweep values, the label list is read against them.
    assert cutoff_job_by_label(document, cutoff, 300.0, sweep_values=[400.0, 300.0]) is None
    del cutoff.parameters["job_labels"]
    assert cutoff_job_by_label(document, cutoff, 300.0) is None
    assert kpoint_job_by_label(document, kpoint, (2, 2, 2), default_prefix="x") is grid
    assert kpoint_job_by_label(document, kpoint, (3, 3, 3), default_prefix="x") is None
    with pytest.raises(ValueError):
        kpoint_job_by_label(document, kpoint, (2, 2, 2, 4), default_prefix="x")  # type: ignore[arg-type]
    del kpoint.parameters["configuration"]["name_prefix"]
    assert kpoint_job_by_label(document, kpoint, (2, 2, 2), default_prefix="k") is grid


# --- a failure of the step never stops a project opening ------------------------


def test_a_failure_of_the_step_is_logged_and_the_project_still_opens(
    project: _Project, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from mufinder.services import project_service as project_service_module

    project.sweep(CUTOFF, [300.0], jobs={300.0: "completed"})
    project.service.save_project(project.document)
    root = project.document.project_root
    saved_state = json.loads((root / "state.json").read_text(encoding="utf-8"))

    def fail(_document: ProjectDocument) -> bool:
        raise RuntimeError("settling failed")

    monkeypatch.setattr(project_service_module, "settle_convergence_sweeps", fail)
    with caplog.at_level("ERROR", logger="mufinder.services.project_service"):
        loaded = project.service.load_project(root)

    assert to_jsonable(loaded.ui_state) == saved_state
    assert project.service.unsaved_changes(loaded) == UnsavedChanges.NONE
    (record,) = [r for r in caplog.records if "convergence sweep" in r.getMessage()]
    assert str(root) in record.getMessage()
    assert record.exc_info is not None


def test_a_failure_half_way_through_the_step_leaves_no_partial_list(
    project: _Project, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mufinder.services import convergence_sweeps as module

    project.sweep(CUTOFF, [300.0], jobs={300.0: "completed"})
    project.sweep(KPOINT, [(2, 2, 2)], jobs={(2, 2, 2): "completed"})
    project.service.save_project(project.document)
    root = project.document.project_root
    saved_state = json.loads((root / "state.json").read_text(encoding="utf-8"))
    settled_list = module._settled_list

    def fail_on_kpoint(document, sweep_stage, definitions, stored):
        if sweep_stage.stage == KPOINT:
            raise RuntimeError("settling failed after the cutoff stage")
        return settled_list(document, sweep_stage, definitions, stored)

    monkeypatch.setattr(module, "_settled_list", fail_on_kpoint)
    loaded = project.service.load_project(root)

    assert CONVERGENCE_SWEEPS_KEY not in loaded.ui_state
    assert to_jsonable(loaded.ui_state) == saved_state
    assert project.service.unsaved_changes(loaded) == UnsavedChanges.NONE


def test_reading_the_list_does_not_order_the_definitions(project: _Project) -> None:
    older = project.sweep(CUTOFF, [300.0], prefix="old", jobs={300.0: "completed"})
    newer = project.sweep(CUTOFF, [300.0], jobs={300.0: "completed"})
    project.document.ui_state[CONVERGENCE_SWEEPS_KEY] = {
        "convergence_cutoff": [str(newer.id), str(older.id)]
    }
    older.created_at = older.created_at.replace(tzinfo=None)

    assert _sweeps(project.document, CUTOFF) == [newer.id, older.id]


# --- names and the list within a session ----------------------------------------


@pytest.mark.parametrize(
    ("name", "taken", "unique"),
    [
        ("Sweep", [], "Sweep"),
        ("Sweep", ["sweep"], "Sweep 2"),
        ("Sweep", ["sweep", "Sweep 2"], "Sweep 3"),
        ("Sweep", ["Sweep", "Sweep_2"], "Sweep 3"),
        ("Sweep 2", ["Sweep_2"], "Sweep 2 2"),
        ("cutoff convergence", ["cutoff_convergence"], "cutoff convergence 2"),
        ("a", ["b", "c"], "a"),
    ],
)
def test_unique_sweep_names_match_on_the_text_and_the_job_name_ignoring_case(
    name: str, taken: list[str], unique: str
) -> None:
    assert unique_sweep_name(name, taken) == unique


@pytest.mark.parametrize(
    ("name", "taken", "problem"),
    [
        ("Sweep 2", ["Sweep 1"], None),
        ("  ", [], "Type a name for the sweep."),
        ("  ", ["sweep"], "Type a name for the sweep."),
        (
            "!!",
            ["sweep"],
            "A sweep's name needs a letter from A to Z or a digit from 0 to 9, since its jobs are named after it.",
        ),
        (
            "--",
            [],
            "A sweep's name needs a letter from A to Z or a digit from 0 to 9, since its jobs are named after it.",
        ),
        (
            "é",
            [],
            "A sweep's name needs a letter from A to Z or a digit from 0 to 9, since its jobs are named after it.",
        ),
        ("x" * 64, [], None),
        (
            "x" * 65,
            [],
            "A sweep's name can be at most 64 characters long; this one has 65.",
        ),
        ("  " + "x" * 64 + "  ", [], None),
        ("sweep 1", ["Sweep 1"], "Another sweep on this page is called 'Sweep 1'."),
        (
            "Sweep_1",
            ["Sweep 1"],
            "Sweep 'Sweep 1' on this page would give its jobs the same names.",
        ),
    ],
)
def test_a_sweep_name_is_refused_when_it_names_no_job_or_another_sweeps_jobs(
    name: str, taken: list[str], problem: str | None
) -> None:
    assert sweep_name_problem(name, taken) == problem


@pytest.mark.parametrize(
    ("taken", "name"),
    [
        ([], "Sweep 1"),
        (["cutoff_convergence"], "Sweep 2"),
        (["Sweep 1", "Sweep 2"], "Sweep 3"),
        (["a", "sweep_2"], "Sweep 3"),
    ],
)
def test_a_new_sweep_is_named_after_how_many_the_page_has(taken: list[str], name: str) -> None:
    assert next_sweep_name(taken) == name


def test_deleting_a_sweep_lists_the_one_before_it_to_show(project: _Project) -> None:
    sweeps = [project.sweep(CUTOFF, [300.0], prefix=prefix) for prefix in ("a", "b", "c")]
    document = project.document
    for sweep in sweeps:
        add_convergence_sweep(document, CUTOFF, sweep.id)

    assert delete_convergence_sweep(document, CUTOFF, sweeps[1].id) == sweeps[0].id
    assert sweeps[1].id not in document.calculations
    assert convergence_sweep_ids(document, CUTOFF) == [sweeps[0].id, sweeps[2].id]
    assert delete_convergence_sweep(document, CUTOFF, sweeps[0].id) == sweeps[2].id
    assert delete_convergence_sweep(document, CUTOFF, sweeps[2].id) is None


def test_renaming_a_sweep_changes_only_its_name(project: _Project) -> None:
    sweep = project.sweep(CUTOFF, [300.0], prefix="a")
    before = dict(sweep.parameters["configuration"])

    rename_convergence_sweep(sweep, "Renamed")

    assert sweep.parameters["configuration"] == {**before, "name_prefix": "Renamed"}


def test_sweeps_join_and_leave_the_list_within_a_session(project: _Project) -> None:
    first = project.sweep(CUTOFF, [300.0], prefix="a")
    second = project.sweep(CUTOFF, [300.0], prefix="b")
    document = project.document

    add_convergence_sweep(document, CUTOFF, first.id)
    add_convergence_sweep(document, CUTOFF, second.id)
    add_convergence_sweep(document, CUTOFF, first.id)

    assert _sweeps(document, CUTOFF) == [first.id, second.id]
    assert sweep_names(document, CUTOFF) == {first.id: "a", second.id: "b"}

    drop_convergence_sweep(document, CUTOFF, first.id)
    drop_convergence_sweep(document, KPOINT, second.id)

    assert _sweeps(document, CUTOFF) == [second.id]
    assert CONVERGENCE_SWEEPS_KEY in document.ui_state


# --- review fixes -----------------------------------------------------------------


def test_a_copied_binding_naming_no_job_is_not_carried(project: _Project) -> None:
    older = project.sweep(CUTOFF, [300.0, 400.0, 500.0], prefix="cutoff")
    older.parameters["job_ids_by_cutoff"] = {"300": "not-a-uuid", "400": str(uuid4())}
    job = project.job(CUTOFF, "cutoff_ecut_500")
    older.parameters["job_ids_by_cutoff"]["500"] = str(job.id)
    active = project.sweep(CUTOFF, [300.0, 400.0, 500.0], prefix="cutoff")

    loaded = _open(project, carried={active.id: {"500": job}})

    assert _sweeps(loaded, CUTOFF) == [active.id]
    assert _page(loaded, CUTOFF) == {"500": job.id}


def test_a_sweep_this_build_listed_gains_no_job_from_another_listed_sweep(
    project: _Project,
) -> None:
    # A sweep started on the same cell as an earlier one (after a cell change and
    # back) keeps its rows ready across a reopen.
    first = project.sweep(CUTOFF, [300.0], prefix="sweep", jobs={300.0: "completed"})
    started = project.sweep(CUTOFF, [300.0], prefix="sweep 2")
    project.document.ui_state[CONVERGENCE_SWEEPS_KEY] = {
        "convergence_cutoff": [str(first.id), str(started.id)]
    }

    loaded = _open(project)

    assert _page(loaded, CUTOFF) == {}
    assert _sweeps(loaded, CUTOFF) == [first.id, started.id]


def test_duplicate_names_in_a_kept_list_are_numbered_the_sweep_on_show_keeping_its(
    project: _Project,
) -> None:
    other = project.sweep(CUTOFF, [300.0], prefix="Sweep", jobs={300.0: "completed"})
    shown = project.sweep(CUTOFF, [400.0], prefix="sweep", jobs={400.0: "completed"})
    project.document.ui_state[CONVERGENCE_SWEEPS_KEY] = {
        "convergence_cutoff": [str(other.id), str(shown.id)]
    }

    loaded = _open(project, renamed={other.id: "Sweep 2"})

    assert _sweeps(loaded, CUTOFF) == [other.id, shown.id]


@pytest.mark.parametrize("stage", [CUTOFF, KPOINT])
@pytest.mark.parametrize("same_prefix", [True, False], ids=["same-prefix", "other-prefix"])
def test_a_removed_value_never_gains_a_carried_binding_while_other_values_still_do(
    project: _Project, stage: WorkflowStage, same_prefix: bool
) -> None:
    first, second = (300.0, 400.0) if stage == CUTOFF else ((2, 2, 2), (3, 3, 3))
    older_prefix = "sweep" if same_prefix else "earlier"
    job_first = project.job(stage, _job_label(older_prefix, first))
    job_second = project.job(stage, _job_label(older_prefix, second))
    project.sweep(
        stage,
        [first, second],
        prefix=older_prefix,
        jobs={first: job_first, second: job_second},
    )
    shown = project.sweep(stage, [first, second], prefix="sweep")
    shown.parameters[REMOVED_SWEEP_KEYS] = [_mapping_key(first)]
    project.document.ui_state[CONVERGENCE_SWEEPS_KEY] = {stage.value: [str(shown.id)]}

    loaded = _open(project, carried={shown.id: {_mapping_key(second): job_second}})

    assert _sweeps(loaded, stage) == [shown.id]
    assert _page(loaded, stage) == {_mapping_key(second): job_second.id}
    assert loaded.calculations[shown.id].parameters[REMOVED_SWEEP_KEYS] == [_mapping_key(first)]


@pytest.mark.parametrize(
    ("stage", "value", "raw_removed"),
    [
        (CUTOFF, 300.0, ["300.0", None, 123, True, "bad", "nan", "inf"]),
        (KPOINT, (2, 2, 2), [" 2x2x2 ", None, [2, 2, 2], "bad", "0x2x2"]),
    ],
    ids=["cutoff", "kpoint"],
)
def test_non_canonical_and_malformed_removed_sweep_keys_are_handled_safely(
    project: _Project, stage: WorkflowStage, value: Any, raw_removed: list[object]
) -> None:
    job = project.job(stage, _job_label("sweep", value))
    project.sweep(stage, [value], prefix="sweep", jobs={value: job})
    shown = project.sweep(stage, [value], prefix="sweep")
    shown.parameters[REMOVED_SWEEP_KEYS] = raw_removed
    project.document.ui_state[CONVERGENCE_SWEEPS_KEY] = {stage.value: [str(shown.id)]}

    loaded = _open(project)

    assert _page(loaded, stage) == {}


def test_updating_and_renaming_a_sweep_keeps_its_removed_sweep_keys(project: _Project) -> None:
    supercell = host_structure(label="2x2x2 supercell", lattice=10.0, origin="supercell")
    project.service.add_structure(project.document, supercell)
    sweep = project.sweep(CUTOFF, [400.0], prefix="sweep")
    sweep.parameters[REMOVED_SWEEP_KEYS] = ["300"]

    update_convergence_sweep(
        project.document,
        sweep,
        configuration={**sweep.parameters["configuration"], "sweep_values": [300.0, 400.0]},
        cell=(
            supercell.id,
            project.document.project_root / "files" / "convergence_cutoff",
            "saved_supercell",
            None,
        ),
    )
    rename_convergence_sweep(sweep, "Renamed")

    assert sweep.parameters[REMOVED_SWEEP_KEYS] == ["300"]
    assert sweep.parameters["output_directory"] == "files/convergence_cutoff"


_CUTOFF_ROW = {
    "task": "SinglePoint",
    "xc_functional": "PBE",
    "kpoint_mp_grid": [4, 4, 6],
    "max_scf_cycles": 100,
}


def test_rows_that_agree_differ_in_nothing() -> None:
    assert (
        differing_sweep_parameters([_CUTOFF_ROW, dict(_CUTOFF_ROW)], swept="cut_off_energy") == ()
    )


def test_fewer_than_two_rows_differ_in_nothing() -> None:
    assert differing_sweep_parameters([], swept="cut_off_energy") == ()
    assert differing_sweep_parameters([_CUTOFF_ROW], swept="cut_off_energy") == ()


def test_rows_differ_in_the_keywords_set_differently_or_by_one_row_only() -> None:
    rows = [
        _CUTOFF_ROW,
        {**_CUTOFF_ROW, "max_scf_cycles": 300},
        {**_CUTOFF_ROW, "nextra_bands": 12},
    ]

    assert differing_sweep_parameters(rows, swept="cut_off_energy") == (
        "MAX_SCF_CYCLES",
        "NEXTRA_BANDS",
    )


@pytest.mark.parametrize(
    ("swept", "rows"),
    [
        (
            "cut_off_energy",
            [
                {**_CUTOFF_ROW, "cut_off_energy": {"unit": "eV", "value": 300.0}},
                {**_CUTOFF_ROW, "cut_off_energy": {"unit": "eV", "value": 400.0}},
            ],
        ),
        (
            "kpoint_mp_grid",
            [{**_CUTOFF_ROW, "kpoint_mp_grid": [2, 2, 3]}, _CUTOFF_ROW],
        ),
    ],
    ids=["cutoff", "kpoint"],
)
def test_the_swept_parameter_is_never_listed(swept: str, rows: list[dict[str, Any]]) -> None:
    assert differing_sweep_parameters(rows, swept=swept) == ()
    assert differing_sweep_parameters(
        [rows[0], {**rows[1], "spin_polarized": True}], swept=swept
    ) == ("SPIN_POLARIZED",)


def test_a_grid_as_a_tuple_and_as_a_list_is_the_same_value() -> None:
    rows = [_CUTOFF_ROW, {**_CUTOFF_ROW, "kpoint_mp_grid": (4, 4, 6)}]

    assert differing_sweep_parameters(rows, swept="cut_off_energy") == ()


def test_a_row_leaving_a_keyword_out_runs_with_its_default_and_agrees_with_one_setting_it() -> None:
    # CALCULATE_STRESS is a flag, off by default: left out, a row runs with it off.
    off = [_CUTOFF_ROW, {**_CUTOFF_ROW, "calculate_stress": False}]
    on = [_CUTOFF_ROW, {**_CUTOFF_ROW, "calculate_stress": True}]

    assert differing_sweep_parameters(off, swept="cut_off_energy") == ()
    assert differing_sweep_parameters(on, swept="cut_off_energy") == ("CALCULATE_STRESS",)
    # SPIN_POLARIZED is tri-state with no GUI default: explicit False differs from omitted.
    assert differing_sweep_parameters(
        [_CUTOFF_ROW, {**_CUTOFF_ROW, "spin_polarized": False}], swept="cut_off_energy"
    ) == ("SPIN_POLARIZED",)


def test_a_keyword_with_no_known_default_differs_when_one_row_leaves_it_out() -> None:
    rows = [_CUTOFF_ROW, {**_CUTOFF_ROW, "not_a_castep_keyword": 1}]

    assert differing_sweep_parameters(rows, swept="cut_off_energy") == ("NOT_A_CASTEP_KEYWORD",)
