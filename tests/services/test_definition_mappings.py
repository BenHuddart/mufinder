"""Tests for syncing job mappings between definitions and removing definition rows."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import pytest

from mufinder.domain.enums import JobStatus, WorkflowStage
from mufinder.domain.models import CalculationDefinition, Project
from mufinder.services.definition_mappings import (
    REMOVED_SWEEP_KEYS,
    rename_row_in_definition,
    convergence_mapping_job_priority,
    definition_stores_configuration,
    definition_workflow_context_matches,
    ensure_job_mapping,
    relaxation_mapping_job_priority,
    remove_cutoff_from_definition,
    remove_definition_if_no_rows,
    remove_grid_keys_from_definition,
    remove_labels_from_definition,
    remove_generated_sources,
    remove_source_keys_from_definition,
    sweep_definition_context_matches,
    sweep_definition_has_context,
    sync_equivalent_mappings,
)
from mufinder.services.project_service import ProjectDocument
from tests.support.jobs import make_job

STAGE = WorkflowStage.PRISTINE_RELAXATION
CALC_TYPE = "castep_pristine_relaxation"
STRUCTURE_ID = uuid4()


@dataclass(frozen=True)
class _Row:
    label: str
    signature: str = "same"


@dataclass(frozen=True)
class _Config:
    rows: tuple[_Row, ...] = ()


def _serialize(config: _Config) -> dict[str, object]:
    return {"rows": [{"label": row.label, "signature": row.signature} for row in config.rows]}


def _deserialize(payload: object) -> _Config | None:
    if not isinstance(payload, dict) or not isinstance(payload.get("rows"), list):
        return None
    return _Config(
        rows=tuple(_Row(str(row["label"]), str(row["signature"])) for row in payload["rows"])
    )


def _row_signatures(config: _Config) -> dict[str, object]:
    return {row.label: row.signature for row in config.rows}


@pytest.fixture
def document(tmp_path: Path) -> ProjectDocument:
    root = tmp_path / "project"
    root.mkdir()
    return ProjectDocument(project_root=root, project=Project())


def _definition(
    document: ProjectDocument,
    rows: tuple[_Row, ...] = (),
    *,
    output_directory: str = "files/relax",
    **parameters: object,
) -> CalculationDefinition:
    definition = CalculationDefinition(
        workflow_stage=STAGE,
        calc_type=CALC_TYPE,
        input_structure_ids=[STRUCTURE_ID],
        parameters={
            "output_directory": output_directory,
            "configuration": _serialize(_Config(rows=rows)),
            **parameters,
        },
    )
    document.calculations[definition.id] = definition
    return definition


def _job_id(document: ProjectDocument, status: JobStatus, *, calc_type: str = CALC_TYPE) -> str:
    job = make_job("job", status=status, calc_type=calc_type, workflow_stage=STAGE)
    document.jobs[job.id] = job
    return str(job.id)


def _sync(document: ProjectDocument, target: CalculationDefinition, **options: object) -> None:
    options.setdefault("priority", relaxation_mapping_job_priority)
    options.setdefault("signatures", _row_signatures)
    sync_equivalent_mappings(
        document,
        list(document.calculations.values()),
        target,
        deserialize=_deserialize,
        **options,  # type: ignore[arg-type]
    )


# --------------------------------------------------------------------------- #
# Job priority
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("status", "convergence", "relaxation"),
    [
        ("submitting", 50, 50),
        ("queued", 50, 50),
        ("running", 50, 50),
        ("retrieving", 50, 50),
        (JobStatus.COMPLETED, 40, 40),
        ("failed", 30, 30),
        ("stopped", 30, 30),
        ("cancelled", 30, 30),
        (JobStatus.DEFINED, 10, 35),
    ],
)
def test_priorities_rank_job_statuses(
    document: ProjectDocument, status: JobStatus, convergence: int, relaxation: int
) -> None:
    job_id = _job_id(document, status)

    assert convergence_mapping_job_priority(document, job_id) == convergence
    assert relaxation_mapping_job_priority(document, job_id) == relaxation


def test_priorities_rank_unknown_jobs_lowest(document: ProjectDocument) -> None:
    for raw in ("not-a-uuid", str(uuid4())):
        assert convergence_mapping_job_priority(document, raw) == 0
        assert relaxation_mapping_job_priority(document, raw) == 0


# --------------------------------------------------------------------------- #
# Context matching
# --------------------------------------------------------------------------- #


def test_workflow_context_needs_stage_calc_type_structures_and_output(
    document: ProjectDocument,
) -> None:
    target = _definition(document)
    same = _definition(document)
    elsewhere = _definition(document, output_directory="files/other")
    other_type = _definition(document)
    other_type.calc_type = "other"

    assert definition_workflow_context_matches(document, same, target)
    assert not definition_workflow_context_matches(document, elsewhere, target)
    assert not definition_workflow_context_matches(document, other_type, target)
    for definition in (same, target):
        definition.parameters["output_directory"] = r"..\outside"
    assert not definition_workflow_context_matches(document, same, target)
    for definition in (same, target):
        del definition.parameters["output_directory"]
    assert definition_workflow_context_matches(document, same, target)


def test_sweep_context_needs_target_structure_output_and_cell(document: ProjectDocument) -> None:
    target = _definition(document, simulation_cell_mode="unit_cell")
    implicit_cell = _definition(document)
    supercell = _definition(document, simulation_cell_mode="supercell")
    no_structure = _definition(document)
    no_structure.input_structure_ids = []

    assert sweep_definition_context_matches(document, implicit_cell, target)
    assert not sweep_definition_context_matches(document, supercell, target)
    assert not sweep_definition_context_matches(document, target, no_structure)


def _sweep_context(document: ProjectDocument, **overrides: object) -> dict[str, object]:
    context: dict[str, object] = {
        "input_structure_id": STRUCTURE_ID,
        "output_directory": document.project_root / "files" / "relax",
        "simulation_cell_mode": "unit_cell",
        "supercell_source_workflow": None,
    }
    context.update(overrides)
    return context


@pytest.mark.parametrize(
    "overrides",
    [
        {"input_structure_id": uuid4()},
        {"output_directory": Path("elsewhere")},
        {"simulation_cell_mode": "saved_supercell"},
        {"supercell_source_workflow": "convergence_cutoff"},
    ],
)
def test_sweep_has_context_needs_every_context_field(
    document: ProjectDocument, overrides: dict[str, object]
) -> None:
    definition = _definition(document)

    assert sweep_definition_has_context(document, definition, **_sweep_context(document))
    assert not sweep_definition_has_context(
        document, definition, **_sweep_context(document, **overrides)
    )


def test_sweep_has_context_needs_exactly_one_input_structure(document: ProjectDocument) -> None:
    definition = _definition(document)
    definition.input_structure_ids = [STRUCTURE_ID, uuid4()]

    assert not sweep_definition_has_context(document, definition, **_sweep_context(document))


# --------------------------------------------------------------------------- #
# definition_stores_configuration
# --------------------------------------------------------------------------- #


def _stores(document: ProjectDocument, definition: CalculationDefinition, **overrides: object):
    context: dict[str, object] = {
        "configuration": _serialize(_Config(rows=(_Row("a"),))),
        "input_structure_ids": [STRUCTURE_ID],
        "output_directory": document.project_root / "files" / "relax",
    }
    context.update(overrides)
    return definition_stores_configuration(document, definition, **context)  # type: ignore[arg-type]


def test_a_definition_stores_its_own_configuration_in_its_context(
    document: ProjectDocument,
) -> None:
    assert _stores(document, _definition(document, (_Row("a"),)))


def test_a_stored_configuration_is_compared_in_its_persisted_form(
    document: ProjectDocument,
) -> None:
    definition = _definition(document)
    definition.parameters["configuration"] = {"rows": [{"supercell_matrix": [[2, 0], [0, 1]]}]}

    assert _stores(
        document, definition, configuration={"rows": [{"supercell_matrix": ((2, 0), (0, 1))}]}
    )


def test_a_configuration_edited_in_place_with_a_tuple_still_matches(
    document: ProjectDocument,
) -> None:
    """A stored tuple, left by an in-place edit, equals the same value from the page."""

    definition = _definition(document)
    definition.parameters["configuration"] = {"rows": [{"kpoint_mp_grid": (4, 4, 4)}]}

    assert _stores(document, definition, configuration={"rows": [{"kpoint_mp_grid": (4, 4, 4)}]})
    assert _stores(document, definition, configuration={"rows": [{"kpoint_mp_grid": [4, 4, 4]}]})


@pytest.mark.parametrize(
    "overrides",
    [
        {"configuration": {"rows": [{"label": "a", "signature": "changed"}]}},
        {"input_structure_ids": [uuid4()]},
        {"input_structure_ids": [STRUCTURE_ID, uuid4()]},
        {"output_directory": Path("elsewhere")},
        {"input_site_ids": [uuid4()]},
    ],
)
def test_a_definition_does_not_store_a_changed_configuration_or_context(
    document: ProjectDocument, overrides: dict[str, object]
) -> None:
    assert not _stores(document, _definition(document, (_Row("a"),)), **overrides)


# --------------------------------------------------------------------------- #
# sync_equivalent_mappings — row workflows
# --------------------------------------------------------------------------- #


def test_sync_copies_a_binding_for_an_unchanged_row(document: ProjectDocument) -> None:
    completed = _job_id(document, JobStatus.COMPLETED)
    _definition(document, (_Row("a"),), job_ids_by_label={"a": completed})
    target = _definition(document, (_Row("a"),))

    _sync(document, target)

    assert target.parameters["job_ids_by_label"] == {"a": completed}


def test_sync_skips_a_row_whose_signature_changed(document: ProjectDocument) -> None:
    _definition(
        document,
        (_Row("a", "old"),),
        job_ids_by_label={"a": _job_id(document, JobStatus.COMPLETED)},
    )
    target = _definition(document, (_Row("a", "new"),))

    _sync(document, target)

    assert "job_ids_by_label" not in target.parameters


def test_sync_ignores_definitions_in_another_context(document: ProjectDocument) -> None:
    _definition(
        document,
        (_Row("a"),),
        output_directory="files/other",
        job_ids_by_label={"a": _job_id(document, JobStatus.COMPLETED)},
    )
    target = _definition(document, (_Row("a"),))

    _sync(document, target)

    assert "job_ids_by_label" not in target.parameters


def test_sync_carries_a_key_neither_configuration_lists(document: ProjectDocument) -> None:
    orphan = _job_id(document, JobStatus.COMPLETED)
    _definition(document, (), job_ids_by_label={"gone": orphan})
    target = _definition(document, ())

    _sync(document, target)

    assert target.parameters["job_ids_by_label"] == {"gone": orphan}


def test_sync_keeps_a_target_binding_that_ranks_as_high(document: ProjectDocument) -> None:
    own = _job_id(document, JobStatus.COMPLETED)
    _definition(
        document, (_Row("a"),), job_ids_by_label={"a": _job_id(document, JobStatus.COMPLETED)}
    )
    target = _definition(document, (_Row("a"),), job_ids_by_label={"a": own})

    _sync(document, target)

    assert target.parameters["job_ids_by_label"] == {"a": own}


def test_sync_replaces_a_lower_ranked_target_binding(document: ProjectDocument) -> None:
    running = _job_id(document, "running")
    _definition(document, (_Row("a"),), job_ids_by_label={"a": running})
    target = _definition(
        document, (_Row("a"),), job_ids_by_label={"a": _job_id(document, "failed")}
    )

    _sync(document, target)

    assert target.parameters["job_ids_by_label"] == {"a": running}


def test_sync_priority_decides_between_a_defined_and_a_failed_job(
    document: ProjectDocument,
) -> None:
    """The relaxation order prefers a re-staged (defined) job; the convergence order a failed one."""

    defined = _job_id(document, JobStatus.DEFINED)
    failed = _job_id(document, "failed")
    _definition(document, (_Row("a"),), job_ids_by_label={"a": failed})
    _definition(document, (_Row("a"),), job_ids_by_label={"a": defined})
    relaxation_target = _definition(document, (_Row("a"),))
    convergence_target = _definition(document, (_Row("a"),))

    _sync(document, relaxation_target, priority=relaxation_mapping_job_priority)
    _sync(document, convergence_target, priority=convergence_mapping_job_priority)

    assert relaxation_target.parameters["job_ids_by_label"] == {"a": defined}
    assert convergence_target.parameters["job_ids_by_label"] == {"a": failed}


def test_sync_leaves_the_target_alone_without_a_candidate(document: ProjectDocument) -> None:
    target = _definition(document, (_Row("a"),), job_ids_by_label="broken")

    _sync(document, target)

    assert target.parameters["job_ids_by_label"] == "broken"


def test_sync_replaces_a_broken_target_mapping_when_it_copies(document: ProjectDocument) -> None:
    completed = _job_id(document, JobStatus.COMPLETED)
    _definition(document, (_Row("a"),), job_ids_by_label={"a": completed, "b": 3})
    target = _definition(document, (_Row("a"),), job_ids_by_label="broken")

    _sync(document, target)

    assert target.parameters["job_ids_by_label"] == {"a": completed}


def test_sync_does_nothing_for_an_unreadable_target(document: ProjectDocument) -> None:
    _definition(
        document, (_Row("a"),), job_ids_by_label={"a": _job_id(document, JobStatus.COMPLETED)}
    )
    target = _definition(document, (_Row("a"),))
    target.parameters["configuration"] = "broken"

    _sync(document, target)

    assert "job_ids_by_label" not in target.parameters


# --------------------------------------------------------------------------- #
# sync_equivalent_mappings — sweep keys
# --------------------------------------------------------------------------- #


def _parse_int(raw: object) -> int | None:
    try:
        return int(str(raw))
    except ValueError:
        return None


def test_sync_respells_parsed_keys_and_needs_both_configurations_to_list_them(
    document: ProjectDocument,
) -> None:
    completed = _job_id(document, JobStatus.COMPLETED)
    unlisted = _job_id(document, JobStatus.COMPLETED)
    _definition(
        document,
        (_Row("1"), _Row("2")),
        job_ids_by_point={"01": completed, "7": unlisted, "bad": completed},
    )
    target = _definition(document, (_Row("1"),))

    _sync(
        document,
        target,
        signatures=lambda config: {int(row.label): row.signature for row in config.rows},
        mapping_name="job_ids_by_point",
        parse_key=_parse_int,
        format_key=lambda key: f"point-{key}",
        unlisted_keys_match=False,
    )

    assert target.parameters["job_ids_by_point"] == {"point-1": completed}


# --------------------------------------------------------------------------- #
# sync_equivalent_mappings — legacy keys, job filter and seed names
# --------------------------------------------------------------------------- #


def _muon_like_sync(
    document: ProjectDocument, target: CalculationDefinition, **options: object
) -> None:
    _sync(
        document,
        target,
        signatures=lambda config: {f"q:{row.label}": row.signature for row in config.rows},
        legacy_keys=lambda config: {row.label: f"q:{row.label}" for row in config.rows},
        seed_mapping_name="job_seed_names_by_label",
        **options,
    )


def test_sync_translates_a_legacy_key_and_brings_its_seed_name(document: ProjectDocument) -> None:
    completed = _job_id(document, JobStatus.COMPLETED)
    _definition(
        document,
        (_Row("a"),),
        job_ids_by_label={"a": completed},
        job_seed_names_by_label={"a": "  seed_a  "},
    )
    target = _definition(document, (_Row("a"),))

    _muon_like_sync(document, target)

    assert target.parameters["job_ids_by_label"] == {"q:a": completed}
    assert target.parameters["job_seed_names_by_label"] == {"q:a": "seed_a"}


def test_sync_reads_a_seed_name_under_the_translated_key(document: ProjectDocument) -> None:
    completed = _job_id(document, JobStatus.COMPLETED)
    _definition(
        document,
        (_Row("a"),),
        job_ids_by_label={"a": completed},
        job_seed_names_by_label={"q:a": "seed_q"},
    )
    target = _definition(document, (_Row("a"),))

    _muon_like_sync(document, target)

    assert target.parameters["job_seed_names_by_label"] == {"q:a": "seed_q"}


def test_sync_creates_the_seed_mapping_but_ignores_a_blank_seed(document: ProjectDocument) -> None:
    completed = _job_id(document, JobStatus.COMPLETED)
    _definition(
        document,
        (_Row("a"),),
        job_ids_by_label={"q:a": completed},
        job_seed_names_by_label={"q:a": "   "},
    )
    target = _definition(document, (_Row("a"),))

    _muon_like_sync(document, target)

    assert target.parameters["job_ids_by_label"] == {"q:a": completed}
    assert target.parameters["job_seed_names_by_label"] == {}


def test_sync_drops_candidates_the_job_filter_rejects(document: ProjectDocument) -> None:
    rejected = _job_id(document, JobStatus.COMPLETED)
    accepted = _job_id(document, "failed")
    _definition(
        document, (_Row("a"), _Row("b")), job_ids_by_label={"q:a": rejected, "q:b": accepted}
    )
    target = _definition(document, (_Row("a"), _Row("b")))
    seen: list[tuple[str, str]] = []

    def accept_job(key: str, raw_job_id: str) -> bool:
        seen.append((key, raw_job_id))
        return raw_job_id != rejected

    _muon_like_sync(document, target, accept_job=accept_job)

    assert target.parameters["job_ids_by_label"] == {"q:b": accepted}
    assert ("q:a", rejected) in seen


# --------------------------------------------------------------------------- #
# Row removal
# --------------------------------------------------------------------------- #


def _remove(
    document: ProjectDocument, definition: CalculationDefinition, labels: set[str], **options
):
    options.setdefault("active_key", "active_id")
    return remove_labels_from_definition(
        document,
        definition,
        labels,
        deserialize=_deserialize,
        serialize=_serialize,
        **options,
    )


def test_remove_labels_drops_rows_and_bindings(document: ProjectDocument) -> None:
    definition = _definition(
        document, (_Row("a"), _Row("b")), job_ids_by_label={"a": "1", "b": "2"}
    )

    assert _remove(document, definition, {"a"}) is False

    assert definition.parameters["configuration"] == _serialize(_Config(rows=(_Row("b"),)))
    assert definition.parameters["job_ids_by_label"] == {"b": "2"}
    assert definition.id in document.calculations


def test_remove_labels_deletes_an_emptied_definition_and_its_active_key(
    document: ProjectDocument,
) -> None:
    definition = _definition(document, (_Row("a"),))
    document.ui_state["active_id"] = str(definition.id)

    assert _remove(document, definition, {"a"}) is True

    assert definition.id not in document.calculations
    assert "active_id" not in document.ui_state


def test_remove_labels_uses_custom_matchers_across_mappings(document: ProjectDocument) -> None:
    definition = _definition(
        document,
        (_Row("a"), _Row("b")),
        job_ids_by_label={"q:a": "1", "a": "2", "q:b": "3"},
        job_seed_names_by_label={"q:a": "s"},
    )

    _remove(
        document,
        definition,
        {"a"},
        row_matches=lambda row: row.label == "a",
        key_matches=lambda key: key.endswith("a"),
        mapping_names=("job_ids_by_label", "job_seed_names_by_label"),
    )

    assert definition.parameters["job_ids_by_label"] == {"q:b": "3"}
    assert definition.parameters["job_seed_names_by_label"] == {}


def _rename(definition: CalculationDefinition, old: str, new: str, keys, **options) -> None:
    options.setdefault("row_key", lambda row: row.label)
    rename_row_in_definition(
        definition,
        old,
        new,
        new.rpartition(":")[2],
        mapping_keys=keys,
        deserialize=_deserialize,
        serialize=_serialize,
        **options,
    )


def test_rename_moves_a_row_and_its_bindings(document: ProjectDocument) -> None:
    definition = _definition(
        document,
        (_Row("a", "first"), _Row("b")),
        job_ids_by_label={"a": "1", "b": "2"},
        job_seed_names_by_label={"a": "seed_a"},
    )

    _rename(
        definition,
        "a",
        "c",
        ["a"],
        mapping_names=("job_ids_by_label", "job_seed_names_by_label"),
    )

    assert definition.parameters["configuration"] == _serialize(
        _Config(rows=(_Row("c", "first"), _Row("b")))
    )
    assert definition.parameters["job_ids_by_label"] == {"b": "2", "c": "1"}
    assert definition.parameters["job_seed_names_by_label"] == {"c": "seed_a"}


def test_rename_drops_a_row_left_under_the_new_label(document: ProjectDocument) -> None:
    # A row once renamed away while it had no job still lists ``c`` here.
    definition = _definition(
        document,
        (_Row("a", "first"), _Row("c", "stale")),
        job_ids_by_label={"a": "1", "c": "gone"},
    )

    _rename(definition, "a", "c", ["a"])

    assert definition.parameters["configuration"] == _serialize(_Config(rows=(_Row("c", "first"),)))
    assert definition.parameters["job_ids_by_label"] == {"c": "1"}


def test_rename_moves_the_old_keys_own_binding_and_keeps_a_second(
    document: ProjectDocument,
) -> None:
    # A bare legacy key and the qualified key both bind the row: the qualified one moves.
    definition = _definition(
        document,
        (_Row("a"),),
        job_ids_by_label={"a": "legacy", "q:a": "1"},
    )

    _rename(definition, "q:a", "q:c", ["a", "q:a"], row_key=lambda row: f"q:{row.label}")

    assert definition.parameters["job_ids_by_label"] == {"a": "legacy", "q:c": "1"}
    assert definition.parameters["configuration"] == _serialize(_Config(rows=(_Row("c"),)))


def test_rename_moves_a_legacy_alias_of_the_same_job_with_its_seed(
    document: ProjectDocument,
) -> None:
    # A legacy bare key and the qualified key name the same job: both are the row's.
    definition = _definition(
        document,
        (_Row("a"),),
        job_ids_by_label={"a": "1", "q:a": "1"},
        job_seed_names_by_label={"a": "seed_a"},
    )

    _rename(
        definition,
        "q:a",
        "q:c",
        ["a", "q:a"],
        row_key=lambda row: f"q:{row.label}",
        mapping_names=("job_ids_by_label", "job_seed_names_by_label"),
    )

    assert definition.parameters["job_ids_by_label"] == {"q:c": "1"}
    assert definition.parameters["job_seed_names_by_label"] == {"q:c": "seed_a"}


def test_rename_drops_a_seed_left_under_the_new_key(document: ProjectDocument) -> None:
    # Row a has no seed name; a row once named c left one behind.
    definition = _definition(
        document,
        (_Row("a"),),
        job_ids_by_label={"a": "1"},
        job_seed_names_by_label={"c": "seed_c"},
    )

    _rename(
        definition,
        "a",
        "c",
        ["a"],
        mapping_names=("job_ids_by_label", "job_seed_names_by_label"),
    )

    assert definition.parameters["job_ids_by_label"] == {"c": "1"}
    assert definition.parameters["job_seed_names_by_label"] == {}


def test_rename_relabels_only_the_row_relabels_accepts(document: ProjectDocument) -> None:
    definition = _definition(
        document, (_Row("a", "first"), _Row("a", "second")), job_ids_by_label={"a": "1"}
    )

    _rename(definition, "a", "c", ["a"], relabels=lambda row: row.signature == "second")

    assert definition.parameters["configuration"] == _serialize(
        _Config(rows=(_Row("a", "first"), _Row("c", "second")))
    )


def test_remove_definition_if_no_rows_keeps_definitions_it_cannot_read(
    document: ProjectDocument,
) -> None:
    unreadable = _definition(document)
    unreadable.parameters["configuration"] = {"rows": "broken"}
    other_active = _definition(document)
    document.ui_state["active_id"] = "someone-else"

    assert remove_definition_if_no_rows(document, unreadable, "active_id") is False
    assert remove_definition_if_no_rows(document, other_active, "active_id") is True
    assert document.ui_state["active_id"] == "someone-else"


# --------------------------------------------------------------------------- #
# Sweep and source removal
# --------------------------------------------------------------------------- #


def test_remove_grid_keys_keeps_the_definition_and_unreadable_values(
    document: ProjectDocument,
) -> None:
    definition = _definition(document, job_ids_by_grid={"2x2x2": "1", "3x3x3": "2"})
    definition.parameters["configuration"] = {
        "sweep_values": [[2, 2, 2], [3, 3, 3], "bad", [1, "x", 1]]
    }

    remove_grid_keys_from_definition(
        definition,
        {"2x2x2"},
        mapping_name="job_ids_by_grid",
        mapping_key=lambda grid: "x".join(str(value) for value in grid),
    )

    assert definition.parameters["configuration"]["sweep_values"] == [[3, 3, 3], "bad", [1, "x", 1]]
    assert definition.parameters["job_ids_by_grid"] == {"3x3x3": "2"}
    assert definition.parameters[REMOVED_SWEEP_KEYS] == ["2x2x2"]
    assert definition.id in document.calculations


def test_remove_grid_keys_records_removed_keys_in_order_without_repeats(
    document: ProjectDocument,
) -> None:
    definition = _definition(document, job_ids_by_grid={"2x2x2": "1", "3x3x3": "2", "4x4x4": "3"})
    definition.parameters["configuration"] = {"sweep_values": [[2, 2, 2], [3, 3, 3], [4, 4, 4]]}
    definition.parameters[REMOVED_SWEEP_KEYS] = ["1x1x1", "1x1x1"]

    remove_grid_keys_from_definition(
        definition,
        {"4x4x4", "2x2x2"},
        mapping_name="job_ids_by_grid",
        mapping_key=lambda grid: "x".join(str(value) for value in grid),
    )
    remove_grid_keys_from_definition(
        definition,
        {"2x2x2", "3x3x3"},
        mapping_name="job_ids_by_grid",
        mapping_key=lambda grid: "x".join(str(value) for value in grid),
    )

    assert definition.parameters[REMOVED_SWEEP_KEYS] == ["1x1x1", "2x2x2", "4x4x4", "3x3x3"]


def test_remove_sweep_keys_does_not_add_removed_list_to_legacy_definitions(
    document: ProjectDocument,
) -> None:
    cutoff_legacy = _definition(document)
    cutoff_legacy.parameters["configuration"] = {"sweep_values": [300.0, 400.0]}
    grid_legacy = _definition(document)
    grid_legacy.parameters["configuration"] = {"sweep_values": [[2, 2, 2], [3, 3, 3]]}

    remove_cutoff_from_definition(
        document,
        cutoff_legacy,
        300.0,
        mapping_name="job_ids_by_cutoff",
        mapping_key=lambda value: f"{float(value):.12g}",
        active_key=None,
        delete_when_empty=False,
    )
    remove_grid_keys_from_definition(
        grid_legacy,
        {"2x2x2"},
        mapping_name="job_ids_by_grid",
        mapping_key=lambda grid: "x".join(str(value) for value in grid),
    )

    assert REMOVED_SWEEP_KEYS not in cutoff_legacy.parameters
    assert REMOVED_SWEEP_KEYS not in grid_legacy.parameters


def test_remove_last_cutoff_deletes_the_definition(document: ProjectDocument) -> None:
    definition = _definition(document, job_ids_by_cutoff={"300": "1"})
    definition.parameters["configuration"] = {"sweep_values": [300.0]}
    document.ui_state["active_cutoff"] = str(definition.id)

    deleted = remove_cutoff_from_definition(
        document,
        definition,
        300.0,
        mapping_name="job_ids_by_cutoff",
        mapping_key=lambda value: f"{float(value):.12g}",
        active_key="active_cutoff",
    )

    assert deleted is True
    assert definition.parameters["job_ids_by_cutoff"] == {}
    assert definition.parameters[REMOVED_SWEEP_KEYS] == ["300"]
    assert definition.id not in document.calculations
    assert "active_cutoff" not in document.ui_state


def test_remove_cutoff_records_removed_keys_without_repeats(document: ProjectDocument) -> None:
    definition = _definition(document, job_ids_by_cutoff={"300": "1", "400": "2"})
    definition.parameters["configuration"] = {"sweep_values": [300.0, 400.0]}

    remove_cutoff_from_definition(
        document,
        definition,
        300.0,
        mapping_name="job_ids_by_cutoff",
        mapping_key=lambda value: f"{float(value):.12g}",
        active_key=None,
        delete_when_empty=False,
    )
    remove_cutoff_from_definition(
        document,
        definition,
        300.0,
        mapping_name="job_ids_by_cutoff",
        mapping_key=lambda value: f"{float(value):.12g}",
        active_key=None,
        delete_when_empty=False,
    )

    assert definition.parameters[REMOVED_SWEEP_KEYS] == ["300"]


def test_remove_source_keys_drops_sources_settings_and_bindings(document: ProjectDocument) -> None:
    definition = _definition(document, job_ids_by_label={"p1": "1", "p2": "2"})
    definition.parameters["configuration"] = {
        "sources": [{"key": " p1 "}, {"key": "p2"}, "junk"],
        "row_settings": {"p1": {"num_farms": 2}},
    }

    assert remove_source_keys_from_definition(document, definition, {"p1"}) is False
    assert definition.parameters["configuration"] == {"sources": [{"key": "p2"}, "junk"]}
    assert definition.parameters["job_ids_by_label"] == {"p2": "2"}

    definition.parameters["configuration"]["sources"] = [{"key": "p2"}]
    assert remove_source_keys_from_definition(document, definition, {"p2"}) is True
    assert definition.id not in document.calculations


def test_remove_generated_sources_drops_paths_from_the_form_state(
    document: ProjectDocument,
) -> None:
    document.ui_state["energy_barriers_form"] = {
        "selected_reactant_key": "a",
        "generated_sources": [{"key": "p1"}, {"key": " p2 "}, "unreadable"],
    }

    remove_generated_sources(document, {"p2"})

    assert document.ui_state["energy_barriers_form"] == {
        "selected_reactant_key": "a",
        "generated_sources": [{"key": "p1"}, "unreadable"],
    }
    document.ui_state["energy_barriers_form"] = "unreadable"
    remove_generated_sources(document, {"p1"})
    assert document.ui_state["energy_barriers_form"] == "unreadable"


def test_ensure_job_mapping_replaces_a_broken_mapping() -> None:
    definition = CalculationDefinition(parameters={"job_ids_by_label": ["broken"]})

    mapping = ensure_job_mapping(definition)
    mapping["a"] = "1"

    assert definition.parameters["job_ids_by_label"] == {"a": "1"}
