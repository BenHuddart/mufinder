"""Tests for saved workflow supercell assets and simulation-cell selection."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import pytest

from mufinder.domain.enums import JobStatus, WorkflowStage
from mufinder.domain.models import CalculationDefinition, Job, MuonSite, Project, Structure
from mufinder.services import supercell_assets
from mufinder.services.project_document import ProjectDocument
from mufinder.services.supercell_assets import WorkflowSupercellSelection
from tests.support.structures import host_structure, silicon_oxide_host

_STAGE = WorkflowStage.CONVERGENCE_CUTOFF
_DOUBLE_A = [[2, 0, 0], [0, 1, 0], [0, 0, 1]]


def _document_with_host(tmp_path: Path) -> tuple[ProjectDocument, Structure]:
    host = silicon_oxide_host()
    document = ProjectDocument(
        project_root=tmp_path, project=Project(name="Assets", host_structure_id=host.id)
    )
    document.structures[host.id] = host
    return document, host


@pytest.mark.parametrize("matrix", [[[1, 0, 0]], [[1, 0, 0], [0, 1], [0, 0, 1]], "2x2x2"])
def test_create_asset_rejects_a_matrix_that_is_not_3x3(tmp_path: Path, matrix: object) -> None:
    document, host = _document_with_host(tmp_path)

    with pytest.raises(ValueError, match="3x3 integer matrix"):
        supercell_assets.create_workflow_supercell_asset(
            document, workflow_stage=_STAGE, host_structure_id=host.id, matrix=matrix
        )


def test_create_asset_rejects_an_unknown_host(tmp_path: Path) -> None:
    document, _host = _document_with_host(tmp_path)

    with pytest.raises(ValueError, match="host_structure_id"):
        supercell_assets.create_workflow_supercell_asset(
            document, workflow_stage=_STAGE, host_structure_id=uuid4(), matrix=_DOUBLE_A
        )


@pytest.mark.parametrize(
    ("matrix", "expected"),
    [
        ([[1, 0, 0], [0, 1, 0], [0, 0, 1]], "1x1x1 supercell"),
        ([[2, 0, 0], [0, 2, 0], [0, 0, 2]], "2x2x2 supercell"),
        ([[-2, 0, 0], [0, -1, 0], [0, 0, 1]], "[-2 0 0; 0 -1 0; 0 0 1] supercell"),
        ([[0, 0, 0], [0, 1, 0], [0, 0, 1]], "[0 0 0; 0 1 0; 0 0 1] supercell"),
        ([[1, 1, 0], [0, 1, 0], [0, 0, 1]], "[1 1 0; 0 1 0; 0 0 1] supercell"),
    ],
)
def test_default_supercell_asset_label_formats_positive_signed_and_general_matrices(
    matrix: list[list[int]], expected: str
) -> None:
    assert supercell_assets.default_supercell_asset_label(matrix) == expected


def test_create_asset_labels_diagonal_and_general_matrices(tmp_path: Path) -> None:
    document, host = _document_with_host(tmp_path)

    diagonal = supercell_assets.create_workflow_supercell_asset(
        document, workflow_stage=_STAGE, host_structure_id=host.id, matrix=_DOUBLE_A
    )
    cubic = supercell_assets.create_workflow_supercell_asset(
        document,
        workflow_stage=_STAGE,
        host_structure_id=host.id,
        matrix=[[2, 0, 0], [0, 2, 0], [0, 0, 2]],
    )
    signed_diagonal = supercell_assets.create_workflow_supercell_asset(
        document,
        workflow_stage=_STAGE,
        host_structure_id=host.id,
        matrix=[[-2, 0, 0], [0, -1, 0], [0, 0, 1]],
    )
    general = supercell_assets.create_workflow_supercell_asset(
        document,
        workflow_stage=_STAGE,
        host_structure_id=host.id,
        matrix=[[1, 1, 0], [0, 1, 0], [0, 0, 1]],
    )

    assert diagonal.label == "2x1x1 supercell"
    assert cubic.label == "2x2x2 supercell"
    assert signed_diagonal.label == "[-2 0 0; 0 -1 0; 0 0 1] supercell"
    assert general.label == "[1 1 0; 0 1 0; 0 0 1] supercell"
    assert len(diagonal.species) == 2 * len(host.species)
    assert diagonal.parent_structure_id == host.id


def test_create_asset_reuses_a_matching_asset_unless_told_not_to(tmp_path: Path) -> None:
    document, host = _document_with_host(tmp_path)

    first = supercell_assets.create_workflow_supercell_asset(
        document, workflow_stage=_STAGE, host_structure_id=host.id, matrix=_DOUBLE_A
    )
    again = supercell_assets.create_workflow_supercell_asset(
        document, workflow_stage=_STAGE, host_structure_id=host.id, matrix=_DOUBLE_A
    )
    fresh = supercell_assets.create_workflow_supercell_asset(
        document,
        workflow_stage=_STAGE,
        host_structure_id=host.id,
        matrix=_DOUBLE_A,
        reuse_existing=False,
    )

    assert again is first
    assert fresh.id != first.id


@pytest.mark.parametrize(
    "raw",
    [
        "bad-state",
        {"convergence_cutoff": "bad"},
        {"convergence_cutoff": {"mode": "saved_supercell", "structure_id": "not-a-uuid"}},
        {"convergence_cutoff": {"mode": "something_else", "structure_id": str(uuid4())}},
    ],
)
def test_malformed_selection_state_reads_as_unit_cell(tmp_path: Path, raw: object) -> None:
    document, _host = _document_with_host(tmp_path)
    document.ui_state["workflow_supercells"] = raw

    selection = supercell_assets.get_workflow_supercell_selection(document, _STAGE)

    assert selection == WorkflowSupercellSelection()
    assert isinstance(document.ui_state["workflow_supercells"], dict)


def test_supercell_asset_ignores_invalid_metadata() -> None:
    structure = silicon_oxide_host(
        parent_structure_id=uuid4(),
        properties={"supercell_asset": {"matrix": "bad", "owner_workflow_stage": "bad"}},
    )
    unknown_stage = silicon_oxide_host(
        properties={
            "supercell_asset": {"matrix": _DOUBLE_A, "owner_workflow_stage": "not_a_stage"}
        },
    )

    assert supercell_assets.supercell_asset(structure) is None
    assert supercell_assets.supercell_asset(unknown_stage) is None
    assert supercell_assets.supercell_asset(silicon_oxide_host()) is None


def test_list_assets_needs_a_host_and_skips_other_hosts(tmp_path: Path) -> None:
    document, host = _document_with_host(tmp_path)
    asset = supercell_assets.create_workflow_supercell_asset(
        document, workflow_stage=_STAGE, host_structure_id=host.id, matrix=_DOUBLE_A
    )

    assert supercell_assets.list_workflow_supercell_assets(document, host_structure_id=None) == []
    assert (
        supercell_assets.list_workflow_supercell_assets(document, host_structure_id=uuid4()) == []
    )
    listed = supercell_assets.list_workflow_supercell_assets(document, host_structure_id=host.id)
    assert [item.structure_id for item in listed] == [asset.id]


def test_use_asset_from_another_stage_keeps_one_library_entry(tmp_path: Path) -> None:
    document, host = _document_with_host(tmp_path)
    original = supercell_assets.create_workflow_supercell_asset(
        document, workflow_stage=_STAGE, host_structure_id=host.id, matrix=_DOUBLE_A
    )

    selected = supercell_assets.use_workflow_supercell_asset(
        document, workflow_stage=WorkflowStage.UEP, asset_structure_id=original.id
    )
    resolution = supercell_assets.resolve_workflow_structure(document, WorkflowStage.UEP)

    assert selected is original
    assert resolution.structure is original
    assert resolution.source_workflow_stage == _STAGE
    assert [
        asset.structure_id
        for asset in supercell_assets.list_workflow_supercell_assets(
            document, host_structure_id=host.id
        )
    ] == [original.id]


def test_create_asset_reuses_a_matching_asset_from_another_stage(tmp_path: Path) -> None:
    document, host = _document_with_host(tmp_path)
    original = supercell_assets.create_workflow_supercell_asset(
        document, workflow_stage=None, host_structure_id=host.id, matrix=_DOUBLE_A
    )

    again = supercell_assets.create_workflow_supercell_asset(
        document, workflow_stage=WorkflowStage.UEP, host_structure_id=host.id, matrix=_DOUBLE_A
    )

    assert again is original


def test_asset_saved_with_no_workflow_has_no_owner_and_can_be_selected(tmp_path: Path) -> None:
    document, host = _document_with_host(tmp_path)

    saved = supercell_assets.create_workflow_supercell_asset(
        document, workflow_stage=None, host_structure_id=host.id, matrix=_DOUBLE_A
    )
    supercell_assets.use_workflow_supercell_asset(
        document, workflow_stage=_STAGE, asset_structure_id=saved.id
    )
    resolution = supercell_assets.resolve_workflow_structure(document, _STAGE)

    assert saved.label == "2x1x1 supercell"
    assert saved.properties["supercell_asset"]["owner_workflow_stage"] is None
    assert resolution.structure is saved
    assert resolution.selected_asset is not None
    assert resolution.selected_asset.owner_workflow_stage is None
    assert resolution.source_workflow_stage is None


def test_asset_without_an_owner_survives_a_matrix_update_and_a_spin_repair(tmp_path: Path) -> None:
    document, host = _document_with_host(tmp_path)
    saved = supercell_assets.create_workflow_supercell_asset(
        document, workflow_stage=None, host_structure_id=host.id, matrix=_DOUBLE_A
    )
    double_b = [[1, 0, 0], [0, 2, 0], [0, 0, 1]]

    supercell_assets.update_workflow_supercell_asset_matrix(
        document, asset_structure_id=saved.id, matrix=double_b
    )
    host.properties["atomic_spins"] = [1.0] * len(host.species)
    assert supercell_assets.repair_supercell_asset_if_needed(document, structure_id=saved.id)

    asset = supercell_assets.supercell_asset(saved)
    assert asset is not None
    assert asset.owner_workflow_stage is None
    assert asset.matrix == double_b


def test_legacy_clone_keeps_resolving_to_its_source_workflow(tmp_path: Path) -> None:
    document, host = _document_with_host(tmp_path)
    source = supercell_assets.create_workflow_supercell_asset(
        document, workflow_stage=_STAGE, host_structure_id=host.id, matrix=_DOUBLE_A
    )
    clone = supercell_assets.create_workflow_supercell_asset(
        document,
        workflow_stage=WorkflowStage.UEP,
        host_structure_id=host.id,
        matrix=_DOUBLE_A,
        label="uep 2x1x1",
        source_asset_structure_id=source.id,
        reuse_existing=False,
    )

    selected = supercell_assets.use_workflow_supercell_asset(
        document, workflow_stage=WorkflowStage.UEP, asset_structure_id=clone.id
    )
    resolution = supercell_assets.resolve_workflow_structure(document, WorkflowStage.UEP)

    assert selected is clone
    assert resolution.source_workflow_stage == _STAGE


def test_assets_are_listed_by_label_whichever_stage_saved_them(tmp_path: Path) -> None:
    document, host = _document_with_host(tmp_path)
    for label, stage, matrix in (
        ("Zinc", WorkflowStage.CONVERGENCE_CUTOFF, _DOUBLE_A),
        ("Alpha", WorkflowStage.UEP, [[1, 0, 0], [0, 2, 0], [0, 0, 1]]),
        ("beta", None, [[1, 0, 0], [0, 1, 0], [0, 0, 2]]),
    ):
        supercell_assets.create_workflow_supercell_asset(
            document, workflow_stage=stage, host_structure_id=host.id, matrix=matrix, label=label
        )

    assets = supercell_assets.list_workflow_supercell_assets(document, host_structure_id=host.id)

    assert [asset.label for asset in assets] == ["Alpha", "beta", "Zinc"]


def _dated_asset(document, host, matrix, day: int) -> Structure:
    structure = supercell_assets.create_workflow_supercell_asset(
        document,
        workflow_stage=None,
        host_structure_id=host.id,
        matrix=matrix,
        reuse_existing=False,
    )
    structure.properties["supercell_asset"]["saved_at"] = datetime(
        2026, 1, day, tzinfo=UTC
    ).isoformat()
    return structure


def test_latest_asset_is_the_newest_and_can_be_narrowed_to_a_matrix(tmp_path: Path) -> None:
    document, host = _document_with_host(tmp_path)
    double_b = [[1, 0, 0], [0, 2, 0], [0, 0, 1]]
    newest_a = _dated_asset(document, host, _DOUBLE_A, day=3)
    _dated_asset(document, host, _DOUBLE_A, day=1)
    newest_b = _dated_asset(document, host, double_b, day=2)

    latest = supercell_assets.latest_workflow_supercell_asset(document, host_structure_id=host.id)
    of_b = supercell_assets.latest_workflow_supercell_asset(
        document, host_structure_id=host.id, matrix=double_b
    )
    of_a = supercell_assets.latest_workflow_supercell_asset(
        document, host_structure_id=host.id, matrix=_DOUBLE_A
    )

    assert latest is not None and latest.structure_id == newest_a.id
    assert of_b is not None and of_b.structure_id == newest_b.id
    assert of_a is not None and of_a.structure_id == newest_a.id
    assert (
        supercell_assets.latest_workflow_supercell_asset(
            document, host_structure_id=host.id, matrix=[[5, 0, 0], [0, 5, 0], [0, 0, 5]]
        )
        is None
    )
    assert (
        supercell_assets.latest_workflow_supercell_asset(document, host_structure_id=None) is None
    )


def test_latest_asset_prefers_any_recorded_save_time_over_none(tmp_path: Path) -> None:
    document, host = _document_with_host(tmp_path)
    dated = _dated_asset(document, host, _DOUBLE_A, day=1)
    undated = _dated_asset(document, host, [[1, 0, 0], [0, 2, 0], [0, 0, 1]], day=2)
    del undated.properties["supercell_asset"]["saved_at"]
    garbled = _dated_asset(document, host, [[1, 0, 0], [0, 1, 0], [0, 0, 2]], day=3)
    garbled.properties["supercell_asset"]["saved_at"] = "not a date"

    latest = supercell_assets.latest_workflow_supercell_asset(document, host_structure_id=host.id)

    assert latest is not None and latest.structure_id == dated.id


def test_latest_asset_ignores_a_save_time_without_a_timezone(tmp_path: Path) -> None:
    document, host = _document_with_host(tmp_path)
    dated = _dated_asset(document, host, _DOUBLE_A, day=1)
    naive = _dated_asset(document, host, [[1, 0, 0], [0, 2, 0], [0, 0, 1]], day=2)
    naive.properties["supercell_asset"]["saved_at"] = "2026-06-01T12:00:00"

    latest = supercell_assets.latest_workflow_supercell_asset(document, host_structure_id=host.id)

    assert latest is not None and latest.structure_id == dated.id


def test_copy_of_a_cell_without_an_owner_keeps_its_own_source_workflow(tmp_path: Path) -> None:
    document, host = _document_with_host(tmp_path)
    source = supercell_assets.create_workflow_supercell_asset(
        document, workflow_stage=None, host_structure_id=host.id, matrix=_DOUBLE_A
    )
    copy = supercell_assets.create_workflow_supercell_asset(
        document,
        workflow_stage=_STAGE,
        host_structure_id=host.id,
        matrix=[[3, 0, 0], [0, 1, 0], [0, 0, 1]],
        source_asset_structure_id=source.id,
        reuse_existing=False,
    )
    supercell_assets.use_workflow_supercell_asset(
        document, workflow_stage=_STAGE, asset_structure_id=copy.id
    )

    resolution = supercell_assets.resolve_workflow_structure(document, _STAGE)

    assert resolution.source_workflow_stage == _STAGE


def test_saving_an_asset_again_makes_it_the_latest(tmp_path: Path, monkeypatch) -> None:
    document, host = _document_with_host(tmp_path)
    now = datetime(2026, 1, 1, tzinfo=UTC)
    monkeypatch.setattr("mufinder.domain.models.utc_now", lambda: now)

    def create(label):
        return supercell_assets.create_workflow_supercell_asset(
            document,
            workflow_stage=None,
            host_structure_id=host.id,
            matrix=_DOUBLE_A,
            label=label,
            reuse_existing=False,
        )

    def latest(matrix=None):
        return supercell_assets.latest_workflow_supercell_asset(
            document, host_structure_id=host.id, matrix=matrix
        )

    first = create("Alpha")
    assert latest().saved_at == now
    second = create("Beta")
    assert latest().structure_id == latest(_DOUBLE_A).structure_id == second.id
    before = latest().saved_at
    supercell_assets.update_workflow_supercell_asset_matrix(
        document, asset_structure_id=second.id, matrix=[[1, 0, 0], [0, 3, 0], [0, 0, 1]]
    )
    assert latest().structure_id == second.id
    assert latest().saved_at > before
    assert latest(_DOUBLE_A).structure_id == first.id
    supercell_assets.rename_workflow_supercell_asset(
        document, asset_structure_id=first.id, label="Renamed"
    )
    assert latest().structure_id == first.id

    # Existing ties still resolve in label order.
    for cell in (first, second):
        cell.properties["supercell_asset"]["saved_at"] = now.isoformat()
    assert latest().structure_id == second.id


def test_spin_repair_keeps_the_asset_metadata(tmp_path: Path) -> None:
    document, host = _document_with_host(tmp_path)
    saved = _dated_asset(document, host, _DOUBLE_A, day=1)
    before = dict(saved.properties["supercell_asset"])
    host.properties["atomic_spins"] = [1.0] * len(host.species)

    assert supercell_assets.repair_supercell_asset_if_needed(document, structure_id=saved.id)

    assert saved.properties["supercell_asset"] == before


def test_workflows_selecting_an_asset_are_listed_in_workflow_order(tmp_path: Path) -> None:
    document, host = _document_with_host(tmp_path)
    shared = supercell_assets.create_workflow_supercell_asset(
        document, workflow_stage=None, host_structure_id=host.id, matrix=_DOUBLE_A
    )
    other = supercell_assets.create_workflow_supercell_asset(
        document,
        workflow_stage=None,
        host_structure_id=host.id,
        matrix=[[1, 0, 0], [0, 2, 0], [0, 0, 1]],
    )
    for stage in (WorkflowStage.CONVERGENCE_KPOINT, _STAGE):
        supercell_assets.use_workflow_supercell_asset(
            document, workflow_stage=stage, asset_structure_id=shared.id
        )
    supercell_assets.use_workflow_supercell_asset(
        document, workflow_stage=WorkflowStage.UEP, asset_structure_id=other.id
    )

    assert supercell_assets.workflows_selecting_supercell_asset(
        document, asset_structure_id=shared.id
    ) == [_STAGE, WorkflowStage.CONVERGENCE_KPOINT]


def test_workflows_with_jobs_using_an_asset_are_listed_once_in_workflow_order(
    tmp_path: Path,
) -> None:
    document, host = _document_with_host(tmp_path)
    cell = supercell_assets.create_workflow_supercell_asset(
        document, workflow_stage=None, host_structure_id=host.id, matrix=_DOUBLE_A
    )
    assert (
        supercell_assets.workflows_with_jobs_using_supercell_asset(
            document, asset_structure_id=cell.id
        )
        == []
    )
    for stage in (WorkflowStage.UEP, _STAGE, WorkflowStage.UEP):
        definition = CalculationDefinition(
            workflow_stage=stage, calc_type="castep_test", input_structure_ids=[cell.id]
        )
        document.calculations[definition.id] = definition
    unrelated = CalculationDefinition(
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        calc_type="castep_test",
        input_structure_ids=[host.id],
    )
    document.calculations[unrelated.id] = unrelated

    assert supercell_assets.workflows_with_jobs_using_supercell_asset(
        document, asset_structure_id=cell.id
    ) == [_STAGE, WorkflowStage.UEP]
    assert supercell_assets.supercell_asset_is_frozen(document, asset_structure_id=cell.id)


def test_distinct_label_adds_copy_only_when_the_name_is_taken(tmp_path: Path) -> None:
    document, host = _document_with_host(tmp_path)
    supercell_assets.create_workflow_supercell_asset(
        document, workflow_stage=None, host_structure_id=host.id, matrix=_DOUBLE_A, label="Cell"
    )

    def distinct(label: str) -> str:
        return supercell_assets.distinct_supercell_asset_label(
            document, host_structure_id=host.id, label=label
        )

    assert distinct("Other") == "Other"
    assert distinct("cell") == "cell copy"
    assert distinct("Cell") == "Cell copy"
    supercell_assets.create_workflow_supercell_asset(
        document,
        workflow_stage=None,
        host_structure_id=host.id,
        matrix=[[1, 0, 0], [0, 2, 0], [0, 0, 1]],
        label="Cell copy",
    )
    assert distinct("Cell") == "Cell copy 2"
    assert distinct("Cell copy") == "Cell copy 2"


def test_a_selection_of_another_hosts_cell_does_not_count_as_selecting_it(tmp_path: Path) -> None:
    document, host = _document_with_host(tmp_path)
    cell = supercell_assets.create_workflow_supercell_asset(
        document, workflow_stage=None, host_structure_id=host.id, matrix=_DOUBLE_A
    )
    supercell_assets.use_workflow_supercell_asset(
        document, workflow_stage=_STAGE, asset_structure_id=cell.id
    )
    other_host = silicon_oxide_host()
    document.structures[other_host.id] = other_host
    document.project.host_structure_id = other_host.id

    assert (
        supercell_assets.workflows_selecting_supercell_asset(document, asset_structure_id=cell.id)
        == []
    )


def test_editor_seed_is_the_identity_for_a_new_project(tmp_path: Path) -> None:
    document, _host = _document_with_host(tmp_path)

    assert supercell_assets.supercell_editor_seed_matrix(document) == [
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
    ]


def test_editor_seed_reads_the_legacy_project_matrix_without_a_saved_cell(tmp_path: Path) -> None:
    document, _host = _document_with_host(tmp_path)
    document.project.supercell_matrix = [[3, 0, 0], [0, 3, 0], [0, 0, 1]]

    assert supercell_assets.supercell_editor_seed_matrix(document) == [
        [3, 0, 0],
        [0, 3, 0],
        [0, 0, 1],
    ]


def test_editor_seed_prefers_the_newest_saved_cell_over_the_legacy_matrix(tmp_path: Path) -> None:
    document, host = _document_with_host(tmp_path)
    document.project.supercell_matrix = [[3, 0, 0], [0, 3, 0], [0, 0, 1]]
    _dated_asset(document, host, _DOUBLE_A, day=2)
    _dated_asset(document, host, [[1, 0, 0], [0, 2, 0], [0, 0, 1]], day=1)

    assert supercell_assets.supercell_editor_seed_matrix(document) == _DOUBLE_A


def test_editor_seed_ignores_a_malformed_legacy_matrix(tmp_path: Path) -> None:
    document, _host = _document_with_host(tmp_path)
    document.project.supercell_matrix = [[1, 0], [0, 1]]

    assert supercell_assets.supercell_editor_seed_matrix(document) == [
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
    ]


def test_frozen_asset_cannot_be_regenerated_or_deleted(tmp_path: Path) -> None:
    document, host = _document_with_host(tmp_path)
    asset = supercell_assets.create_workflow_supercell_asset(
        document, workflow_stage=_STAGE, host_structure_id=host.id, matrix=_DOUBLE_A
    )
    definition = CalculationDefinition(
        workflow_stage=_STAGE, calc_type="castep_cutoff", input_structure_ids=[asset.id]
    )
    document.calculations[definition.id] = definition

    assert supercell_assets.supercell_asset_is_frozen(document, asset_structure_id=asset.id)
    assert supercell_assets.supercell_asset_references(document, asset_structure_id=asset.id) == [
        "convergence_cutoff calculation 'castep_cutoff'"
    ]
    with pytest.raises(ValueError, match="save a new copy"):
        supercell_assets.update_workflow_supercell_asset_matrix(
            document, asset_structure_id=asset.id, matrix=[[3, 0, 0], [0, 1, 0], [0, 0, 1]]
        )
    with pytest.raises(ValueError, match="cannot be deleted"):
        supercell_assets.delete_workflow_supercell_asset(document, asset_structure_id=asset.id)


def test_delete_asset_resets_selections_that_pointed_at_it(tmp_path: Path) -> None:
    document, host = _document_with_host(tmp_path)
    asset = supercell_assets.create_workflow_supercell_asset(
        document, workflow_stage=_STAGE, host_structure_id=host.id, matrix=_DOUBLE_A
    )
    supercell_assets.use_workflow_supercell_asset(
        document, workflow_stage=_STAGE, asset_structure_id=asset.id
    )

    supercell_assets.delete_workflow_supercell_asset(document, asset_structure_id=asset.id)

    assert asset.id not in document.structures
    assert (
        supercell_assets.get_workflow_supercell_selection(document, _STAGE)
        == WorkflowSupercellSelection()
    )


def test_structure_atomic_spins_prefers_moments_over_stale_zero_spins() -> None:
    stale = host_structure(
        species=("Fe",),
        positions=((0.0, 0.0, 0.0),),
        properties={
            "atomic_spins": [0.0],
            "magnetic_structure": {"moments": [{"vector": [0.0, 0.0, 1.75]}]},
        },
    )

    assert supercell_assets.structure_atomic_spins(stale) == pytest.approx([1.75])


def test_structure_atomic_spins_ignores_malformed_asset_metadata() -> None:
    structure = host_structure(
        species=("Fe",),
        positions=((0.0, 0.0, 0.0),),
        properties={
            "atomic_spins": [0.0],
            "magnetic_structure": {"moments": [{"vector": [0.0, 0.0, 1.75]}]},
            "supercell_asset": {"matrix": "not a matrix"},
        },
    )

    assert supercell_assets.supercell_asset(structure) is None
    assert supercell_assets.structure_atomic_spins(structure) == pytest.approx([1.75])


def test_structure_atomic_spins_keeps_a_valid_assets_stored_spins() -> None:
    structure = host_structure(
        species=("Fe",),
        positions=((0.0, 0.0, 0.0),),
        properties={
            "atomic_spins": [0.0],
            "magnetic_structure": {"moments": [{"vector": [0.0, 0.0, 1.75]}]},
            "supercell_asset": {
                "matrix": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                "owner_workflow_stage": _STAGE.value,
            },
        },
    )

    assert supercell_assets.supercell_asset(structure) is not None
    assert supercell_assets.structure_atomic_spins(structure) == pytest.approx([0.0])


# --- Row-based workflows (Pristine Relaxation, UEP, Muon Relaxations) ---------------------


@pytest.mark.parametrize(
    ("stage", "calc_type"),
    [
        (WorkflowStage.PRISTINE_RELAXATION, "castep_pristine_relaxation"),
        (WorkflowStage.UEP, "castep_uep_source"),
        (WorkflowStage.MUON_RELAXATION, "castep_muon_relaxation_set"),
    ],
)
def test_row_workflow_definition_freezes_and_unfreezes_matching_asset(
    tmp_path: Path, stage: WorkflowStage, calc_type: str
) -> None:
    document, host = _document_with_host(tmp_path)
    asset = supercell_assets.create_workflow_supercell_asset(
        document, workflow_stage=None, host_structure_id=host.id, matrix=_DOUBLE_A
    )
    other_matrix = [[1, 0, 0], [0, 2, 0], [0, 0, 1]]
    other_asset = supercell_assets.create_workflow_supercell_asset(
        document, workflow_stage=None, host_structure_id=host.id, matrix=other_matrix
    )
    definition = CalculationDefinition(
        workflow_stage=stage,
        calc_type=calc_type,
        input_structure_ids=[host.id],
        parameters={
            "configuration": {
                "rows": [
                    {"label": "row_a", "supercell_matrix": _DOUBLE_A},
                    {"label": "row_unit", "supercell_matrix": None},
                ]
            }
        },
    )
    document.calculations[definition.id] = definition

    assert supercell_assets.workflows_with_jobs_using_supercell_asset(
        document, asset_structure_id=asset.id
    ) == [stage]
    assert supercell_assets.supercell_asset_is_frozen(document, asset_structure_id=asset.id)
    assert supercell_assets.supercell_asset_references(document, asset_structure_id=asset.id) == [
        f"{stage.value} calculation '{calc_type}'"
    ]
    assert not supercell_assets.supercell_asset_is_frozen(
        document, asset_structure_id=other_asset.id
    )
    with pytest.raises(ValueError, match="save a new copy"):
        supercell_assets.update_workflow_supercell_asset_matrix(
            document, asset_structure_id=asset.id, matrix=[[3, 0, 0], [0, 1, 0], [0, 0, 1]]
        )
    with pytest.raises(ValueError, match="cannot be deleted"):
        supercell_assets.delete_workflow_supercell_asset(document, asset_structure_id=asset.id)

    # Removing every row using that matrix unfreezes the asset.
    definition.parameters["configuration"]["rows"] = [
        {"label": "row_unit", "supercell_matrix": None}
    ]
    assert (
        supercell_assets.workflows_with_jobs_using_supercell_asset(
            document, asset_structure_id=asset.id
        )
        == []
    )
    assert not supercell_assets.supercell_asset_is_frozen(document, asset_structure_id=asset.id)


def test_row_workflow_definition_for_another_source_structure_does_not_freeze_host_asset(
    tmp_path: Path,
) -> None:
    document, host = _document_with_host(tmp_path)
    relaxed = silicon_oxide_host(
        label="Relaxed", origin="pristine_relaxation", parent_structure_id=host.id
    )
    document.structures[relaxed.id] = relaxed
    host_asset = supercell_assets.create_workflow_supercell_asset(
        document, workflow_stage=None, host_structure_id=host.id, matrix=_DOUBLE_A
    )
    relaxed_asset = supercell_assets.create_workflow_supercell_asset(
        document, workflow_stage=None, host_structure_id=relaxed.id, matrix=_DOUBLE_A
    )
    definition = CalculationDefinition(
        workflow_stage=WorkflowStage.UEP,
        calc_type="castep_uep_source",
        input_structure_ids=[relaxed.id],
        parameters={"configuration": {"rows": [{"label": "uep_1", "supercell_matrix": _DOUBLE_A}]}},
    )
    document.calculations[definition.id] = definition

    assert not supercell_assets.supercell_asset_is_frozen(
        document, asset_structure_id=host_asset.id
    )
    assert supercell_assets.supercell_asset_is_frozen(document, asset_structure_id=relaxed_asset.id)


def test_workflows_selecting_asset_includes_row_forms_and_respects_source_structures(
    tmp_path: Path,
) -> None:
    from tests.support.structures import attach_pristine_relaxation_result

    document, host = _document_with_host(tmp_path)
    relaxed = silicon_oxide_host(
        label="Relaxed", origin="pristine_relaxation", parent_structure_id=host.id
    )
    document.structures[relaxed.id] = relaxed
    attach_pristine_relaxation_result(document, relaxed)
    host_asset = supercell_assets.create_workflow_supercell_asset(
        document, workflow_stage=None, host_structure_id=host.id, matrix=_DOUBLE_A
    )
    relaxed_asset = supercell_assets.create_workflow_supercell_asset(
        document, workflow_stage=None, host_structure_id=relaxed.id, matrix=_DOUBLE_A
    )

    supercell_assets.use_workflow_supercell_asset(
        document, workflow_stage=WorkflowStage.CONVERGENCE_CUTOFF, asset_structure_id=host_asset.id
    )
    document.ui_state["pristine_relaxation_form"] = {
        "rows": [{"label": "relax_1", "supercell_matrix": _DOUBLE_A}]
    }
    document.ui_state["uep_form"] = {
        "rows": [{"label": "uep_1", "supercell_matrix": _DOUBLE_A}],
        "selected_source_structure_id": str(host.id),
    }
    document.ui_state["muon_relaxation_form"] = {
        "rows": [{"label": "Site 1", "supercell_matrix": _DOUBLE_A}]
    }

    assert supercell_assets.workflows_selecting_supercell_asset(
        document, asset_structure_id=host_asset.id
    ) == [
        WorkflowStage.CONVERGENCE_CUTOFF,
        WorkflowStage.PRISTINE_RELAXATION,
        WorkflowStage.UEP,
        WorkflowStage.MUON_RELAXATION,
    ]
    refs = supercell_assets.supercell_asset_references(document, asset_structure_id=host_asset.id)
    assert refs == [
        "convergence_cutoff active selection",
        "pristine_relaxation active selection",
        "uep active selection",
        "muon_relaxation active selection",
    ]

    # Switching UEP's source to the relaxed structure moves UEP's match to relaxed_asset.
    document.ui_state["uep_form"]["selected_source_structure_id"] = str(relaxed.id)
    assert supercell_assets.workflows_selecting_supercell_asset(
        document, asset_structure_id=host_asset.id
    ) == [
        WorkflowStage.CONVERGENCE_CUTOFF,
        WorkflowStage.PRISTINE_RELAXATION,
        WorkflowStage.MUON_RELAXATION,
    ]
    assert supercell_assets.workflows_selecting_supercell_asset(
        document, asset_structure_id=relaxed_asset.id
    ) == [WorkflowStage.UEP]

    # Promoting the relaxed structure keeps Pristine Relaxation anchored to the unrelaxed host,
    # while UEP and Muon Relaxations follow the promoted host.
    document.project.host_structure_id = relaxed.id
    assert supercell_assets.workflows_selecting_supercell_asset(
        document, asset_structure_id=host_asset.id
    ) == [WorkflowStage.PRISTINE_RELAXATION]
    assert supercell_assets.workflows_selecting_supercell_asset(
        document, asset_structure_id=relaxed_asset.id
    ) == [
        WorkflowStage.UEP,
        WorkflowStage.MUON_RELAXATION,
    ]


def test_update_unfrozen_asset_propagates_to_matching_row_forms(tmp_path: Path) -> None:
    document, host = _document_with_host(tmp_path)
    other_matrix = [[1, 0, 0], [0, 2, 0], [0, 0, 1]]
    new_matrix = [[3, 0, 0], [0, 1, 0], [0, 0, 1]]
    asset = supercell_assets.create_workflow_supercell_asset(
        document, workflow_stage=None, host_structure_id=host.id, matrix=_DOUBLE_A
    )
    document.ui_state["pristine_relaxation_form"] = {
        "rows": [
            {"label": "r1", "supercell_matrix": [list(row) for row in _DOUBLE_A]},
            {"label": "r2", "supercell_matrix": [list(row) for row in other_matrix]},
        ]
    }
    document.ui_state["uep_form"] = {
        "rows": [{"label": "u1", "supercell_matrix": [list(row) for row in _DOUBLE_A]}],
        "selected_source_structure_id": str(host.id),
    }
    document.ui_state["muon_relaxation_form"] = {
        "rows": [
            {"label": "m1", "supercell_matrix": [list(row) for row in _DOUBLE_A]},
            {
                "label": "imported_m",
                "supercell_matrix": [list(row) for row in _DOUBLE_A],
                "imported": True,
            },
        ]
    }

    supercell_assets.update_workflow_supercell_asset_matrix(
        document, asset_structure_id=asset.id, matrix=new_matrix
    )

    assert (
        document.ui_state["pristine_relaxation_form"]["rows"][0]["supercell_matrix"] == new_matrix
    )
    assert (
        document.ui_state["pristine_relaxation_form"]["rows"][1]["supercell_matrix"] == other_matrix
    )
    assert document.ui_state["uep_form"]["rows"][0]["supercell_matrix"] == new_matrix
    assert document.ui_state["muon_relaxation_form"]["rows"][0]["supercell_matrix"] == new_matrix
    assert document.ui_state["muon_relaxation_form"]["rows"][1]["supercell_matrix"] == _DOUBLE_A


def test_delete_unfrozen_asset_clears_matching_row_forms_to_unit_cell(tmp_path: Path) -> None:
    document, host = _document_with_host(tmp_path)
    other_matrix = [[1, 0, 0], [0, 2, 0], [0, 0, 1]]
    asset = supercell_assets.create_workflow_supercell_asset(
        document, workflow_stage=None, host_structure_id=host.id, matrix=_DOUBLE_A
    )
    document.ui_state["pristine_relaxation_form"] = {
        "rows": [
            {"label": "r1", "supercell_matrix": [list(row) for row in _DOUBLE_A]},
            {"label": "r2", "supercell_matrix": [list(row) for row in other_matrix]},
        ]
    }
    document.ui_state["uep_form"] = {
        "rows": [{"label": "u1", "supercell_matrix": [list(row) for row in _DOUBLE_A]}],
    }
    document.ui_state["muon_relaxation_form"] = {
        "rows": [{"label": "m1", "supercell_matrix": [list(row) for row in _DOUBLE_A]}]
    }

    supercell_assets.delete_workflow_supercell_asset(document, asset_structure_id=asset.id)

    assert document.ui_state["pristine_relaxation_form"]["rows"][0]["supercell_matrix"] is None
    assert (
        document.ui_state["pristine_relaxation_form"]["rows"][1]["supercell_matrix"] == other_matrix
    )
    assert document.ui_state["uep_form"]["rows"][0]["supercell_matrix"] is None
    assert document.ui_state["muon_relaxation_form"]["rows"][0]["supercell_matrix"] is None


def test_update_or_delete_keeps_row_forms_when_another_saved_asset_retains_matrix(
    tmp_path: Path,
) -> None:
    document, host = _document_with_host(tmp_path)
    first = supercell_assets.create_workflow_supercell_asset(
        document,
        workflow_stage=None,
        host_structure_id=host.id,
        matrix=_DOUBLE_A,
        label="First",
        reuse_existing=False,
    )
    second = supercell_assets.create_workflow_supercell_asset(
        document,
        workflow_stage=None,
        host_structure_id=host.id,
        matrix=_DOUBLE_A,
        label="Second",
        reuse_existing=False,
    )
    document.ui_state["pristine_relaxation_form"] = {
        "rows": [{"label": "r1", "supercell_matrix": [list(row) for row in _DOUBLE_A]}]
    }

    supercell_assets.update_workflow_supercell_asset_matrix(
        document, asset_structure_id=first.id, matrix=[[3, 0, 0], [0, 1, 0], [0, 0, 1]]
    )
    assert document.ui_state["pristine_relaxation_form"]["rows"][0]["supercell_matrix"] == _DOUBLE_A

    # Deleting the last asset with _DOUBLE_A clears the row.
    supercell_assets.delete_workflow_supercell_asset(document, asset_structure_id=second.id)
    assert document.ui_state["pristine_relaxation_form"]["rows"][0]["supercell_matrix"] is None


def test_supercell_display_label_resolves_unit_saved_diagonal_and_general(tmp_path: Path) -> None:
    document, host = _document_with_host(tmp_path)
    other_host = silicon_oxide_host(label="Other")
    document.structures[other_host.id] = other_host
    supercell_assets.create_workflow_supercell_asset(
        document,
        workflow_stage=None,
        host_structure_id=host.id,
        matrix=[[2, 0, 0], [0, 2, 0], [0, 0, 2]],
        label="CoF2 2x2x2",
    )

    assert (
        supercell_assets.supercell_display_label(document, host_structure_id=host.id, matrix=None)
        == "Unit cell"
    )
    assert (
        supercell_assets.supercell_display_label(
            document, host_structure_id=host.id, matrix=((1, 0, 0), (0, 1, 0), (0, 0, 1))
        )
        == "Unit cell"
    )
    assert (
        supercell_assets.supercell_display_label(
            document, host_structure_id=host.id, matrix=((2, 0, 0), (0, 2, 0), (0, 0, 2))
        )
        == "CoF2 2x2x2"
    )
    assert (
        supercell_assets.supercell_display_label(
            document, host_structure_id=other_host.id, matrix=((2, 0, 0), (0, 2, 0), (0, 0, 2))
        )
        == "2×2×2"
    )
    assert (
        supercell_assets.supercell_display_label(
            None, host_structure_id=None, matrix=[[2, 0, 0], [0, 3, 0], [0, 0, 1]]
        )
        == "2×3×1"
    )
    assert (
        supercell_assets.supercell_display_label(
            document, host_structure_id=host.id, matrix=[[1, 1, 0], [0, 1, 0], [0, 0, 2]]
        )
        == "[1,1,0; 0,1,0; 0,0,2]"
    )
    assert (
        supercell_assets.supercell_display_label(
            document, host_structure_id=host.id, matrix=[[-2, 0, 0], [0, 2, 0], [0, 0, 1]]
        )
        == "[-2,0,0; 0,2,0; 0,0,1]"
    )


def test_supercell_display_label_matches_row_picker_rule_for_duplicate_matrices(
    tmp_path: Path,
) -> None:
    document, host = _document_with_host(tmp_path)
    # "Beta" is saved earlier than "Alpha", yet sorts last by label — matching SupercellColumn.
    beta = _dated_asset(document, host, _DOUBLE_A, day=1)
    beta.label = "Beta"
    alpha = _dated_asset(document, host, _DOUBLE_A, day=5)
    alpha.label = "Alpha"

    assert (
        supercell_assets.supercell_display_label(
            document, host_structure_id=host.id, matrix=_DOUBLE_A
        )
        == "Beta"
    )


def test_workflows_affected_by_change_handles_same_page_rows_imported_rows_and_siblings(
    tmp_path: Path,
) -> None:
    document, host = _document_with_host(tmp_path)
    asset = supercell_assets.create_workflow_supercell_asset(
        document, workflow_stage=None, host_structure_id=host.id, matrix=_DOUBLE_A, label="First"
    )
    document.ui_state["pristine_relaxation_form"] = {
        "rows": [{"label": "r1", "supercell_matrix": _DOUBLE_A}]
    }
    document.ui_state["muon_relaxation_form"] = {
        "rows": [{"label": "imp", "supercell_matrix": _DOUBLE_A, "imported": True}]
    }

    # Only the initiating row uses it (imported muon row is ignored): nothing else is affected.
    assert (
        supercell_assets.workflows_affected_by_supercell_asset_change(
            document,
            asset_structure_id=asset.id,
            exclude_stage=WorkflowStage.PRISTINE_RELAXATION,
            initiating_row_matrix=_DOUBLE_A,
        )
        == []
    )
    # Editing from a unit-cell row on the same page affects the other row on that page.
    assert supercell_assets.workflows_affected_by_supercell_asset_change(
        document,
        asset_structure_id=asset.id,
        exclude_stage=WorkflowStage.PRISTINE_RELAXATION,
        initiating_row_matrix=None,
    ) == [WorkflowStage.PRISTINE_RELAXATION]

    # A second row on the same page using _DOUBLE_A triggers a same-page warning.
    document.ui_state["pristine_relaxation_form"]["rows"].append(
        {"label": "r2", "supercell_matrix": _DOUBLE_A}
    )
    assert supercell_assets.workflows_affected_by_supercell_asset_change(
        document,
        asset_structure_id=asset.id,
        exclude_stage=WorkflowStage.PRISTINE_RELAXATION,
        initiating_row_matrix=_DOUBLE_A,
    ) == [WorkflowStage.PRISTINE_RELAXATION]

    # Adding a sibling asset with _DOUBLE_A suppresses row workflows while keeping sweep workflows.
    supercell_assets.create_workflow_supercell_asset(
        document,
        workflow_stage=None,
        host_structure_id=host.id,
        matrix=_DOUBLE_A,
        label="Second",
        reuse_existing=False,
    )
    supercell_assets.use_workflow_supercell_asset(
        document, workflow_stage=WorkflowStage.CONVERGENCE_CUTOFF, asset_structure_id=asset.id
    )
    assert supercell_assets.workflows_affected_by_supercell_asset_change(
        document, asset_structure_id=asset.id
    ) == [WorkflowStage.CONVERGENCE_CUTOFF]


def test_supercell_display_label_preserves_saved_identity_supercell_name(tmp_path: Path) -> None:
    document, host = _document_with_host(tmp_path)
    identity = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    assert (
        supercell_assets.supercell_display_label(
            document, host_structure_id=host.id, matrix=identity
        )
        == "Unit cell"
    )
    supercell_assets.create_workflow_supercell_asset(
        document,
        workflow_stage=None,
        host_structure_id=host.id,
        matrix=identity,
        label="Primitive 1x1x1",
    )

    assert (
        supercell_assets.supercell_display_label(document, host_structure_id=host.id, matrix=None)
        == "Unit cell"
    )
    assert (
        supercell_assets.supercell_display_label(
            document, host_structure_id=host.id, matrix=identity
        )
        == "Primitive 1x1x1"
    )


def test_staged_muon_row_matches_its_own_site_host_after_host_switch(tmp_path: Path) -> None:
    document, host_a = _document_with_host(tmp_path)
    host_b = silicon_oxide_host(label="Host B")
    document.structures[host_b.id] = host_b
    site_a = MuonSite(
        label="Site A",
        source_structure_id=host_a.id,
        initial_fractional_position=[0.1, 0.2, 0.3],
    )
    document.sites[site_a.id] = site_a
    two = [[2, 0, 0], [0, 2, 0], [0, 0, 2]]
    asset_a = supercell_assets.create_workflow_supercell_asset(
        document, workflow_stage=None, host_structure_id=host_a.id, matrix=two, label="A 2x2x2"
    )
    asset_b = supercell_assets.create_workflow_supercell_asset(
        document, workflow_stage=None, host_structure_id=host_b.id, matrix=two, label="B 2x2x2"
    )
    document.ui_state["muon_relaxation_form"] = {
        "rows": [
            {
                "site_id": str(site_a.id),
                "label": "Site A",
                "fractional_position": [0.1, 0.2, 0.3],
                "charge_state": "positive_muon",
                "supercell_matrix": [list(row) for row in two],
            }
        ]
    }
    document.project.host_structure_id = host_b.id

    assert supercell_assets.workflows_selecting_supercell_asset(
        document, asset_structure_id=asset_a.id
    ) == [WorkflowStage.MUON_RELAXATION]
    assert (
        supercell_assets.workflows_selecting_supercell_asset(
            document, asset_structure_id=asset_b.id
        )
        == []
    )
    assert (
        supercell_assets.supercell_asset_references(document, asset_structure_id=asset_b.id) == []
    )
    assert (
        supercell_assets.workflows_affected_by_supercell_asset_change(
            document, asset_structure_id=asset_b.id
        )
        == []
    )

    supercell_assets.update_workflow_supercell_asset_matrix(
        document, asset_structure_id=asset_b.id, matrix=[[3, 0, 0], [0, 2, 0], [0, 0, 2]]
    )
    assert document.ui_state["muon_relaxation_form"]["rows"][0]["supercell_matrix"] == two

    supercell_assets.delete_workflow_supercell_asset(document, asset_structure_id=asset_b.id)
    assert document.ui_state["muon_relaxation_form"]["rows"][0]["supercell_matrix"] == two


def test_pristine_supercell_lock_scopes_to_displayed_host_and_keeps_promoted_host_locked(
    tmp_path: Path,
) -> None:
    document, host_a = _document_with_host(tmp_path)
    host_b = silicon_oxide_host(label="Host B")
    relaxed_a = silicon_oxide_host(
        label="Relaxed A", origin="pristine_relaxation", parent_structure_id=host_a.id
    )
    document.structures[host_b.id] = host_b
    document.structures[relaxed_a.id] = relaxed_a
    two = [[2, 0, 0], [0, 2, 0], [0, 0, 2]]
    asset_a = supercell_assets.create_workflow_supercell_asset(
        document, workflow_stage=None, host_structure_id=host_a.id, matrix=two, label="A 2x2x2"
    )
    asset_b = supercell_assets.create_workflow_supercell_asset(
        document, workflow_stage=None, host_structure_id=host_b.id, matrix=two, label="B 2x2x2"
    )
    completed_job = Job(
        label="pristine_relax_relax_1",
        workflow_stage=WorkflowStage.PRISTINE_RELAXATION,
        calc_type="castep_pristine_relaxation",
        status=JobStatus.COMPLETED,
    )
    document.jobs[completed_job.id] = completed_job
    definition_a = CalculationDefinition(
        workflow_stage=WorkflowStage.PRISTINE_RELAXATION,
        calc_type="castep_pristine_relaxation",
        input_structure_ids=[host_a.id],
        parameters={
            "configuration": {
                "rows": [{"label": "relax_1", "supercell_matrix": [list(row) for row in two]}]
            },
            "job_ids_by_label": {"relax_1": str(completed_job.id)},
        },
    )
    document.calculations[definition_a.id] = definition_a
    document.ui_state["active_pristine_relaxation_definition_id"] = str(definition_a.id)
    document.ui_state["pristine_relaxation_form"] = {
        "rows": [{"label": "relax_1", "supercell_matrix": [list(row) for row in two]}]
    }

    # Promoting relaxed_a keeps Pristine Relaxation anchored to host_a and locked on definition_a.
    document.project.host_structure_id = relaxed_a.id
    assert supercell_assets.workflows_selecting_supercell_asset(
        document, asset_structure_id=asset_a.id
    ) == [WorkflowStage.PRISTINE_RELAXATION]
    assert (
        supercell_assets.workflows_affected_by_supercell_asset_change(
            document, asset_structure_id=asset_a.id
        )
        == []
    )

    # Switching to a separate imported host (host_b) with no pristine definition unlocks the row
    # against host_b's asset instead of falsely locking it under host_a's pinned definition.
    document.project.host_structure_id = host_b.id
    assert supercell_assets.workflows_selecting_supercell_asset(
        document, asset_structure_id=asset_b.id
    ) == [WorkflowStage.PRISTINE_RELAXATION]
    assert supercell_assets.workflows_affected_by_supercell_asset_change(
        document, asset_structure_id=asset_b.id
    ) == [WorkflowStage.PRISTINE_RELAXATION]

    new_matrix = [[3, 0, 0], [0, 2, 0], [0, 0, 2]]
    supercell_assets.update_workflow_supercell_asset_matrix(
        document, asset_structure_id=asset_b.id, matrix=new_matrix
    )
    assert (
        document.ui_state["pristine_relaxation_form"]["rows"][0]["supercell_matrix"] == new_matrix
    )
    assert definition_a.parameters["configuration"]["rows"][0]["supercell_matrix"] == two

    supercell_assets.delete_workflow_supercell_asset(document, asset_structure_id=asset_b.id)
    assert document.ui_state["pristine_relaxation_form"]["rows"][0]["supercell_matrix"] is None
