"""Tests for structural-relaxation workflow expansion and constraint builders."""

from __future__ import annotations

import numpy as np
import pytest

from mufinder.castep_io import (
    AtomicPosition,
    BlockSection,
    CastepValidationError,
    KeywordAssignment,
    PositionBlock,
    parse_cell_text,
    write_cell,
    write_param,
)
from mufinder.domain.enums import WorkflowStage
from mufinder.domain.models import Structure
from mufinder.workflow._common import constrained_muon_relaxation_constraints_block
from mufinder.workflow.bridge import structure_to_spec
from mufinder.workflow.relaxation import RelaxationJobConfig, expand_relaxation_jobs
from mufinder.workflow.types import CellTemplate, InputTemplate, ParamTemplate


def _base_structure_spec():
    structure = Structure(
        label="Si",
        lattice_vectors=[[5.43, 0.0, 0.0], [0.0, 5.43, 0.0], [0.0, 0.0, 5.43]],
        species=["Si", "Si"],
        fractional_positions=[[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
    )
    return structure_to_spec(structure)


def test_expand_relaxation_jobs_sets_geometry_task_and_row_controls() -> None:
    jobs = expand_relaxation_jobs(
        jobs=(
            RelaxationJobConfig(
                label="row1",
                structure=_base_structure_spec(),
                fix_all_cell=False,
                kpoint_grid=(2, 2, 2),
            ),
        ),
        name_prefix="pristine",
    )

    assert len(jobs) == 1
    job = jobs[0]
    assert job.name == "pristine_row1"
    assert job.workflow_stage == WorkflowStage.PRISTINE_RELAXATION
    assert job.provenance["workflow"] == "pristine_relaxation"

    task_values = [keyword.value for keyword in job.param_file.keywords if keyword.name == "task"]
    assert task_values == ["GEOMETRYOPTIMIZATION"]
    param_values = {keyword.name: keyword.value for keyword in job.param_file.keywords}
    assert param_values["continuation"] == "DEFAULT"
    assert "CONTINUATION : DEFAULT" in write_param(job.param_file)

    scalar_map = {keyword.name: keyword.value for keyword in job.cell_file.scalars}
    assert scalar_map["fix_all_cell"] is False
    assert "fix_com" not in scalar_map
    assert "FIX_ALL_CELL : FALSE" in write_cell(job.cell_file)
    assert "FIX_COM" not in write_cell(job.cell_file)
    assert "IONIC_CONSTRAINTS" not in write_cell(job.cell_file)
    assert job.cell_file.kpoint_mp_grid == (2, 2, 2)
    assert job.provenance["label"] == "row1"


def test_expand_relaxation_jobs_rejects_blank_labels() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        expand_relaxation_jobs(
            jobs=(
                RelaxationJobConfig(
                    label="   ",
                    structure=_base_structure_spec(),
                ),
            ),
            name_prefix="pristine",
        )


@pytest.mark.parametrize(
    "normals",
    [
        [(3.0, 4.0, 0.0)],
        [(1.0, 0.0, 0.0), (1.0, 1.0, 0.0)],
        np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 1.0], [1.0, 0.0, 1.0]]),
    ],
    ids=["1-normal", "2-normals", "3-normals-numpy"],
)
def test_constrained_muon_relaxation_constraints_block_emits_orthonormal_muon_and_host_centroid(
    interleaved_muon_structure_spec,
    normals,
) -> None:
    block = constrained_muon_relaxation_constraints_block(
        interleaved_muon_structure_spec,
        "H:mu",
        normals,
        anchor_host_centroid=True,
    )

    k = len(normals)
    assert block.name == "ionic_constraints"
    # k muon rows + 3 axes * 5 host atoms (Fe1, O1, H1, Fe2, O2)
    assert len(block.rows) == k + 3 * 5

    muon_rows = block.rows[:k]
    basis = np.array([row[3:] for row in muon_rows], dtype=float)
    assert [row[0] for row in muon_rows] == list(range(1, k + 1))
    assert all((row[1], row[2]) == ("H:mu", 1) for row in muon_rows)
    # Orthonormal basis rows: B @ B.T == I_k
    assert np.allclose(basis @ basis.T, np.eye(k), atol=1e-12)

    expected_host_order = [("Fe", 1), ("O", 1), ("H", 1), ("Fe", 2), ("O", 2)]
    expected_axes = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    for axis_offset, axis in enumerate(expected_axes):
        cid = k + 1 + axis_offset
        chunk = block.rows[k + axis_offset * 5 : k + (axis_offset + 1) * 5]
        assert [(row[0], row[1], row[2], row[3], row[4], row[5]) for row in chunk] == [
            (cid, species, ion_idx, *axis) for species, ion_idx in expected_host_order
        ]


def test_constrained_muon_relaxation_constraints_block_without_host_centroid(
    interleaved_muon_structure_spec,
) -> None:
    block = constrained_muon_relaxation_constraints_block(
        interleaved_muon_structure_spec,
        "H:mu",
        [(0.0, 0.0, 2.0)],
        anchor_host_centroid=False,
    )

    assert block.rows == ((1, "H:mu", 1, 0.0, 0.0, 1.0),)


def test_constrained_muon_relaxation_preserves_already_orthonormal_directions(
    interleaved_muon_structure_spec,
) -> None:
    n1 = (0.6, 0.8, 0.0)
    n2 = (-0.8, 0.6, 0.0)
    block = constrained_muon_relaxation_constraints_block(
        interleaved_muon_structure_spec,
        "H:mu",
        [n1, n2],
        anchor_host_centroid=False,
    )

    assert block.rows[0][3:] == pytest.approx(n1, abs=1e-12)
    assert block.rows[1][3:] == pytest.approx(n2, abs=1e-12)


def test_constrained_muon_relaxation_constraints_block_handles_large_normals_and_mixed_species() -> (
    None
):
    mixed = structure_to_spec(
        Structure(
            label="mixed_h_mu",
            lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
            species=["1", " H ", "H:mu"],
            fractional_positions=[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5], [0.25, 0.25, 0.25]],
        )
    )
    block = constrained_muon_relaxation_constraints_block(
        mixed,
        " H:mu ",
        [(1e200, 0.0, 0.0), (0.0, 3e200, 4e200)],
        anchor_host_centroid=True,
    )

    assert block.rows[0][:3] == (1, "H:mu", 1)
    assert block.rows[0][3:] == pytest.approx((1.0, 0.0, 0.0), abs=1e-12)
    assert block.rows[1][:3] == (2, "H:mu", 1)
    assert block.rows[1][3:] == pytest.approx((0.0, 0.6, 0.8), abs=1e-12)
    # Host centroid anchors both normalized H ions (1 and 2) with equal weight on each axis.
    assert block.rows[2:] == (
        (3, "H", 1, 1, 0, 0),
        (3, "H", 2, 1, 0, 0),
        (4, "H", 1, 0, 1, 0),
        (4, "H", 2, 0, 1, 0),
        (5, "H", 1, 0, 0, 1),
        (5, "H", 2, 0, 0, 1),
    )

    (job,) = expand_relaxation_jobs(
        jobs=(
            RelaxationJobConfig(
                label="mixed",
                structure=mixed,
                fix_com=False,
                ionic_constraints=block,
            ),
        ),
        name_prefix="relax",
    )
    assert "%BLOCK IONIC_CONSTRAINTS" in write_cell(job.cell_file)


def test_expand_relaxation_jobs_eagerly_validates_ionic_constraints_against_structure_positions() -> (
    None
):
    spec = _base_structure_spec()
    with pytest.raises(CastepValidationError, match="references species 'H:mu', which is not"):
        expand_relaxation_jobs(
            jobs=(
                RelaxationJobConfig(
                    label="row1",
                    structure=spec,
                    ionic_constraints=BlockSection("ionic_constraints", ((1, "H:mu", 1, 1, 0, 0),)),
                ),
            ),
            name_prefix="pristine",
        )

    with pytest.raises(CastepValidationError, match="references Si ion 3.*only 2 Si atoms"):
        expand_relaxation_jobs(
            jobs=(
                RelaxationJobConfig(
                    label="row1",
                    structure=spec,
                    ionic_constraints=BlockSection("ionic_constraints", ((1, "Si", 3, 1, 0, 0),)),
                ),
            ),
            name_prefix="pristine",
        )


@pytest.mark.parametrize(
    ("normals", "message"),
    [
        ([], "between 1 and 3"),
        ([(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1)], "between 1 and 3"),
        ([(1.0, 0.0)], "3 Cartesian components"),
        ([(0.0, 0.0, 0.0)], "must be non-zero"),
        ([(float("nan"), 0.0, 0.0)], "finite numeric"),
        ([(float("inf"), 0.0, 0.0)], "finite numeric"),
        ([(True, 0.0, 0.0)], "finite numeric"),
        ("xyz", "sequence of 3-component vectors"),
        ([(1.0, 0.0, 0.0), (2.0, 0.0, 0.0)], "linearly independent"),
        ([(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (1.0, 1.0, 0.0)], "linearly independent"),
        ([(1.0, 1.0, 1.0), (1.0 + 1e-8, 1.0, 1.0), (1.0, 0.0, 0.0)], "linearly independent"),
    ],
)
def test_constrained_muon_relaxation_constraints_block_validates_normals(
    interleaved_muon_structure_spec, normals, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        constrained_muon_relaxation_constraints_block(
            interleaved_muon_structure_spec, "H:mu", normals
        )


def test_constrained_muon_relaxation_constraints_block_validates_structure_species() -> None:
    # Missing muon species
    with pytest.raises(ValueError, match="no atom matching muon species"):
        constrained_muon_relaxation_constraints_block(_base_structure_spec(), "H:mu", [(1, 0, 0)])

    # Multiple muon atoms
    two_muons = structure_to_spec(
        Structure(
            label="two_mu",
            lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
            species=["Si", "H:mu", "H:mu"],
            fractional_positions=[[0.0, 0.0, 0.0], [0.25, 0.25, 0.25], [0.75, 0.75, 0.75]],
        )
    )
    with pytest.raises(ValueError, match="Expected exactly one"):
        constrained_muon_relaxation_constraints_block(two_muons, "H:mu", [(1, 0, 0)])

    # No host atoms when anchoring host centroid
    muon_only = structure_to_spec(
        Structure(
            label="mu_only",
            lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
            species=["H:mu"],
            fractional_positions=[[0.25, 0.25, 0.25]],
        )
    )
    with pytest.raises(ValueError, match="contains no host atoms"):
        constrained_muon_relaxation_constraints_block(
            muon_only, "H:mu", [(1, 0, 0)], anchor_host_centroid=True
        )
    # Without host anchoring, a muon-only cell is allowed.
    unanchored = constrained_muon_relaxation_constraints_block(
        muon_only, "H:mu", [(1, 0, 0)], anchor_host_centroid=False
    )
    assert unanchored.rows == ((1, "H:mu", 1, 1.0, 0.0, 0.0),)


def test_expand_relaxation_jobs_supports_constrained_muon_stage_fix_com_and_constraints(
    interleaved_muon_structure_spec,
) -> None:
    spec = interleaved_muon_structure_spec
    constraints = constrained_muon_relaxation_constraints_block(
        spec, "H:mu", [(1.0, 1.0, 0.0)], anchor_host_centroid=True
    )
    species_mass = BlockSection("species_mass", (("H:mu", 0.1134289257),), unit="AMU")

    (job,) = expand_relaxation_jobs(
        jobs=(
            RelaxationJobConfig(
                label="constrained_site1",
                structure=spec,
                fix_all_cell=True,
                kpoint_grid=(2, 2, 2),
                cell_overrides=CellTemplate(extra_blocks=(species_mass,)),
                param_overrides=ParamTemplate(keywords=(KeywordAssignment("charge", 1),)),
                workflow_stage=WorkflowStage.MUON_RELAXATION,
                workflow_name="constrained_muon_relaxation",
                fix_com=False,
                ionic_constraints=constraints,
            ),
        ),
        name_prefix="muon_constrained",
        global_defaults=InputTemplate(
            cell=CellTemplate(
                extra_scalars=(KeywordAssignment("fix_com", True),),
                extra_blocks=(BlockSection("ionic_constraints", ((1, "Fe", 1, 1, 1, 1),)),),
            )
        ),
    )

    assert job.workflow_stage == WorkflowStage.MUON_RELAXATION
    assert job.provenance["workflow"] == "constrained_muon_relaxation"
    cell_text = write_cell(job.cell_file)
    param_text = write_param(job.param_file)
    assert "FIX_ALL_CELL : TRUE" in cell_text
    assert "FIX_COM : FALSE" in cell_text
    assert "FIX_COM : TRUE" not in cell_text
    assert "%BLOCK IONIC_CONSTRAINTS" in cell_text
    assert "%BLOCK SPECIES_MASS" in cell_text
    assert "CHARGE : 1" in param_text

    reparsed = parse_cell_text(cell_text)
    block_map = {block.name: block for block in reparsed.cell_file.blocks}
    assert len(block_map["ionic_constraints"].rows) == len(constraints.rows)


@pytest.mark.parametrize(
    "override_cell",
    [
        pytest.param(
            CellTemplate(extra_scalars=(KeywordAssignment("fix_com", True),)), id="fix-com-true"
        ),
        pytest.param(
            CellTemplate(extra_scalars=(KeywordAssignment("FIX_COM", False),)), id="fix-com-false"
        ),
        pytest.param(
            CellTemplate(extra_scalars=(KeywordAssignment("fix_com", None),)), id="fix-com-clear"
        ),
        pytest.param(
            CellTemplate(
                extra_blocks=(BlockSection("ionic_constraints", ((1, "Fe", 1, 1, 0, 0),)),)
            ),
            id="ionic-constraints-block",
        ),
        pytest.param(
            CellTemplate(extra_blocks=(BlockSection("IONIC_CONSTRAINTS", ()),)),
            id="ionic-constraints-empty",
        ),
        pytest.param(
            CellTemplate(extra_scalars=(KeywordAssignment("ionic_constraints", None),)),
            id="ionic-constraints-scalar-clear",
        ),
    ],
)
def test_expand_relaxation_jobs_rejects_conflicting_fix_com_and_ionic_constraints_overrides(
    interleaved_muon_structure_spec,
    override_cell: CellTemplate,
) -> None:
    spec = interleaved_muon_structure_spec
    constraints = constrained_muon_relaxation_constraints_block(
        spec, "H:mu", [(1.0, 0.0, 0.0)], anchor_host_centroid=True
    )

    with pytest.raises(ValueError, match="cannot be overridden or cleared"):
        expand_relaxation_jobs(
            jobs=(
                RelaxationJobConfig(
                    label="row1",
                    structure=spec,
                    fix_com=False,
                    ionic_constraints=constraints,
                    cell_overrides=override_cell,
                ),
            ),
            name_prefix="relax",
        )

    with pytest.raises(ValueError, match="cannot be overridden or cleared"):
        expand_relaxation_jobs(
            jobs=(
                RelaxationJobConfig(
                    label="row1",
                    structure=spec,
                    fix_com=False,
                    ionic_constraints=constraints,
                ),
            ),
            name_prefix="relax",
            user_overrides=InputTemplate(cell=override_cell),
        )


def test_expand_relaxation_jobs_rejects_position_block_overrides_when_ionic_constraints_active(
    interleaved_muon_structure_spec,
) -> None:
    spec = interleaved_muon_structure_spec
    constraints = constrained_muon_relaxation_constraints_block(
        spec, "H:mu", [(1.0, 0.0, 0.0)], anchor_host_centroid=True
    )
    replacement_frac = CellTemplate(
        positions_frac=PositionBlock(positions=(AtomicPosition("Si", (0.0, 0.0, 0.0)),))
    )
    replacement_abs = CellTemplate(
        positions_abs=PositionBlock(positions=(AtomicPosition("Si", (0.0, 0.0, 0.0)),), unit="ang")
    )

    for cell_template in (replacement_frac, replacement_abs):
        with pytest.raises(
            ValueError, match="cannot be overridden when.*controls IONIC_CONSTRAINTS"
        ):
            expand_relaxation_jobs(
                jobs=(
                    RelaxationJobConfig(
                        label="row1",
                        structure=spec,
                        ionic_constraints=constraints,
                        cell_overrides=cell_template,
                    ),
                ),
                name_prefix="relax",
            )
        with pytest.raises(
            ValueError, match="cannot be overridden when.*controls IONIC_CONSTRAINTS"
        ):
            expand_relaxation_jobs(
                jobs=(
                    RelaxationJobConfig(
                        label="row1",
                        structure=spec,
                        ionic_constraints=constraints,
                    ),
                ),
                name_prefix="relax",
                global_defaults=InputTemplate(cell=cell_template),
            )
        with pytest.raises(
            ValueError, match="cannot be overridden when.*controls IONIC_CONSTRAINTS"
        ):
            expand_relaxation_jobs(
                jobs=(
                    RelaxationJobConfig(
                        label="row1",
                        structure=spec,
                        ionic_constraints=constraints,
                    ),
                ),
                name_prefix="relax",
                user_overrides=InputTemplate(cell=cell_template),
            )


def test_expand_relaxation_jobs_validates_new_config_fields_and_allows_uncontrolled_overrides() -> (
    None
):
    spec = _base_structure_spec()
    # When fix_com / ionic_constraints are None on config, cell_overrides may supply them freely.
    (job,) = expand_relaxation_jobs(
        jobs=(
            RelaxationJobConfig(
                label="row1",
                structure=spec,
                cell_overrides=CellTemplate(
                    extra_scalars=(KeywordAssignment("fix_com", False),),
                    extra_blocks=(BlockSection("ionic_constraints", ((1, "Si", 1, 1, 0, 0),)),),
                ),
            ),
        ),
        name_prefix="pristine",
    )
    assert "FIX_COM : FALSE" in write_cell(job.cell_file)
    assert "%BLOCK IONIC_CONSTRAINTS" in write_cell(job.cell_file)

    with pytest.raises(ValueError, match="workflow_name must not be empty"):
        expand_relaxation_jobs(
            jobs=(RelaxationJobConfig(label="row1", structure=spec, workflow_name="   "),),
            name_prefix="pristine",
        )

    with pytest.raises(ValueError, match="must be an IONIC_CONSTRAINTS block"):
        expand_relaxation_jobs(
            jobs=(
                RelaxationJobConfig(
                    label="row1",
                    structure=spec,
                    ionic_constraints=BlockSection("cell_constraints", ((1, 2, 3), (0, 0, 0))),
                ),
            ),
            name_prefix="pristine",
        )

    with pytest.raises(CastepValidationError, match="constraint IDs must be positive"):
        expand_relaxation_jobs(
            jobs=(
                RelaxationJobConfig(
                    label="row1",
                    structure=spec,
                    ionic_constraints=BlockSection("ionic_constraints", ((0, "Si", 1, 1, 0, 0),)),
                ),
            ),
            name_prefix="pristine",
        )


@pytest.mark.parametrize(
    "layer_name",
    [
        "global_defaults",
        "workflow_defaults",
        "structure_defaults",
        "cell_overrides",
        "user_overrides",
    ],
)
@pytest.mark.parametrize("raw_value", [True, None, "TRUE"], ids=["bool-true", "bare-flag", "str"])
def test_expand_relaxation_jobs_rejects_effective_fix_all_ions_across_all_template_layers(
    interleaved_muon_structure_spec,
    layer_name: str,
    raw_value: object,
) -> None:
    spec = interleaved_muon_structure_spec
    constraints = constrained_muon_relaxation_constraints_block(
        spec, "H:mu", [(1.0, 0.0, 0.0)], anchor_host_centroid=True
    )
    fix_all_cell = CellTemplate(extra_scalars=(KeywordAssignment("FIX_ALL_IONS", raw_value),))
    kwargs: dict[str, object] = {}
    cell_overrides = None
    if layer_name == "cell_overrides":
        cell_overrides = fix_all_cell
    else:
        kwargs[layer_name] = InputTemplate(cell=fix_all_cell)

    with pytest.raises(ValueError, match="FIX_ALL_IONS : TRUE cannot be used"):
        expand_relaxation_jobs(
            jobs=(
                RelaxationJobConfig(
                    label="row1",
                    structure=spec,
                    ionic_constraints=constraints,
                    cell_overrides=cell_overrides,
                ),
            ),
            name_prefix="relax",
            **kwargs,  # type: ignore[arg-type]
        )


def test_expand_relaxation_jobs_allows_fix_all_ions_false_overriding_lower_true(
    interleaved_muon_structure_spec,
) -> None:
    spec = interleaved_muon_structure_spec
    constraints = constrained_muon_relaxation_constraints_block(
        spec, "H:mu", [(1.0, 0.0, 0.0)], anchor_host_centroid=True
    )

    (job,) = expand_relaxation_jobs(
        jobs=(
            RelaxationJobConfig(
                label="row1",
                structure=spec,
                ionic_constraints=constraints,
                cell_overrides=CellTemplate(
                    extra_scalars=(KeywordAssignment("fix_all_ions", False),)
                ),
            ),
        ),
        name_prefix="relax",
        global_defaults=InputTemplate(
            cell=CellTemplate(extra_scalars=(KeywordAssignment("fix_all_ions", True),))
        ),
    )
    scalars = {item.name.lower(): item.value for item in job.cell_file.scalars}
    assert scalars["fix_all_ions"] is False

    # Without ionic_constraints, FIX_ALL_IONS : TRUE is not blocked by this guard.
    (unconstrained_job,) = expand_relaxation_jobs(
        jobs=(RelaxationJobConfig(label="row1", structure=spec),),
        name_prefix="relax",
        global_defaults=InputTemplate(
            cell=CellTemplate(extra_scalars=(KeywordAssignment("fix_all_ions", True),))
        ),
    )
    unconstrained_scalars = {
        item.name.lower(): item.value for item in unconstrained_job.cell_file.scalars
    }
    assert unconstrained_scalars["fix_all_ions"] is True


def test_expand_relaxation_jobs_keeps_explicit_kpoints_list_without_conflicting_grid() -> None:
    from mufinder.castep_io import KPoint

    kpoints = (KPoint((0.0, 0.0, 0.0), 0.5), KPoint((0.5, 0.5, 0.5), 0.5))
    (job,) = expand_relaxation_jobs(
        jobs=(
            RelaxationJobConfig(
                label="row1",
                structure=_base_structure_spec(),
                kpoint_grid=(4, 4, 4),
                cell_overrides=CellTemplate(kpoints_list=kpoints),
            ),
        ),
        name_prefix="pristine",
        workflow_defaults=InputTemplate(cell=CellTemplate(kpoint_mp_grid=(3, 3, 3))),
    )

    assert job.cell_file.kpoints_list == kpoints
    assert job.cell_file.kpoint_mp_grid is None
    assert job.cell_file.kpoint_mp_spacing is None
    cell_text = write_cell(job.cell_file)
    assert "%BLOCK KPOINTS_LIST" in cell_text
    assert "KPOINT_MP_GRID" not in cell_text
    assert "KPOINT_MP_SPACING" not in cell_text
