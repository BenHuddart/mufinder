"""Structural-relaxation workflow expansion into resolved JobSpec objects."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from mufinder.castep_io.schema import canonical_keyword_name
from mufinder.castep_io.types import BlockSection, KeywordAssignment
from mufinder.castep_io.validators import (
    validate_ionic_constraints_against_positions,
    validate_keyword_value,
)
from mufinder.domain.enums import WorkflowStage

from ._common import (
    refuse_controlled_cell_overrides,
    refuse_effective_fix_all_ions,
    refuse_position_block_overrides,
    require_jobs,
)
from .merge import compose_patch, resolve_job
from .naming import job_name
from .types import CellTemplate, InputTemplate, JobPatch, JobSpec, ParamTemplate, StructureSpec


@dataclass(frozen=True, slots=True)
class RelaxationJobConfig:
    """Configuration for one structural-relaxation job."""

    label: str
    structure: StructureSpec
    fix_all_cell: bool = False
    kpoint_grid: tuple[int, int, int] | None = None
    cell_overrides: CellTemplate | None = None
    param_overrides: ParamTemplate | None = None
    provenance: dict[str, Any] = field(default_factory=dict)
    workflow_stage: WorkflowStage = WorkflowStage.PRISTINE_RELAXATION
    workflow_name: str = "pristine_relaxation"
    fix_com: bool | None = None
    ionic_constraints: BlockSection | None = None


def _task_param_template() -> ParamTemplate:
    return ParamTemplate(
        keywords=(
            KeywordAssignment("task", "GEOMETRYOPTIMIZATION"),
            KeywordAssignment("continuation", "DEFAULT"),
        )
    )


def _cell_base_template(config: RelaxationJobConfig) -> CellTemplate:
    scalars = [KeywordAssignment("fix_all_cell", bool(config.fix_all_cell))]
    if config.fix_com is not None:
        scalars.append(KeywordAssignment("fix_com", config.fix_com))
    blocks: list[BlockSection] = []
    if config.ionic_constraints is not None:
        blocks.append(
            BlockSection(
                "ionic_constraints",
                config.ionic_constraints.rows,
                unit=config.ionic_constraints.unit,
            )
        )
    return CellTemplate(
        kpoint_mp_grid=(
            tuple(int(value) for value in config.kpoint_grid)
            if config.kpoint_grid is not None
            else None
        ),
        extra_scalars=tuple(scalars),
        extra_blocks=tuple(blocks),
    )


def _validate_relaxation_config(
    config: RelaxationJobConfig,
    *,
    global_defaults: InputTemplate | None,
    workflow_defaults: InputTemplate | None,
    structure_defaults: InputTemplate | None,
    user_overrides: InputTemplate | None,
) -> tuple[str, str]:
    suffix = config.label.strip()
    if not suffix:
        raise ValueError("Relaxation job labels must not be empty.")
    workflow_name = config.workflow_name.strip()
    if not workflow_name:
        raise ValueError("Relaxation workflow_name must not be empty.")
    if config.fix_com is not None and not isinstance(config.fix_com, bool):
        raise ValueError("RelaxationJobConfig.fix_com must be a boolean when specified.")
    if config.ionic_constraints is not None:
        if not isinstance(config.ionic_constraints, BlockSection):
            raise ValueError(
                "RelaxationJobConfig.ionic_constraints must be a BlockSection when specified."
            )
        if canonical_keyword_name("cell", config.ionic_constraints.name) != "ionic_constraints":
            raise ValueError(
                "RelaxationJobConfig.ionic_constraints must be an IONIC_CONSTRAINTS block, "
                f"received {config.ionic_constraints.name!r}."
            )
        canonical_constraints = BlockSection(
            "ionic_constraints",
            config.ionic_constraints.rows,
            unit=config.ionic_constraints.unit,
        )
        validate_keyword_value("cell", "ionic_constraints", canonical_constraints)
        validate_ionic_constraints_against_positions(
            canonical_constraints, config.structure.positions_frac
        )

    owner = f"RelaxationJobConfig ({workflow_name})"
    controlled_cell: list[str] = []
    if config.fix_com is not None:
        controlled_cell.append("fix_com")
    if config.ionic_constraints is not None:
        controlled_cell.append("ionic_constraints")
    if controlled_cell:
        refuse_controlled_cell_overrides(config.cell_overrides, controlled_cell, owner=owner)
        refuse_controlled_cell_overrides(
            user_overrides.cell if user_overrides is not None else None,
            controlled_cell,
            owner=owner,
        )
    if config.ionic_constraints is not None:
        cell_layers = (
            global_defaults.cell if global_defaults is not None else None,
            workflow_defaults.cell if workflow_defaults is not None else None,
            structure_defaults.cell if structure_defaults is not None else None,
            config.cell_overrides,
            user_overrides.cell if user_overrides is not None else None,
        )
        refuse_position_block_overrides(cell_layers, owner=owner)
        refuse_effective_fix_all_ions(cell_layers, owner=owner)
    return suffix, workflow_name


def expand_relaxation_jobs(
    *,
    jobs: Sequence[RelaxationJobConfig],
    name_prefix: str,
    global_defaults: InputTemplate | None = None,
    workflow_defaults: InputTemplate | None = None,
    structure_defaults: InputTemplate | None = None,
    user_overrides: InputTemplate | None = None,
    tags: tuple[str, ...] = (),
) -> list[JobSpec]:
    """Expand structural-relaxation job configurations into resolved jobs."""

    require_jobs(jobs, "relaxation job")

    resolved: list[JobSpec] = []
    for config in jobs:
        suffix, workflow_name = _validate_relaxation_config(
            config,
            global_defaults=global_defaults,
            workflow_defaults=workflow_defaults,
            structure_defaults=structure_defaults,
            user_overrides=user_overrides,
        )

        patch_template = compose_patch(
            InputTemplate(cell=_cell_base_template(config), param=_task_param_template()),
            InputTemplate(cell=config.cell_overrides, param=config.param_overrides),
        )
        patch = JobPatch(
            label_suffix=suffix,
            structure=config.structure,
            cell=patch_template.cell,
            param=patch_template.param,
        )

        resolved.append(
            resolve_job(
                name=job_name(name_prefix, suffix),
                base_structure=config.structure,
                workflow_stage=config.workflow_stage,
                global_defaults=global_defaults,
                workflow_defaults=workflow_defaults,
                structure_defaults=structure_defaults,
                patch=patch,
                user_overrides=user_overrides,
                tags=tags,
                provenance={
                    "workflow": workflow_name,
                    "label": suffix,
                    "fix_all_cell": bool(config.fix_all_cell),
                    "kpoint_mp_grid": config.kpoint_grid,
                    **dict(config.provenance),
                },
            )
        )

    return resolved
