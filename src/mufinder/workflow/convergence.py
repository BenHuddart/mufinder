"""Convergence workflow expansion into resolved JobSpec objects."""

from __future__ import annotations

from typing import Sequence

from mufinder.castep_io.schema import canonical_keyword_name
from mufinder.castep_io.types import KeywordAssignment, ValueWithUnit
from mufinder.domain.enums import WorkflowStage

from ._common import format_value_token, require_jobs
from .merge import _are_mutually_exclusive, resolve_job
from .naming import job_name
from .types import CellTemplate, InputTemplate, JobPatch, JobSpec, ParamTemplate, StructureSpec


def refuse_sweep_override_conflicts(
    sweep_parameter: str,
    user_overrides: InputTemplate | None,
) -> None:
    """Reject ``user_overrides`` that replace or conflict with ``sweep_parameter``.

    ``user_overrides`` sits above the sweep patch layer in
    :data:`~mufinder.workflow.merge.MERGE_PRECEDENCE_ORDER`, so setting the
    swept keyword or a keyword mutually exclusive with it there would discard
    the swept value while leaving ``provenance["sweep_value"]`` unchanged.
    """

    if user_overrides is None:
        return
    if sweep_parameter == "cut_off_energy":
        param = user_overrides.param
        if param is None:
            return
        for item in (*param.keywords, *param.extra_blocks):
            canonical = canonical_keyword_name("param", item.name)
            if canonical == sweep_parameter:
                raise ValueError(
                    "cut_off_energy is controlled by the sweep list and cannot be overridden."
                )
            if _are_mutually_exclusive("param", sweep_parameter, canonical):
                raise ValueError(
                    f"{canonical} conflicts with {sweep_parameter}, which is controlled by the "
                    "sweep list."
                )
        for cleared in param.cleared_keywords:
            if canonical_keyword_name("param", cleared) == sweep_parameter:
                raise ValueError(
                    "cut_off_energy is controlled by the sweep list and cannot be cleared."
                )
        return

    cell = user_overrides.cell
    if cell is None:
        return
    if cell.kpoint_mp_grid is not None:
        raise ValueError("kpoint_mp_grid is controlled by the sweep list and cannot be overridden.")
    if cell.kpoint_mp_spacing is not None:
        raise ValueError(
            "kpoint_mp_spacing conflicts with kpoint_mp_grid, which is controlled by the sweep list."
        )
    if cell.kpoints_list is not None:
        raise ValueError(
            "kpoints_list conflicts with kpoint_mp_grid, which is controlled by the sweep list."
        )
    for item in (*cell.extra_scalars, *cell.extra_blocks):
        canonical = canonical_keyword_name("cell", item.name)
        if canonical == sweep_parameter:
            raise ValueError(
                "kpoint_mp_grid is controlled by the sweep list and cannot be overridden."
            )
        if _are_mutually_exclusive("cell", sweep_parameter, canonical):
            raise ValueError(
                f"{canonical} conflicts with {sweep_parameter}, which is controlled by the "
                "sweep list."
            )


def _patch_for_value(sweep_parameter: str, value: float | tuple[int, int, int]) -> JobPatch:
    if sweep_parameter == "cut_off_energy":
        numeric_value = float(value)  # type: ignore[arg-type]
        suffix = f"ecut_{format_value_token(numeric_value)}"
        return JobPatch(
            label_suffix=suffix,
            param=ParamTemplate(
                keywords=(KeywordAssignment("cut_off_energy", ValueWithUnit(numeric_value, "eV")),)
            ),
        )

    triplet = tuple(int(component) for component in value)  # type: ignore[arg-type]
    if len(triplet) != 3:
        raise ValueError("kpoint_mp_grid sweep values must be integer triplets.")
    suffix = f"kgrid_{triplet[0]}x{triplet[1]}x{triplet[2]}"
    return JobPatch(
        label_suffix=suffix,
        cell=CellTemplate(kpoint_mp_grid=(triplet[0], triplet[1], triplet[2])),
    )


def expand_convergence_sweep_jobs(
    *,
    structure: StructureSpec,
    sweep_parameter: str,
    sweep_values: Sequence[float | tuple[int, int, int]],
    name_prefix: str = "convergence",
    global_defaults: InputTemplate | None = None,
    workflow_defaults: InputTemplate | None = None,
    structure_defaults: InputTemplate | None = None,
    user_overrides: InputTemplate | None = None,
    workflow_stage: WorkflowStage | None = None,
    tags: tuple[str, ...] = (),
) -> list[JobSpec]:
    """Expand a convergence sweep into resolved JobSpec objects.

    Iterates ``sweep_values`` along a single ``sweep_parameter`` axis
    (``"cut_off_energy"`` or ``"kpoint_mp_grid"``), layering the supplied
    ``InputTemplate`` arguments in
    :data:`~mufinder.workflow.merge.MERGE_PRECEDENCE_ORDER`.
    """

    require_jobs(sweep_values, "convergence sweep value")

    if sweep_parameter not in {"cut_off_energy", "kpoint_mp_grid"}:
        raise ValueError(
            "Convergence sweep_parameter must be 'cut_off_energy' or 'kpoint_mp_grid'."
        )
    refuse_sweep_override_conflicts(sweep_parameter, user_overrides)

    stage = workflow_stage
    if stage is None:
        stage = (
            WorkflowStage.CONVERGENCE_CUTOFF
            if sweep_parameter == "cut_off_energy"
            else WorkflowStage.CONVERGENCE_KPOINT
        )

    jobs: list[JobSpec] = []
    for value in sweep_values:
        patch = _patch_for_value(sweep_parameter, value)
        name = job_name(name_prefix, patch.label_suffix)
        jobs.append(
            resolve_job(
                name=name,
                base_structure=structure,
                workflow_stage=stage,
                global_defaults=global_defaults,
                workflow_defaults=workflow_defaults,
                structure_defaults=structure_defaults,
                patch=patch,
                user_overrides=user_overrides,
                tags=tags,
                provenance={
                    "workflow": "convergence",
                    "sweep_parameter": sweep_parameter,
                    "sweep_value": value,
                },
            )
        )

    return jobs
