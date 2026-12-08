"""UEP optimisation results for tests, built without a potential."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any
from uuid import UUID

import numpy as np

from mufinder.domain.enums import JobStatus, WorkflowStage
from mufinder.domain.models import CalculationDefinition, Job, Result, Structure
from mufinder.persistence.codec import to_jsonable
from mufinder.science.uep import StationaryPointClassification, UepOptimizationResult
from mufinder.science.uep_clustering import group_uep_minima
from mufinder.services.project_document import ProjectDocument
from mufinder.services.uep_results import UEP_BATCH_SEARCH_RESULT_TYPE, store_uep_batch_search

_CUBE_LATTICE = ((4.0, 0.0, 0.0), (0.0, 4.0, 0.0), (0.0, 0.0, 4.0))


def fake_optimization(
    fractional: tuple[float, float, float],
    *,
    total: float | None = None,
    classical: float | None = None,
    label: str = "minimum",
    success: bool = True,
    lattice_vectors: tuple[tuple[float, float, float], ...] = _CUBE_LATTICE,
) -> UepOptimizationResult:
    """An optimization endpoint; the classical energy defaults to the total energy."""

    lattice = np.asarray(lattice_vectors, dtype=float)
    cartesian = tuple(
        float(value) for value in (np.asarray(fractional, dtype=float) @ lattice).tolist()
    )
    return UepOptimizationResult(
        start_position_ang=cartesian,
        optimized_position_ang=cartesian,
        optimized_fractional_position=fractional,
        classical_energy_ev=float(total if classical is None else classical),
        zero_point_energy_ev=0.0 if total is not None else None,
        total_energy_ev=None if total is None else float(total),
        success=success,
        message="",
        iterations=1,
        classification=StationaryPointClassification(
            label=label,
            eigenvalues=(1.0, 1.0, 1.0),
            positive_count=3,
            negative_count=0,
            near_zero_count=0,
        ),
    )


def store_search(
    document: ProjectDocument,
    job_id: UUID | str,
    *,
    results: Sequence[Any],
    grouping: Mapping[str, Any] | None = None,
    log: str = "",
    settings: Mapping[str, Any] | None = None,
    calculation_run_id: UUID | None = None,
) -> Result:
    """Store a UEP batch search for ``job_id`` as its result record, and return the record.

    ``results`` and ``grouping`` may be dataclasses or their saved dictionaries.
    """

    record = Result(
        calculation_run_id=calculation_run_id,
        result_type=UEP_BATCH_SEARCH_RESULT_TYPE,
        data=to_jsonable(
            {
                "source_job_id": str(job_id),
                "settings": dict(settings or {}),
                "results": list(results),
                "grouping": grouping,
                "log": log,
            }
        ),
    )
    document.results[record.id] = record
    return record


def store_grouped_uep_search(
    document: ProjectDocument,
    host: Structure,
    *,
    label: str = "UEP host",
    minima: Sequence[
        tuple[tuple[float, float, float], float] | tuple[tuple[float, float, float], float, int]
    ] = (
        ((0.25, 0.25, 0.25), -16.0, 4),
        ((0.5, 0.0, 0.0), -15.6, 2),
    ),
    tolerance_ang: float = 0.25,
    job: Job | None = None,
) -> Job:
    """Store a grouped UEP batch search using real :func:`fake_optimization` and :func:`group_uep_minima`.

    Each entry of ``minima`` is ``(fractional_position, classical_energy_ev)`` or
    ``(fractional_position, classical_energy_ev, count)`` where ``count`` repeats
    the minimum so the grouped cluster has ``count`` members while exercising real
    asymmetric-unit representatives and :func:`store_uep_batch_search`.
    """

    if job is None:
        job = Job(
            label=label,
            workflow_stage=WorkflowStage.UEP,
            calc_type="uep",
            status=JobStatus.COMPLETED,
        )
        document.jobs[job.id] = job
        definition = CalculationDefinition(
            workflow_stage=WorkflowStage.UEP,
            calc_type="uep",
            input_structure_ids=[host.id],
            parameters={"job_ids_by_label": {label: str(job.id)}},
        )
        document.calculations[definition.id] = definition
    lattice = tuple(tuple(float(value) for value in vector) for vector in host.lattice_vectors)
    optimizations: list[UepOptimizationResult] = []
    for entry in minima:
        frac = entry[0]
        energy = entry[1]
        count = entry[2] if len(entry) == 3 else 1
        for _ in range(max(1, int(count))):
            optimizations.append(fake_optimization(frac, classical=energy, lattice_vectors=lattice))
    summary = group_uep_minima(optimizations, source_structure=host, tolerance_ang=tolerance_ang)
    store_uep_batch_search(
        document,
        job,
        to_jsonable({"settings": {}, "results": optimizations, "grouping": summary, "log": ""}),
    )
    return job
