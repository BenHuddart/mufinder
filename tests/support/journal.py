"""Provenance records for Journal tests."""

from __future__ import annotations

from datetime import UTC, datetime

from mufinder.domain.enums import WorkflowStage
from mufinder.domain.models import ProvenanceRecord


def generation_record(hour: int, *, day: int = 21, count: int = 2) -> ProvenanceRecord:
    """A muon-site generation record at ``hour``:00 UTC on ``day`` April 2026."""

    return ProvenanceRecord(
        timestamp=datetime(2026, 4, day, hour, 0, tzinfo=UTC),
        action="generate_candidates",
        workflow_stage=WorkflowStage.MUON_GENERATION,
        parameters={"method": "random", "count": count},
    )


def barrier_record(
    timestamp: datetime,
    *,
    start: str = "4c",
    end: str = "T_A",
    forward_barrier_eV: float = 0.31,  # noqa: N803 - the record's parameter name.
) -> ProvenanceRecord:
    """An energy-barrier finding from ``start`` to ``end`` at ``timestamp``."""

    return ProvenanceRecord(
        timestamp=timestamp,
        action="barrier_calculated",
        workflow_stage=WorkflowStage.ENERGY_BARRIERS,
        parameters={
            "start_label": start,
            "end_label": end,
            "forward_barrier_eV": forward_barrier_eV,
        },
    )
