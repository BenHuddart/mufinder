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


def hyperfine_record(
    timestamp: datetime,
    *,
    site: str = "24d · site 1",
    isotropic_mhz: float = 512.344,
) -> ProvenanceRecord:
    """A hyperfine-coupling finding at ``site`` at ``timestamp``."""

    return ProvenanceRecord(
        timestamp=timestamp,
        action="hyperfine_calculated",
        workflow_stage=WorkflowStage.HYPERFINE_COUPLING,
        parameters={
            "site_label": site,
            "charge_state_label": "positive muon",
            "isotropic_mhz": isotropic_mhz,
            "contact_field_T": 0.47123,
            "dipolar_principal_mhz": [-1.234, 0.5, 0.734],
        },
    )


def pristine_record(
    timestamp: datetime,
    *,
    lattice_after: dict[str, float] | None = None,
    fixed_cell: bool = False,
    same_space_group: bool | None = True,
    space_group_after: str = "P4₂/mnm (136)",
) -> ProvenanceRecord:
    """A pristine-relaxation finding for rutile CoF₂ at ``timestamp``."""

    before = {
        "a": 4.695,
        "b": 4.695,
        "c": 3.18,
        "alpha": 90.0,
        "beta": 90.0,
        "gamma": 90.0,
        "cell_volume": 70.098,
    }
    after = dict(before)
    after.update(
        lattice_after
        if lattice_after is not None
        else {"a": 4.709, "b": 4.709, "c": 3.1736, "cell_volume": 70.373}
    )
    return ProvenanceRecord(
        timestamp=timestamp,
        action="pristine_relaxed",
        workflow_stage=WorkflowStage.PRISTINE_RELAXATION,
        parameters={
            "job_label": "pristine_relax_relax_1",
            "row_label": "relax_1",
            "fixed_cell": fixed_cell,
            "lattice_before": before,
            "lattice_after": after,
            "rmsd_A": 0.00412,
            "max_displacement_A": 0.00631,
            "space_group_before": "P4₂/mnm (136)",
            "space_group_after": space_group_after,
            "same_space_group": same_space_group,
            "notes": [],
        },
    )
