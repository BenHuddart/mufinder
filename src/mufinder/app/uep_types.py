"""Types used by the UEP workflow UI, adapter, and analysis wizard."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TypeAlias
from uuid import UUID


SupercellMatrix: TypeAlias = tuple[
    tuple[int, int, int],
    tuple[int, int, int],
    tuple[int, int, int],
]


@dataclass(frozen=True, slots=True)
class UepSourceRow:
    """One user-configured CASTEP source job for UEP analysis."""

    label: str
    supercell_matrix: SupercellMatrix | None = None
    parameter_values: dict[str, object] = field(default_factory=dict)
    added_advanced: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class UepConfig:
    """Structured persisted UEP workflow configuration."""

    name_prefix: str = "uep"
    rows: tuple[UepSourceRow, ...] = ()


@dataclass(frozen=True, slots=True)
class UepRunState:
    """Runtime state shown for one configured UEP source row."""

    status: str = ""
    total_energy: float | None = None
    job_id: UUID | None = None
    job_label: str | None = None
    error_message: str | None = None
    density_available: bool | None = None
    #: The row's recorded settings from the active definition when the row is
    #: locked (queued, running or completed), so switching back from another
    #: source structure displays what this job ran with without overwriting the
    #: shared draft form. ``ran_parameters`` of ``None`` means no recorded
    #: settings were supplied and the widget shows the row's draft.
    ran_supercell_matrix: SupercellMatrix | None = None
    ran_parameters: Mapping[str, object] | None = None
    ran_added_advanced: tuple[str, ...] = ()
