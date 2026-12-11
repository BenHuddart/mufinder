"""Formatters every Journal entry builder shares: labels, days, parameters and the entry itself."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime

from mufinder.domain.charge_states import (
    MUON_RELAXATION_CALC_TYPES,
    canonical_charge_state,
    muon_charge_state_label,
)
from mufinder.domain.enums import WorkflowStage
from mufinder.domain.models import ProvenanceRecord
from mufinder.domain.workflows import STAGE_SPECS, NavigatorSection, stage_page_name
from mufinder.services.journal.model import JournalEntry


_STAMP_LABELS = {
    "milestone": "Milestone",
    "success": "Completed",
    "warning": "Attention",
    "danger": "Failed",
}


#: The navigator route of each workflow's page.
_WORKFLOW_ROUTES: dict[WorkflowStage, str] = {
    stage: spec.route_key for stage, spec in STAGE_SPECS.items()
}


def stamp_label(stamp_kind: str) -> str:
    """Return the word a journal entry's stamp shows for ``stamp_kind``."""

    return _STAMP_LABELS.get(stamp_kind, "Entry")


def day_label(timestamp: datetime) -> str:
    """The Journal's heading for the local day of ``timestamp``: ``Tuesday 24 November 2026``."""

    return timestamp.astimezone().strftime("%A %d %B %Y")


def short_day_label(timestamp: datetime) -> str:
    """The local day of ``timestamp`` in a line of other text: ``24 Nov 2026``."""

    return timestamp.astimezone().strftime("%d %b %Y")


def _record_day(record: ProvenanceRecord) -> str:
    return day_label(record.timestamp)


def _entry(
    record: ProvenanceRecord,
    *,
    stamp_kind: str,
    title: str,
    body: str,
) -> JournalEntry:
    linked_entities = tuple(record.input_entity_ids) + tuple(record.output_entity_ids)
    return JournalEntry(
        timestamp=record.timestamp,
        stamp_kind=stamp_kind,
        title=title,
        body=body,
        workflow_label=_workflow_label(record.workflow_stage),
        linked_entity_ids=linked_entities,
        linked_job_id=record.job_id,
        route=_WORKFLOW_ROUTES.get(record.workflow_stage),
        open_label=_open_label(record.workflow_stage),
    )


def _open_label(workflow_stage: WorkflowStage | None) -> str | None:
    label = _workflow_label(workflow_stage)
    return f"Open in {label}" if label else None


def workflow_label(stage: WorkflowStage) -> str:
    """Name the page of workflow ``stage`` as the navigator does: ``Muon Sites > Relaxations``."""

    return stage_page_name(stage)


def _on_section_page(entry: JournalEntry, section: NavigatorSection) -> JournalEntry:
    """``entry`` placed on a navigator section's own page (``Convergence Testing``)."""

    return replace(
        entry,
        workflow_label=section.title,
        route=section.key,
        open_label=f"Open in {section.title}",
    )


def _workflow_label(workflow_stage: WorkflowStage | None) -> str | None:
    return None if workflow_stage is None else workflow_label(workflow_stage)


def _int_param(record: ProvenanceRecord, key: str) -> int | None:
    value = record.parameters.get(key)
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _text_param(record: ProvenanceRecord, key: str) -> str | None:
    value = record.parameters.get(key)
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _float_param(record: ProvenanceRecord, key: str) -> float | None:
    value = record.parameters.get(key)
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _charge_state_text(value: object) -> str | None:
    """Return a recorded muon charge state as text names it, or ``None`` when there is none."""

    charge_state = canonical_charge_state(value) if isinstance(value, str) else None
    if charge_state not in MUON_RELAXATION_CALC_TYPES:
        return None
    return muon_charge_state_label(charge_state)


def _grid_text(value: object) -> str | None:
    """A k-point grid of three whole numbers as ``4×4×6``."""

    if not isinstance(value, list) or len(value) != 3:
        return None
    if not all(isinstance(item, int) and not isinstance(item, bool) for item in value):
        return None
    return "×".join(str(item) for item in value)


def _label_summary(value: object) -> str:
    if not isinstance(value, list):
        return ""
    labels = [str(item).strip() for item in value if str(item).strip()]
    if not labels:
        return ""
    if len(labels) <= 3:
        return ", ".join(labels)
    return ", ".join(labels[:3]) + f", and {len(labels) - 3} more"
