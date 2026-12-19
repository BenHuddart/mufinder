"""Formatters every Journal entry builder shares: labels, days, parameters and the entry itself."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime
import math

from mufinder.domain.charge_states import (
    MUON_RELAXATION_CALC_TYPES,
    canonical_charge_state,
    muon_charge_state_label,
)
from mufinder.domain.enums import WorkflowStage
from mufinder.domain.models import ProvenanceRecord
from mufinder.domain.text import grid_text
from mufinder.domain.workflows import STAGE_SPECS, NavigatorSection, stage_page_name
from mufinder.science.lattice import wrap_fractional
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


def _number_triplet(value: object) -> tuple[float, float, float] | None:
    """Three numbers recorded as a list or tuple, or ``None`` when ``value`` is not that."""

    if not isinstance(value, (list, tuple)) or len(value) != 3:
        return None
    numbers = [_number(item) for item in value]
    if any(number is None or not math.isfinite(number) for number in numbers):
        return None
    return (numbers[0], numbers[1], numbers[2])  # type: ignore[return-value]


def _significant_decimals(value: float, figures: int) -> int:
    """The decimal places that give ``value`` ``figures`` significant figures.

    Negative for a value whose last significant figure is tens or more, and
    ``0`` for zero or a value that is not finite. A value that rounds up to the
    next power of ten (``0.99996`` to four figures) takes the decimals of
    ``1.000``.
    """

    if value == 0.0 or not math.isfinite(value):
        return 0
    decimals = figures - 1 - math.floor(math.log10(abs(value)))
    rounded = round(value, decimals)
    if rounded == 0.0:
        return decimals
    return figures - 1 - math.floor(math.log10(abs(rounded)))


def _decimal_text(value: float, decimals: int, *, keep_zeros: bool = True) -> str:
    """``value`` rounded to ``decimals`` places (tens and more when negative), in plain decimals.

    Trailing zeros are kept, so the text shows the figures it was rounded to
    (``0.2000``), unless ``keep_zeros`` is false (``0.2``). A value that rounds
    to zero is the bare ``0``; none is ever ``-0`` or in exponent notation.
    """

    text = f"{round(value, decimals):.{max(decimals, 0)}f}"
    if float(text) == 0.0:
        return "0"
    if not keep_zeros and "." in text:
        text = text.rstrip("0").rstrip(".")
    return text


def _significant_text(value: float, figures: int) -> str:
    """``value`` to ``figures`` significant figures in plain decimals, trailing zeros kept.

    ``0.00707``, ``0.0100``, ``3.200``; a value of ``figures`` or more integer
    digits is a whole number rounded to ``figures`` figures (``12350``). Never in
    exponent notation.
    """

    return _decimal_text(value, _significant_decimals(value, figures))


#: Significant figures of a field in tesla on a card; a field vector's components
#: are given to the decimals of its size at this many figures.
_FIELD_FIGURES = 4

#: A field no larger than this, in tesla, or than ``_FIELD_NOISE_RELATIVE`` times
#: the size of its vector, is rounding noise and reads ``0``: the display-zero
#: tolerances of the results tables, which cannot be imported from the app layer.
_FIELD_NOISE_T = 1e-12
_FIELD_NOISE_RELATIVE = 1e-9


def _tesla_text(value: float) -> str:
    """A field's size in tesla on a card to four figures: ``0.2000``; rounding noise reads ``0``."""

    return "0" if abs(value) <= _FIELD_NOISE_T else _significant_text(value, _FIELD_FIGURES)


def _field_vector_text(value: object, size: float | None = None, *, entered: bool = False) -> str:
    """A field vector in tesla, each component to the decimals of ``size`` as :func:`_tesla_text` gives it.

    ``size`` is the ``|B|`` or RMS the card shows beside the vector; without it,
    the vector's own length. Every non-zero component has the same decimals
    (``(0, -8.730, 8.700)``); one that rounds to zero, or is rounding noise,
    reads ``0``, and a vector whose size is rounding noise reads ``(0, 0, 0)``.
    An ``entered`` vector, an applied field as the user typed it, drops
    trailing zeros (``(0, 0, 0.01)``). Empty when ``value`` is not a vector.
    """

    vector = _number_triplet(value)
    if vector is None:
        return ""
    if size is None:
        size = math.sqrt(sum(component * component for component in vector))
    if abs(size) <= _FIELD_NOISE_T:
        return "(0, 0, 0)"
    decimals = _significant_decimals(size, _FIELD_FIGURES)
    noise = max(_FIELD_NOISE_T, _FIELD_NOISE_RELATIVE * abs(size))
    return (
        "("
        + ", ".join(
            "0"
            if abs(component) <= noise
            else _decimal_text(component, decimals, keep_zeros=not entered)
            for component in vector
        )
        + ")"
    )


def _fractional_position_text(value: object, decimals: int = 3) -> str:
    """A fractional position wrapped into [0, 1) after rounding: ``(0.000, 0.500, 0.000)``.

    A coordinate that rounds to ``1.000`` reads ``0.000`` and one of ``-0.250``
    reads ``0.750``; what is recorded is not changed. Empty when ``value`` is
    not a position.
    """

    position = _number_triplet(value)
    if position is None:
        return ""
    # Rounded first, so a coordinate that rounds to 1 wraps to 0; the snap
    # catches float error leaving a wrapped coordinate just under 1.
    wrapped = wrap_fractional(
        [round(coordinate, decimals) for coordinate in position],
        snap_tolerance=0.5 * 10.0**-decimals,
    )
    return "(" + ", ".join(f"{coordinate:.{decimals}f}" for coordinate in wrapped) + ")"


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
    return grid_text(value)


def _label_summary(value: object) -> str:
    if not isinstance(value, list):
        return ""
    labels = [str(item).strip() for item in value if str(item).strip()]
    if not labels:
        return ""
    if len(labels) <= 3:
        return ", ".join(labels)
    return ", ".join(labels[:3]) + f", and {len(labels) - 3} more"
