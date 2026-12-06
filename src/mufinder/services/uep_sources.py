"""The structures a UEP workflow can run on, and the one the UEP page has selected.

A UEP source job runs on the active host or on one of the host's completed,
converged pristine relaxations. The page's choice is kept in the page's form
state, ``ui_state["uep_form"]``, under ``selected_source_structure_id``. A
choice counts only while it names one of those structures; otherwise the page
uses the host.
"""

from __future__ import annotations

from uuid import UUID

from mufinder.domain.enums import WorkflowStage
from mufinder.domain.models import CalculationDefinition, Structure
from mufinder.services.project_document import (
    ProjectDocument,
    active_definition,
    active_host_structure,
    completed_relaxation_results,
    has_completed_relaxation_result,
)

_FORM_KEY = "uep_form"
_SELECTED_KEY = "selected_source_structure_id"


def uep_source_structures(document: ProjectDocument) -> list[Structure]:
    """Return the active host, then its completed, converged pristine relaxations.

    Derived relaxations are sorted by label (case-folded, then id). Empty when
    the project has no active host.
    """

    host = active_host_structure(document)
    if host is None:
        return []
    completed_ids = completed_relaxation_results(document)
    derived = [
        structure
        for structure in document.structures.values()
        if structure.origin == "pristine_relaxation"
        and structure.parent_structure_id == host.id
        and structure.id in completed_ids
    ]
    derived.sort(key=lambda structure: (structure.label.casefold(), str(structure.id)))
    return [host, *derived]


def _resolve_offered(
    document: ProjectDocument, host: Structure, raw_id: object
) -> Structure | None:
    """Return the offered UEP source ``raw_id`` names for ``host``, or ``None``.

    Short-circuits when ``raw_id`` names ``host`` directly or fails structural
    eligibility, scanning ``document.results`` only for a pristine-relaxation
    child of ``host``.
    """

    if not isinstance(raw_id, str):
        return None
    try:
        structure_id = UUID(raw_id)
    except ValueError:
        return None
    if structure_id == host.id:
        return host
    candidate = document.structures.get(structure_id)
    if (
        candidate is None
        or candidate.origin != "pristine_relaxation"
        or candidate.parent_structure_id != host.id
    ):
        return None
    if not has_completed_relaxation_result(document, structure_id):
        return None
    return candidate


def _offered(document: ProjectDocument, raw_id: object) -> Structure | None:
    """Return the structure of :func:`uep_source_structures` that ``raw_id`` names."""

    host = active_host_structure(document)
    return None if host is None else _resolve_offered(document, host, raw_id)


def _stored_choice(document: ProjectDocument) -> object:
    raw_state = document.ui_state.get(_FORM_KEY, {})
    return raw_state.get(_SELECTED_KEY) if isinstance(raw_state, dict) else None


def selected_uep_source_structure(document: ProjectDocument) -> Structure | None:
    """Return the structure the UEP page has selected, else the first available one.

    A saved selection wins while it names one of :func:`uep_source_structures`;
    otherwise the first of them (the active host), or ``None`` when there is none.
    A structure of a host that is no longer active is not a choice.
    """

    host = active_host_structure(document)
    if host is None:
        return None
    raw_id = _stored_choice(document)
    if raw_id is None:
        return host
    selected = _resolve_offered(document, host, raw_id)
    return selected if selected is not None else host


def normalize_uep_source_selection(document: ProjectDocument) -> Structure | None:
    """Drop any unoffered ``selected_source_structure_id`` and return the resolved source.

    When ``ui_state["uep_form"]["selected_source_structure_id"]`` holds a value
    that does not name one of :func:`uep_source_structures`, removes that stale
    key so saving never persists a former host's or removed relaxation's id.
    Returns the same structure as :func:`selected_uep_source_structure`.
    """

    host = active_host_structure(document)
    raw_state = document.ui_state.get(_FORM_KEY)
    if not isinstance(raw_state, dict) or _SELECTED_KEY not in raw_state:
        return host
    raw_id = raw_state[_SELECTED_KEY]
    if raw_id is None:
        return host
    if host is not None:
        selected = _resolve_offered(document, host, raw_id)
        if selected is not None:
            return selected
    state = dict(raw_state)
    state.pop(_SELECTED_KEY, None)
    document.ui_state[_FORM_KEY] = state
    return host


def select_uep_source_structure(document: ProjectDocument, structure_id: str) -> None:
    """Keep ``structure_id`` as the UEP page's selection; an empty id clears it."""

    state = dict(document.ui_state.get(_FORM_KEY, {}))
    if structure_id:
        state[_SELECTED_KEY] = structure_id
    else:
        state.pop(_SELECTED_KEY, None)
    document.ui_state[_FORM_KEY] = state


def store_uep_form_state(document: ProjectDocument, state: dict) -> None:
    """Keep the UEP page's form ``state``, but never a source choice it cannot show.

    The page reports the structure its picker shows. While the picker is not yet
    filled for this project (empty, or still listing another project's
    structures, as when a saved form is restored on opening) that names no
    structure of :func:`uep_source_structures`. Such a report is never stored:
    the stored choice stays if it names one of those structures, and otherwise
    no choice is stored.
    """

    form = dict(state)
    if _SELECTED_KEY in form and _offered(document, form[_SELECTED_KEY]) is None:
        stored = _stored_choice(document)
        form[_SELECTED_KEY] = stored if _offered(document, stored) is not None else None
    document.ui_state[_FORM_KEY] = form


def uep_definition_for_structure(
    document: ProjectDocument,
    structure_id: UUID,
    *,
    active_key: str | None = None,
) -> CalculationDefinition | None:
    """Return the active UEP definition for ``structure_id``, or ``None``.

    Delegates to :func:`~mufinder.services.project_document.active_definition`
    filtered to ``input_structure_ids == [structure_id]``.
    """

    return active_definition(
        document,
        WorkflowStage.UEP,
        active_key=active_key,
        input_structure_id=structure_id,
    )


__all__ = [
    "normalize_uep_source_selection",
    "select_uep_source_structure",
    "selected_uep_source_structure",
    "store_uep_form_state",
    "uep_definition_for_structure",
    "uep_source_structures",
]
