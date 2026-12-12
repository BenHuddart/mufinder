"""The Journal's document model: entries, their details, days and the document."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from uuid import UUID


@dataclass(frozen=True, slots=True)
class JournalJobRow:
    """What the Journal knows about one job of a submitted batch.

    ``status`` is ``submitted`` until a terminal record arrives, then that
    record's outcome: ``completed``, ``failed``, ``stopped`` or ``cancelled``.
    """

    label: str
    status: str
    total_energy: float | None = None
    max_force: float | None = None
    warnings_count: int | None = None
    failure_reason: str | None = None


@dataclass(frozen=True, slots=True)
class JournalJobTable:
    """A table on an expanded card as display text, in column order.

    ``name`` says what it holds, for assistive technology; columns from
    ``first_number_column`` on hold numbers and align right.
    """

    headers: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]
    name: str = "Calculations in this batch"
    first_number_column: int = 2


@dataclass(frozen=True, slots=True)
class JournalEntry:
    """One user-facing journal entry derived from provenance.

    ``body`` is the curated text exports print. ``summary`` is the shorter line a
    collapsed card shows when it differs from the body (see :attr:`card_summary`).
    ``detail_lines``, ``job_rows`` and ``table`` feed :func:`entry_details`:
    ``job_column`` heads the first column of the job table, whose energy and
    force columns are there only for a ``relaxation_batch``; a finding's own
    numbers come as ``table``. ``route`` is the navigator route of the page
    ``open_label`` opens. ``is_finding`` marks a finding, a result that concludes
    a step of a study; :func:`~mufinder.services.journal.findings_only` keeps
    only those.
    """

    timestamp: datetime
    stamp_kind: str
    title: str
    body: str
    workflow_label: str | None
    linked_entity_ids: tuple[UUID, ...] = ()
    linked_job_id: UUID | None = None
    job_rows: tuple[JournalJobRow, ...] = ()
    summary: str = ""
    detail_lines: tuple[str, ...] = ()
    job_column: str = "Calculation"
    route: str | None = None
    open_label: str | None = None
    table: JournalJobTable | None = None
    is_finding: bool = False
    relaxation_batch: bool = False

    @property
    def card_summary(self) -> str:
        """The one line a collapsed card shows under its title."""

        return self.summary or self.body


@dataclass(frozen=True, slots=True)
class JournalDetails:
    """What an expanded card shows: the exact time, logged details and any job table."""

    exact_time: str
    lines: tuple[str, ...] = ()
    job_table: JournalJobTable | None = None


@dataclass(frozen=True, slots=True)
class JournalDay:
    """Journal entries grouped under one calendar-day heading."""

    date_label: str
    entries: tuple[JournalEntry, ...] = ()


@dataclass(frozen=True, slots=True)
class JournalDocument:
    """Stable journal model for UI rendering and export."""

    project_name: str
    days: tuple[JournalDay, ...] = ()
