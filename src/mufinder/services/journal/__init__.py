"""The Journal: a curated, day-grouped reading of a project's provenance records.

Callers import from this package; its modules split the work:

- ``model``: the document model (``JournalEntry``, ``JournalDocument`` and peers).
- ``formatting``: what every entry builder shares (workflow labels, day labels,
  parameter readers and ``_entry``).
- ``jobs``: job cards, with job outcomes folded into their submission's batch card.
- ``findings``: findings, the records of results that conclude a study.
- ``configuration``: imports, workflow configurations, adopted defaults and
  comparison tables, with the configuration detail lines.
- ``sites``: muon-site generation, staging, classification and transition states.
- ``builder``: ``build_journal``, ``findings_only`` and the details of an expanded card.
- ``export``: plain-text and Markdown rendering and export.
"""

from __future__ import annotations

from mufinder.services.journal.builder import (
    build_journal,
    entry_details,
    entry_meta_text,
    findings_only,
    recent_entries,
)
from mufinder.services.journal.configuration import SHOWN_SOURCE_NAMES_KEY
from mufinder.services.journal.export import (
    export_journal,
    render_journal_markdown,
    render_journal_text,
)
from mufinder.services.journal.formatting import (
    day_label,
    short_day_label,
    stamp_label,
    workflow_label,
)
from mufinder.services.journal.model import (
    JournalDay,
    JournalDetails,
    JournalDocument,
    JournalEntry,
    JournalJobRow,
    JournalJobTable,
)

__all__ = [
    "JournalDay",
    "JournalDetails",
    "JournalDocument",
    "JournalEntry",
    "JournalJobRow",
    "JournalJobTable",
    "SHOWN_SOURCE_NAMES_KEY",
    "build_journal",
    "day_label",
    "entry_details",
    "entry_meta_text",
    "export_journal",
    "findings_only",
    "recent_entries",
    "render_journal_markdown",
    "render_journal_text",
    "short_day_label",
    "stamp_label",
    "workflow_label",
]
