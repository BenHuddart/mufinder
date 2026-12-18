"""Controller for the Polarisation tab inside the unified Magnetic Fields page.

Owns all Polarisation orchestration off ``MainWindow``:
- Creating new simulations via :class:`~mufinder.app.polarisation_configure_dialog.PolarisationConfigureDialog`
  (from ``Simulate polarisation…`` on ``Local fields`` or ``New simulation…`` on
  ``Polarisation``), running off the GUI thread with cooperative cancellation,
  storing the simulation, switching to ``Polarisation``, selecting the row, and
  opening its non-modal :class:`~mufinder.app.polarisation_results_dialog.PolarisationResultsDialog`.
- Editing existing simulations (``Update simulation`` in place or ``Save as new``),
  duplicating, inline renaming, batch recalculating (skipping removed-source
  simulations with a clear status note), confirmed deletion, and data export.
- Per-simulation non-modal :class:`~mufinder.app.polarisation_results_dialog.PolarisationResultsDialog`
  lifecycle (reuse & raise, live refresh on mutations, auto-close on deletion,
  host switch, project close, or window shutdown).
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
import threading
from uuid import UUID, uuid4

import shiboken6
from PySide6.QtCore import QObject, Qt
from PySide6.QtWidgets import QDialog, QMessageBox, QWidget

from mufinder.app import workflow_table_utils
from mufinder.app.action_errors import run_guarded_action
from mufinder.app.blocking_call import BlockingCallCancelled, run_blocking_call
from mufinder.app.export_dialogs import (
    DATA_TEXT_FORMATS,
    ask_save_path,
    report_export_saved,
    write_export,
)
from mufinder.app.magnetic_field_widget import MagneticFieldWidget
from mufinder.app.magnetic_fields_controller import MagneticFieldsController
from mufinder.app.page_registry import PageRegistry
from mufinder.app.polarisation_configure_dialog import PolarisationConfigureDialog
from mufinder.app.polarisation_results_dialog import PolarisationResultsDialog
from mufinder.app.polarisation_tab_widget import PolarisationRowDisplay, PolarisationTabWidget
from mufinder.app.workflow_table_utils import DONT_CANCEL_TEXT, NO_VALUE_TEXT
from mufinder.domain.enums import WorkflowStage
from mufinder.domain.routes import LEGACY_POLARISATION_ROUTE, MAGNETIC_FIELDS_POLARISATION_ROUTE
from mufinder.domain.text import plural
from mufinder.persistence.codec import uuid_or_none
from mufinder.science.polarisation import PolarisationCancelledError, PolarisationError
from mufinder.services.magnetic_field_results import (
    UNRELAXED_RESULTS_NOTE,
    canonical_magnetic_field_owner,
)
from mufinder.services.polarisation_simulations import (
    PolarisationSimulationRecord,
    SimulationSource,
    SimulationSummary,
    duplicate_simulation_title,
    field_sources,
    format_experiment_summary,
    format_relaxation_summary,
    older_fields_note,
    older_method_sources,
    out_of_date_sources,
    polarisation_export_table,
    polarisation_simulation,
    polarisation_simulation_summaries,
    prepare_polarisation_simulation,
    remove_polarisation_simulation,
    removed_sources,
    rename_polarisation_simulation,
    run_prepared_polarisation_simulation,
    simulation_source_job_ids,
    stale_fields_note,
    stale_sources,
    store_polarisation_simulation,
)
from mufinder.services.project_document import ProjectDocument, active_host_structure
from mufinder.services.tabular_export import export_provenance, write_table_export

_MAX_INLINE_SOURCES = 3


@dataclass(frozen=True)
class PolarisationControllerDeps:
    """Window-side dependencies required by :class:`PolarisationController`."""

    document: Callable[[], ProjectDocument | None]
    dialog_parent: Callable[[], QWidget]
    persist_document: Callable[..., bool | None]
    refresh_navigator: Callable[[], None]
    refresh_journal: Callable[[], None]
    show_status: Callable[[str], None]
    show_polarisation_tab: Callable[[], None]
    show_local_fields_tab: Callable[[], None]
    shutting_down: Callable[[], bool]


def _safe_filename_stem(label: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in label.strip())
    return cleaned.strip("_") or "polarisation"


def _normalize_simulation_ids(simulation_ids: object) -> tuple[str, ...]:
    if isinstance(simulation_ids, str):
        return (simulation_ids,) if simulation_ids else ()
    if not isinstance(simulation_ids, Sequence):
        return ()
    seen: set[str] = set()
    ordered: list[str] = []
    for item in simulation_ids:
        if isinstance(item, str) and item and item not in seen:
            seen.add(item)
            ordered.append(item)
    return tuple(ordered)


def _format_sources_cells(sources: Sequence[SimulationSource]) -> tuple[str, str]:
    """Return ``(inline_text, full_text)`` describing ``sources`` with normalised shares."""

    if not sources:
        return NO_VALUE_TEXT, NO_VALUE_TEXT
    if len(sources) == 1:
        label = sources[0].title.strip() or sources[0].owner
        return label, label
    weights = [max(0.0, float(source.weight)) for source in sources]
    total = sum(weights)
    parts: list[str] = []
    for source, weight in zip(sources, weights, strict=True):
        label = source.title.strip() or source.owner
        if total > 0.0:
            pct = 100.0 * weight / total
            pct_text = f"{round(pct)}%" if abs(pct - round(pct)) < 0.05 else f"{pct:.1f}%"
            parts.append(f"{label} ({pct_text})")
        else:
            parts.append(label)
    full = ", ".join(parts)
    if len(parts) <= _MAX_INLINE_SOURCES:
        return full, full
    shown = ", ".join(parts[:_MAX_INLINE_SOURCES])
    return f"{shown}, + {len(parts) - _MAX_INLINE_SOURCES} more", full


def _stored_warnings(document: ProjectDocument, summary: SimulationSummary) -> tuple[str, ...]:
    result_uuid = uuid_or_none(summary.result_id)
    if result_uuid is None:
        return ()
    result = document.results.get(result_uuid)
    if result is None or not isinstance(result.data, Mapping):
        return ()
    raw = result.data.get("warnings")
    if not isinstance(raw, list):
        return ()
    return tuple(str(item).strip() for item in raw if str(item).strip())


class PolarisationController(QObject):
    """Orchestrates the Polarisation tab table, dialogs, and simulation runs."""

    def __init__(
        self,
        deps: PolarisationControllerDeps,
        view: PolarisationTabWidget,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._deps = deps
        self._view = view
        self._results_dialogs: dict[str, PolarisationResultsDialog] = {}
        self._last_document: ProjectDocument | None = None
        self._last_host_id: UUID | None = None
        self._shutting_down = False
        self._active_stop_event: threading.Event | None = None

        self._view.new_simulation_requested.connect(lambda: self.open_new_simulation())
        self._view.configure_requested.connect(self.open_configure_simulation)
        self._view.duplicate_requested.connect(self.duplicate_simulation)
        self._view.rename_requested.connect(self.rename_simulation)
        self._view.open_plot_requested.connect(self.open_results_dialog)
        self._view.recalculate_requested.connect(self.recalculate_simulations)
        self._view.export_requested.connect(self.export_simulation)
        self._view.delete_requested.connect(self.delete_simulations)
        self._view.go_to_local_fields_requested.connect(self._deps.show_local_fields_tab)

    # --- View & Results window lifecycle ------------------------------------

    def open_results_dialogs(self) -> dict[str, PolarisationResultsDialog]:
        """Return currently open non-modal results dialogs keyed by ``simulation_id``."""

        live: dict[str, PolarisationResultsDialog] = {}
        for sim_id, dialog in list(self._results_dialogs.items()):
            if shiboken6.isValid(dialog):
                live[sim_id] = dialog
            else:
                self._results_dialogs.pop(sim_id, None)
        return live

    def close_results_dialogs(self, simulation_ids: Sequence[str] | None = None) -> None:
        """Close open results dialogs (for ``simulation_ids``, or all open when ``None``)."""

        targets = (
            list(self._results_dialogs)
            if simulation_ids is None
            else [sid for sid in simulation_ids if sid in self._results_dialogs]
        )
        for sim_id in targets:
            dialog = self._results_dialogs.pop(sim_id, None)
            if dialog is not None and shiboken6.isValid(dialog):
                dialog.close()
                dialog.deleteLater()

    def close_all_dialogs(self) -> None:
        """Close every open non-modal :class:`PolarisationResultsDialog`."""

        self.close_results_dialogs(None)

    def _is_shutting_down(self) -> bool:
        return self._shutting_down or bool(self._deps.shutting_down())

    def shutdown(self) -> None:
        """Cancel any active simulation, suppress post-close persistence, and close all dialogs."""

        self._shutting_down = True
        stop_event = self._active_stop_event
        if stop_event is not None:
            stop_event.set()
        self.close_all_dialogs()

    def refresh_view(self) -> None:
        """Project ``document``'s active-host simulations onto the tab and refresh open plots."""

        document = self._deps.document()
        if document is None:
            self._last_document = None
            self._last_host_id = None
            self.close_all_dialogs()
            self._view.set_state(rows=(), has_completed_fields=False, has_host=False)
            return

        host_id = document.project.host_structure_id
        if document is not self._last_document or host_id != self._last_host_id:
            self.close_all_dialogs()
            self._last_document = document
            self._last_host_id = host_id

        host = active_host_structure(document)
        available_sources = field_sources(document)
        has_completed_fields = bool(available_sources)
        ready_owners = {
            canonical_magnetic_field_owner(document, src.owner) for src in available_sources
        }
        summaries = polarisation_simulation_summaries(document)
        display_rows = [
            self._build_row_display(document, summary, ready_owners=ready_owners)
            for summary in summaries
        ]
        self._view.set_state(
            rows=display_rows,
            has_completed_fields=has_completed_fields,
            has_host=host is not None,
        )

        active_sim_ids = {summary.simulation_id for summary in summaries}
        stale_dialog_ids = [sid for sid in list(self._results_dialogs) if sid not in active_sim_ids]
        if stale_dialog_ids:
            self.close_results_dialogs(stale_dialog_ids)
        for dialog in self.open_results_dialogs().values():
            dialog.refresh(document)

    def _build_row_display(
        self,
        document: ProjectDocument,
        summary: SimulationSummary,
        *,
        ready_owners: Collection[str] | None = None,
    ) -> PolarisationRowDisplay:
        sources_inline, sources_full = _format_sources_cells(summary.sources)
        experiment_text = format_experiment_summary(summary.settings)
        relaxation_text = format_relaxation_summary(summary.settings)
        stale = stale_sources(document, summary)
        removed = removed_sources(document, summary)
        out_of_date = out_of_date_sources(document, summary, ready_owners=ready_owners)
        older = older_method_sources(summary, document)
        warnings = _stored_warnings(document, summary)

        recalculate_blocked_tooltip = ""
        if removed:
            removed_names = ", ".join(source.title.strip() or source.owner for source in removed)
            status_text = "Stale (missing source)"
            status_key = "failed"
            recalculate_blocked_tooltip = (
                f"Cannot recalculate because the field results of {removed_names} were removed."
            )
        elif out_of_date:
            edited_names = ", ".join(source.title.strip() or source.owner for source in out_of_date)
            status_text = "Stale"
            status_key = "stopped"
            recalculate_blocked_tooltip = (
                f"Cannot recalculate because the local-field inputs of {edited_names} were edited. "
                "Recalculate them on Local fields first."
            )
        elif stale:
            status_text = "Stale"
            status_key = "stopped"
        else:
            status_text = "Current"
            status_key = "stopped" if older else "completed"
        if older:
            status_text += ", older method"
        if summary.estimate:
            status_text += ", estimate"
        if warnings:
            status_text += " ⚠"

        status_notes: list[str] = []
        if stale or removed or out_of_date:
            status_notes.append(stale_fields_note(stale, removed, out_of_date=out_of_date))
        if older:
            status_notes.append(older_fields_note(older, stale, removed))
        if summary.estimate:
            status_notes.append(UNRELAXED_RESULTS_NOTE)
        status_notes.extend(warnings)

        row_tooltip_lines = [
            f"Simulation: {summary.title}",
            f"Sources: {sources_full}",
            f"Experiment: {experiment_text}",
            f"Relaxation: {relaxation_text} · {summary.settings.end_time_us:g} μs",
        ]
        row_tooltip_lines.extend(status_notes)
        row_tooltip = "\n".join(row_tooltip_lines)

        return PolarisationRowDisplay(
            simulation_id=summary.simulation_id,
            title=summary.title,
            sources_text=sources_inline,
            sources_tooltip=f"Sources: {sources_full}"
            + ("\n" + "\n".join(status_notes) if status_notes else ""),
            experiment_text=experiment_text,
            experiment_tooltip=f"{experiment_text} · {summary.settings.end_time_us:g} μs",
            relaxation_text=relaxation_text,
            relaxation_tooltip=f"{relaxation_text} · {summary.settings.end_time_us:g} μs",
            status_text=status_text,
            status_key=status_key,
            status_tooltip="\n".join(status_notes) if status_notes else "Up to date.",
            row_tooltip=row_tooltip,
            can_recalculate=not removed and not out_of_date,
            stale=bool(stale or removed or out_of_date),
            has_warnings=bool(warnings or summary.estimate or older),
            recalculate_blocked_tooltip=recalculate_blocked_tooltip,
        )

    # --- Simulation creation & configuration --------------------------------

    def _confirm_cancel_simulation(self, parent: QWidget) -> bool:
        return workflow_table_utils.confirm_destructive(
            parent,
            "Cancel polarisation simulation",
            "Cancel the running polarisation simulation?",
            detail="The simulation will stop without saving a result.",
            accept_label="Cancel simulation",
            reject_label=DONT_CANCEL_TEXT,
        )

    def _run_simulation(
        self,
        document: ProjectDocument,
        *,
        title: str,
        settings,
        sources: Sequence[SimulationSource],
        simulation_id: str | None,
        description: str | None = None,
    ) -> PolarisationSimulationRecord | None:
        parent = self._deps.dialog_parent()
        try:
            request = prepare_polarisation_simulation(
                document,
                title=title,
                settings=settings,
                sources=sources,
                simulation_id=simulation_id,
            )
        except (PolarisationError, ValueError) as exc:
            QMessageBox.warning(parent, "Polarisation simulation failed", str(exc))
            return None

        cancel_event = threading.Event()
        self._active_stop_event = cancel_event
        try:
            return run_blocking_call(
                parent,
                lambda: run_prepared_polarisation_simulation(
                    request, should_stop=lambda: cancel_event.is_set() or self._is_shutting_down()
                ),
                title="Simulating polarisation",
                description=description or f"Simulating '{request.title}'…",
                cancellable=True,
                cancel_event=cancel_event,
                confirm_cancel=self._confirm_cancel_simulation,
            )
        except (BlockingCallCancelled, PolarisationCancelledError):
            if not self._is_shutting_down():
                self._deps.show_status("Cancelled polarisation simulation.")
            return None
        except (PolarisationError, ValueError) as exc:
            if not self._is_shutting_down():
                QMessageBox.warning(parent, "Polarisation simulation failed", str(exc))
            return None
        finally:
            if self._active_stop_event is cancel_event:
                self._active_stop_event = None

    def open_new_simulation(self, selected_source_ids: Sequence[str] | None = None) -> None:
        """Open :class:`PolarisationConfigureDialog` in create mode and run on acceptance."""

        run_guarded_action(
            "creating a polarisation simulation",
            self._open_new_simulation_impl,
            selected_source_ids,
            parent=self._deps.dialog_parent,
        )

    def _open_new_simulation_impl(self, selected_source_ids: Sequence[str] | None) -> None:
        document = self._deps.document()
        if document is None or self._is_shutting_down():
            return
        available = field_sources(document)
        if not available:
            self._deps.show_status(
                "Complete at least one local field calculation before simulating polarisation."
            )
            return

        preselected = None if selected_source_ids is None else list(selected_source_ids)
        dialog = PolarisationConfigureDialog(
            document,
            selected_source_ids=preselected,
            edit_mode=False,
            parent=self._deps.dialog_parent(),
        )
        try:
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return
            title = dialog.title()
            settings = dialog.settings()
            sim_sources = dialog.simulation_sources()
        finally:
            dialog.deleteLater()

        if self._is_shutting_down() or self._deps.document() is not document:
            return

        record = self._run_simulation(
            document,
            title=title,
            settings=settings,
            sources=sim_sources,
            simulation_id=None,
        )
        if record is None or self._is_shutting_down() or self._deps.document() is not document:
            return

        store_polarisation_simulation(document, record)
        self.refresh_view()
        self._deps.refresh_navigator()
        self._deps.refresh_journal()
        self._deps.show_polarisation_tab()
        self._view.select_simulations([record.simulation_id])
        saved = self._deps.persist_document(
            failure_message="Polarisation simulation was kept, but autosave failed."
        )
        if saved is not False:
            self._deps.show_status(
                f"Simulated '{record.title}' ({plural(len(record.simulation.static.site_labels), 'site')})."
            )
        self.open_results_dialog(record.simulation_id)

    def open_configure_simulation(self, simulation_id: str) -> None:
        """Open :class:`PolarisationConfigureDialog` in edit mode for ``simulation_id``."""

        run_guarded_action(
            "configuring polarisation simulation",
            self._open_configure_simulation_impl,
            simulation_id,
            parent=self._deps.dialog_parent,
        )

    def _open_configure_simulation_impl(self, simulation_id: str) -> None:
        document = self._deps.document()
        if document is None or not simulation_id or self._is_shutting_down():
            return
        summary = next(
            (
                item
                for item in polarisation_simulation_summaries(document, all_hosts=True)
                if item.simulation_id == simulation_id
            ),
            None,
        )
        if summary is None:
            return

        dialog = PolarisationConfigureDialog(
            document,
            initial_sources=summary.sources,
            settings=summary.settings,
            title=summary.title,
            edit_mode=True,
            edit_label=summary.title,
            parent=self._deps.dialog_parent(),
        )
        try:
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return
            mode = dialog.submit_mode()
            title = dialog.title()
            settings = dialog.settings()
            sim_sources = dialog.simulation_sources()
        finally:
            dialog.deleteLater()

        if self._is_shutting_down() or self._deps.document() is not document:
            return

        target_id = simulation_id if mode == "update" else None
        record = self._run_simulation(
            document,
            title=title,
            settings=settings,
            sources=sim_sources,
            simulation_id=target_id,
        )
        if record is None or self._is_shutting_down() or self._deps.document() is not document:
            return

        store_polarisation_simulation(document, record)
        self.refresh_view()
        self._deps.refresh_navigator()
        self._deps.refresh_journal()
        self._view.select_simulations([record.simulation_id], reveal_tab=(mode == "save_as_new"))
        saved = self._deps.persist_document(
            failure_message="Polarisation simulation was updated, but autosave failed."
        )
        if mode == "save_as_new":
            self._deps.show_polarisation_tab()
            if saved is not False:
                self._deps.show_status(f"Saved new polarisation simulation '{record.title}'.")
            self.open_results_dialog(record.simulation_id)
        elif saved is not False:
            self._deps.show_status(f"Updated polarisation simulation '{record.title}'.")

    # --- Duplicate, rename, recalculate, delete, export ---------------------

    def duplicate_simulation(self, simulation_id: str) -> None:
        """Create an immediate copy of ``simulation_id`` preserving settings, sources, and results."""

        run_guarded_action(
            "duplicating polarisation simulation",
            self._duplicate_simulation_impl,
            simulation_id,
            parent=self._deps.dialog_parent,
        )

    def _duplicate_simulation_impl(self, simulation_id: str) -> None:
        document = self._deps.document()
        if document is None or not simulation_id or self._is_shutting_down():
            return
        record = polarisation_simulation(document, simulation_id)
        if record is None:
            return
        existing_titles = [summary.title for summary in polarisation_simulation_summaries(document)]
        copy_title = duplicate_simulation_title(existing_titles, record.title)
        copy_record = PolarisationSimulationRecord(
            simulation_id=uuid4().hex,
            title=copy_title,
            settings=record.settings,
            sources=record.sources,
            simulation=record.simulation,
            site_source=record.site_source,
            host_structure_id=(
                record.host_structure_id
                if record.host_structure_id is not None
                else document.project.host_structure_id
            ),
        )
        store_polarisation_simulation(document, copy_record)
        self.refresh_view()
        self._view.select_simulations([copy_record.simulation_id])
        self._deps.refresh_navigator()
        self._deps.refresh_journal()
        saved = self._deps.persist_document(
            failure_message="Polarisation simulation was duplicated, but autosave failed."
        )
        if saved is not False:
            self._deps.show_status(f"Duplicated simulation as '{copy_title}'.")

    def rename_simulation(self, simulation_id: str, new_title: str) -> None:
        """Apply an inline label rename, reverting and refocusing on validation error."""

        run_guarded_action(
            "renaming polarisation simulation",
            self._rename_simulation_impl,
            simulation_id,
            new_title,
            parent=self._deps.dialog_parent,
        )

    def _rename_simulation_impl(self, simulation_id: str, new_title: str) -> None:
        document = self._deps.document()
        if document is None or not simulation_id or self._is_shutting_down():
            return
        summary = next(
            (
                item
                for item in polarisation_simulation_summaries(document, all_hosts=True)
                if item.simulation_id == simulation_id
            ),
            None,
        )
        if summary is None:
            return
        original_title = summary.title
        try:
            rename_polarisation_simulation(document, simulation_id, new_title)
        except (PolarisationError, ValueError) as exc:
            QMessageBox.warning(self._deps.dialog_parent(), "Cannot rename simulation", str(exc))
            self._view.revert_row_label(simulation_id, original_title)
            return
        self.refresh_view()
        self._deps.persist_document(
            failure_message="Simulation label was updated, but autosave failed."
        )

    def recalculate_simulations(self, simulation_ids: object) -> None:
        """Recalculate ``simulation_ids`` off the GUI thread, skipping removed-source simulations."""

        run_guarded_action(
            "recalculating polarisation simulations",
            self._recalculate_simulations_impl,
            simulation_ids,
            parent=self._deps.dialog_parent,
        )

    def _recalculate_simulations_impl(self, simulation_ids: object) -> None:
        document = self._deps.document()
        if document is None or self._is_shutting_down():
            return
        ids = _normalize_simulation_ids(simulation_ids)
        if not ids:
            return
        summaries_by_id = {
            summary.simulation_id: summary
            for summary in polarisation_simulation_summaries(document, all_hosts=True)
        }
        targets = [summaries_by_id[sid] for sid in ids if sid in summaries_by_id]
        if not targets:
            return

        ready_owners = {
            canonical_magnetic_field_owner(document, src.owner) for src in field_sources(document)
        }
        skipped_removed: list[SimulationSummary] = []
        skipped_out_of_date: list[SimulationSummary] = []
        candidates: list[SimulationSummary] = []
        for summary in targets:
            if removed_sources(document, summary):
                skipped_removed.append(summary)
            elif out_of_date_sources(document, summary, ready_owners=ready_owners):
                skipped_out_of_date.append(summary)
            else:
                candidates.append(summary)

        if not candidates:
            skip_parts: list[str] = []
            if skipped_removed:
                skip_parts.append(
                    f"skipped {plural(len(skipped_removed), 'simulation')} with removed field sources"
                )
            if skipped_out_of_date:
                skip_parts.append(
                    f"skipped {plural(len(skipped_out_of_date), 'simulation')} whose local-field "
                    "rows need recalculation on Local fields first"
                )
            if skip_parts:
                message = "; ".join(skip_parts)
                self._deps.show_status(message[0].upper() + message[1:] + ".")
            return

        failed_messages: list[str] = []
        succeeded = 0
        cancelled = False
        total = len(candidates)
        for index, summary in enumerate(candidates, start=1):
            if self._is_shutting_down() or self._deps.document() is not document:
                return
            try:
                request = prepare_polarisation_simulation(
                    document,
                    title=summary.title,
                    settings=summary.settings,
                    sources=summary.sources,
                    simulation_id=summary.simulation_id,
                )
            except (PolarisationError, ValueError) as exc:
                failed_messages.append(f"{summary.title}: {exc}")
                continue

            if self._is_shutting_down() or self._deps.document() is not document:
                return
            cancel_event = threading.Event()
            self._active_stop_event = cancel_event
            description = (
                f"Recalculating '{summary.title}' ({index} of {total})…"
                if total > 1
                else f"Recalculating '{summary.title}'…"
            )
            try:
                record = run_blocking_call(
                    self._deps.dialog_parent(),
                    lambda req=request, ev=cancel_event: run_prepared_polarisation_simulation(
                        req,
                        should_stop=lambda: ev.is_set() or self._is_shutting_down(),
                    ),
                    title="Recalculating polarisation",
                    description=description,
                    cancellable=True,
                    cancel_event=cancel_event,
                    confirm_cancel=self._confirm_cancel_simulation,
                )
            except (BlockingCallCancelled, PolarisationCancelledError):
                cancelled = True
                break
            except (PolarisationError, ValueError) as exc:
                failed_messages.append(f"{summary.title}: {exc}")
                continue
            finally:
                if self._active_stop_event is cancel_event:
                    self._active_stop_event = None

            if self._is_shutting_down() or self._deps.document() is not document:
                return
            store_polarisation_simulation(document, record)
            succeeded += 1
            self.refresh_view()

        if self._is_shutting_down() or self._deps.document() is not document:
            return
        self.refresh_view()
        self._deps.refresh_navigator()
        self._deps.refresh_journal()
        saved: bool | None = True
        if succeeded:
            saved = self._deps.persist_document(
                failure_message="Polarisation simulations were recalculated, but autosave failed."
            )

        if failed_messages:
            QMessageBox.warning(
                self._deps.dialog_parent(),
                "Recalculation failed",
                "\n".join(failed_messages),
            )
        if saved is False:
            return

        parts: list[str] = []
        if succeeded:
            parts.append(f"Recalculated {plural(succeeded, 'simulation')}")
        if skipped_removed:
            parts.append(
                f"skipped {plural(len(skipped_removed), 'simulation')} with removed field sources"
            )
        if skipped_out_of_date:
            parts.append(
                f"skipped {plural(len(skipped_out_of_date), 'simulation')} with out-of-date "
                "local-field rows"
            )
        if failed_messages:
            parts.append(f"{plural(len(failed_messages), 'simulation')} failed")
        if cancelled:
            parts.append(
                "cancelled remaining simulations" if succeeded else "cancelled recalculation"
            )
        if parts:
            message = "; ".join(parts)
            self._deps.show_status(message[0].upper() + message[1:] + ".")

    def delete_simulations(self, simulation_ids: object, already_confirmed: bool = False) -> None:
        """Confirm (unless ``already_confirmed``) and delete ``simulation_ids``."""

        run_guarded_action(
            "deleting polarisation simulations",
            self._delete_simulations_impl,
            simulation_ids,
            bool(already_confirmed),
            parent=self._deps.dialog_parent,
        )

    def _delete_simulations_impl(self, simulation_ids: object, already_confirmed: bool) -> None:
        document = self._deps.document()
        if document is None or self._is_shutting_down():
            return
        requested = _normalize_simulation_ids(simulation_ids)
        summaries_by_id = {
            summary.simulation_id: summary
            for summary in polarisation_simulation_summaries(document, all_hosts=True)
        }
        ids = tuple(sid for sid in requested if sid in summaries_by_id)
        if not ids:
            return

        if not already_confirmed:
            if len(ids) == 1:
                title = summaries_by_id[ids[0]].title.strip()
                confirmed = workflow_table_utils.confirm_destructive(
                    self._deps.dialog_parent(),
                    "Delete simulation",
                    f"Delete '{title}'?" if title else "Delete this simulation?",
                    detail="Its traces and settings will be deleted from the project.",
                    accept_label="Delete simulation",
                    reject_label="Keep",
                )
            else:
                confirmed = workflow_table_utils.confirm_destructive(
                    self._deps.dialog_parent(),
                    "Delete simulations",
                    f"Delete {plural(len(ids), 'polarisation simulation')}?",
                    detail="Their traces and settings will be deleted from the project.",
                    accept_label=f"Delete {len(ids)} simulations",
                    reject_label="Keep",
                )
            if not confirmed:
                return

        first_removed_index = self._view.first_row_index_for_ids(ids)
        self.close_results_dialogs(ids)
        for sim_id in ids:
            remove_polarisation_simulation(document, sim_id)
        self.refresh_view()
        self._view.focus_after_removal(first_removed_index)
        self._deps.refresh_navigator()
        saved = self._deps.persist_document(
            failure_message="Polarisation simulations were deleted, but autosave failed."
        )
        if saved is not False:
            self._deps.show_status(f"Deleted {plural(len(ids), 'polarisation simulation')}.")

    def export_simulation(self, simulation_id: str) -> None:
        """Export ``simulation_id``'s traces and spectrum through ``export_dialogs``."""

        run_guarded_action(
            "exporting polarisation data",
            self._export_simulation_impl,
            simulation_id,
            parent=self._deps.dialog_parent,
        )

    def _export_simulation_impl(self, simulation_id: str) -> None:
        document = self._deps.document()
        if document is None or not simulation_id or self._is_shutting_down():
            return
        record = polarisation_simulation(document, simulation_id)
        if record is None:
            return
        parent = self._deps.dialog_parent()
        path = ask_save_path(
            parent,
            "Export polarisation",
            f"{_safe_filename_stem(record.title)}.dat",
            DATA_TEXT_FORMATS,
        )
        if path is None:
            return

        def _write(target: Path) -> None:
            export = polarisation_export_table(
                record,
                provenance=export_provenance(document, simulation_source_job_ids(document, record)),
                stale=stale_sources(document, record),
                removed=removed_sources(document, record),
                older=older_method_sources(record, document),
            )
            write_table_export(export, target)

        if not write_export(parent, path, _write):
            return
        report_export_saved(parent, path)

    # --- Non-modal Results dialog management --------------------------------

    def open_results_dialog(self, simulation_id: str) -> PolarisationResultsDialog | None:
        """Open (or raise & focus) the non-modal results dialog for ``simulation_id``."""

        return run_guarded_action(
            "opening polarisation results",
            self._open_results_dialog_impl,
            simulation_id,
            parent=self._deps.dialog_parent,
        )

    def _open_results_dialog_impl(self, simulation_id: str) -> PolarisationResultsDialog | None:
        document = self._deps.document()
        if document is None or not simulation_id or self._is_shutting_down():
            return None
        existing = self._results_dialogs.get(simulation_id)
        if existing is not None and shiboken6.isValid(existing):
            existing.refresh(document)
            existing.show()
            existing.raise_()
            existing.activateWindow()
            return existing
        exists = any(
            item.simulation_id == simulation_id
            for item in polarisation_simulation_summaries(document, all_hosts=True)
        )
        if not exists:
            return None
        dialog = PolarisationResultsDialog(
            document,
            simulation_id,
            on_configure=self.open_configure_simulation,
            on_recalculate=lambda sid: self.recalculate_simulations((sid,)),
            parent=self._deps.dialog_parent(),
        )
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        dialog.finished.connect(
            lambda _code, key=simulation_id: self._results_dialogs.pop(key, None)
        )
        self._results_dialogs[simulation_id] = dialog
        dialog.show()
        return dialog


@dataclass(frozen=True)
class MagneticFieldsPage:
    """Both tabs share a page and are refreshed together."""

    view: MagneticFieldWidget
    fields: MagneticFieldsController
    polarisation: PolarisationController

    def refresh(self) -> None:
        self.fields.refresh_view()
        self.polarisation.refresh_view()


def register_magnetic_fields_routes(
    registry: PageRegistry,
    view: MagneticFieldWidget,
    magnetic_fields: MagneticFieldsController,
    polarisation: PolarisationController,
) -> None:
    """Register a page whose widget and controllers already exist."""
    page = MagneticFieldsPage(view, magnetic_fields, polarisation)
    register_lazy_magnetic_fields_routes(registry, lambda: page)


def register_lazy_magnetic_fields_routes(
    registry: PageRegistry, page: Callable[[], MagneticFieldsPage]
) -> None:
    """Resolve both tabs and the legacy route to one lazily constructed page."""

    def _view() -> MagneticFieldWidget:
        return page().view

    def _show_local_fields() -> None:
        current = page()
        current.refresh()
        current.view.show_local_fields_tab()

    def _show_polarisation() -> None:
        current = page()
        current.refresh()
        current.view.show_polarisation_tab()

    registry.register(WorkflowStage.MAGNETIC_FIELD, _view, on_show=_show_local_fields, lazy=True)
    for route in (MAGNETIC_FIELDS_POLARISATION_ROUTE, LEGACY_POLARISATION_ROUTE):
        registry.register(
            route,
            _view,
            on_show=_show_polarisation,
            navigator_route="magnetic_fields",
            lazy=True,
        )


__all__ = [
    "MagneticFieldsPage",
    "PolarisationController",
    "PolarisationControllerDeps",
    "register_magnetic_fields_routes",
    "register_lazy_magnetic_fields_routes",
]
