"""Controller for the unified Magnetic Fields workflow page.

Owns all Magnetic Fields orchestration off ``MainWindow``:
- Row CRUD (``Add sites…`` via Site catalogue, ``Add manual site…``, inline
  label edits, magnetic-structure & sample assignment, multi-row parameter
  configuration, duplication, and confirmed removal).
- Project asset managers (``MagneticStructureManagerDialog`` and
  ``SampleEditorDialog`` in manage and select modes).
- Off-GUI-thread batch calculations via :func:`~mufinder.app.blocking_call.run_blocking_call`
  with confirmed cancellation (``DONT_CANCEL_TEXT``).
- Per-row non-modal :class:`~mufinder.app.magnetic_field_results_dialog.MagneticFieldResultsDialog`
  lifecycle (reuse, refresh on changes, auto-close on row removal, host switch,
  or project close).
- Secondary single-site dialogs (``Dipolar tensor…`` and ``Nuclear widths…``).
- ``Simulate polarisation…`` hand-off to :class:`~mufinder.app.polarisation_controller.PolarisationController`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import threading
from uuid import UUID

import shiboken6
from PySide6.QtCore import QObject, Qt
from PySide6.QtWidgets import QDialog, QMessageBox, QWidget

from mufinder.app import muon_sites_dialog, workflow_table_utils
from mufinder.app.action_errors import run_guarded_action
from mufinder.app.blocking_call import BlockingCallCancelled, run_blocking_call
from mufinder.app.magnetic_analysis_dialogs import DipolarTensorDialog, NuclearRelaxationDialog
from mufinder.app.magnetic_field_configure_dialog import (
    MagneticFieldConfigureDialog,
    ManualMuonSiteDialog,
)
from mufinder.app.magnetic_field_results_dialog import MagneticFieldResultsDialog
from mufinder.app.magnetic_field_widget import MagneticFieldRowDisplay, MagneticFieldWidget
from mufinder.app.magnetic_structure_manager_dialog import MagneticStructureManagerDialog
from mufinder.app.sample_editor_dialog import SampleEditorDialog
from mufinder.app.workflow_table_utils import (
    DONT_CANCEL_TEXT,
    make_message_box_resizable,
)
from mufinder.domain.models import (
    STOPPING_SITE_UEP_ORIGIN,
    MagneticFieldRow,
    magnetic_field_row_owner,
)
from mufinder.domain.text import plural, quote_control
from mufinder.science.ase_bridge import host_elements
from mufinder.science.magnetic_fields import MagneticFieldError
from mufinder.science.magnetic_structure import MagneticStructureError, MagneticStructureModel
from mufinder.services.magnetic_field_calculation import (
    prepare_dipolar_tensor_calculation,
    prepare_nuclear_relaxation_calculation,
    run_prepared_dipolar_tensor_calculation,
    run_prepared_magnetic_field_calculation,
    run_prepared_nuclear_relaxation_calculation,
)
from mufinder.services.magnetic_field_results import (
    MAGNETIC_FIELD_RESULT_TYPE,
    UNRELAXED_SITE_NOTE,
    attach_magnetic_field_results,
    owner_host_moments_moved,
)
from mufinder.services.magnetic_field_rows import (
    MagneticFieldRowStatus,
    add_manual_row,
    add_row_from_stopping_site,
    apply_magnetic_field_configure_patch,
    duplicate_row,
    list_magnetic_field_rows,
    magnetic_field_row_result,
    magnetic_field_row_status_detail,
    prepare_magnetic_field_calculation_for_row,
    record_row_calculation_error,
    remove_rows,
    row_fractional_position,
    row_has_custom_parameters,
    row_has_relaxed_structure,
    row_muon_site_option,
    row_site_text,
    store_row_dipolar_tensor_result,
    store_row_field_result,
    store_row_nuclear_relaxation_result,
    summarize_row_field_result,
    update_row,
)
from mufinder.services.magnetic_samples import list_samples
from mufinder.services.magnetic_structures import (
    list_magnetic_structures,
    magnetic_structure_model,
)
from mufinder.services.project_document import ProjectDocument, active_host_structure
from mufinder.services.stopping_sites import (
    SiteSelectionRequest,
    reconcile_after_magnetic_field_change,
    sites_leaving_catalogue_for_magnetic_rows,
    stopping_site_by_key,
)

_CALCULABLE_STATUSES = frozenset(
    {
        MagneticFieldRowStatus.READY,
        MagneticFieldRowStatus.EDITED,
        MagneticFieldRowStatus.COMPLETED,
        MagneticFieldRowStatus.FAILED,
    }
)


@dataclass(frozen=True)
class MagneticFieldsDeps:
    """Window-side dependencies required by :class:`MagneticFieldsController`."""

    document: Callable[[], ProjectDocument | None]
    dialog_parent: Callable[[], QWidget]
    persist_document: Callable[..., bool | None]
    refresh_navigator: Callable[[], None]
    refresh_journal: Callable[[], None]
    refresh_polarisation: Callable[[], None]
    show_status: Callable[[str], None]
    show_page: Callable[[str], object]
    open_polarisation_for_owners: Callable[[Sequence[str]], None]
    shutting_down: Callable[[], bool]


def _format_fractional_coords(pos: tuple[float, float, float]) -> str:
    return f"({pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f})"


def _site_display(document: ProjectDocument, row: MagneticFieldRow) -> tuple[str, str, bool]:
    """Return ``(site_text, site_tooltip, is_stale)`` for ``row``."""

    pos = row_fractional_position(document, row)
    pos_text = _format_fractional_coords(pos) if pos is not None else "unavailable"
    display = row_site_text(document, row)
    if row.stopping_site_id is not None:
        site = document.stopping_sites.get(row.stopping_site_id)
        if site is None:
            return (
                display,
                "The selected stopping site is no longer in the project.",
                True,
            )
        name = site.name.strip() or "Muon site"
        is_uep = site.origin_kind == STOPPING_SITE_UEP_ORIGIN
        lines = [f"Site: {name}", f"Fractional position: {pos_text}"]
        if is_uep:
            lines.append(UNRELAXED_SITE_NOTE)
        if site.stale_reason:
            lines.append(f"Stale: {site.stale_reason}")
        return display, "\n".join(lines), bool(site.stale_reason)
    return (
        display,
        f"Manual host-cell fractional coordinates: {pos_text}",
        False,
    )


class MagneticFieldsController(QObject):
    """Orchestrates the unified Magnetic Fields table, dialogs, and calculations."""

    def __init__(
        self,
        deps: MagneticFieldsDeps,
        view: MagneticFieldWidget,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._deps = deps
        self._view = view
        self._results_dialogs: dict[UUID, MagneticFieldResultsDialog] = {}
        self._last_document: ProjectDocument | None = None
        self._last_host_id: UUID | None = None

        self._view.manage_magnetic_structures_requested.connect(self.manage_magnetic_structures)
        self._view.manage_samples_requested.connect(self.manage_samples)
        self._view.add_sites_requested.connect(self.add_sites)
        self._view.add_manual_site_requested.connect(self.add_manual_site)
        self._view.row_renamed.connect(self.rename_row)
        self._view.magnetic_structure_assigned.connect(self.assign_magnetic_structure)
        self._view.sample_assigned.connect(self.assign_sample)
        self._view.configure_requested.connect(self.configure_rows)
        self._view.duplicate_requested.connect(self.duplicate_row)
        self._view.remove_requested.connect(self.remove_rows)
        self._view.calculate_requested.connect(self.calculate_rows)
        self._view.open_results_requested.connect(self.open_results)
        self._view.dipolar_tensor_requested.connect(self.open_dipolar_tensor)
        self._view.nuclear_widths_requested.connect(self.open_nuclear_widths)
        self._view.inspect_failure_requested.connect(self.inspect_failure)
        self._view.open_polarisation_requested.connect(self.open_polarisation)
        self._view.set_removal_detail_provider(self.removal_detail_for_rows)

    # --- View & Results window lifecycle ------------------------------------

    def open_results_dialogs(self) -> dict[UUID, MagneticFieldResultsDialog]:
        """Return currently open non-modal results windows keyed by ``row_id``."""

        live: dict[UUID, MagneticFieldResultsDialog] = {}
        for row_id, dialog in list(self._results_dialogs.items()):
            if shiboken6.isValid(dialog):
                live[row_id] = dialog
            else:
                self._results_dialogs.pop(row_id, None)
        return live

    def close_results_windows(self, row_ids: Sequence[UUID] | None = None) -> None:
        """Close open results windows (for ``row_ids``, or every open window when ``None``)."""

        targets = (
            list(self._results_dialogs)
            if row_ids is None
            else [rid for rid in row_ids if rid in self._results_dialogs]
        )
        for row_id in targets:
            dialog = self._results_dialogs.pop(row_id, None)
            if dialog is not None and shiboken6.isValid(dialog):
                dialog.close()
                dialog.deleteLater()

    def refresh_view(self) -> None:
        """Project ``document``'s active-host rows onto the table and refresh open results windows."""

        document = self._deps.document()
        if document is None:
            self._last_document = None
            self._last_host_id = None
            self.close_results_windows()
            self._view.set_state(rows=(), magnetic_structures=(), samples=(), has_host=False)
            return

        host_id = document.project.host_structure_id
        if document is not self._last_document or host_id != self._last_host_id:
            self.close_results_windows()
            self._last_document = document
            self._last_host_id = host_id

        host = active_host_structure(document)
        structures = [
            (entry.id, entry.name)
            for entry in list_magnetic_structures(document, host_structure_id=host_id)
        ]
        samples = [
            (entry.id, entry.name) for entry in list_samples(document, host_structure_id=host_id)
        ]
        rows = list_magnetic_field_rows(document, host_structure_id=host_id)
        display_rows = [
            self._build_row_display(document, row, has_host=host is not None) for row in rows
        ]
        self._view.set_state(
            rows=display_rows,
            magnetic_structures=structures,
            samples=samples,
            has_host=host is not None,
        )

        active_row_ids = {row.id for row in rows}
        stale_dialog_ids = [rid for rid in list(self._results_dialogs) if rid not in active_row_ids]
        if stale_dialog_ids:
            self.close_results_windows(stale_dialog_ids)
        for dialog in self.open_results_dialogs().values():
            dialog.refresh(document)

    def _build_row_display(
        self,
        document: ProjectDocument,
        row: MagneticFieldRow,
        *,
        has_host: bool,
    ) -> MagneticFieldRowDisplay:
        status_info = magnetic_field_row_status_detail(document, row)
        site_text, site_tooltip, site_stale = _site_display(document, row)
        summary = summarize_row_field_result(document, row)
        field_record = magnetic_field_row_result(document, row.id, MAGNETIC_FIELD_RESULT_TYPE)
        pos = row_fractional_position(document, row)
        return MagneticFieldRowDisplay(
            row_id=row.id,
            label=row.label,
            site_text=site_text,
            site_tooltip=site_tooltip,
            magnetic_structure_id=row.magnetic_structure_id,
            sample_id=row.sample_id,
            status=status_info.status.value,
            status_reason=status_info.reason,
            field_text=summary.text,
            field_tooltip=summary.tooltip,
            configured=row_has_custom_parameters(row),
            has_result=field_record is not None,
            has_error=bool(row.last_error.strip()),
            can_calculate=status_info.status in _CALCULABLE_STATUSES,
            can_open_analysis=has_host and pos is not None,
            stale=site_stale or status_info.status == MagneticFieldRowStatus.STALE,
        )

    # --- Row CRUD -----------------------------------------------------------

    def add_sites(self) -> None:
        """Open the Site catalogue in select mode (allowing unrelaxed and repeated sites)."""

        run_guarded_action(
            "adding sites to Magnetic Fields",
            self._add_sites_impl,
            parent=self._deps.dialog_parent,
        )

    def _add_sites_impl(self) -> None:
        document = self._deps.document()
        if document is None or self._deps.shutting_down():
            return
        host = active_host_structure(document)
        if host is None:
            QMessageBox.information(
                self._deps.dialog_parent(),
                "Host structure required",
                "Load a host structure before adding muon sites.",
            )
            return

        listed_keys = frozenset(
            site.source_key
            for row in list_magnetic_field_rows(document)
            if row.stopping_site_id is not None
            and (site := document.stopping_sites.get(row.stopping_site_id)) is not None
            and site.source_key
        )
        request = SiteSelectionRequest(
            prompt="Select sites for magnetic fields",
            on_page=listed_keys,
            many=True,
            verb="Add",
            allow_unrelaxed=True,
            allow_already_selected=True,
        )
        choice = muon_sites_dialog.choose_sites(
            document,
            request,
            parent=self._deps.dialog_parent(),
        )
        if choice.requested_route:
            self._deps.show_page(choice.requested_route)
            return
        if not choice.keys:
            return

        added_ids: list[UUID] = []
        for key in choice.keys:
            site = stopping_site_by_key(document, key)
            if site is None:
                continue
            row = add_row_from_stopping_site(document, site.id, disambiguate_label=True)
            added_ids.append(row.id)
        if not added_ids:
            return
        reconcile_after_magnetic_field_change(document)
        self.refresh_view()
        self._view.select_rows_for_keys(added_ids)
        self._deps.refresh_navigator()
        saved = self._deps.persist_document(
            failure_message="Sites were added to Magnetic Fields, but autosave failed."
        )
        if saved is not False:
            self._deps.show_status(f"Added {plural(len(added_ids), 'site')} to Magnetic Fields.")

    def add_manual_site(self) -> None:
        """Open :class:`ManualMuonSiteDialog` and append a manual calculation row."""

        run_guarded_action(
            "adding a manual muon site",
            self._add_manual_site_impl,
            parent=self._deps.dialog_parent,
        )

    def _add_manual_site_impl(self) -> None:
        document = self._deps.document()
        if document is None or self._deps.shutting_down():
            return
        host = active_host_structure(document)
        if host is None:
            QMessageBox.information(
                self._deps.dialog_parent(),
                "Host structure required",
                "Load a host structure before adding a manual muon site.",
            )
            return
        dialog = ManualMuonSiteDialog(
            host,
            document=document,
            parent=self._deps.dialog_parent(),
        )
        try:
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return
            label = dialog.site_label()
            coords = dialog.fractional_position()
        finally:
            dialog.deleteLater()
        row = add_manual_row(
            document,
            coords,
            label=label,
            host_structure_id=host.id,
            disambiguate_label=True,
        )
        self.refresh_view()
        self._view.select_rows_for_keys([row.id])
        self._deps.refresh_navigator()
        saved = self._deps.persist_document(
            failure_message="Manual muon site was added, but autosave failed."
        )
        if saved is not False:
            self._deps.show_status(f"Added manual site '{row.label}'.")

    def rename_row(self, row_id: object, new_label: str) -> None:
        """Apply an inline label edit, reverting and refocusing on validation error."""

        run_guarded_action(
            "renaming calculation row",
            self._rename_row_impl,
            row_id,
            new_label,
            parent=self._deps.dialog_parent,
        )

    def _rename_row_impl(self, row_id: object, new_label: str) -> None:
        document = self._deps.document()
        if document is None or not isinstance(row_id, UUID) or self._deps.shutting_down():
            return
        row = document.magnetic_field_rows.get(row_id)
        if row is None:
            return
        original_label = row.label
        try:
            update_row(document, row_id, label=new_label)
        except ValueError as exc:
            QMessageBox.warning(self._deps.dialog_parent(), "Cannot rename row", str(exc))
            self._view.revert_row_label(row_id, original_label)
            return
        self.refresh_view()
        self._deps.refresh_polarisation()
        self._deps.persist_document(
            failure_message="Calculation row label was updated, but autosave failed."
        )

    def assign_magnetic_structure(self, row_ids: object, structure_id: object) -> None:
        """Assign ``structure_id`` (or ``None``) to every row in ``row_ids``."""

        run_guarded_action(
            "assigning magnetic structure",
            self._assign_magnetic_structure_impl,
            row_ids,
            structure_id,
            parent=self._deps.dialog_parent,
        )

    def _assign_magnetic_structure_impl(self, row_ids: object, structure_id: object) -> None:
        document = self._deps.document()
        if document is None or self._deps.shutting_down():
            return
        ids = tuple(
            rid
            for rid in (row_ids if isinstance(row_ids, Sequence) else ())
            if isinstance(rid, UUID)
        )
        if not ids:
            return
        target_struct = structure_id if isinstance(structure_id, UUID) else None
        updated = 0
        for rid in ids:
            if rid not in document.magnetic_field_rows:
                continue
            update_row(document, rid, magnetic_structure_id=target_struct)
            updated += 1
        if not updated:
            return
        self.refresh_view()
        self._deps.refresh_navigator()
        self._deps.refresh_polarisation()
        saved = self._deps.persist_document(
            failure_message="Magnetic structure assignment was updated, but autosave failed."
        )
        if saved is not False and updated > 1:
            self._deps.show_status(f"Updated magnetic structure on {plural(updated, 'row')}.")

    def assign_sample(self, row_ids: object, sample_id: object) -> None:
        """Assign ``sample_id`` (or ``None``) to every row in ``row_ids``."""

        run_guarded_action(
            "assigning sample",
            self._assign_sample_impl,
            row_ids,
            sample_id,
            parent=self._deps.dialog_parent,
        )

    def _assign_sample_impl(self, row_ids: object, sample_id: object) -> None:
        document = self._deps.document()
        if document is None or self._deps.shutting_down():
            return
        ids = tuple(
            rid
            for rid in (row_ids if isinstance(row_ids, Sequence) else ())
            if isinstance(rid, UUID)
        )
        if not ids:
            return
        target_sample = sample_id if isinstance(sample_id, UUID) else None
        updated = 0
        for rid in ids:
            if rid not in document.magnetic_field_rows:
                continue
            update_row(document, rid, sample_id=target_sample)
            updated += 1
        if not updated:
            return
        self.refresh_view()
        self._deps.refresh_polarisation()
        saved = self._deps.persist_document(
            failure_message="Sample assignment was updated, but autosave failed."
        )
        if saved is not False and updated > 1:
            self._deps.show_status(f"Updated sample on {plural(updated, 'row')}.")

    def manage_magnetic_structures(
        self, target_row_ids: object = (), select_mode: bool = False
    ) -> None:
        """Open :class:`MagneticStructureManagerDialog` in manage or select mode."""

        run_guarded_action(
            "managing magnetic structures",
            self._manage_magnetic_structures_impl,
            target_row_ids,
            bool(select_mode),
            parent=self._deps.dialog_parent,
        )

    def _manage_magnetic_structures_impl(self, target_row_ids: object, select_mode: bool) -> None:
        document = self._deps.document()
        if document is None or self._deps.shutting_down():
            return
        host = active_host_structure(document)
        ids = tuple(
            rid
            for rid in (target_row_ids if isinstance(target_row_ids, Sequence) else ())
            if isinstance(rid, UUID)
        )
        initial_id: UUID | None = None
        if ids and (first_row := document.magnetic_field_rows.get(ids[0])) is not None:
            initial_id = first_row.magnetic_structure_id

        dialog = MagneticStructureManagerDialog(
            document=document,
            source_structure=host,
            initial_structure_id=initial_id,
            select_mode=select_mode,
            parent=self._deps.dialog_parent(),
        )
        try:
            dialog.exec()
            chosen_id = dialog.selected_magnetic_structure_id() if select_mode else None
        finally:
            dialog.deleteLater()

        if chosen_id is not None and ids:
            for rid in ids:
                if rid in document.magnetic_field_rows:
                    update_row(document, rid, magnetic_structure_id=chosen_id)
        self.refresh_view()
        self._deps.refresh_navigator()
        self._deps.refresh_polarisation()
        self._deps.persist_document(
            failure_message="Magnetic structures were updated, but autosave failed."
        )

    def manage_samples(self, target_row_ids: object = (), select_mode: bool = False) -> None:
        """Open :class:`SampleEditorDialog` in manage or select mode."""

        run_guarded_action(
            "managing samples",
            self._manage_samples_impl,
            target_row_ids,
            bool(select_mode),
            parent=self._deps.dialog_parent,
        )

    def _manage_samples_impl(self, target_row_ids: object, select_mode: bool) -> None:
        document = self._deps.document()
        if document is None or self._deps.shutting_down():
            return
        host = active_host_structure(document)
        ids = tuple(
            rid
            for rid in (target_row_ids if isinstance(target_row_ids, Sequence) else ())
            if isinstance(rid, UUID)
        )
        initial_id: UUID | None = None
        if ids and (first_row := document.magnetic_field_rows.get(ids[0])) is not None:
            initial_id = first_row.sample_id

        dialog = SampleEditorDialog(
            document=document,
            source_structure=host,
            initial_sample_id=initial_id,
            select_mode=select_mode,
            parent=self._deps.dialog_parent(),
        )
        try:
            dialog.exec()
            chosen_id = dialog.selected_sample_id() if select_mode else None
        finally:
            dialog.deleteLater()

        if chosen_id is not None and ids:
            for rid in ids:
                if rid in document.magnetic_field_rows:
                    update_row(document, rid, sample_id=chosen_id)
        self.refresh_view()
        self._deps.refresh_polarisation()
        self._deps.persist_document(failure_message="Samples were updated, but autosave failed.")

    def configure_rows(self, row_ids: object) -> None:
        """Open :class:`MagneticFieldConfigureDialog` for one or more rows."""

        run_guarded_action(
            "configuring magnetic field parameters",
            self._configure_rows_impl,
            row_ids,
            parent=self._deps.dialog_parent,
        )

    def _configure_rows_impl(self, row_ids: object) -> None:
        document = self._deps.document()
        if document is None or self._deps.shutting_down():
            return
        ids = tuple(
            rid
            for rid in (row_ids if isinstance(row_ids, Sequence) else ())
            if isinstance(rid, UUID)
        )
        rows = [row for rid in ids if (row := document.magnetic_field_rows.get(rid)) is not None]
        if not rows:
            return
        dialog = MagneticFieldConfigureDialog(
            document,
            rows,
            parent=self._deps.dialog_parent(),
        )
        try:
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return
            patch = dialog.patch()
        finally:
            dialog.deleteLater()

        if not patch.changed_fields:
            return
        try:
            outcome = apply_magnetic_field_configure_patch(
                document, [row.id for row in rows], patch
            )
        except ValueError as exc:
            QMessageBox.warning(self._deps.dialog_parent(), "Cannot apply parameters", str(exc))
            return
        self.refresh_view()
        self._deps.refresh_polarisation()
        saved = self._deps.persist_document(
            failure_message="Magnetic field parameters were updated, but autosave failed."
        )
        if saved is not False:
            if outcome.skipped_measured_magnetization_message:
                self._deps.show_status(outcome.skipped_measured_magnetization_message)
            else:
                self._deps.show_status(
                    f"Updated parameters on {plural(len(outcome.updated_rows), 'calculation row')}."
                )

    def duplicate_row(self, row_id: object) -> None:
        """Duplicate ``row_id``'s configuration as a fresh row."""

        run_guarded_action(
            "duplicating calculation row",
            self._duplicate_row_impl,
            row_id,
            parent=self._deps.dialog_parent,
        )

    def _duplicate_row_impl(self, row_id: object) -> None:
        document = self._deps.document()
        if document is None or not isinstance(row_id, UUID) or self._deps.shutting_down():
            return
        if row_id not in document.magnetic_field_rows:
            return
        copy_row = duplicate_row(document, row_id)
        self.refresh_view()
        self._view.select_rows_for_keys([copy_row.id])
        self._deps.refresh_navigator()
        saved = self._deps.persist_document(
            failure_message="Calculation row was duplicated, but autosave failed."
        )
        if saved is not False:
            self._deps.show_status(f"Duplicated calculation row as '{copy_row.label}'.")

    def remove_rows(self, row_ids: object, already_confirmed: bool = False) -> None:
        """Confirm (unless ``already_confirmed``) and remove ``row_ids`` with their results."""

        run_guarded_action(
            "removing calculation rows",
            self._remove_rows_impl,
            row_ids,
            bool(already_confirmed),
            parent=self._deps.dialog_parent,
        )

    def removal_detail_for_rows(self, row_ids: Sequence[UUID]) -> str:
        """Describe stored results and any orphaned stale sites removed with ``row_ids``."""

        document = self._deps.document()
        if document is None:
            return ""
        ids = tuple(
            rid for rid in row_ids if isinstance(rid, UUID) and rid in document.magnetic_field_rows
        )
        if not ids:
            return ""
        parts: list[str] = []
        with_results = sum(
            1
            for rid in ids
            if magnetic_field_row_result(document, rid, MAGNETIC_FIELD_RESULT_TYPE) is not None
        )
        if with_results:
            if len(ids) == 1:
                parts.append("Stored magnetic-field results for this row will also be removed.")
            else:
                parts.append(f"{plural(with_results, 'stored field result')} will also be removed.")
        leaving_sites = sites_leaving_catalogue_for_magnetic_rows(document, ids)
        if leaving_sites:
            names = [f"'{site.name.strip() or 'Muon site'}'" for site in leaving_sites]
            listed = names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"
            if len(leaving_sites) == 1:
                parts.append(
                    f"{listed} leaves the Site catalogue with its name and notes: "
                    "it is stale and no other page uses it."
                )
            else:
                parts.append(
                    f"{listed} leave the Site catalogue with their names and notes: "
                    "they are stale and no other page uses them."
                )
        return " ".join(parts)

    def _remove_rows_impl(self, row_ids: object, already_confirmed: bool) -> None:
        document = self._deps.document()
        if document is None or self._deps.shutting_down():
            return
        ids = tuple(
            rid
            for rid in (row_ids if isinstance(row_ids, Sequence) else ())
            if isinstance(rid, UUID) and rid in document.magnetic_field_rows
        )
        if not ids:
            return
        if not already_confirmed:
            detail = self.removal_detail_for_rows(ids)
            if not workflow_table_utils.confirm_destructive(
                self._deps.dialog_parent(),
                "Remove field calculations",
                f"Remove {plural(len(ids), 'field calculation row')}?",
                detail=detail,
                accept_label="Remove",
            ):
                return

        first_removed_index = self._view.first_row_index_for_ids(ids)
        self.close_results_windows(ids)
        removed = remove_rows(document, ids)
        if not removed:
            return
        reconcile_after_magnetic_field_change(document)
        self.refresh_view()
        self._view.focus_after_removal(first_removed_index)
        self._deps.refresh_navigator()
        self._deps.refresh_polarisation()
        saved = self._deps.persist_document(
            failure_message="Field calculation rows were removed, but autosave failed."
        )
        if saved is not False:
            self._deps.show_status(f"Removed {plural(len(removed), 'field calculation row')}.")

    # --- Batch local calculation --------------------------------------------

    def calculate_rows(self, row_ids: object = ()) -> None:
        """Calculate dipolar fields off the GUI thread for ``row_ids`` (or all ready rows)."""

        run_guarded_action(
            "calculating magnetic fields",
            self._calculate_rows_impl,
            row_ids,
            parent=self._deps.dialog_parent,
        )

    def _confirm_cancel_calculation(self, parent: QWidget) -> bool:
        return workflow_table_utils.confirm_destructive(
            parent,
            "Cancel magnetic field calculation",
            "Cancel the running magnetic field calculation?",
            detail="Any rows already calculated will be kept.",
            accept_label="Cancel calculation",
            reject_label=DONT_CANCEL_TEXT,
        )

    def _calculate_rows_impl(self, row_ids: object) -> None:
        document = self._deps.document()
        if document is None or self._deps.shutting_down():
            return
        requested_ids = tuple(
            rid
            for rid in (row_ids if isinstance(row_ids, Sequence) else ())
            if isinstance(rid, UUID)
        )
        all_rows = list_magnetic_field_rows(document)
        target_rows = (
            [row for row in all_rows if row.id in set(requested_ids)] if requested_ids else all_rows
        )
        calculable = [
            row
            for row in target_rows
            if magnetic_field_row_status_detail(document, row).status in _CALCULABLE_STATUSES
        ]
        if not calculable:
            self._deps.show_status("No magnetic-field calculation rows are ready to run.")
            return

        prepared: list[tuple[UUID, str, object]] = []
        failed_count = 0
        for row in calculable:
            try:
                request = prepare_magnetic_field_calculation_for_row(document, row.id)
            except (MagneticFieldError, MagneticStructureError, ValueError) as exc:
                record_row_calculation_error(document, row.id, str(exc))
                failed_count += 1
            else:
                prepared.append((row.id, row.label or "Untitled row", request))

        succeeded_count = 0
        cancelled = False
        total = len(prepared)
        for index, (rid, label, request) in enumerate(prepared, start=1):
            if self._deps.shutting_down() or self._deps.document() is not document:
                break
            cancel_event = threading.Event()
            description = (
                f"Calculating magnetic field for '{label}' ({index} of {total})…"
                if total > 1
                else f"Calculating magnetic field for '{label}'…"
            )
            try:
                outcome = run_blocking_call(
                    self._deps.dialog_parent(),
                    lambda req=request, ev=cancel_event: run_prepared_magnetic_field_calculation(
                        req,  # type: ignore[arg-type]
                        should_cancel=ev.is_set,
                    ),
                    title="Calculating magnetic fields",
                    description=description,
                    cancellable=True,
                    cancel_event=cancel_event,
                    confirm_cancel=self._confirm_cancel_calculation,
                )
            except BlockingCallCancelled:
                cancelled = True
                break
            except Exception as exc:  # noqa: BLE001 - muesr/science calculation errors
                if self._deps.document() is document and rid in document.magnetic_field_rows:
                    record_row_calculation_error(document, rid, str(exc))
                    failed_count += 1
                continue

            if self._deps.document() is not document or rid not in document.magnetic_field_rows:
                break
            store_row_field_result(
                document,
                rid,
                kind=outcome.kind,
                results=outcome.results,
                request=request,  # type: ignore[arg-type]
                record_journal=True,
            )
            succeeded_count += 1
            self.refresh_view()

        if self._deps.document() is not document:
            return
        self.refresh_view()
        self._deps.refresh_navigator()
        self._deps.refresh_journal()
        self._deps.refresh_polarisation()
        saved: bool | None = True
        if succeeded_count or failed_count:
            saved = self._deps.persist_document(
                failure_message="Magnetic field results were updated, but autosave failed."
            )

        if saved is False:
            return

        if cancelled:
            if succeeded_count:
                self._deps.show_status(
                    f"Calculated {plural(succeeded_count, 'row')}; cancelled remaining calculations."
                )
            else:
                self._deps.show_status("Cancelled magnetic field calculation.")
        elif failed_count and succeeded_count:
            self._deps.show_status(
                f"Calculated {plural(succeeded_count, 'row')}; {plural(failed_count, 'row')} failed."
            )
        elif failed_count:
            self._deps.show_status(
                f"Magnetic field calculation failed for {plural(failed_count, 'row')}. "
                f"Use {quote_control('Inspect failure')} to see details."
            )
        elif succeeded_count:
            self._deps.show_status(
                f"Calculated local magnetic fields for {plural(succeeded_count, 'row')}."
            )

    # --- Results window & secondary single-site dialogs ---------------------

    def open_results(self, row_ids: object) -> None:
        """Open (or raise & focus) non-modal results windows for ``row_ids``."""

        run_guarded_action(
            "opening magnetic field results",
            self._open_results_impl,
            row_ids,
            parent=self._deps.dialog_parent,
        )

    def _open_results_impl(self, row_ids: object) -> None:
        document = self._deps.document()
        if document is None or self._deps.shutting_down():
            return
        ids = (
            (row_ids,)
            if isinstance(row_ids, UUID)
            else tuple(
                rid
                for rid in (row_ids if isinstance(row_ids, Sequence) else ())
                if isinstance(rid, UUID)
            )
        )
        for rid in ids:
            if rid not in document.magnetic_field_rows:
                continue
            existing = self._results_dialogs.get(rid)
            if existing is not None and shiboken6.isValid(existing):
                existing.refresh(document)
                existing.show()
                existing.raise_()
                existing.activateWindow()
                continue
            dialog = MagneticFieldResultsDialog(
                document,
                rid,
                on_dipolar_tensor=self.open_dipolar_tensor,
                on_nuclear_widths=self.open_nuclear_widths,
                parent=self._deps.dialog_parent(),
            )
            dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
            dialog.finished.connect(lambda _code, key=rid: self._results_dialogs.pop(key, None))
            self._results_dialogs[rid] = dialog
            dialog.show()

    def open_dipolar_tensor(self, row_id: object) -> None:
        """Open :class:`DipolarTensorDialog` pre-populated for ``row_id``."""

        run_guarded_action(
            "opening dipolar tensor calculator",
            self._open_dipolar_tensor_impl,
            row_id,
            parent=self._deps.dialog_parent,
        )

    def _open_dipolar_tensor_impl(self, row_id: object) -> None:
        document = self._deps.document()
        if document is None or not isinstance(row_id, UUID) or self._deps.shutting_down():
            return
        row = document.magnetic_field_rows.get(row_id)
        if row is None:
            return
        host = (
            document.structures.get(row.host_structure_id)
            if row.host_structure_id is not None
            else active_host_structure(document)
        )
        if host is None:
            return
        try:
            site = row_muon_site_option(document, row)
        except MagneticFieldError as exc:
            QMessageBox.warning(self._deps.dialog_parent(), "Dipolar tensor unavailable", str(exc))
            return

        model = MagneticStructureModel()
        if row.magnetic_structure_id is not None:
            saved_struct = document.magnetic_structures.get(row.magnetic_structure_id)
            if saved_struct is not None:
                try:
                    model = magnetic_structure_model(saved_struct)
                except (MagneticStructureError, TypeError, ValueError):
                    model = MagneticStructureModel()

        owner = magnetic_field_row_owner(row.id)
        attached = attach_magnetic_field_results(document, owner, {})
        initial_results = attached.get("dipolar_tensor_results", [])
        if not isinstance(initial_results, list):
            initial_results = []
        moved = owner_host_moments_moved(document, owner)

        def _calculate(dialog: DipolarTensorDialog) -> Sequence[object]:
            request = prepare_dipolar_tensor_calculation(
                host,
                site,
                dialog.selected_ion_indices(),
                include_equivalent_sites=dialog.include_equivalent_sites(),
            )
            return run_blocking_call(
                dialog,
                lambda: run_prepared_dipolar_tensor_calculation(request),
                title="Calculating dipolar tensor",
                description=f"Calculating dipolar tensor for '{row.label}'…",
                cancellable=True,
                confirm_cancel=self._confirm_cancel_calculation,
            )

        initial_selector = dict(row.dipolar_tensor_selector)
        include_equiv = bool(
            initial_selector.get("include_equivalent_sites", row.include_equivalent_sites)
        )
        dialog = DipolarTensorDialog(
            host,
            model,
            site,
            selector_state=initial_selector or None,
            include_equivalent_sites=include_equiv,
            results_state=initial_results,
            host_moments_moved=moved,
            calculate_callback=_calculate,
            parent=self._deps.dialog_parent(),
        )
        opening_selector = (
            dict(dialog.selector_state())
            if callable(getattr(dialog, "selector_state", None))
            else initial_selector
        )
        try:
            dialog.exec()
            final_results = dialog.results_state()
            final_selector = (
                dict(dialog.selector_state())
                if callable(getattr(dialog, "selector_state", None))
                else initial_selector
            )
        finally:
            dialog.deleteLater()

        current_row = document.magnetic_field_rows.get(row.id)
        if current_row is None:
            return
        results_changed = bool(final_results) and final_results != initial_results
        selector_changed = final_selector != opening_selector or (
            bool(initial_selector) and final_selector != initial_selector
        )
        if results_changed or selector_changed:
            current_row.dipolar_tensor_selector = final_selector
            if results_changed:
                store_row_dipolar_tensor_result(
                    document,
                    row.id,
                    results=final_results,
                    site_source=site.source,
                )
            self._deps.persist_document(
                failure_message=(
                    "Dipolar tensor results were calculated, but autosave failed."
                    if results_changed
                    else "Dipolar tensor settings were updated, but autosave failed."
                )
            )

    def open_nuclear_widths(self, row_id: object) -> None:
        """Open :class:`NuclearRelaxationDialog` pre-populated for ``row_id``."""

        run_guarded_action(
            "opening nuclear relaxation calculator",
            self._open_nuclear_widths_impl,
            row_id,
            parent=self._deps.dialog_parent,
        )

    def _open_nuclear_widths_impl(self, row_id: object) -> None:
        document = self._deps.document()
        if document is None or not isinstance(row_id, UUID) or self._deps.shutting_down():
            return
        row = document.magnetic_field_rows.get(row_id)
        if row is None:
            return
        host = (
            document.structures.get(row.host_structure_id)
            if row.host_structure_id is not None
            else active_host_structure(document)
        )
        if host is None:
            return
        try:
            site = row_muon_site_option(document, row)
        except MagneticFieldError as exc:
            QMessageBox.warning(
                self._deps.dialog_parent(), "Nuclear relaxation unavailable", str(exc)
            )
            return

        distortion_available = row_has_relaxed_structure(document, row)
        owner = magnetic_field_row_owner(row.id)
        attached = attach_magnetic_field_results(document, owner, {})
        initial_results = attached.get("nuclear_relaxation_results", {})
        if not isinstance(initial_results, dict):
            initial_results = {}
        initial_options = dict(row.nuclear_relaxation_options)
        options_state: dict[str, object] = dict(initial_options)
        if "use_distortion_correction" not in options_state:
            options_state["use_distortion_correction"] = bool(
                row.include_distortion and distortion_available
            )
        elif not distortion_available:
            options_state["use_distortion_correction"] = False

        def _calculate(dialog: NuclearRelaxationDialog) -> object:
            request = prepare_nuclear_relaxation_calculation(
                document,
                host,
                site,
                dialog.options(),
            )
            return run_blocking_call(
                dialog,
                lambda: run_prepared_nuclear_relaxation_calculation(request),
                title="Calculating nuclear relaxation",
                description=f"Calculating nuclear dipolar widths for '{row.label}'…",
                cancellable=True,
                confirm_cancel=self._confirm_cancel_calculation,
            )

        dialog = NuclearRelaxationDialog(
            muon_site=site,
            distortion_available=distortion_available,
            elements=host_elements(host.species),
            options_state=options_state,
            results_state=initial_results,
            calculate_callback=_calculate,
            parent=self._deps.dialog_parent(),
        )
        opening_options = (
            dict(dialog.options_state())
            if callable(getattr(dialog, "options_state", None))
            else initial_options
        )
        try:
            dialog.exec()
            final_results = dialog.results_state()
            final_options = (
                dict(dialog.options_state())
                if callable(getattr(dialog, "options_state", None))
                else initial_options
            )
        finally:
            dialog.deleteLater()

        current_row = document.magnetic_field_rows.get(row.id)
        if current_row is None:
            return
        results_changed = bool(final_results) and final_results != initial_results
        options_changed = final_options != opening_options or (
            bool(initial_options) and final_options != initial_options
        )
        if results_changed or options_changed:
            current_row.nuclear_relaxation_options = final_options
            if results_changed:
                store_row_nuclear_relaxation_result(
                    document,
                    row.id,
                    result=final_results,
                    site_source=site.source,
                )
            self._deps.persist_document(
                failure_message=(
                    "Nuclear relaxation results were calculated, but autosave failed."
                    if results_changed
                    else "Nuclear relaxation settings were updated, but autosave failed."
                )
            )

    def inspect_failure(self, row_id: object) -> None:
        """Show the recorded failure detail for ``row_id``."""

        run_guarded_action(
            "inspecting calculation failure",
            self._inspect_failure_impl,
            row_id,
            parent=self._deps.dialog_parent,
        )

    def _inspect_failure_impl(self, row_id: object) -> None:
        document = self._deps.document()
        if document is None or not isinstance(row_id, UUID):
            return
        row = document.magnetic_field_rows.get(row_id)
        if row is None or not row.last_error.strip():
            return
        box = QMessageBox(self._deps.dialog_parent())
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle("Magnetic field calculation failed")
        box.setText(f"Calculation for '{row.label}' failed.")
        box.setInformativeText(row.last_error.strip())
        make_message_box_resizable(box)
        box.exec()

    def open_polarisation(self, row_ids: object = ()) -> None:
        """Open a new polarisation simulation pre-filled with selected (or all) completed rows."""

        run_guarded_action(
            "simulating polarisation",
            self._open_polarisation_impl,
            row_ids,
            parent=self._deps.dialog_parent,
        )

    def _open_polarisation_impl(self, row_ids: object) -> None:
        document = self._deps.document()
        if document is None or self._deps.shutting_down():
            return
        requested_ids = tuple(
            rid
            for rid in (row_ids if isinstance(row_ids, Sequence) else ())
            if isinstance(rid, UUID)
        )
        all_rows = list_magnetic_field_rows(document)
        pool = (
            [row for row in all_rows if row.id in set(requested_ids)] if requested_ids else all_rows
        )
        completed_owners = [
            magnetic_field_row_owner(row.id)
            for row in pool
            if magnetic_field_row_status_detail(document, row).status
            is MagneticFieldRowStatus.COMPLETED
            and magnetic_field_row_result(document, row.id, MAGNETIC_FIELD_RESULT_TYPE) is not None
        ]
        if not completed_owners:
            has_stale = any(
                magnetic_field_row_result(document, row.id, MAGNETIC_FIELD_RESULT_TYPE) is not None
                for row in pool
            )
            self._deps.show_status(
                "Recalculate out-of-date magnetic-field calculations before simulating polarisation."
                if has_stale
                else "Complete at least one magnetic-field calculation before simulating polarisation."
            )
            return
        self._deps.open_polarisation_for_owners(completed_owners)


__all__ = [
    "MagneticFieldsController",
    "MagneticFieldsDeps",
]
