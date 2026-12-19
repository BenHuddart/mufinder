"""Muon structural-relaxation configuration panel.

A row whose job is active or completed keeps its inline parameter lock: its
inputs must not drift away from the directory that was rendered from them. A
failed, stopped or cancelled row stays editable, since running it again rebuilds
its inputs. Continuing a completed or ended row with new parameters goes through
the "Continue relaxation…" path, which mutates the active definition's row in
place via
:meth:`~mufinder.app.workflow_controllers.muon_relaxation.MuonRelaxationController.update_row_parameters`
(keyed by the charge-qualified row key) and mirrors the edit back into this
form, preserving the row→job binding.

The row scaffold is :class:`~mufinder.app.workflow_row_widget.RelaxationRowTableWidget`;
this module adds one table per charge state, the staged-site position columns
and the read-only rows imported from calculations run outside MuFinder.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from typing import Any
from uuid import UUID

from PySide6.QtCore import QModelIndex, QPersistentModelIndex, QRect, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QIcon, QPainter, QPalette, QPen
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QStyle,
    QStyleOptionViewItem,
    QTableWidget,
    QTableWidgetItem,
    QWidget,
)

from mufinder.app.adapter_common import IDENTITY_SUPERCELL, is_identity_supercell
from mufinder.app.param_dialog import ParameterDialog
from mufinder.app.relaxation_adapter import (
    FIXED_MUON_CONSTRAINT_NORMALS,
    MUONIUM_CHARGE_STATE,
    POSITIVE_MUON_CHARGE_STATE,
    muon_charge_for_state,
    muon_charge_state_label,
    preview_muon_symmetry_locus,
    spin_polarized_changes_symmetry_locus,
)
from mufinder.app.relaxation_types import (
    MUON_CONSTRAINT_LABELS,
    VALID_MUON_CONSTRAINTS,
    MuonConstraintMode,
    MuonRelaxationConfig,
    MuonRelaxationRow,
    SupercellMatrix,
    constraint_continue_note,
)
from mufinder.app.theme import (
    adjust_font_size,
    current_palette,
    style_hint_text,
    style_warning_text,
)
from mufinder.app.workflow_config_codecs import (
    coerce_constraint_anchor_fingerprint,
    coerce_constraint_normals,
    coerce_muon_constraint,
    muon_relaxation_row_key,
)
from mufinder.app.workflow_row_widget import RelaxationRowTableWidget, RowEntry
from mufinder.app.workflow_table_utils import (
    JobTableTabs,
    PaddedCellDelegate,
    WorkflowTableHeader,
    selected_table_rows,
    set_workflow_table_item,
    with_number_gap,
)
from mufinder.domain.enums import WorkflowStage
from mufinder.domain.workflows import stage_spec
from mufinder.domain.enums import JobStatus
from mufinder.domain.models import Structure
from mufinder.domain.text import plural
from mufinder.science.supercell import normalize_supercell_matrix


_IMPORTED_ROW_TOOLTIP = (
    "Imported from a calculation run outside MuFinder. Its parameters and results are read-only."
)
_CHARGE_STATE_TABS = (
    (POSITIVE_MUON_CHARGE_STATE, "Positive muon"),
    (MUONIUM_CHARGE_STATE, "Muonium"),
)
_ANALYSIS_WORKSPACE_ENABLED_TOOLTIP = (
    "Create a structural-relaxation analysis workspace from the selected completed relaxations."
)
_ANALYSIS_WORKSPACE_DISABLED_TOOLTIP = (
    "Select one or more completed relaxations to create an analysis workspace."
)
#: Custom item data role storing the compact constraint badge label (e.g. ``"Sym 2D"`` / ``"Fix"``).
CONSTRAINT_INDICATOR_ROLE = Qt.ItemDataRole.UserRole + 2
_DIAGNOSTICS_TOOLTIP_ROLE = Qt.ItemDataRole.UserRole + 3

_FIXED_SUMMARY_TEXT = "Fixed muon position (3 constraints; host centroid anchored)"
_UNSET_SUPERCELL: Any = object()
_USE_ROW_SPIN_POLARIZED: Any = object()


def _constraint_dimension_tag(summary: str, normals: Sequence[Sequence[float]]) -> str:
    for tag in ("0D", "1D", "2D"):
        if summary.startswith(tag):
            return tag
    if 1 <= len(normals) <= 3:
        return f"{3 - len(normals)}D"
    return ""


def _constraint_badge_font(base_font: QFont) -> QFont:
    """Return the compact bold font used for constraint pill badges."""

    badge_font = QFont(base_font)
    adjust_font_size(badge_font, -2, minimum=9)
    badge_font.setBold(True)
    return badge_font


def _constraint_badge_size(text: str, base_font: QFont) -> QSize:
    """Return the logical pixel size of the pill badge for ``text``."""

    metrics = QFontMetrics(_constraint_badge_font(base_font))
    text_width = max(metrics.horizontalAdvance(text), metrics.boundingRect(text).width())
    pad_x = 6
    pad_y = 2
    width = max(text_width + 2 * pad_x, 26)
    height = max(metrics.height() + 2 * pad_y, 18)
    return QSize(width, height)


def _apply_item_diagnostics_tooltip(item: QTableWidgetItem, diagnostics_tip: str) -> None:
    """Attach ``diagnostics_tip`` onto ``item`` while preserving any non-diagnostic base tooltip."""

    previous_diag = item.data(_DIAGNOSTICS_TOOLTIP_ROLE)
    prev_text = previous_diag if isinstance(previous_diag, str) else ""
    current_tip = item.toolTip().strip()
    base_tip = current_tip
    if prev_text:
        if current_tip == prev_text:
            base_tip = ""
        elif current_tip.endswith(f"\n{prev_text}"):
            base_tip = current_tip[: -(len(prev_text) + 1)].strip()
    item.setData(_DIAGNOSTICS_TOOLTIP_ROLE, diagnostics_tip)
    if base_tip and diagnostics_tip:
        item.setToolTip(f"{base_tip}\n{diagnostics_tip}")
    else:
        item.setToolTip(diagnostics_tip or base_tip)


class _ConstraintLabelDelegate(PaddedCellDelegate):
    """Paints a crisp right-aligned vector pill badge beside constrained row labels.

    Unconstrained (``"free"``) rows delegate straight to :class:`PaddedCellDelegate`
    so their width, padding and rendering remain unchanged.
    """

    _BADGE_GAP = 6
    _BADGE_RIGHT_MARGIN = 6
    _BADGE_RADIUS = 4.0

    def sizeHint(  # noqa: N802 - Qt API naming.
        self, option: QStyleOptionViewItem, index: QModelIndex | QPersistentModelIndex
    ) -> QSize:
        base = super().sizeHint(option, index)
        badge_text = index.data(CONSTRAINT_INDICATOR_ROLE)
        if not isinstance(badge_text, str) or not badge_text:
            return base
        badge_size = _constraint_badge_size(badge_text, option.font)
        return QSize(
            base.width() + badge_size.width() + self._BADGE_GAP + self._BADGE_RIGHT_MARGIN,
            max(base.height(), badge_size.height() + 4),
        )

    def paint(
        self,
        painter: QPainter,
        option: QStyleOptionViewItem,
        index: QModelIndex | QPersistentModelIndex,
    ) -> None:
        badge_text = index.data(CONSTRAINT_INDICATOR_ROLE)
        if not isinstance(badge_text, str) or not badge_text:
            super().paint(painter, option, index)
            return

        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        label_text = opt.text
        widget = opt.widget
        style = widget.style() if widget is not None else QApplication.style()

        bg_opt = QStyleOptionViewItem(opt)
        bg_opt.text = ""
        bg_opt.icon = QIcon()
        bg_opt.features &= ~QStyleOptionViewItem.ViewItemFeature.HasDisplay
        bg_opt.features &= ~QStyleOptionViewItem.ViewItemFeature.HasDecoration
        if style is not None:
            style.drawControl(QStyle.ControlElement.CE_ItemViewItem, bg_opt, painter, widget)
            text_rect = style.subElementRect(QStyle.SubElement.SE_ItemViewItemText, opt, widget)
        else:
            text_rect = QRect(opt.rect)

        if not text_rect.isValid():
            text_rect = QRect(opt.rect)
        text_margin = (
            style.pixelMetric(QStyle.PixelMetric.PM_FocusFrameHMargin, opt, widget) + 1
            if style is not None
            else 3
        )
        text_rect = text_rect.adjusted(text_margin, 0, -text_margin, 0)

        badge_font = _constraint_badge_font(opt.font)
        badge_size = _constraint_badge_size(badge_text, opt.font)
        badge_w = badge_size.width()
        badge_h = min(badge_size.height(), max(1, opt.rect.height() - 4))
        badge_x = opt.rect.right() - self._BADGE_RIGHT_MARGIN - badge_w + 1
        badge_y = opt.rect.top() + (opt.rect.height() - badge_h) // 2
        badge_rect = QRect(badge_x, badge_y, badge_w, badge_h)

        available_right = badge_rect.left() - self._BADGE_GAP
        label_rect = QRect(
            text_rect.left(),
            text_rect.top(),
            max(0, available_right - text_rect.left()),
            text_rect.height(),
        )

        painter.save()
        painter.setClipRect(opt.rect)

        selected = bool(opt.state & QStyle.StateFlag.State_Selected)
        enabled = bool(opt.state & QStyle.StateFlag.State_Enabled)
        active = bool(opt.state & QStyle.StateFlag.State_Active)
        if not enabled:
            color_group = QPalette.ColorGroup.Disabled
        elif not active:
            color_group = QPalette.ColorGroup.Inactive
        else:
            color_group = QPalette.ColorGroup.Normal

        if label_rect.width() > 0 and label_text:
            painter.setFont(opt.font)
            if selected:
                text_color = opt.palette.color(color_group, QPalette.ColorRole.HighlightedText)
            else:
                text_color = opt.palette.color(color_group, QPalette.ColorRole.Text)
            painter.setPen(text_color)
            elided = QFontMetrics(opt.font).elidedText(
                label_text, Qt.TextElideMode.ElideRight, label_rect.width()
            )
            alignment = int(opt.displayAlignment) or int(
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
            )
            painter.drawText(label_rect, alignment, elided)

        palette = current_palette()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        if selected:
            pill_fill = QColor(palette.bg_surface)
            pill_border = QColor(palette.bg_surface)
            pill_text = QColor(palette.accent)
        else:
            pill_fill = QColor(palette.accent)
            pill_fill.setAlpha(30 if palette.mode == "light" else 48)
            pill_border = QColor(palette.accent)
            pill_text = QColor(palette.accent)
        painter.setBrush(pill_fill)
        painter.setPen(QPen(pill_border, 1.0))
        painter.drawRoundedRect(
            QRectF(badge_rect).adjusted(0.5, 0.5, -0.5, -0.5),
            self._BADGE_RADIUS,
            self._BADGE_RADIUS,
        )
        painter.setFont(badge_font)
        painter.setPen(pill_text)
        painter.drawText(badge_rect, Qt.AlignmentFlag.AlignCenter, badge_text)
        painter.restore()


def _validated_supercell_matrix(value: object) -> SupercellMatrix | None:
    """Return a valid 3x3 integer supercell matrix with positive determinant, or ``None``."""

    if not isinstance(value, (list, tuple)) or len(value) != 3:
        return None
    parsed_rows: list[tuple[int, int, int]] = []
    for row in value:
        if not isinstance(row, (list, tuple)) or len(row) != 3:
            return None
        parsed_entries: list[int] = []
        for entry in row:
            if isinstance(entry, bool) or not isinstance(entry, int):
                return None
            parsed_entries.append(entry)
        parsed_rows.append((parsed_entries[0], parsed_entries[1], parsed_entries[2]))
    try:
        normalized = normalize_supercell_matrix(parsed_rows)
    except (TypeError, ValueError, OverflowError):
        return None
    return (
        (int(normalized[0, 0]), int(normalized[0, 1]), int(normalized[0, 2])),
        (int(normalized[1, 0]), int(normalized[1, 1]), int(normalized[1, 2])),
        (int(normalized[2, 0]), int(normalized[2, 1]), int(normalized[2, 2])),
    )


class _GroupedCoordinateHeader(WorkflowTableHeader):
    """Horizontal header that groups coordinate components under one label."""

    def __init__(
        self,
        groups: tuple[tuple[int, int, str], ...],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._groups = groups
        self._coordinate_columns = {
            column for start, end, _label in groups for column in range(start, end + 1)
        }
        self.setDefaultAlignment(Qt.AlignmentFlag.AlignCenter)

    def sizeHint(self) -> QSize:
        size = super().sizeHint()
        size.setHeight(max(size.height(), 46))
        return size

    def sectionSizeFromContents(self, logical_index: int) -> QSize:
        size = super().sectionSizeFromContents(logical_index)
        if logical_index in self._coordinate_columns:
            size.setHeight(max(size.height(), 46))
        return size

    def paintSection(self, painter: QPainter, rect: QRect, logical_index: int) -> None:
        if logical_index not in self._coordinate_columns:
            super().paintSection(painter, rect, logical_index)
            return
        if not rect.isValid():
            return

        palette = current_palette()
        painter.save()
        painter.fillRect(rect, QColor(palette.bg_surface_alt))
        painter.setPen(QColor(palette.border))
        painter.drawLine(rect.bottomLeft(), rect.bottomRight())
        painter.setPen(QColor(palette.text_primary))

        text = self.model().headerData(
            logical_index, self.orientation(), Qt.ItemDataRole.DisplayRole
        )
        text = "" if text is None else str(text)
        # A column of numbers right-aligns its label as its cells, the same
        # gap in from the right; the rest centre it.
        horizontal = Qt.AlignmentFlag.AlignHCenter
        if self.right_aligned(logical_index):
            horizontal = Qt.AlignmentFlag.AlignRight
            if logical_index not in self.gapless:
                text = with_number_gap(text)
        margin = self.style().pixelMetric(QStyle.PixelMetric.PM_HeaderMargin, None, self)
        label_rect = QRect(rect).adjusted(margin, 0, -margin, 0)
        label_rect.setTop(rect.top() + rect.height() // 2)
        painter.drawText(label_rect, horizontal | Qt.AlignmentFlag.AlignVCenter, text)
        painter.restore()

    def paintEvent(self, event) -> None:  # noqa: ANN001 - Qt override signature.
        super().paintEvent(event)
        painter = QPainter(self.viewport())
        palette = current_palette()
        painter.setPen(QColor(palette.text_primary))
        for start, end, label in self._groups:
            left = self.sectionViewportPosition(start)
            right = self.sectionViewportPosition(end) + self.sectionSize(end)
            if right <= 0 or left >= self.viewport().width():
                continue
            visible_left = max(left, 0)
            group_rect = QRect(
                visible_left,
                0,
                min(right, self.viewport().width()) - visible_left,
                self.height() // 2,
            )
            painter.drawText(group_rect, Qt.AlignmentFlag.AlignCenter, label)
            painter.setPen(QColor(palette.border))
            underline_y = group_rect.bottom()
            painter.drawLine(
                group_rect.left() + 6, underline_y, group_rect.right() - 6, underline_y
            )
            painter.setPen(QColor(palette.text_primary))


class MuonRelaxationWidget(RelaxationRowTableWidget):
    """UI for staging and running fixed-cell muon relaxation jobs."""

    _LABEL_COLUMN = 0
    _SUPERCELL_COLUMN = 1
    _INITIAL_FX_COLUMN = 2
    _INITIAL_FY_COLUMN = 3
    _INITIAL_FZ_COLUMN = 4
    _FINAL_FX_COLUMN = 5
    _FINAL_FY_COLUMN = 6
    _FINAL_FZ_COLUMN = 7
    _TOTAL_ENERGY_COLUMN = 8
    _STATUS_COLUMN = 9
    _CONFIGURE_COLUMN = 10
    _REMOVE_COLUMN = 11
    _COLUMN_HEADERS = (
        "Label",
        "Supercell",
        "fX",
        "fY",
        "fZ",
        "fX",
        "fY",
        "fZ",
        "Total energy\n(eV)",
        "Status",
        "Parameters",
        "",
    )
    _NUMBER_COLUMNS = (
        _INITIAL_FX_COLUMN,
        _INITIAL_FY_COLUMN,
        _INITIAL_FZ_COLUMN,
        _FINAL_FX_COLUMN,
        _FINAL_FY_COLUMN,
        _FINAL_FZ_COLUMN,
        _TOTAL_ENERGY_COLUMN,
    )

    _WORKFLOW_STAGE = "muon_relaxation"
    _EXCLUDED_PARAMETER_NAMES = frozenset(
        {"task", "fix_all_cell", "write_cell_structure", "charge"}
    )
    # Starting values that differ from the schema default in this workflow.
    _PARAMETER_DEFAULT_OVERRIDES = {
        "geom_max_iter": 300,
        "continuation": "DEFAULT",
        "symmetry_generate": None,
    }
    _DIALOG_SUBJECT = "muon relaxation parameters"
    _LOCKED_DIALOG_VALUES = {
        "task": "GEOMETRYOPTIMIZATION",
        "fix_all_cell": "TRUE (required for muon relaxation)",
        "write_cell_structure": "TRUE (required for relaxed-cell outputs)",
    }
    _ADD_ROW_TEXT = None
    _NO_ROWS_MESSAGE = "Create one or more jobs from generated muon sites first."
    _EMPTY_ROWS_TEXT = (
        "No muon relaxations are staged yet. Generate starting positions under "
        "Muon Sites > Generation and choose Create relaxation jobs…"
    )
    _READ_ONLY_ROW_TOOLTIP = _IMPORTED_ROW_TOOLTIP

    analysis_workspace_requested = Signal(object)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._row_site_ids: dict[int, UUID] = {}
        self._row_positions: dict[int, tuple[float, float, float]] = {}
        self._row_charge_states: dict[int, str] = {}
        # Rows ingested from a calculation performed outside MuFinder. Membership
        # is the read-only marker; the batch id groups one import's rows.
        self._row_imported: set[int] = set()
        self._row_import_batch_ids: dict[int, UUID] = {}
        self._row_muon_constraints: dict[int, MuonConstraintMode] = {}
        self._row_constraint_normals: dict[int, tuple[tuple[float, float, float], ...]] = {}
        self._row_constraint_summaries: dict[int, str] = {}
        self._row_constraint_fingerprints: dict[int, str | None] = {}
        self._row_owns_ionic_constraints: dict[int, bool] = {}
        self._row_seed_structure_ids: dict[int, UUID] = {}
        self._host_structure: Structure | None = None
        self._active_host_structure_id: str | None = None
        self._active_host_site_ids: frozenset[UUID] | None = None
        self._site_host_ids: dict[str, str] | None = None
        self._completed_analysis_row_keys: frozenset[str] | None = None
        self._last_supercell_matrices: dict[str, SupercellMatrix] = {}
        self._last_seen_row_matrices: dict[int, SupercellMatrix | None] = {}

        self._create_analysis_button = QPushButton("Create analysis workspace from selection")
        self._build_layout(
            title=stage_spec(WorkflowStage.MUON_RELAXATION).title,
            subtitle="Configure and run geometry optimisation calculations from staged initial muon positions.",
            table_group_title="Relaxation jobs",
            table_view=self._charge_tabs,
            control_leading=self._create_analysis_button,
        )
        self._connect_signals()
        # The count label and run/remove buttons follow the table on show.
        self._charge_tabs.currentChanged.connect(lambda *_: self._refresh_batch_button_state())
        self._create_analysis_button.clicked.connect(self._create_analysis_workspace_from_selection)
        self._refresh_batch_button_state()

    def _create_tables(self) -> tuple[QTableWidget, ...]:
        self._charge_tabs = JobTableTabs()
        self._tables_by_charge_state: dict[str, QTableWidget] = {}
        groups = (
            (self._INITIAL_FX_COLUMN, self._INITIAL_FZ_COLUMN, "Initial"),
            (self._FINAL_FX_COLUMN, self._FINAL_FZ_COLUMN, "Final"),
        )
        for charge_state, tab_label in _CHARGE_STATE_TABS:
            # The coordinate columns sit under a grouped "Initial"/"Final" header.
            table = self._create_table(lambda parent: _GroupedCoordinateHeader(groups, parent))
            table.setItemDelegateForColumn(self._LABEL_COLUMN, _ConstraintLabelDelegate(table))
            table.setAccessibleName(f"{tab_label} Relaxation Jobs")
            table.horizontalHeader().setAccessibleName(f"{tab_label} Relaxation Job Columns")
            self._tables_by_charge_state[charge_state] = table
            self._charge_tabs.add_table(table, tab_label)
        self._table = self._tables_by_charge_state[POSITIVE_MUON_CHARGE_STATE]
        return tuple(
            self._tables_by_charge_state[charge_state]
            for charge_state, _label in _CHARGE_STATE_TABS
        )

    def _active_table(self) -> QTableWidget:
        return self._charge_tabs.active_table() or self._table

    def _table_for_charge_state(self, charge_state: str) -> QTableWidget:
        return self._tables_by_charge_state.get(charge_state, self._table)

    def _refresh_empty_rows_state(self) -> None:
        if self._empty_rows_label is None:
            return
        has_rows = any(table.rowCount() > 0 for table in self._all_tables())
        self._charge_tabs.setVisible(has_rows)
        self._empty_rows_label.setVisible(not has_rows)

    def set_completed_analysis_row_keys(self, keys: Collection[str] | None) -> None:
        """Record row keys backed by eligible completed results for the active host.

        When set (even to an empty collection), selection gating uses this
        eligibility set strictly instead of displayed row status alone; pass
        ``None`` to revert to displayed-status gating (standalone widget use).
        """

        self._completed_analysis_row_keys = (
            None if keys is None else frozenset(str(key) for key in keys)
        )
        self._refresh_create_analysis_button_state()

    def _has_selected_completed_row(self) -> bool:
        table = self._active_table()
        if self._completed_analysis_row_keys is not None:
            return any(
                self._submission_key_at_row(row, table=table) in self._completed_analysis_row_keys
                for row in selected_table_rows(table)
            )
        return any(
            self._row_status(row, table=table).strip().casefold() == JobStatus.COMPLETED.value
            for row in selected_table_rows(table)
        )

    def _refresh_create_analysis_button_state(self) -> None:
        if not hasattr(self, "_create_analysis_button"):
            return
        enabled = self._has_selected_completed_row()
        self._create_analysis_button.setEnabled(enabled)
        self._create_analysis_button.setToolTip(
            _ANALYSIS_WORKSPACE_ENABLED_TOOLTIP if enabled else _ANALYSIS_WORKSPACE_DISABLED_TOOLTIP
        )

    def _refresh_batch_button_state(self) -> None:
        super()._refresh_batch_button_state()
        if self._batch_depth == 0:
            self._refresh_create_analysis_button_state()

    def _refresh_all_rows(self) -> None:
        super()._refresh_all_rows()
        if self._batch_depth == 0:
            self._refresh_create_analysis_button_state()

    def set_host_structure(self, structure: Structure | None) -> None:
        """Record the active host structure used for live symmetry-locus summaries."""

        self._host_structure = structure

    def set_active_host_id(
        self,
        host_id: UUID | str | None,
        *,
        host_site_ids: Collection[UUID] | None = None,
        site_host_ids: Mapping[str, str] | None = None,
    ) -> None:
        """Track the active host id and per-site host mapping for supercell inheritance."""

        self._active_host_structure_id = str(host_id) if host_id is not None else None
        self._active_host_site_ids = frozenset(host_site_ids) if host_site_ids is not None else None
        self._site_host_ids = (
            {str(site_id): str(source_id) for site_id, source_id in site_host_ids.items()}
            if site_host_ids is not None
            else None
        )

    def _active_host_key(self) -> str:
        return self._active_host_structure_id or ""

    def _host_key_for_row(self, row_id: int) -> str | None:
        """Return the host key owning ``row_id``, or ``None`` if its host is unknown."""

        if self._site_host_ids is not None:
            site_id = self._row_site_ids.get(row_id)
            if site_id is not None:
                owner = self._site_host_ids.get(str(site_id))
                if owner is not None:
                    return owner
            return None if self._active_host_structure_id is not None else ""
        if self._active_host_site_ids is not None:
            site_id = self._row_site_ids.get(row_id)
            if site_id is not None and site_id not in self._active_host_site_ids:
                return None
        return self._active_host_key()

    def _record_last_supercell_matrix(
        self, matrix: SupercellMatrix | None, *, host_key: str | None = None
    ) -> None:
        resolved = IDENTITY_SUPERCELL if matrix is None else _validated_supercell_matrix(matrix)
        if resolved is None:
            return
        target_key = self._active_host_key() if host_key is None else host_key
        self._last_supercell_matrices[target_key] = resolved

    def default_supercell_matrix(self) -> SupercellMatrix:
        """Return the default 3x3 supercell matrix for newly staged rows on the active host.

        Uses the active host's remembered ``last_supercell_matrix`` when valid,
        otherwise falls back to the last existing row's supercell matrix on the
        active host, and finally to the unit cell (identity matrix).
        """

        remembered = self._last_supercell_matrices.get(self._active_host_key())
        if remembered is not None:
            return remembered
        for entry in reversed(list(self._row_entries())):
            site_id = self._row_site_ids.get(entry.row_id)
            if self._active_host_site_ids is not None and site_id not in self._active_host_site_ids:
                continue
            row_matrix = self._supercells.matrices.get(entry.row_id)
            if row_matrix is None:
                return IDENTITY_SUPERCELL
            validated = _validated_supercell_matrix(row_matrix)
            if validated is not None:
                return validated
        return IDENTITY_SUPERCELL

    def _invalidate_row_constraint_resolution(
        self,
        row_id: int,
        *,
        supercell_matrix: Any = _UNSET_SUPERCELL,
    ) -> None:
        """Clear stale resolved normals/fingerprint and recompute preview for the active supercell."""

        self._row_constraint_normals.pop(row_id, None)
        self._row_constraint_fingerprints.pop(row_id, None)
        mode = self._row_muon_constraints.get(row_id, "free")
        if mode == "free":
            self._row_constraint_summaries.pop(row_id, None)
            self._row_owns_ionic_constraints.pop(row_id, None)
            return
        if mode == "fixed":
            self._row_constraint_normals[row_id] = FIXED_MUON_CONSTRAINT_NORMALS
            self._row_constraint_summaries[row_id] = _FIXED_SUMMARY_TEXT
            self._row_owns_ionic_constraints[row_id] = True
            return
        effective_matrix = (
            self._supercells.matrices.get(row_id)
            if supercell_matrix is _UNSET_SUPERCELL
            else supercell_matrix
        )
        if self._host_structure is not None and row_id in self._row_positions:
            preview = preview_muon_symmetry_locus(
                self._host_structure,
                initial_fractional_position=self._row_positions[row_id],
                supercell_matrix=effective_matrix,
                charge_state=self._row_charge_states.get(row_id, POSITIVE_MUON_CHARGE_STATE),
                spin_polarized=self._effective_spin_polarized_for_row(row_id),
            )
            self._row_constraint_summaries[row_id] = preview.locus_summary
            if preview.is_constrainable:
                self._row_constraint_normals[row_id] = preview.constraint_normals_cartesian
                self._row_owns_ionic_constraints[row_id] = True
            else:
                self._row_owns_ionic_constraints[row_id] = False
        else:
            self._row_constraint_summaries.pop(row_id, None)
            self._row_owns_ionic_constraints[row_id] = False

    def _effective_spin_polarized_for_row(self, row_id: int) -> bool | None:
        params = self._row_parameter_values.get(row_id, {})
        raw = params.get("spin_polarized")
        return raw if isinstance(raw, bool) else None

    def _sync_edited_row_supercells(self) -> None:
        changed_ids: list[int] = []
        for row_id, matrix in self._supercells.matrices.items():
            if (
                row_id in self._last_seen_row_matrices
                and self._last_seen_row_matrices[row_id] != matrix
            ):
                owner_key = self._host_key_for_row(row_id)
                if owner_key is not None:
                    self._record_last_supercell_matrix(matrix, host_key=owner_key)
                self._row_seed_structure_ids.pop(row_id, None)
                self._invalidate_row_constraint_resolution(row_id, supercell_matrix=matrix)
                changed_ids.append(row_id)
        self._last_seen_row_matrices = dict(self._supercells.matrices)
        if changed_ids:
            self._refresh_all_rows()

    def set_row_supercell(
        self,
        row_id: int,
        matrix: SupercellMatrix | None,
        *,
        message: str | None = None,
    ) -> None:
        previous = self._last_seen_row_matrices.get(int(row_id))
        owner_key = self._host_key_for_row(int(row_id))
        if owner_key is not None:
            self._record_last_supercell_matrix(matrix, host_key=owner_key)
        self._last_seen_row_matrices[int(row_id)] = matrix
        if previous != matrix:
            self._row_seed_structure_ids.pop(int(row_id), None)
            self._invalidate_row_constraint_resolution(int(row_id), supercell_matrix=matrix)
        super().set_row_supercell(row_id, matrix, message=message)

    def _emit_state(self) -> None:
        if not self._restoring_form_state:
            self._sync_edited_row_supercells()
        super()._emit_state()

    def add_staged_sites(
        self,
        rows: list[dict[str, object]],
        *,
        charge_states: tuple[str, ...] = (POSITIVE_MUON_CHARGE_STATE,),
        supercell_matrix: SupercellMatrix | None = None,
    ) -> None:
        normalized_charge_states = tuple(
            charge_state
            for charge_state in charge_states
            if charge_state in self._tables_by_charge_state
        ) or (POSITIVE_MUON_CHARGE_STATE,)
        inherited = (
            _validated_supercell_matrix(supercell_matrix) if supercell_matrix is not None else None
        ) or self.default_supercell_matrix()
        row_matrix = None if is_identity_supercell(inherited) else inherited
        added_any = False
        last_staged_matrix: SupercellMatrix | None = None
        for row_data in rows:
            raw_site_id = row_data.get("id")
            try:
                site_id = UUID(str(raw_site_id))
            except (TypeError, ValueError):
                continue
            fractional = row_data.get(
                "fractional_position", row_data.get("fractional", (0.0, 0.0, 0.0))
            )
            if not isinstance(fractional, (list, tuple)) or len(fractional) != 3:
                continue
            if "supercell_matrix" in row_data:
                per_row_raw_matrix = row_data.get("supercell_matrix")
                if per_row_raw_matrix is None:
                    effective_row_matrix = None
                else:
                    per_row_matrix = _validated_supercell_matrix(per_row_raw_matrix)
                    effective_row_matrix = (
                        None if is_identity_supercell(per_row_matrix) else per_row_matrix
                    )
            else:
                effective_row_matrix = row_matrix
            last_staged_matrix = (
                IDENTITY_SUPERCELL if effective_row_matrix is None else effective_row_matrix
            )
            row_constraint = coerce_muon_constraint(row_data.get("muon_constraint"))
            row_normals = coerce_constraint_normals(row_data.get("constraint_normals_cartesian"))
            row_summary = str(row_data.get("constraint_locus_summary", "") or "")
            row_fingerprint = coerce_constraint_anchor_fingerprint(
                row_data.get("constraint_anchor_fingerprint")
            )
            row_owns = bool(row_data.get("workflow_owns_ionic_constraints", False))
            row_seed_id: UUID | None = None
            raw_seed_id = row_data.get("seed_structure_id")
            if raw_seed_id is not None:
                try:
                    row_seed_id = UUID(str(raw_seed_id))
                except (TypeError, ValueError):
                    row_seed_id = None
            raw_params = row_data.get("parameter_values")
            raw_advanced = row_data.get("added_advanced")
            for charge_state in normalized_charge_states:
                table = self._table_for_charge_state(charge_state)
                base_label = (
                    str(row_data.get("label", "")).strip() or f"site_{table.rowCount() + 1}"
                )
                row_id = self._new_site_row_id(
                    site_id=site_id,
                    fractional=(float(fractional[0]), float(fractional[1]), float(fractional[2])),
                    charge_state=charge_state,
                )
                self._supercells.matrices[row_id] = effective_row_matrix
                self._last_seen_row_matrices[row_id] = effective_row_matrix
                if row_seed_id is not None:
                    self._row_seed_structure_ids[row_id] = row_seed_id
                if isinstance(raw_params, Mapping) and raw_params:
                    stored_params = self._stored_row_values(
                        row_id, dict(raw_params), record_unset_overrides=False
                    )
                    if stored_params:
                        self._row_parameter_values[row_id] = stored_params
                if isinstance(raw_advanced, (list, tuple, set)):
                    self._row_added_advanced[row_id] = {
                        str(name) for name in raw_advanced if isinstance(name, str)
                    }
                self._store_row_constraint_fields(
                    row_id,
                    mode=row_constraint,
                    normals=row_normals,
                    summary=row_summary,
                    fingerprint=row_fingerprint,
                    owns=row_owns,
                )
                if self._active_host_structure_id is not None:
                    if self._active_host_site_ids is not None:
                        self._active_host_site_ids = self._active_host_site_ids | {site_id}
                    if self._site_host_ids is not None:
                        self._site_host_ids[str(site_id)] = self._active_host_structure_id
                self._insert_row(row_id, self._unique_label(base_label, table=table), table=table)
                added_any = True
        if added_any:
            self._record_last_supercell_matrix(
                last_staged_matrix if last_staged_matrix is not None else inherited
            )
        self._emit_state()

    def focus_charge_state_row(self, charge_state: str, key: str) -> None:
        """Switch to ``charge_state``'s tab and select the row matching ``key``."""

        table = self._table_for_charge_state(charge_state)
        self._charge_tabs.setCurrentWidget(table)
        location = self._row_location_for_key(str(key))
        if location is None:
            return
        target_table, target_row = location
        target_table.clearSelection()
        target_table.selectRow(target_row)
        target_table.scrollToItem(target_table.item(target_row, self._LABEL_COLUMN))

    def _unique_label(self, base_label: str, *, table: QTableWidget) -> str:
        """Return ``base_label``, or it with the first free suffix (``Site 1 2``).

        A label is free when no row of ``table`` and no existing job of that
        charge state has it or shares its normalised CASTEP seed name
        (:meth:`_label_is_taken`).
        """

        if not self._label_is_taken(base_label, table=table, skip_held=True):
            return base_label
        suffix = 2
        while self._label_is_taken(f"{base_label} {suffix}", table=table, skip_held=True):
            suffix += 1
        return f"{base_label} {suffix}"

    def _new_site_row_id(
        self,
        *,
        site_id: UUID,
        fractional: tuple[float, float, float],
        charge_state: str,
    ) -> int:
        """Allocate a row id for a staged site in ``charge_state``'s table."""

        row_id = self._allocate_row_id()
        self._row_site_ids[row_id] = site_id
        self._row_positions[row_id] = fractional
        self._row_charge_states[row_id] = (
            charge_state
            if charge_state in self._tables_by_charge_state
            else POSITIVE_MUON_CHARGE_STATE
        )
        return row_id

    def _store_row_constraint_fields(
        self,
        row_id: int,
        *,
        mode: MuonConstraintMode,
        normals: tuple[tuple[float, float, float], ...] = (),
        summary: str = "",
        fingerprint: str | None = None,
        owns: bool = False,
    ) -> None:
        if mode == "free" and not normals and not summary and fingerprint is None and not owns:
            self._row_muon_constraints.pop(row_id, None)
            self._row_constraint_normals.pop(row_id, None)
            self._row_constraint_summaries.pop(row_id, None)
            self._row_constraint_fingerprints.pop(row_id, None)
            self._row_owns_ionic_constraints.pop(row_id, None)
            return
        self._row_muon_constraints[row_id] = mode
        if normals:
            self._row_constraint_normals[row_id] = normals
        else:
            self._row_constraint_normals.pop(row_id, None)
        if summary:
            self._row_constraint_summaries[row_id] = summary
        else:
            self._row_constraint_summaries.pop(row_id, None)
        if fingerprint is not None:
            self._row_constraint_fingerprints[row_id] = fingerprint
        else:
            self._row_constraint_fingerprints.pop(row_id, None)
        if owns:
            self._row_owns_ionic_constraints[row_id] = True
        else:
            self._row_owns_ionic_constraints.pop(row_id, None)

    def _forget_row(self, row_id: int) -> None:
        super()._forget_row(row_id)
        self._row_site_ids.pop(row_id, None)
        self._row_positions.pop(row_id, None)
        self._row_charge_states.pop(row_id, None)
        self._row_imported.discard(row_id)
        self._row_import_batch_ids.pop(row_id, None)
        self._row_muon_constraints.pop(row_id, None)
        self._row_constraint_normals.pop(row_id, None)
        self._row_constraint_summaries.pop(row_id, None)
        self._row_constraint_fingerprints.pop(row_id, None)
        self._row_owns_ionic_constraints.pop(row_id, None)
        self._row_seed_structure_ids.pop(row_id, None)
        self._last_seen_row_matrices.pop(row_id, None)

    def _charge_state_at_row(self, row: int, *, table: QTableWidget | None = None) -> str:
        row_id = self._row_id_at(row, table=table)
        if row_id is None:
            return POSITIVE_MUON_CHARGE_STATE
        return self._row_charge_states.get(row_id, POSITIVE_MUON_CHARGE_STATE)

    @staticmethod
    def _runtime_key(label: str, charge_state: str) -> str:
        prefix = "muonium" if charge_state == MUONIUM_CHARGE_STATE else "positivemuon"
        return f"{prefix}:{label}"

    def _key_for_label(self, label: str, *, table: QTableWidget) -> str:
        """Qualify ``label`` with ``table``'s charge state: each tab holds one charge state."""

        charge_state = next(
            (state for state, shown in self._tables_by_charge_state.items() if shown is table),
            POSITIVE_MUON_CHARGE_STATE,
        )
        return self._runtime_key(label, charge_state)

    def job_seed_prefix(self, *, table: QTableWidget) -> str:
        """Return the charge-state seed prefix for ``table``."""

        charge_state = next(
            (state for state, shown in self._tables_by_charge_state.items() if shown is table),
            POSITIVE_MUON_CHARGE_STATE,
        )
        return "muonium" if charge_state == MUONIUM_CHARGE_STATE else "positivemuon"

    def _row_display_label(self, row: int, *, table: QTableWidget, quoted: bool = False) -> str:
        charge_label = muon_charge_state_label(self._charge_state_at_row(row, table=table))
        return f"{super()._row_display_label(row, table=table, quoted=quoted)} ({charge_label})"

    def _row_is_read_only(self, row_id: int) -> bool:
        # An imported row's parameters describe a run that already happened;
        # editing them would misdescribe it.
        return row_id in self._row_imported

    def _row_default_overrides(self, row_id: int) -> dict[str, object]:
        # relaxation_adapter runs muonium spin-polarised unless the row says
        # otherwise, so show True rather than Unspecified.
        if self._row_charge_states.get(row_id) == MUONIUM_CHARGE_STATE:
            return {"spin_polarized": True}
        return {}

    def _effective_row_constraint(
        self, row_id: int, *, runtime: Any = None, locked: bool = False
    ) -> tuple[MuonConstraintMode, str]:
        if locked and runtime is not None and getattr(runtime, "ran_muon_constraint", None):
            mode = coerce_muon_constraint(runtime.ran_muon_constraint)
            summary = str(getattr(runtime, "ran_constraint_locus_summary", "") or "")
            if not summary:
                summary = self._row_constraint_summaries.get(row_id, "")
            return mode, summary
        return (
            self._row_muon_constraints.get(row_id, "free"),
            self._row_constraint_summaries.get(row_id, ""),
        )

    def _row_is_configured(self, row_id: int) -> bool:
        return (
            bool(self._row_parameter_values.get(row_id, {}))
            or self._row_muon_constraints.get(row_id, "free") != "free"
        )

    def _dialog_locked_values(self, row_ids: tuple[int, ...]) -> dict[str, str]:
        charges = {
            self._row_charge_states.get(row_id, POSITIVE_MUON_CHARGE_STATE)
            for row_id in row_ids
            if self._row_location_for_id(row_id) is not None
        }
        charge_text = "Variable (selected charge-state tabs)"
        if len(charges) == 1:
            charge_state = next(iter(charges))
            charge_text = f"{muon_charge_for_state(charge_state):+d} ({muon_charge_state_label(charge_state)})"
        locked = {**self._LOCKED_DIALOG_VALUES, "charge": charge_text}
        if (
            row_ids
            and self._row_parameters_locked(row_ids)
            and all(
                self._row_muon_constraints.get(row_id, "free") != "free"
                or self._row_owns_ionic_constraints.get(row_id, False)
                for row_id in row_ids
            )
        ):
            locked["fix_com"] = "FALSE (managed by 'Muon constraint')"
            locked["ionic_constraints"] = "Managed by 'Muon constraint'"
        return locked

    def continue_relaxation_dialog_seed(self, key: object) -> dict[str, object] | None:
        seed = super().continue_relaxation_dialog_seed(key)
        if seed is None:
            return None
        location = self._row_location_for_key(str(key))
        if location is None:
            return seed
        table, row = location
        row_id = self._row_id_at(row, table=table)
        if row_id is None:
            return seed
        runtime = self._runtime_state_at(row, table=table)
        mode, summary = self._effective_row_constraint(row_id, runtime=runtime, locked=True)
        enriched = dict(seed)
        enriched["constraint_note"] = constraint_continue_note(mode, summary)
        if mode != "free" or self._row_owns_ionic_constraints.get(row_id, False):
            locked = dict(enriched.get("locked_values") or {})  # type: ignore[arg-type]
            locked["fix_com"] = "FALSE (managed by 'Muon constraint')"
            locked["ionic_constraints"] = "Managed by 'Muon constraint'"
            raw_params = enriched.get("parameter_values")
            cleaned_params = (
                {
                    name: value
                    for name, value in raw_params.items()
                    if str(name) not in ("fix_com", "ionic_constraints")
                }
                if isinstance(raw_params, Mapping)
                else {}
            )
            if (
                mode == "symmetry"
                and self._host_structure is not None
                and row_id in self._row_positions
            ):
                probe_row = MuonRelaxationRow(
                    site_id=self._row_site_ids[row_id],
                    label=self._label_at_row(row, table=table),
                    initial_fractional_position=self._row_positions[row_id],
                    charge_state=self._row_charge_states.get(row_id, POSITIVE_MUON_CHARGE_STATE),
                    supercell_matrix=(
                        runtime.ran_supercell_matrix
                        if runtime is not None and runtime.ran_supercell_matrix is not None
                        else self._supercells.matrices.get(row_id)
                    ),
                    parameter_values=dict(cleaned_params),
                    muon_constraint="symmetry",
                )
                if spin_polarized_changes_symmetry_locus(self._host_structure, probe_row):
                    spin_val = cleaned_params.get("spin_polarized")
                    spin_label = "FALSE" if spin_val is False else "TRUE"
                    locked["spin_polarized"] = f"{spin_label} (locked by 'Muon constraint')"
            enriched["locked_values"] = locked
            if isinstance(raw_params, Mapping):
                enriched["parameter_values"] = cleaned_params
        return enriched

    def _has_parameter_dialog_extras(self, row_ids: tuple[int, ...]) -> bool:
        return bool(row_ids)

    def _describe_constraint_selection(
        self,
        selected_mode: MuonConstraintMode | None,
        row_ids: tuple[int, ...],
        *,
        read_only: bool,
        spin_polarized_override: Any = _USE_ROW_SPIN_POLARIZED,
    ) -> tuple[str, bool]:
        """Return ``(summary_text, is_warning)`` for the live constraint locus label."""

        if selected_mode is None:
            return (
                "Selected rows use different Muon constraint modes. "
                "Each row keeps its own constraint unless changed here.",
                False,
            )
        if selected_mode == "free":
            return (
                "Equilibrium relaxation — the muon and host atoms relax freely.",
                False,
            )
        if selected_mode == "fixed":
            return (
                "Fixed muon position (3 constraints; host centroid anchored, FIX_COM : FALSE).",
                False,
            )

        if read_only and len(row_ids) == 1:
            row_id = row_ids[0]
            location = self._row_location_for_id(row_id)
            runtime = (
                self._runtime_state_at(location[1], table=location[0])
                if location is not None
                else None
            )
            _mode, stored_summary = self._effective_row_constraint(
                row_id, runtime=runtime, locked=True
            )
            if stored_summary:
                return (
                    f"Symmetry locus: {stored_summary}. "
                    "Host and muon coordinates orbit-averaged; host centroid anchored (FIX_COM : FALSE).",
                    False,
                )

        if self._host_structure is not None:
            previews = []
            for row_id in row_ids:
                pos = self._row_positions.get(row_id)
                if pos is None:
                    continue
                location = self._row_location_for_id(row_id)
                label = (
                    self._label_at_row(location[1], table=location[0])
                    if location is not None
                    else "site"
                )
                effective_spin = (
                    self._effective_spin_polarized_for_row(row_id)
                    if spin_polarized_override is _USE_ROW_SPIN_POLARIZED
                    else spin_polarized_override
                )
                previews.append(
                    preview_muon_symmetry_locus(
                        self._host_structure,
                        initial_fractional_position=pos,
                        supercell_matrix=self._supercells.matrices.get(row_id),
                        charge_state=self._row_charge_states.get(
                            row_id, POSITIVE_MUON_CHARGE_STATE
                        ),
                        spin_polarized=effective_spin,
                        label=label,
                    )
                )
            if len(previews) == 1:
                preview = previews[0]
                if preview.is_constrainable:
                    return (
                        f"Symmetry locus: {preview.locus_summary}. "
                        "Host and muon coordinates orbit-averaged; host centroid anchored (FIX_COM : FALSE).",
                        False,
                    )
                return (f"{preview.locus_summary}. {preview.reason}", True)
            if len(previews) > 1:
                unconstrainable = [p for p in previews if not p.is_constrainable]
                if unconstrainable:
                    return (
                        f"{plural(len(unconstrainable), 'selected row lies', 'selected rows lie')} "
                        "on a general 3D position with 0 symmetry constraints; "
                        "choose 'Fix muon position' or 'Free' for those rows.",
                        True,
                    )
                return (
                    f"All {plural(len(previews), 'selected row')} lie on constrainable 0D–2D "
                    "symmetry loci (host centroid anchored, FIX_COM : FALSE).",
                    False,
                )

        if len(row_ids) == 1:
            stored_summary = self._row_constraint_summaries.get(row_ids[0], "")
            if stored_summary:
                return (f"Symmetry locus: {stored_summary}.", False)
        return (
            "Projects the muon onto its 0D, 1D, or 2D host symmetry locus with "
            "orbit-averaged coordinates and host-centroid anchoring (FIX_COM : FALSE).",
            False,
        )

    def _attach_parameter_dialog_extras(
        self,
        dialog: ParameterDialog,
        row_ids: tuple[int, ...],
        *,
        read_only: bool,
    ) -> QComboBox:
        modes: list[MuonConstraintMode] = []
        for row_id in row_ids:
            location = self._row_location_for_id(row_id)
            runtime = (
                self._runtime_state_at(location[1], table=location[0])
                if location is not None
                else None
            )
            mode, _summary = self._effective_row_constraint(
                row_id, runtime=runtime, locked=read_only
            )
            modes.append(mode)
        distinct_modes = list(dict.fromkeys(modes))
        is_mixed = len(distinct_modes) > 1

        constraint_row = QHBoxLayout()
        constraint_label = QLabel("Muon constraint", dialog)
        combo = QComboBox(dialog)
        combo.setObjectName("muonConstraintCombo")
        combo.setAccessibleName("Muon constraint")
        constraint_label.setBuddy(combo)
        if is_mixed:
            combo.addItem("Mixed (keep each row)", None)
        for mode_value in VALID_MUON_CONSTRAINTS:
            combo.addItem(MUON_CONSTRAINT_LABELS[mode_value], mode_value)
        if is_mixed:
            combo.setCurrentIndex(0)
        else:
            target_mode = distinct_modes[0] if distinct_modes else "free"
            target_idx = combo.findData(target_mode)
            if target_idx >= 0:
                combo.setCurrentIndex(target_idx)
        if read_only:
            combo.setEnabled(False)
        constraint_row.addWidget(constraint_label)
        constraint_row.addWidget(combo, 1)

        summary_label = dialog._make_wrapped_label("")
        summary_label.setAccessibleName("Constraint locus summary")
        dialog._muon_constraint_combo = combo  # type: ignore[attr-defined]
        dialog._muon_constraint_summary_label = summary_label  # type: ignore[attr-defined]

        root = dialog.layout()
        assert root is not None
        scroll_index = root.indexOf(dialog._scroll_area)
        insert_at = scroll_index if scroll_index >= 0 else max(0, root.count() - 2)
        root.insertLayout(insert_at, constraint_row)
        root.insertWidget(insert_at + 1, summary_label)

        def _pending_spin_polarized() -> Any:
            if read_only:
                return _USE_ROW_SPIN_POLARIZED
            spin_row = dialog._rows.get("spin_polarized")
            if spin_row is None or spin_row.editor is None:
                return _USE_ROW_SPIN_POLARIZED
            if dialog._is_untouched_mixed("spin_polarized"):
                return _USE_ROW_SPIN_POLARIZED
            raw_spin = spin_row.editor.value()
            return raw_spin if isinstance(raw_spin, bool) else None

        button_box = dialog.findChild(QDialogButtonBox)
        ok_button = (
            button_box.button(QDialogButtonBox.StandardButton.Ok)
            if (button_box is not None and not read_only)
            else None
        )

        def _update_summary() -> None:
            selected = combo.currentData()
            text, is_warning = self._describe_constraint_selection(
                selected,
                row_ids,
                read_only=read_only,
                spin_polarized_override=_pending_spin_polarized(),
            )
            summary_label.setText(text)
            if is_warning:
                style_warning_text(summary_label)
            else:
                style_hint_text(summary_label)
            label_style = summary_label.style()
            if label_style is not None:
                label_style.unpolish(summary_label)
                label_style.polish(summary_label)
            summary_label.updateGeometry()
            summary_label.update()
            if ok_button is not None:
                block_accept = selected == "symmetry" and is_warning
                ok_button.setEnabled(not block_accept)
                ok_button.setToolTip(text if block_accept else "")

        connected_spin_editor_ids: set[int] = set()

        def _connect_spin_editor() -> None:
            spin_row = dialog._rows.get("spin_polarized")
            if spin_row is None or spin_row.editor is None:
                return
            editor_id = id(spin_row.editor)
            if editor_id in connected_spin_editor_ids:
                return
            connected_spin_editor_ids.add(editor_id)
            spin_row.editor.value_changed.connect(lambda *_: _update_summary())

        orig_rebuild_rows = dialog._rebuild_rows

        def _rebuild_and_reconnect(*args: Any, **kwargs: Any) -> Any:
            result = orig_rebuild_rows(*args, **kwargs)
            _connect_spin_editor()
            _update_summary()
            return result

        dialog._rebuild_rows = _rebuild_and_reconnect  # type: ignore[method-assign]

        orig_reset_parameter = dialog._reset_parameter

        def _reset_and_refresh(name: str, *args: Any, **kwargs: Any) -> Any:
            result = orig_reset_parameter(name, *args, **kwargs)
            if name == "spin_polarized":
                _update_summary()
            return result

        dialog._reset_parameter = _reset_and_refresh  # type: ignore[method-assign]

        combo.currentIndexChanged.connect(lambda *_: _update_summary())
        _connect_spin_editor()
        _update_summary()
        return combo

    def _snapshot_parameter_dialog_extras(self, handle: Any) -> MuonConstraintMode | None:
        if isinstance(handle, QComboBox):
            selected = handle.currentData()
            if isinstance(selected, str) and selected in VALID_MUON_CONSTRAINTS:
                return selected  # type: ignore[return-value]
        return None

    def _apply_parameter_dialog_extras(
        self, handle: MuonConstraintMode | None, row_ids: tuple[int, ...]
    ) -> None:
        if handle is None:
            return
        for row_id in row_ids:
            if handle == "free":
                self._store_row_constraint_fields(row_id, mode="free")
                continue
            if handle == "fixed":
                self._store_row_constraint_fields(
                    row_id,
                    mode="fixed",
                    normals=FIXED_MUON_CONSTRAINT_NORMALS,
                    summary=_FIXED_SUMMARY_TEXT,
                    owns=True,
                )
                continue
            # Use the fast cached locus preview on the UI thread (full structure
            # orbit-averaging and anchor fingerprinting run during configure/expand).
            if self._host_structure is not None and row_id in self._row_positions:
                location = self._row_location_for_id(row_id)
                label = (
                    self._label_at_row(location[1], table=location[0])
                    if location is not None
                    else "site"
                )
                preview = preview_muon_symmetry_locus(
                    self._host_structure,
                    initial_fractional_position=self._row_positions[row_id],
                    supercell_matrix=self._supercells.matrices.get(row_id),
                    charge_state=self._row_charge_states.get(row_id, POSITIVE_MUON_CHARGE_STATE),
                    spin_polarized=self._effective_spin_polarized_for_row(row_id),
                    label=label,
                )
                if preview.is_constrainable:
                    self._store_row_constraint_fields(
                        row_id,
                        mode="symmetry",
                        normals=preview.constraint_normals_cartesian,
                        summary=preview.locus_summary,
                        owns=True,
                    )
                else:
                    self._store_row_constraint_fields(
                        row_id,
                        mode="symmetry",
                        summary=preview.locus_summary,
                        owns=False,
                    )
                continue
            self._store_row_constraint_fields(row_id, mode="symmetry")

    def _configurable_row_ids(self, row_ids: tuple[int, ...]) -> tuple[int, ...]:
        editable = tuple(row_id for row_id in row_ids if row_id not in self._row_imported)
        excluded = len(row_ids) - len(editable)
        if not editable:
            QMessageBox.information(
                self,
                "Imported rows are read-only",
                f"The selected {'row was' if len(row_ids) == 1 else 'rows were'} imported from calculations run outside "
                "MuFinder, so their parameters cannot be edited. Use Configure on a "
                "single row to view them.",
            )
            return ()
        if excluded:
            QMessageBox.information(
                self,
                "Imported rows excluded",
                f"{plural(excluded, 'imported row was', 'imported rows were')} left out of this edit because their "
                "parameters describe calculations that have already run.",
            )
        return editable

    def _removable_row_ids(self, row_ids: tuple[int, ...]) -> tuple[int, ...]:
        # Removing an imported row must go through the dedicated cascade, which
        # first checks whether anything downstream still references it.
        protected = tuple(row_id for row_id in row_ids if row_id in self._row_imported)
        if protected:
            QMessageBox.information(
                self,
                "Imported rows are read-only",
                f"{plural(len(protected), 'imported row was', 'imported rows were')} not removed. Imported "
                "relaxations own the only copy of their results, so they are "
                "removed through 'Remove imported relaxations…' in the File menu instead.",
            )
        return tuple(row_id for row_id in row_ids if row_id not in protected)

    def create_row_cells(self, table: QTableWidget, row: int, row_id: int) -> None:
        for column, value in zip(
            (self._INITIAL_FX_COLUMN, self._INITIAL_FY_COLUMN, self._INITIAL_FZ_COLUMN),
            self._row_positions[row_id],
            strict=True,
        ):
            set_workflow_table_item(table, row, column, f"{float(value):.3f}")
        for column in (
            self._FINAL_FX_COLUMN,
            self._FINAL_FY_COLUMN,
            self._FINAL_FZ_COLUMN,
            self._TOTAL_ENERGY_COLUMN,
        ):
            set_workflow_table_item(table, row, column, "")

    def _on_theme_reapplied(self) -> None:
        self._refresh_all_rows()
        for table in self._all_tables():
            table.viewport().update()

    def _constraint_badge_text(self, row_id: int, *, runtime: Any, locked: bool) -> str:
        mode, summary = self._effective_row_constraint(row_id, runtime=runtime, locked=locked)
        if mode == "free":
            return ""
        if mode == "fixed":
            return "Fix"
        dim = _constraint_dimension_tag(summary, self._row_constraint_normals.get(row_id, ()))
        return f"Sym {dim}" if dim else "Sym"

    def _row_diagnostics_tooltip(
        self, row_id: int, *, runtime: Any, status: str, locked: bool
    ) -> str:
        lines: list[str] = []
        mode, summary = self._effective_row_constraint(row_id, runtime=runtime, locked=locked)
        if mode != "free":
            mode_label = MUON_CONSTRAINT_LABELS.get(mode, mode)
            if summary:
                lines.append(f"Muon constraint: {mode_label} — {summary}")
            else:
                lines.append(f"Muon constraint: {mode_label}")
        if runtime is not None:
            force = getattr(runtime, "unconstrained_muon_force_eV_per_A", None)
            force_tol = getattr(runtime, "geom_force_tol_eV_per_A", None)
            if force is not None:
                if force_tol is not None and force > force_tol:
                    lines.append(
                        f"Pre-constraint |F_μ|: {force:.4f} eV/Å "
                        f"(exceeds tolerance {force_tol:.4g} eV/Å)"
                    )
                elif force_tol is not None:
                    lines.append(
                        f"Pre-constraint |F_μ|: {force:.4f} eV/Å "
                        f"(within tolerance {force_tol:.4g} eV/Å)"
                    )
                else:
                    lines.append(f"Pre-constraint |F_μ|: {force:.4f} eV/Å")
            elif mode != "free" and status in ("completed", "not converged"):
                lines.append("Pre-constraint |F_μ|: n/a (CASTEP reported only constrained forces)")
            excursion = getattr(runtime, "muon_excursion_ang", None)
            centroid_shift = getattr(runtime, "host_centroid_shift_ang", None)
            max_host_disp = getattr(runtime, "max_host_displacement_ang", None)
            if excursion is not None:
                lines.append(f"Host-frame muon excursion: {excursion:.3f} Å")
            if centroid_shift is not None:
                lines.append(f"Host centroid shift: {centroid_shift:.3f} Å")
            if max_host_disp is not None:
                lines.append(f"Max host displacement: {max_host_disp:.3f} Å")
        return "\n".join(lines)

    def _row_configure_tooltip_suffix(self, row_id: int, *, runtime: Any, status: str) -> str:
        locked = status in ("queued", "running", "completed") or self._row_is_read_only(row_id)
        return self._row_diagnostics_tooltip(row_id, runtime=runtime, status=status, locked=locked)

    def refresh_row_cells(
        self,
        table: QTableWidget,
        row: int,
        row_id: int,
        runtime: Any,
        *,
        status: str,
        locked: bool,
    ) -> None:
        final = None if runtime is None else runtime.final_fractional_position
        diagnostics_tip = self._row_diagnostics_tooltip(
            row_id, runtime=runtime, status=status, locked=locked
        )
        for column, value in zip(
            (self._FINAL_FX_COLUMN, self._FINAL_FY_COLUMN, self._FINAL_FZ_COLUMN),
            final or (None, None, None),
            strict=True,
        ):
            self._set_float_item(row, column, value, formatter=".3f", table=table)
            item = table.item(row, column)
            if item is not None:
                item.setToolTip(diagnostics_tip)
        self._set_float_item(
            row,
            self._TOTAL_ENERGY_COLUMN,
            None if runtime is None else runtime.total_energy,
            table=table,
        )

        badge_text = self._constraint_badge_text(row_id, runtime=runtime, locked=locked)
        label_item = table.item(row, self._LABEL_COLUMN)
        if label_item is not None:
            label_item.setData(CONSTRAINT_INDICATOR_ROLE, badge_text)
            label_item.setData(
                Qt.ItemDataRole.AccessibleDescriptionRole,
                (diagnostics_tip or badge_text) if badge_text else "",
            )
            _apply_item_diagnostics_tooltip(label_item, diagnostics_tip)

        status_item = table.item(row, self._STATUS_COLUMN)
        if status_item is not None:
            _apply_item_diagnostics_tooltip(status_item, diagnostics_tip)

    def _create_analysis_workspace_from_selection(self) -> None:
        keys = self._selected_keys()
        if not keys:
            QMessageBox.information(
                self,
                "No relaxations selected",
                "Select one or more completed structural relaxation rows first.",
            )
            return
        self.analysis_workspace_requested.emit(keys)

    def _build_config_or_warn(
        self, *, target_keys: Sequence[object] | None = None
    ) -> MuonRelaxationConfig | None:
        config = super()._build_config_or_warn(target_keys=target_keys)
        if config is None or self._host_structure is None:
            return config
        for row in config.rows:
            if row.imported or row.muon_constraint != "symmetry":
                continue
            location = self._row_location_for_key(muon_relaxation_row_key(row))
            if location is not None:
                row_id = self._row_id_at(location[1], table=location[0])
                if row_id is not None and not self._row_is_editable(row_id):
                    continue
            raw_spin = row.parameter_values.get("spin_polarized")
            spin_arg = raw_spin if isinstance(raw_spin, bool) else None
            preview = preview_muon_symmetry_locus(
                self._host_structure,
                initial_fractional_position=row.initial_fractional_position,
                supercell_matrix=row.supercell_matrix,
                charge_state=row.charge_state,
                spin_polarized=spin_arg,
                label=row.label,
            )
            if not preview.is_constrainable:
                QMessageBox.warning(self, "Muon relaxation setup invalid", preview.reason)
                return None
        return config

    def build_config_for_rows(
        self, rows: Sequence[RowEntry], *, use_recorded: bool
    ) -> MuonRelaxationConfig:
        config_rows: list[MuonRelaxationRow] = []
        for entry in rows:
            matrix, added_advanced, _runtime = self._row_config_fields(
                entry, use_recorded=use_recorded
            )
            config_rows.append(
                MuonRelaxationRow(
                    site_id=self._row_site_ids[entry.row_id],
                    label=entry.label,
                    initial_fractional_position=self._row_positions[entry.row_id],
                    charge_state=self._charge_state_at_row(entry.row, table=entry.table),
                    supercell_matrix=matrix,
                    parameter_values=dict(self._row_parameter_values.get(entry.row_id, {})),
                    added_advanced=tuple(sorted(added_advanced)),
                    imported=entry.row_id in self._row_imported,
                    import_batch_id=self._row_import_batch_ids.get(entry.row_id),
                    muon_constraint=self._row_muon_constraints.get(entry.row_id, "free"),
                    constraint_normals_cartesian=self._row_constraint_normals.get(entry.row_id, ()),
                    constraint_locus_summary=self._row_constraint_summaries.get(entry.row_id, ""),
                    constraint_anchor_fingerprint=self._row_constraint_fingerprints.get(
                        entry.row_id
                    ),
                    workflow_owns_ionic_constraints=bool(
                        self._row_owns_ionic_constraints.get(entry.row_id, False)
                    ),
                    seed_structure_id=self._row_seed_structure_ids.get(entry.row_id),
                )
            )
        return MuonRelaxationConfig(rows=tuple(config_rows))

    def collect_state(self) -> dict[str, Any]:
        rows: list[dict[str, object]] = []
        for entry in self._row_entries():
            row_id = entry.row_id
            row_payload: dict[str, object] = {
                "site_id": str(self._row_site_ids[row_id]),
                "label": entry.label,
                "fractional_position": list(self._row_positions[row_id]),
                "charge_state": self._charge_state_at_row(entry.row, table=entry.table),
                "supercell_matrix": self._supercell_matrix_state(row_id),
                "parameter_values": dict(self._row_parameter_values.get(row_id, {})),
                "added_advanced": sorted(self._row_added_advanced.get(row_id, set())),
                "imported": row_id in self._row_imported,
                "import_batch_id": (
                    str(self._row_import_batch_ids[row_id])
                    if row_id in self._row_import_batch_ids
                    else None
                ),
            }
            mode = self._row_muon_constraints.get(row_id, "free")
            normals = self._row_constraint_normals.get(row_id, ())
            summary = self._row_constraint_summaries.get(row_id, "")
            fingerprint = self._row_constraint_fingerprints.get(row_id)
            owns = bool(self._row_owns_ionic_constraints.get(row_id, False))
            if mode != "free" or normals or summary or fingerprint is not None or owns:
                row_payload["muon_constraint"] = mode
                row_payload["constraint_normals_cartesian"] = [
                    [float(component) for component in normal] for normal in normals
                ]
                row_payload["constraint_locus_summary"] = summary
                row_payload["constraint_anchor_fingerprint"] = fingerprint
                row_payload["workflow_owns_ionic_constraints"] = owns
            if row_id in self._row_seed_structure_ids:
                row_payload["seed_structure_id"] = str(self._row_seed_structure_ids[row_id])
            rows.append(row_payload)
        state: dict[str, Any] = {"rows": rows}
        if self._last_supercell_matrices:
            state["last_supercell_matrix"] = {
                host_key: [list(line) for line in matrix]
                for host_key, matrix in self._last_supercell_matrices.items()
            }
        return state

    def set_form_state(self, state: dict[str, Any]) -> None:
        with self._restoring_form():
            self._row_muon_constraints.clear()
            self._row_constraint_normals.clear()
            self._row_constraint_summaries.clear()
            self._row_constraint_fingerprints.clear()
            self._row_owns_ionic_constraints.clear()
            self._row_seed_structure_ids.clear()
            self._last_supercell_matrices = {}
            raw_last_matrices = (
                state.get("last_supercell_matrix", {}) if isinstance(state, dict) else {}
            )
            if isinstance(raw_last_matrices, Mapping):
                for raw_host_id, raw_matrix in raw_last_matrices.items():
                    validated = _validated_supercell_matrix(raw_matrix)
                    if validated is not None:
                        self._last_supercell_matrices[str(raw_host_id)] = validated
            raw_rows = state.get("rows", []) if isinstance(state, dict) else []
            for entry in raw_rows if isinstance(raw_rows, list) else []:
                if not isinstance(entry, dict):
                    continue
                try:
                    site_id = UUID(str(entry.get("site_id")))
                except (TypeError, ValueError):
                    continue
                fractional = entry.get("fractional_position", (0.0, 0.0, 0.0))
                if not isinstance(fractional, (list, tuple)) or len(fractional) != 3:
                    continue
                charge_state = str(entry.get("charge_state", POSITIVE_MUON_CHARGE_STATE))
                table = self._table_for_charge_state(charge_state)
                label = str(entry.get("label", "")).strip() or f"site_{table.rowCount() + 1}"
                row_id = self._new_site_row_id(
                    site_id=site_id,
                    fractional=(float(fractional[0]), float(fractional[1]), float(fractional[2])),
                    charge_state=charge_state,
                )
                # The imported marker is read *before* the parameter values,
                # because sanitising them consults it: an imported row keeps
                # names the current keyword catalog does not know.
                if bool(entry.get("imported", False)):
                    self._row_imported.add(row_id)
                    raw_batch_id = entry.get("import_batch_id")
                    if raw_batch_id is not None:
                        try:
                            self._row_import_batch_ids[row_id] = UUID(str(raw_batch_id))
                        except (TypeError, ValueError):
                            # A malformed batch id must not silently unlock the
                            # row: keep it imported, just ungrouped.
                            pass
                self._restore_row_fields(
                    row_id,
                    entry,
                    params_key="parameter_values",
                    keep_unknown=row_id in self._row_imported,
                )
                self._store_row_constraint_fields(
                    row_id,
                    mode=coerce_muon_constraint(entry.get("muon_constraint")),
                    normals=coerce_constraint_normals(entry.get("constraint_normals_cartesian")),
                    summary=str(entry.get("constraint_locus_summary", "") or ""),
                    fingerprint=coerce_constraint_anchor_fingerprint(
                        entry.get("constraint_anchor_fingerprint")
                    ),
                    owns=bool(entry.get("workflow_owns_ionic_constraints", False)),
                )
                raw_seed_id = entry.get("seed_structure_id")
                if raw_seed_id is not None:
                    try:
                        self._row_seed_structure_ids[row_id] = UUID(str(raw_seed_id))
                    except (TypeError, ValueError):
                        pass
                self._insert_row(row_id, label, table=table)
            self._last_seen_row_matrices = dict(self._supercells.matrices)
