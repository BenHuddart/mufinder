"""Non-modal Magnetic Fields results window for one calculation row.

Displays a row's latest dipolar-field calculation:
- :class:`~mufinder.app.fact_card.FactCard` header with Site, Magnetic structure, Sample,
  and recorded automatic numerical settings (summation sphere/cells, phase sampling).
- Status and warning banners (unrelaxed UEP estimate, older calculation method, edited
  out-of-date inputs, contact-shell tie warnings).
- Commensurate mode: grouped unique-``|B|`` table, per-image vector table, term-by-term
  field breakdown, and group hints.
- Incommensurate distribution mode: summary table (``Mean |B|``, ``RMS |B|``, ``Min–Max |B|``),
  term-by-term breakdown, convergence checks, embedded :class:`~mufinder.app.plot_canvas.PlotFrame`
  rendering ``p(|B|)`` via :func:`~mufinder.app.magnetic_field_distribution_dialog.draw_distribution_plot`,
  and ``Export plot data…``.
- Footer bar with ``Dipolar tensor…`` and ``Nuclear widths…`` launchers, ``Export table…``
  (CSV and Markdown), and ``Close``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import csv
import io
from pathlib import Path
from uuid import UUID

import numpy as np
from PySide6.QtCore import QEvent, QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from mufinder.app.export_dialogs import (
    CSV_FORMAT,
    DATA_TEXT_FORMATS,
    MARKDOWN_FORMAT,
    ask_save_path,
    report_export_saved,
    write_export,
)
from mufinder.app.fact_card import Fact, FactCard
from mufinder.app.magnetic_field_distribution_dialog import (
    build_distribution_table_export,
    distribution_title_label,
    draw_distribution_plot,
)
from mufinder.app.plot_canvas import PlotFrame, create_plot_canvas
from mufinder.app.result_notes import older_method_results_note
from mufinder.app.screen_utils import clamped_size
from mufinder.app.table_keyboard import set_screen_tab_order
from mufinder.app.theme import (
    SPACING,
    current_palette,
    form_spacing,
    is_theme_change_event,
    make_empty_state_label,
    page_margins,
    style_hint_text,
    style_subsection_title,
    style_warning_text,
)
from mufinder.app.workflow_table_utils import (
    NO_VALUE_TEXT,
    apply_padded_table_rows,
    create_workflow_table,
    format_table_number,
    format_vector_components,
    selected_table_rows,
)
from mufinder.domain.models import MagneticFieldRow, magnetic_field_row_owner
from mufinder.domain.text import plural
from mufinder.persistence.codec import uuid_or_none
from mufinder.science.magnetic_fields import (
    MagneticFieldDistributionResult,
    distribution_fields_from_json,
    summarize_commensurate_group,
)
from mufinder.services.magnetic_field_calculation import non_finite_field_label
from mufinder.services.magnetic_field_results import (
    MAGNETIC_FIELD_RESULT_TYPE,
    UNRELAXED_SITE_NOTE,
    field_result_uses_older_method,
    is_unrelaxed_site_source,
    magnetic_field_owner_form,
    magnetic_field_owner_model,
    owner_host_moments_moved,
)
from mufinder.services.magnetic_field_rows import (
    MagneticFieldRowStatus,
    magnetic_field_row_result,
    magnetic_field_row_status_detail,
    row_fractional_position,
    row_site_source,
)
from mufinder.services.magnetic_field_settings import phase_sampling_label
from mufinder.services.magnetic_field_sites import CUSTOM_SITE_SOURCE
from mufinder.services.project_document import ProjectDocument
from mufinder.services.tabular_export import export_provenance, write_table_export

_COMMENSURATE_GROUP_HEADERS = ("Group / Site", "Count", "|B| (T)")
_PER_IMAGE_HEADERS = ("Site", "Position", "Bx (T)", "By (T)", "Bz (T)", "|B| (T)")
_COMMENSURATE_BREAKDOWN_HEADERS = ("Term", "Bx (T)", "By (T)", "Bz (T)", "|B| (T)")
_DISTRIBUTION_SUMMARY_HEADERS = (
    "Group / Site",
    "Count",
    "Mean |B| (T)",
    "RMS |B| (T)",
    "Min–Max |B| (T)",
)
_DISTRIBUTION_BREAKDOWN_HEADERS = (
    "Term",
    "Mean Bx (T)",
    "Mean By (T)",
    "Mean Bz (T)",
    "RMS |B| (T)",
)
_COMMENSURATE_TERMS = (
    ("Dipolar", "dipolar_T"),
    ("Lorentz", "lorentz_T"),
    ("Contact", "contact_T"),
    ("Demagnetizing", "demag_T"),
    ("Distortion correction", "distortion_T"),
    ("Applied", "applied_T"),
)
_DISTRIBUTION_TERMS = (
    ("Dipolar", "dipolar"),
    ("Lorentz", "lorentz"),
    ("Contact", "contact"),
    ("Demagnetizing", "demag"),
    ("Applied", "applied"),
)
_MERGED_DIPOLAR_LORENTZ_LABEL = "Dipolar (incl. Lorentz)"


def _safe_filename_stem(label: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in label.strip())
    return cleaned.strip("_") or "magnetic_field_results"


def _entry_multiplicity(payload: Mapping[str, object]) -> int:
    raw = payload.get("multiplicity", 1)
    if isinstance(raw, bool) or not isinstance(raw, (int, np.integer)):
        return 1
    return max(1, int(raw))


def _merges_dipolar_and_lorentz(payload: Mapping[str, object]) -> bool:
    params = payload.get("calculation_parameters")
    return isinstance(params, Mapping) and bool(params.get("modulated", False))


def _contact_shell_warning_lines(payload: Mapping[str, object]) -> list[str]:
    params = payload.get("calculation_parameters")
    warnings = params.get("contact_shell_warnings") if isinstance(params, Mapping) else None
    if not isinstance(warnings, Sequence) or isinstance(warnings, (str, bytes)):
        return []
    return [f"Contact shell: {warning}" for warning in warnings if isinstance(warning, str)]


def _convergence_lines(raw_checks: object) -> list[str]:
    if not isinstance(raw_checks, Sequence) or isinstance(raw_checks, (str, bytes)):
        return []
    lines: list[str] = []
    for check in raw_checks:
        if not isinstance(check, Mapping):
            continue
        verdict = "OK" if check.get("converged") else "Needs attention"
        lines.append(
            f"{check.get('label', check.get('setting', 'Check'))}: {verdict}. "
            f"{check.get('message', '')}".strip()
        )
    return lines


def _commensurate_breakdown_rows(
    payload: Mapping[str, object], *, modulated_hint: bool = False
) -> list[tuple[str, ...]]:
    rows: list[tuple[str, ...]] = []
    merge = modulated_hint or _merges_dipolar_and_lorentz(payload)
    for label, key in _COMMENSURATE_TERMS:
        if merge and key == "lorentz_T":
            continue
        vector = np.asarray(payload.get(key, ()), dtype=float)
        if key == "applied_T" and (vector.shape != (3,) or not np.any(vector != 0.0)):
            continue
        if merge and key == "dipolar_T":
            label = _MERGED_DIPOLAR_LORENTZ_LABEL
            lorentz = np.asarray(payload.get("lorentz_T", ()), dtype=float)
            vector = vector + lorentz if lorentz.shape == vector.shape == (3,) else np.empty(0)
        if vector.shape == (3,):
            rows.append(
                (
                    label,
                    *format_vector_components(vector),
                    format_table_number(float(np.linalg.norm(vector))),
                )
            )
    if not rows:
        return []
    total = np.asarray(payload.get("total_T", (0.0, 0.0, 0.0)), dtype=float)
    if total.shape == (3,):
        rows.append(
            (
                "Total",
                *format_vector_components(total),
                format_table_number(float(np.linalg.norm(total))),
            )
        )
    return rows


def _distribution_breakdown_rows(payload: Mapping[str, object]) -> list[tuple[str, ...]]:
    terms = payload.get("terms")
    if not isinstance(terms, Mapping):
        return []
    merged = payload.get("dipolar_lorentz")
    merge = _merges_dipolar_and_lorentz(payload) and isinstance(merged, Mapping)
    entries: list[tuple[str, object]] = []
    for label, key in _DISTRIBUTION_TERMS:
        if merge and key == "lorentz":
            continue
        if key == "applied":
            term = terms.get(key)
            if not isinstance(term, Mapping):
                continue
            try:
                applied_mean = np.asarray(term.get("mean_T"), dtype=float)
                applied_rms = float(term.get("rms_T"))
            except (TypeError, ValueError):
                continue
            if applied_mean.shape != (3,) or (
                applied_rms == 0.0 and not np.any(applied_mean != 0.0)
            ):
                continue
        if merge and key == "dipolar":
            entries.append((_MERGED_DIPOLAR_LORENTZ_LABEL, merged))
        else:
            entries.append((label, terms.get(key)))
    entries.append(
        ("Total", {"mean_T": payload.get("mean_T"), "rms_T": payload.get("total_rms_T")})
    )
    rows: list[tuple[str, ...]] = []
    for label, term in entries:
        if not isinstance(term, Mapping):
            return []
        try:
            mean = np.asarray(term.get("mean_T"), dtype=float)
            rms = float(term.get("rms_T"))
        except (TypeError, ValueError):
            return []
        if mean.shape != (3,):
            return []
        rows.append((label, *format_vector_components(mean, scale=rms), format_table_number(rms)))
    return rows


def _commensurate_members(payload: Mapping[str, object]) -> list[Mapping[str, object]]:
    raw_members = payload.get("members")
    if isinstance(raw_members, Sequence) and not isinstance(raw_members, (str, bytes)):
        members = [item for item in raw_members if isinstance(item, Mapping)]
        if members:
            return members
    return [payload]


def _distribution_magnitude_stats(
    payload: Mapping[str, object],
) -> tuple[float | None, float | None, float | None, float | None]:
    """Return ``(mean_mag, rms_mag, min_mag, max_mag)`` in Tesla for one distribution payload."""

    try:
        fields = distribution_fields_from_json(payload)
    except (TypeError, ValueError):
        fields = np.zeros((0, 3), dtype=float)
    if fields.ndim == 2 and fields.shape[1] == 3 and fields.size:
        mags = np.linalg.norm(fields, axis=1)
        mean_mag = float(np.mean(mags))
        raw_rms = payload.get("total_rms_T")
        rms_mag = (
            float(raw_rms)
            if isinstance(raw_rms, (int, float)) and not isinstance(raw_rms, bool)
            else float(np.sqrt(np.mean(mags**2)))
        )
        return (mean_mag, rms_mag, float(np.min(mags)), float(np.max(mags)))

    centres = np.asarray(payload.get("histogram_centres_T", ()), dtype=float)
    counts = np.asarray(payload.get("histogram_counts", ()), dtype=float)
    if centres.size and centres.shape == counts.shape and np.any(counts > 0):
        mask = np.isfinite(centres) & np.isfinite(counts) & (counts > 0)
        if np.any(mask):
            c = centres[mask]
            w = counts[mask]
            total_w = float(np.sum(w))
            mean_mag = float(np.sum(c * w) / total_w)
            rms_mag = float(np.sqrt(np.sum((c**2) * w) / total_w))
            return (mean_mag, rms_mag, float(np.min(c)), float(np.max(c)))
    return (None, None, None, None)


def _format_position(raw: object) -> str:
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)) and len(raw) == 3:
        try:
            x, y, z = (float(raw[0]), float(raw[1]), float(raw[2]))
            return f"({x:.4f}, {y:.4f}, {z:.4f})"
        except (TypeError, ValueError):
            pass
    return NO_VALUE_TEXT


def _group_hint_text(payload: Mapping[str, object], *, kind: str) -> str:
    mult = _entry_multiplicity(payload)
    if mult <= 1:
        return ""
    if kind != "commensurate":
        return f"Group of {plural(mult, 'equivalent site')} with matching |B| distribution."
    summary = summarize_commensurate_group(payload)
    parts: list[str] = []
    if summary.directions_vary:
        parts.append(
            f"Group of {plural(mult, 'equivalent site')} with matching |B| "
            "(field vector directions vary across members)."
        )
    else:
        parts.append(f"Group of {plural(mult, 'equivalent site')} with matching |B|.")
    if summary.group_mean_magnitude_T is not None:
        parts.append(f"Group mean |B| = {format_table_number(summary.group_mean_magnitude_T)} T.")
    return " ".join(parts)


def _numerical_settings_facts(payloads: Sequence[Mapping[str, object]], *, kind: str) -> list[Fact]:
    if not payloads:
        return []
    params = payloads[0].get("calculation_parameters")
    if not isinstance(params, Mapping):
        return []
    facts: list[Fact] = []
    radius = params.get("radius_ang")
    cells = params.get("cells")
    if isinstance(radius, (int, float)) and not isinstance(radius, bool):
        sphere_text = f"Sphere {float(radius):g} Å"
        if isinstance(cells, Sequence) and not isinstance(cells, (str, bytes)) and len(cells) == 3:
            try:
                na, nb, nc = (int(cells[0]), int(cells[1]), int(cells[2]))
                sphere_text += f" ({na} × {nb} × {nc} cells)"
            except (TypeError, ValueError):
                pass
        facts.append(("Lattice sum", sphere_text))
    if kind == "distribution":
        raw_sampling = params.get("resolved_phase_sampling", params.get("phase_sampling"))
        raw_count = params.get("phase_sample_count")
        if raw_sampling is not None or raw_count is not None:
            method = phase_sampling_label(raw_sampling) if raw_sampling is not None else "Auto"
            if isinstance(raw_count, (int, np.integer)) and not isinstance(raw_count, bool):
                facts.append(("Phase sampling", f"{method} ({int(raw_count):,} samples)"))
            else:
                facts.append(("Phase sampling", method))
        raw_bins = params.get("histogram_bins")
        if isinstance(raw_bins, (int, np.integer)) and not isinstance(raw_bins, bool):
            facts.append(("Histogram bins", str(int(raw_bins))))
    return facts


def render_field_results_csv(
    kind: str,
    payloads: Sequence[Mapping[str, object]],
) -> str:
    """Render commensurate or distribution field results as rectangular CSV text."""

    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    if kind == "commensurate":
        writer.writerow(
            [
                "Group / Site",
                "Count",
                "Site",
                "fx",
                "fy",
                "fz",
                "Bx (T)",
                "By (T)",
                "Bz (T)",
                "|B| (T)",
            ]
        )
        for index, payload in enumerate(payloads, start=1):
            group_label = str(payload.get("site_label", f"site {index}"))
            mult = _entry_multiplicity(payload)
            for member in _commensurate_members(payload):
                m_label = str(member.get("site_label", group_label))
                pos = member.get("muon_position")
                if (
                    isinstance(pos, Sequence)
                    and not isinstance(pos, (str, bytes))
                    and len(pos) == 3
                ):
                    fx, fy, fz = (
                        f"{float(pos[0]):.6f}",
                        f"{float(pos[1]):.6f}",
                        f"{float(pos[2]):.6f}",
                    )
                else:
                    fx, fy, fz = ("", "", "")
                total = np.asarray(member.get("total_T", (0.0, 0.0, 0.0)), dtype=float)
                if total.shape != (3,):
                    total = np.zeros(3, dtype=float)
                mag = float(member.get("magnitude_T", np.linalg.norm(total)))
                bx, by, bz = format_vector_components(total, scale=mag)
                writer.writerow(
                    [
                        group_label,
                        str(mult),
                        m_label,
                        fx,
                        fy,
                        fz,
                        bx,
                        by,
                        bz,
                        format_table_number(mag),
                    ]
                )
    else:
        writer.writerow(
            ["Group / Site", "Count", "Mean |B| (T)", "RMS |B| (T)", "Min |B| (T)", "Max |B| (T)"]
        )
        for index, payload in enumerate(payloads, start=1):
            group_label = str(payload.get("site_label", f"site {index}"))
            mult = _entry_multiplicity(payload)
            mean_mag, rms_mag, min_mag, max_mag = _distribution_magnitude_stats(payload)
            writer.writerow(
                [
                    group_label,
                    str(mult),
                    NO_VALUE_TEXT if mean_mag is None else format_table_number(mean_mag),
                    NO_VALUE_TEXT if rms_mag is None else format_table_number(rms_mag),
                    NO_VALUE_TEXT if min_mag is None else format_table_number(min_mag),
                    NO_VALUE_TEXT if max_mag is None else format_table_number(max_mag),
                ]
            )
    return buf.getvalue()


def _markdown_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    def _esc(cell: str) -> str:
        return str(cell).replace("|", "\\|").replace("\n", " ")

    lines = [
        "| " + " | ".join(_esc(h) for h in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(_esc(val) for val in row) + " |")
    return lines


def render_field_results_markdown(
    title: str,
    kind: str,
    payloads: Sequence[Mapping[str, object]],
    *,
    facts: Sequence[Fact] = (),
    notes: Sequence[str] = (),
    selected_index: int = 0,
) -> str:
    """Render commensurate or distribution field results as a structured Markdown report."""

    lines: list[str] = [f"# {title}", ""]
    if facts:
        for caption, value in facts:
            lines.append(f"- **{caption}:** {value}")
        lines.append("")
    if notes:
        for note in notes:
            lines.append(f"> {note}")
        lines.append("")

    if kind == "commensurate":
        lines.append("## Grouped fields")
        lines.append("")
        group_rows: list[tuple[str, str, str]] = []
        image_rows: list[tuple[str, ...]] = []
        for index, payload in enumerate(payloads, start=1):
            label = str(payload.get("site_label", f"site {index}"))
            mult = _entry_multiplicity(payload)
            total = np.asarray(payload.get("total_T", (0.0, 0.0, 0.0)), dtype=float)
            mag = float(
                payload.get("magnitude_T", np.linalg.norm(total) if total.shape == (3,) else 0.0)
            )
            group_rows.append((label, str(mult), format_table_number(mag)))
            for member in _commensurate_members(payload):
                m_total = np.asarray(member.get("total_T", (0.0, 0.0, 0.0)), dtype=float)
                if m_total.shape != (3,):
                    m_total = np.zeros(3, dtype=float)
                m_mag = float(member.get("magnitude_T", np.linalg.norm(m_total)))
                image_rows.append(
                    (
                        str(member.get("site_label", label)),
                        _format_position(member.get("muon_position")),
                        *format_vector_components(m_total, scale=m_mag),
                        format_table_number(m_mag),
                    )
                )
        lines.extend(_markdown_table(_COMMENSURATE_GROUP_HEADERS, group_rows))
        lines.append("")
        if image_rows:
            lines.append("## Per-image vectors")
            lines.append("")
            lines.extend(_markdown_table(_PER_IMAGE_HEADERS, image_rows))
            lines.append("")
        if payloads:
            chosen = payloads[min(max(0, selected_index), len(payloads) - 1)]
            breakdown = _commensurate_breakdown_rows(chosen)
            if breakdown:
                lines.append(f"## Field breakdown ({chosen.get('site_label', 'selected group')})")
                lines.append("")
                lines.extend(_markdown_table(_COMMENSURATE_BREAKDOWN_HEADERS, breakdown))
                lines.append("")
    else:
        lines.append("## Field distributions")
        lines.append("")
        summary_rows: list[tuple[str, ...]] = []
        for index, payload in enumerate(payloads, start=1):
            label = str(payload.get("site_label", f"site {index}"))
            mult = _entry_multiplicity(payload)
            mean_mag, rms_mag, min_mag, max_mag = _distribution_magnitude_stats(payload)
            minmax = (
                f"{format_table_number(min_mag)}–{format_table_number(max_mag)}"
                if min_mag is not None and max_mag is not None
                else NO_VALUE_TEXT
            )
            summary_rows.append(
                (
                    label,
                    str(mult),
                    NO_VALUE_TEXT if mean_mag is None else format_table_number(mean_mag),
                    NO_VALUE_TEXT if rms_mag is None else format_table_number(rms_mag),
                    minmax,
                )
            )
        lines.extend(_markdown_table(_DISTRIBUTION_SUMMARY_HEADERS, summary_rows))
        lines.append("")
        if payloads:
            chosen = payloads[min(max(0, selected_index), len(payloads) - 1)]
            breakdown = _distribution_breakdown_rows(chosen)
            if breakdown:
                lines.append(f"## Field breakdown ({chosen.get('site_label', 'selected group')})")
                lines.append("")
                lines.extend(_markdown_table(_DISTRIBUTION_BREAKDOWN_HEADERS, breakdown))
                lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _distribution_result_from_payload(payload: Mapping[str, object]) -> object:
    try:
        return MagneticFieldDistributionResult.from_json(payload)
    except (TypeError, ValueError, KeyError):
        return dict(payload)


def _fill_readonly_table(table: QTableWidget, rows: Sequence[Sequence[str]]) -> None:
    with QSignalBlocker(table):
        table.setRowCount(0)
        for values in rows:
            row_idx = table.rowCount()
            table.insertRow(row_idx)
            for col_idx, value in enumerate(values):
                item = QTableWidgetItem(str(value))
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                table.setItem(row_idx, col_idx, item)
        table.resizeRowsToContents()


class MagneticFieldResultsDialog(QDialog):
    """Non-modal results window for one :class:`~mufinder.domain.models.MagneticFieldRow`."""

    dipolar_tensor_requested = Signal(object)
    nuclear_widths_requested = Signal(object)

    def __init__(
        self,
        document: ProjectDocument,
        row_id: UUID,
        *,
        on_dipolar_tensor: Callable[[UUID], None] | None = None,
        on_nuclear_widths: Callable[[UUID], None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("magneticFieldResultsDialog")
        self.setModal(False)
        self._document: ProjectDocument | None = document
        self._row_id = row_id
        self._result_kind = ""
        self._payloads: list[dict[str, object]] = []
        self._distribution_objects: list[object] = []
        self._selected_group_members: list[Mapping[str, object]] = []
        self._is_estimate = False
        self._is_older_method = False
        self._recorded_source_job_id: UUID | None = None
        self._has_recorded_source_job_key = False
        self._recorded_site_source: str | None = None
        self._row_status: MagneticFieldRowStatus | None = None
        self._flat_facts: list[Fact] = []
        self._active_notes: list[str] = []
        self._plot_error: str | None = None

        if on_dipolar_tensor is not None:
            self.dipolar_tensor_requested.connect(on_dipolar_tensor)
        if on_nuclear_widths is not None:
            self.nuclear_widths_requested.connect(on_nuclear_widths)

        self.setMinimumSize(780, 520)
        self.resize(clamped_size(self, 1120, 760))

        self._fact_card = FactCard(accessible_name="Field calculation summary", parent=self)
        self._status_banner = QLabel("", self)
        self._status_banner.setWordWrap(True)
        style_warning_text(self._status_banner)
        self._status_banner.setVisible(False)

        self._unrelaxed_banner = QLabel(UNRELAXED_SITE_NOTE, self)
        self._unrelaxed_banner.setWordWrap(True)
        style_hint_text(self._unrelaxed_banner)
        self._unrelaxed_banner.setVisible(False)

        self._older_method_banner = older_method_results_note(self)
        self._contact_warning_banner = QLabel("", self)
        self._contact_warning_banner.setWordWrap(True)
        style_warning_text(self._contact_warning_banner)
        self._contact_warning_banner.setVisible(False)

        self._stack = QStackedWidget(self)
        self._empty_page = self._build_empty_page()
        self._commensurate_page = self._build_commensurate_page()
        self._distribution_page = self._build_distribution_page()
        self._stack.addWidget(self._empty_page)
        self._stack.addWidget(self._commensurate_page)
        self._stack.addWidget(self._distribution_page)

        # Footer controls.
        self._dipolar_tensor_button = QPushButton("Dipolar tensor…", self)
        self._dipolar_tensor_button.setAutoDefault(False)
        self._dipolar_tensor_button.setToolTip(
            "Open the dipolar tensor calculator for this muon site."
        )
        self._dipolar_tensor_button.clicked.connect(self._emit_dipolar_tensor)

        self._nuclear_widths_button = QPushButton("Nuclear widths…", self)
        self._nuclear_widths_button.setAutoDefault(False)
        self._nuclear_widths_button.setToolTip(
            "Open the nuclear dipolar relaxation calculator for this muon site."
        )
        self._nuclear_widths_button.clicked.connect(self._emit_nuclear_widths)

        self._export_table_button = QPushButton("Export table…", self)
        self._export_table_button.setAutoDefault(False)
        self._export_table_button.setToolTip("Export the field results table as CSV or Markdown.")
        self._export_table_button.clicked.connect(self._export_table)

        self._button_box = QDialogButtonBox(QDialogButtonBox.StandardButton.Close, self)
        self._button_box.rejected.connect(self.reject)

        root = QVBoxLayout(self)
        root.setContentsMargins(page_margins())
        root.setSpacing(form_spacing())
        root.addWidget(self._fact_card)
        root.addWidget(self._status_banner)
        root.addWidget(self._unrelaxed_banner)
        root.addWidget(self._older_method_banner)
        root.addWidget(self._contact_warning_banner)
        root.addWidget(self._stack, 1)

        footer = QHBoxLayout()
        footer.setContentsMargins(0, 0, 0, 0)
        footer.setSpacing(SPACING.sm)
        footer.addWidget(self._dipolar_tensor_button)
        footer.addWidget(self._nuclear_widths_button)
        footer.addWidget(self._export_table_button)
        footer.addStretch(1)
        footer.addWidget(self._button_box)
        root.addLayout(footer)

        self.refresh(document)

    @property
    def row_id(self) -> UUID:
        """Return the ``MagneticFieldRow.id`` displayed by this window."""

        return self._row_id

    def changeEvent(self, event: QEvent) -> None:  # noqa: N802 - Qt API naming.
        super().changeEvent(event)
        if is_theme_change_event(event) and self._result_kind == "distribution":
            self._redraw_distribution_plot(preserve_limits=True)

    # --- Page builders ------------------------------------------------------

    def _build_empty_page(self) -> QWidget:
        page = QWidget(self)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        self._empty_label = make_empty_state_label("No calculated field results yet.", parent=page)
        layout.addWidget(self._empty_label, 1)
        return page

    def _build_commensurate_page(self) -> QWidget:
        page = QWidget(self)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(form_spacing())

        v_splitter = QSplitter(Qt.Orientation.Vertical, page)
        v_splitter.setChildrenCollapsible(False)

        top_splitter = QSplitter(Qt.Orientation.Horizontal, v_splitter)
        top_splitter.setChildrenCollapsible(False)

        # Top-left: grouped unique-|B| table
        group_panel = QWidget(top_splitter)
        group_layout = QVBoxLayout(group_panel)
        group_layout.setContentsMargins(0, 0, 0, 0)
        group_layout.setSpacing(SPACING.xs)
        group_heading = QLabel("Grouped fields", group_panel)
        style_subsection_title(group_heading)
        self._comm_group_table = create_workflow_table(
            _COMMENSURATE_GROUP_HEADERS,
            selection_mode=QAbstractItemView.SelectionMode.SingleSelection,
            stretch_last_section=False,
            accessible_name="Grouped field results",
            parent=group_panel,
        )
        apply_padded_table_rows(self._comm_group_table)
        g_header = self._comm_group_table.horizontalHeader()
        g_header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        g_header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        g_header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self._comm_group_table.itemSelectionChanged.connect(self._on_comm_group_selected)
        group_layout.addWidget(group_heading)
        group_layout.addWidget(self._comm_group_table, 1)
        top_splitter.addWidget(group_panel)

        # Top-right: term-by-term field breakdown
        breakdown_panel = QWidget(top_splitter)
        breakdown_layout = QVBoxLayout(breakdown_panel)
        breakdown_layout.setContentsMargins(0, 0, 0, 0)
        breakdown_layout.setSpacing(SPACING.xs)
        breakdown_heading = QLabel("Field breakdown", breakdown_panel)
        style_subsection_title(breakdown_heading)
        self._comm_breakdown_table = create_workflow_table(
            _COMMENSURATE_BREAKDOWN_HEADERS,
            selection_mode=QAbstractItemView.SelectionMode.NoSelection,
            stretch_last_section=False,
            accessible_name="Commensurate field breakdown",
            parent=breakdown_panel,
        )
        apply_padded_table_rows(self._comm_breakdown_table)
        b_header = self._comm_breakdown_table.horizontalHeader()
        b_header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for col in (1, 2, 3, 4):
            b_header.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        self._comm_hint_label = QLabel("", breakdown_panel)
        self._comm_hint_label.setWordWrap(True)
        style_hint_text(self._comm_hint_label)
        self._comm_hint_label.setVisible(False)
        breakdown_layout.addWidget(breakdown_heading)
        breakdown_layout.addWidget(self._comm_breakdown_table, 1)
        breakdown_layout.addWidget(self._comm_hint_label)
        top_splitter.addWidget(breakdown_panel)
        top_splitter.setStretchFactor(0, 2)
        top_splitter.setStretchFactor(1, 3)

        # Bottom: per-image vectors table
        image_panel = QWidget(v_splitter)
        image_layout = QVBoxLayout(image_panel)
        image_layout.setContentsMargins(0, 0, 0, 0)
        image_layout.setSpacing(SPACING.xs)
        image_heading = QLabel("Per-image vectors", image_panel)
        style_subsection_title(image_heading)
        self._per_image_table = create_workflow_table(
            _PER_IMAGE_HEADERS,
            selection_mode=QAbstractItemView.SelectionMode.SingleSelection,
            stretch_last_section=False,
            accessible_name="Per-image field vectors",
            parent=image_panel,
        )
        apply_padded_table_rows(self._per_image_table)
        i_header = self._per_image_table.horizontalHeader()
        i_header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for col in (1, 2, 3, 4, 5):
            i_header.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        self._per_image_table.itemSelectionChanged.connect(self._on_per_image_selected)
        image_layout.addWidget(image_heading)
        image_layout.addWidget(self._per_image_table, 1)

        v_splitter.addWidget(top_splitter)
        v_splitter.addWidget(image_panel)
        v_splitter.setStretchFactor(0, 3)
        v_splitter.setStretchFactor(1, 2)
        layout.addWidget(v_splitter, 1)
        return page

    def _build_distribution_page(self) -> QWidget:
        page = QWidget(self)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(form_spacing())

        splitter = QSplitter(Qt.Orientation.Horizontal, page)
        splitter.setChildrenCollapsible(False)

        # Left pane: summary table + breakdown table + convergence checks
        left_panel = QWidget(splitter)
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(SPACING.sm)

        summary_heading = QLabel("Distribution summary", left_panel)
        style_subsection_title(summary_heading)
        self._dist_summary_table = create_workflow_table(
            _DISTRIBUTION_SUMMARY_HEADERS,
            selection_mode=QAbstractItemView.SelectionMode.SingleSelection,
            stretch_last_section=False,
            accessible_name="Distribution summary",
            parent=left_panel,
        )
        apply_padded_table_rows(self._dist_summary_table)
        s_header = self._dist_summary_table.horizontalHeader()
        s_header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for col in (1, 2, 3, 4):
            s_header.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        self._dist_summary_table.itemSelectionChanged.connect(self._on_dist_group_selected)
        left_layout.addWidget(summary_heading)
        left_layout.addWidget(self._dist_summary_table, 1)

        breakdown_heading = QLabel("Field breakdown", left_panel)
        style_subsection_title(breakdown_heading)
        self._dist_breakdown_table = create_workflow_table(
            _DISTRIBUTION_BREAKDOWN_HEADERS,
            selection_mode=QAbstractItemView.SelectionMode.NoSelection,
            stretch_last_section=False,
            accessible_name="Distribution field breakdown",
            parent=left_panel,
        )
        apply_padded_table_rows(self._dist_breakdown_table)
        db_header = self._dist_breakdown_table.horizontalHeader()
        db_header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for col in (1, 2, 3, 4):
            db_header.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        left_layout.addWidget(breakdown_heading)
        left_layout.addWidget(self._dist_breakdown_table, 1)

        self._dist_hint_label = QLabel("", left_panel)
        self._dist_hint_label.setWordWrap(True)
        style_hint_text(self._dist_hint_label)
        self._dist_hint_label.setVisible(False)
        left_layout.addWidget(self._dist_hint_label)

        splitter.addWidget(left_panel)

        # Right pane: PlotFrame + Export plot data…
        right_panel = QWidget(splitter)
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(SPACING.sm)

        palette = current_palette()
        self._dist_figure, self._dist_canvas = create_plot_canvas(
            figsize=(5.6, 4.0),
            facecolor=palette.bg_surface,
            minimum_size=(340, 240),
        )
        self._dist_plot_frame = PlotFrame(
            self._dist_canvas, title="Field distribution", parent=right_panel
        )
        right_layout.addWidget(self._dist_plot_frame, 1)

        plot_footer = QHBoxLayout()
        plot_footer.setContentsMargins(0, 0, 0, 0)
        plot_footer.addStretch(1)
        self._export_plot_button = QPushButton("Export plot data…", right_panel)
        self._export_plot_button.setAutoDefault(False)
        self._export_plot_button.setToolTip(
            "Export the plotted p(|B|) probability density curve as DAT or text."
        )
        self._export_plot_button.clicked.connect(self._export_plot_data)
        plot_footer.addWidget(self._export_plot_button)
        right_layout.addLayout(plot_footer)

        splitter.addWidget(right_panel)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 1)
        layout.addWidget(splitter, 1)
        return page

    # --- Live refresh -------------------------------------------------------

    def refresh(self, document: ProjectDocument | None) -> None:
        """Reload row metadata, banners, tables, and plots from ``document``."""

        self._document = document
        row = document.magnetic_field_rows.get(self._row_id) if document is not None else None
        if document is None or row is None:
            self._dist_plot_frame.show_here()
            self.setWindowTitle("Field results")
            self._fact_card.set_message("This calculation row is no longer in the project.")
            self._status_banner.setVisible(False)
            self._unrelaxed_banner.setVisible(False)
            self._older_method_banner.setVisible(False)
            self._contact_warning_banner.setVisible(False)
            self._result_kind = ""
            self._payloads = []
            self._distribution_objects = []
            self._recorded_source_job_id = None
            self._has_recorded_source_job_key = False
            self._recorded_site_source = None
            self._row_status = None
            self._flat_facts = []
            self._active_notes = []
            self._empty_label.setText("This calculation row is no longer in the project.")
            self._stack.setCurrentWidget(self._empty_page)
            self._dipolar_tensor_button.setEnabled(False)
            self._nuclear_widths_button.setEnabled(False)
            self._export_table_button.setEnabled(False)
            self._export_plot_button.setEnabled(False)
            set_screen_tab_order(self)
            return

        row_label = row.label.strip() or "Muon site"
        self.setWindowTitle(f"Field results — {row_label}")

        # Enable secondary launchers when host and muon position are live.
        has_host = (
            row.host_structure_id is not None and row.host_structure_id in document.structures
        )
        has_pos = row_fractional_position(document, row) is not None
        launchers_ready = has_host and has_pos
        self._dipolar_tensor_button.setEnabled(launchers_ready)
        self._nuclear_widths_button.setEnabled(launchers_ready)

        record = magnetic_field_row_result(document, row.id, MAGNETIC_FIELD_RESULT_TYPE)
        data = record.data if record is not None and isinstance(record.data, Mapping) else None
        kind = str(data.get("kind", "")).strip() if data is not None else ""
        raw_results = data.get("results") if data is not None else None
        payloads = (
            [dict(entry) for entry in raw_results if isinstance(entry, Mapping)]
            if isinstance(raw_results, Sequence) and not isinstance(raw_results, (str, bytes))
            else []
        )

        # Build FactCard groups.
        input_facts = self._input_facts(document, row, payloads)
        num_facts = _numerical_settings_facts(payloads, kind=kind) if payloads else []
        fact_groups = [input_facts, num_facts] if num_facts else [input_facts]
        self._fact_card.set_groups(fact_groups)
        self._flat_facts = [*input_facts, *num_facts]

        # Status & warning banners.
        status_info = magnetic_field_row_status_detail(document, row)
        self._row_status = status_info.status
        self._has_recorded_source_job_key = data is not None and "source_job_id" in data
        self._recorded_source_job_id = (
            uuid_or_none(data.get("source_job_id")) if data is not None else None
        )
        raw_site_source = data.get("site_source") if data is not None else None
        self._recorded_site_source = (
            str(raw_site_source).strip() if raw_site_source is not None else None
        )

        status_banner_text = ""
        if payloads:
            reason = status_info.reason.strip().rstrip(".")
            if status_info.status == MagneticFieldRowStatus.EDITED:
                status_banner_text = (
                    "Inputs changed since the last calculation. Recalculate to update these "
                    "results."
                )
            elif status_info.status == MagneticFieldRowStatus.INCOMPLETE:
                status_banner_text = (
                    f"Row inputs are incomplete ({reason}). These saved results may be out of date."
                    if reason
                    else "Row inputs are incomplete. These saved results may be out of date."
                )
            elif status_info.status == MagneticFieldRowStatus.STALE:
                status_banner_text = (
                    f"{reason}. These saved results may be out of date."
                    if reason
                    else "These saved results may be out of date."
                )
            elif status_info.status == MagneticFieldRowStatus.FAILED:
                status_banner_text = (
                    f"Last calculation failed: {reason}. Showing earlier saved results."
                    if reason
                    else "Last calculation failed. Showing earlier saved results."
                )
        elif status_info.status in {MagneticFieldRowStatus.STALE, MagneticFieldRowStatus.FAILED}:
            status_banner_text = status_info.reason
        self._status_banner.setText(status_banner_text)
        self._status_banner.setVisible(bool(status_banner_text))

        site_source = (
            data.get("site_source") if data is not None else row_site_source(document, row)
        )
        self._is_estimate = is_unrelaxed_site_source(site_source)
        self._unrelaxed_banner.setVisible(self._is_estimate)

        owner = magnetic_field_row_owner(row.id)
        self._is_older_method = bool(
            data is not None
            and payloads
            and field_result_uses_older_method(
                data,
                magnetic_field_owner_form(document, owner),
                magnetic_field_owner_model(document, owner),
                host_moments_moved=owner_host_moments_moved(document, owner),
            )
        )
        self._older_method_banner.setVisible(self._is_older_method)

        self._active_notes = [
            note
            for note, active in (
                (status_banner_text, bool(status_banner_text)),
                (UNRELAXED_SITE_NOTE, self._is_estimate),
                (self._older_method_banner.text(), self._is_older_method),
            )
            if active
        ]

        if not payloads or kind not in {"commensurate", "distribution"}:
            self._dist_plot_frame.show_here()
            self._result_kind = ""
            self._payloads = []
            self._distribution_objects = []
            self._contact_warning_banner.setVisible(False)
            self._empty_label.setText(
                "No calculated field results yet."
                if not status_banner_text
                else "No calculated field results available."
            )
            self._stack.setCurrentWidget(self._empty_page)
            self._export_table_button.setEnabled(False)
            self._export_plot_button.setEnabled(False)
            set_screen_tab_order(self)
            return

        non_finite = non_finite_field_label(payloads)
        if non_finite is not None:
            self._dist_plot_frame.show_here()
            self._result_kind = ""
            self._payloads = []
            self._distribution_objects = []
            self._contact_warning_banner.setVisible(False)
            self._empty_label.setText(
                f"The saved field at {non_finite} is not a finite number (NaN or infinity), "
                "so it is not shown."
            )
            self._stack.setCurrentWidget(self._empty_page)
            self._export_table_button.setEnabled(False)
            self._export_plot_button.setEnabled(False)
            set_screen_tab_order(self)
            return

        self._result_kind = kind
        self._payloads = payloads
        self._export_table_button.setEnabled(True)

        if kind == "commensurate":
            self._dist_plot_frame.show_here()
            self._distribution_objects = []
            self._populate_commensurate_view()
            self._stack.setCurrentWidget(self._commensurate_page)
            self._export_plot_button.setEnabled(False)
        else:
            self._distribution_objects = [
                _distribution_result_from_payload(payload) for payload in self._payloads
            ]
            self._populate_distribution_view()
            self._stack.setCurrentWidget(self._distribution_page)
        set_screen_tab_order(self)

    def _input_facts(
        self,
        document: ProjectDocument,
        row: MagneticFieldRow,
        payloads: Sequence[Mapping[str, object]],
    ) -> list[Fact]:
        if payloads:
            first = payloads[0]
            raw_label = first.get("site_label")
            saved_label = raw_label.strip() if isinstance(raw_label, str) else ""
            saved_pos: object = first.get("muon_position")
            if saved_pos is None:
                members = _commensurate_members(first)
                if members:
                    saved_pos = members[0].get("muon_position")
            if saved_pos is not None:
                pos_text = _format_position(saved_pos)
            else:
                pos = row_fractional_position(document, row)
                pos_text = _format_position(pos) if pos is not None else NO_VALUE_TEXT
            if saved_label:
                site_name = saved_label
            elif row.stopping_site_id is not None:
                site = document.stopping_sites.get(row.stopping_site_id)
                site_name = (
                    site.name if site is not None and site.name else row.label or "Stopping site"
                )
            else:
                site_name = row.label or "Manual site"
            distortion_used = any(
                "distortion_T" in entry
                or (
                    isinstance(entry.get("calculation_parameters"), Mapping)
                    and bool(entry["calculation_parameters"].get("distortion_corrected", False))
                )
                for entry in payloads
            )
        else:
            pos = row_fractional_position(document, row)
            pos_text = _format_position(pos) if pos is not None else NO_VALUE_TEXT
            if row.stopping_site_id is not None:
                site = document.stopping_sites.get(row.stopping_site_id)
                site_name = (
                    site.name if site is not None and site.name else row.label or "Stopping site"
                )
            else:
                site_name = row.label or "Manual site"
            distortion_used = bool(row.include_distortion)

        site_value = f"{site_name} {pos_text}" + (
            " (distortion-corrected)" if distortion_used else ""
        )

        if row.magnetic_structure_id is None:
            struct_value = "None"
        else:
            saved_struct = document.magnetic_structures.get(row.magnetic_structure_id)
            struct_value = saved_struct.name if saved_struct is not None else "Missing"

        if row.sample_id is None:
            sample_value = "None"
        else:
            saved_sample = document.magnetic_samples.get(row.sample_id)
            sample_value = saved_sample.name if saved_sample is not None else "Missing"

        return [
            ("Site", site_value),
            ("Magnetic structure", struct_value),
            ("Sample", sample_value),
        ]

    # --- Commensurate view population ---------------------------------------

    def _populate_commensurate_view(self) -> None:
        rows: list[tuple[str, str, str]] = []
        for index, payload in enumerate(self._payloads, start=1):
            label = str(payload.get("site_label", f"site {index}"))
            mult = _entry_multiplicity(payload)
            total = np.asarray(payload.get("total_T", (0.0, 0.0, 0.0)), dtype=float)
            mag = float(
                payload.get("magnitude_T", np.linalg.norm(total) if total.shape == (3,) else 0.0)
            )
            rows.append((label, str(mult), format_table_number(mag)))
        _fill_readonly_table(self._comm_group_table, rows)
        if self._comm_group_table.rowCount() > 0:
            self._comm_group_table.selectRow(0)
        self._on_comm_group_selected()

    def _selected_comm_group_index(self) -> int | None:
        selected = selected_table_rows(self._comm_group_table)
        if not selected or not (0 <= selected[0] < len(self._payloads)):
            return None
        return selected[0]

    def _on_comm_group_selected(self) -> None:
        index = self._selected_comm_group_index()
        if index is None:
            self._selected_group_members = []
            _fill_readonly_table(self._per_image_table, ())
            _fill_readonly_table(self._comm_breakdown_table, ())
            self._comm_hint_label.setVisible(False)
            self._contact_warning_banner.setVisible(False)
            return
        payload = self._payloads[index]
        members = _commensurate_members(payload)
        self._selected_group_members = members
        image_rows: list[tuple[str, ...]] = []
        for m_idx, member in enumerate(members, start=1):
            m_label = str(member.get("site_label", f"site {m_idx}"))
            m_total = np.asarray(member.get("total_T", (0.0, 0.0, 0.0)), dtype=float)
            if m_total.shape != (3,):
                m_total = np.zeros(3, dtype=float)
            m_mag = float(member.get("magnitude_T", np.linalg.norm(m_total)))
            image_rows.append(
                (
                    m_label,
                    _format_position(member.get("muon_position")),
                    *format_vector_components(m_total, scale=m_mag),
                    format_table_number(m_mag),
                )
            )
        _fill_readonly_table(self._per_image_table, image_rows)
        if self._per_image_table.rowCount() > 0:
            with QSignalBlocker(self._per_image_table):
                self._per_image_table.selectRow(0)

        hint = _group_hint_text(payload, kind="commensurate")
        self._comm_hint_label.setText(hint)
        self._comm_hint_label.setVisible(bool(hint))

        warnings = _contact_shell_warning_lines(payload)
        self._contact_warning_banner.setText("\n".join(warnings))
        self._contact_warning_banner.setVisible(bool(warnings))
        self._refresh_comm_breakdown(payload, members[0] if members else None)

    def _on_per_image_selected(self) -> None:
        group_index = self._selected_comm_group_index()
        if group_index is None:
            return
        payload = self._payloads[group_index]
        image_rows = selected_table_rows(self._per_image_table)
        member = (
            self._selected_group_members[image_rows[0]]
            if image_rows and 0 <= image_rows[0] < len(self._selected_group_members)
            else None
        )
        self._refresh_comm_breakdown(payload, member)

    def _refresh_comm_breakdown(
        self,
        group_payload: Mapping[str, object],
        member_payload: Mapping[str, object] | None,
    ) -> None:
        modulated = _merges_dipolar_and_lorentz(group_payload)
        rows = (
            _commensurate_breakdown_rows(member_payload, modulated_hint=modulated)
            if member_payload is not None
            else []
        )
        if not rows:
            rows = _commensurate_breakdown_rows(group_payload, modulated_hint=modulated)
        _fill_readonly_table(self._comm_breakdown_table, rows)
        if not rows:
            self._comm_hint_label.setText(
                "This saved result has no term breakdown; recalculate to see it."
            )
            self._comm_hint_label.setVisible(True)

    # --- Distribution view population ---------------------------------------

    def _populate_distribution_view(self) -> None:
        rows: list[tuple[str, ...]] = []
        for index, payload in enumerate(self._payloads, start=1):
            label = str(payload.get("site_label", f"site {index}"))
            mult = _entry_multiplicity(payload)
            mean_mag, rms_mag, min_mag, max_mag = _distribution_magnitude_stats(payload)
            minmax = (
                f"{format_table_number(min_mag)}–{format_table_number(max_mag)}"
                if min_mag is not None and max_mag is not None
                else NO_VALUE_TEXT
            )
            rows.append(
                (
                    label,
                    str(mult),
                    NO_VALUE_TEXT if mean_mag is None else format_table_number(mean_mag),
                    NO_VALUE_TEXT if rms_mag is None else format_table_number(rms_mag),
                    minmax,
                )
            )
        _fill_readonly_table(self._dist_summary_table, rows)
        if self._dist_summary_table.rowCount() > 0:
            self._dist_summary_table.selectRow(0)
        self._on_dist_group_selected()
        self._redraw_distribution_plot()

    def _on_dist_group_selected(self) -> None:
        selected = selected_table_rows(self._dist_summary_table)
        if not selected or not (0 <= selected[0] < len(self._payloads)):
            _fill_readonly_table(self._dist_breakdown_table, ())
            self._dist_hint_label.setVisible(False)
            self._contact_warning_banner.setVisible(False)
            return
        payload = self._payloads[selected[0]]
        rows = _distribution_breakdown_rows(payload)
        _fill_readonly_table(self._dist_breakdown_table, rows)

        lines: list[str] = []
        member_hint = _group_hint_text(payload, kind="distribution")
        if member_hint:
            lines.append(member_hint)
        checks = _convergence_lines(payload.get("convergence"))
        if checks:
            lines.extend(["Convergence checks:", *checks])
        if not rows:
            lines.append("This saved distribution has no term breakdown; recalculate to see it.")
        hint_text = "\n".join(lines)
        self._dist_hint_label.setText(hint_text)
        self._dist_hint_label.setVisible(bool(hint_text))

        warnings = _contact_shell_warning_lines(payload)
        self._contact_warning_banner.setText("\n".join(warnings))
        self._contact_warning_banner.setVisible(bool(warnings))

    def _redraw_distribution_plot(self, *, preserve_limits: bool = False) -> None:
        title = distribution_title_label(
            self._distribution_objects,
            estimate=self._is_estimate,
            older_method=self._is_older_method,
        )
        self._plot_error = draw_distribution_plot(
            self._dist_figure,
            self._dist_canvas,
            self._distribution_objects,
            title=title,
            preserve_limits=preserve_limits,
        )
        self._export_plot_button.setEnabled(
            bool(self._distribution_objects) and self._plot_error is None
        )

    # --- Actions & exports --------------------------------------------------

    def _emit_dipolar_tensor(self) -> None:
        self.dipolar_tensor_requested.emit(self._row_id)

    def _emit_nuclear_widths(self) -> None:
        self.nuclear_widths_requested.emit(self._row_id)

    def _row_source_job_ids(self) -> tuple[UUID, ...]:
        if self._recorded_source_job_id is not None:
            return (self._recorded_source_job_id,)
        if self._has_recorded_source_job_key or self._recorded_site_source == CUSTOM_SITE_SOURCE:
            return ()
        if self._document is None or self._row_status != MagneticFieldRowStatus.COMPLETED:
            return ()
        row = self._document.magnetic_field_rows.get(self._row_id)
        if row is None or row.stopping_site_id is None:
            return ()
        site = self._document.stopping_sites.get(row.stopping_site_id)
        if site is None or site.representative_job_id is None:
            return ()
        return (site.representative_job_id,)

    def _export_table(self) -> None:
        if not self._payloads or self._result_kind not in {"commensurate", "distribution"}:
            return
        row = (
            self._document.magnetic_field_rows.get(self._row_id)
            if self._document is not None
            else None
        )
        stem = _safe_filename_stem(row.label if row is not None else "field_results")
        path = ask_save_path(
            self,
            "Export field results",
            f"{stem}_fields.csv",
            (CSV_FORMAT, MARKDOWN_FORMAT),
        )
        if path is None:
            return

        selected_idx = 0
        if self._result_kind == "commensurate":
            sel = self._selected_comm_group_index()
            if sel is not None:
                selected_idx = sel
        else:
            sel_rows = selected_table_rows(self._dist_summary_table)
            if sel_rows:
                selected_idx = sel_rows[0]

        def _write(target: Path) -> None:
            if target.suffix.lower() == MARKDOWN_FORMAT.suffix:
                content = render_field_results_markdown(
                    self.windowTitle(),
                    self._result_kind,
                    self._payloads,
                    facts=self._flat_facts,
                    notes=self._active_notes,
                    selected_index=selected_idx,
                )
            else:
                content = render_field_results_csv(self._result_kind, self._payloads)
            target.write_text(content, encoding="utf-8")

        if not write_export(self, path, _write):
            return
        report_export_saved(self, path)

    def _export_plot_data(self) -> None:
        if not self._distribution_objects or self._plot_error is not None:
            return
        row = (
            self._document.magnetic_field_rows.get(self._row_id)
            if self._document is not None
            else None
        )
        stem = _safe_filename_stem(row.label if row is not None else "field_distribution")
        path = ask_save_path(
            self,
            "Export field distribution",
            f"{stem}_distribution.dat",
            DATA_TEXT_FORMATS,
        )
        if path is None:
            return
        table_export = build_distribution_table_export(
            self._distribution_objects,
            estimate=self._is_estimate,
            older_method=self._is_older_method,
            provenance=export_provenance(self._document, self._row_source_job_ids()),
        )
        if not write_export(self, path, lambda target: write_table_export(table_export, target)):
            return
        report_export_saved(self, path)


__all__ = [
    "MagneticFieldResultsDialog",
    "render_field_results_csv",
    "render_field_results_markdown",
]
