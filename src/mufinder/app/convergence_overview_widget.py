"""Overview page for the parent convergence workflow."""

from __future__ import annotations

import json
from collections.abc import Mapping
from html import escape

from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from mufinder.app.convergence_plot import (
    ConvergencePlotAxes,
    ConvergencePlotData,
    clear_convergence_plot,
    draw_convergence_plot,
    restyle_convergence_plot,
)
from mufinder.app.page_layout import PageHeader
from mufinder.app.plot_canvas import PlotFrame, create_plot_canvas
from mufinder.app.theme import (
    MuFinderPalette,
    SPACING,
    card_margins,
    current_palette,
    is_theme_change_event,
    make_empty_state_label,
    page_margins,
    reading_scroll_area,
    style_hint_text,
    style_link_button,
    style_subsection_title,
)
from mufinder.domain.enums import WorkflowStage
from mufinder.domain.workflows import stage_spec
from mufinder.science.kpoint_grids import format_kpoint_grid, kpoint_count
from mufinder.services.convergence_defaults import overview_snapshot_sweep_name
from mufinder.services.project_summary import stage_group

_PINNED_PLOT_TITLES = {"cutoff": "Cutoff convergence", "kpoint": "K-point convergence"}
#: A sweep name longer than about this many average characters is cut short on
#: its card, as on its tab; the row's tooltip gives the whole name.
_SWEEP_NAME_CHARS = 24


class _PinnedPlotWidget(QWidget):
    """Render either a pinned convergence plot or an instructional placeholder."""

    def __init__(self, *, sweep_kind: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._sweep_kind = sweep_kind
        self._placeholder = make_empty_state_label(object_name="overviewPlaceholder", parent=self)
        # Fingerprint of the snapshot data currently drawn on the canvas (independent of
        # theme), so unchanged data is not redrawn on refresh and theme switches never
        # mask in-place mutations of a caller's snapshot mapping.
        self._drawn_fingerprint: str | None = None
        self._plot_axes: ConvergencePlotAxes | None = None

        self._figure, self._canvas = create_plot_canvas(
            figsize=(5.0, 3.8),
            facecolor=current_palette().bg_surface_alt,
            minimum_size=(220, 200),
        )
        layout_engine = self._figure.get_layout_engine()
        if layout_engine is not None:
            layout_engine.set(w_pad=0.06, h_pad=0.04, hspace=0.04, wspace=0.03)
        self.setMinimumHeight(280)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._placeholder, stretch=1)
        self._canvas_frame = PlotFrame(
            self._canvas, title=_PINNED_PLOT_TITLES.get(sweep_kind, "Convergence"), parent=self
        )
        # A canvas's size hint is its current size, which would hold the page at
        # the largest size it has had; the plot takes the room the card has left.
        self._canvas_frame.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        layout.addWidget(self._canvas_frame, stretch=1)

        self._drawn_palette: MuFinderPalette = current_palette()
        self.show_placeholder(
            "Open the analysis tool and adopt a result to pin a convergence plot here."
        )

    def changeEvent(self, event: QEvent) -> None:  # noqa: N802 - Qt API naming.
        """Restyle the active pinned plot or placeholder figure in place when the theme changes."""

        super().changeEvent(event)
        if not is_theme_change_event(event) or not hasattr(self, "_drawn_palette"):
            return
        palette = current_palette()
        if palette == self._drawn_palette:
            return
        if self._plot_axes is not None:
            restyle_convergence_plot(self._figure, self._plot_axes, compact=True)
            self._drawn_palette = palette
            self._canvas.draw_idle()
            return
        self._figure.set_facecolor(palette.bg_surface_alt)
        self._drawn_palette = palette
        self._canvas.draw_idle()

    def show_placeholder(self, message: str) -> None:
        palette = current_palette()
        self._plot_axes = None
        self._drawn_fingerprint = None
        self._drawn_palette = palette
        self._placeholder.setText(message)
        self._placeholder.show()
        self._canvas_frame.show_here()
        self._canvas.hide()
        self._canvas_frame.hide()
        self._figure.set_facecolor(palette.bg_surface_alt)
        if self._figure.axes:
            clear_convergence_plot(self._figure)
            self._canvas.draw_idle()

    def set_snapshot(
        self,
        snapshot: Mapping[str, object] | None,
        *,
        placeholder_message: str,
    ) -> bool:
        """Draw ``snapshot``'s plot, or show the placeholder; return whether the plot shows."""

        if not isinstance(snapshot, Mapping):
            self.show_placeholder(placeholder_message)
            return False
        data = ConvergencePlotData.from_mapping(snapshot.get("plot_data"))
        if data is None:
            self.show_placeholder(placeholder_message)
            return False

        palette = current_palette()
        fingerprint = self._snapshot_fingerprint(snapshot)
        if fingerprint is None or fingerprint != self._drawn_fingerprint or self._plot_axes is None:
            self._draw_snapshot(snapshot, data, palette=palette, fingerprint=fingerprint)
        elif palette != self._drawn_palette:
            restyle_convergence_plot(self._figure, self._plot_axes, compact=True)
            self._drawn_palette = palette
            self._canvas.draw_idle()
        self._placeholder.hide()
        self._canvas_frame.show()
        self._canvas.show()
        return True

    @staticmethod
    def _snapshot_fingerprint(snapshot: Mapping[str, object]) -> str | None:
        try:
            return json.dumps(snapshot, sort_keys=True, default=str)
        except TypeError:
            # Keys of mixed types cannot be sorted; draw the card every time.
            return None

    def _draw_snapshot(
        self,
        snapshot: Mapping[str, object],
        data: ConvergencePlotData,
        *,
        palette: MuFinderPalette,
        fingerprint: str | None,
    ) -> None:
        recommended, recommended_label = self._recommended_point(snapshot.get("default_value"))
        self._plot_axes = draw_convergence_plot(
            self._figure,
            data,
            kind=self._sweep_kind,
            compact=True,
            recommended=recommended,
            recommended_label=recommended_label,
            lattice_vectors=self._lattice_vectors(snapshot.get("lattice_vectors")),
        )
        self._canvas.draw_idle()
        self._drawn_fingerprint = fingerprint
        self._drawn_palette = palette

    def _recommended_point(self, raw: object) -> tuple[float | None, str | None]:
        """Return the adopted value on the plot axis and, for a grid, its name."""

        if self._sweep_kind == "cutoff":
            try:
                return float(raw), None  # type: ignore[arg-type]
            except (TypeError, ValueError):
                return None, None
        if not isinstance(raw, (list, tuple)) or len(raw) != 3:
            return None, None
        try:
            grid = (int(raw[0]), int(raw[1]), int(raw[2]))
        except (TypeError, ValueError):
            return None, None
        return float(kpoint_count(grid)), format_kpoint_grid(grid)

    @staticmethod
    def _lattice_vectors(raw: object) -> list[list[float]] | None:
        if not isinstance(raw, (list, tuple)) or len(raw) != 3:
            return None
        try:
            vectors = [[float(component) for component in vector] for vector in raw]
        except (TypeError, ValueError):
            return None
        return vectors if all(len(vector) == 3 for vector in vectors) else None


class _OverviewCard(QFrame):
    """Notebook-style card for a single convergence sub-workflow."""

    def __init__(
        self,
        *,
        title: str,
        guidance: str,
        action_text: str,
        sweep_kind: str,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("overviewCard")

        self._title = QLabel(title, self)
        style_subsection_title(self._title)
        self._action_button = QPushButton(action_text, self)
        style_link_button(self._action_button)

        header_row = QHBoxLayout()
        header_row.setContentsMargins(0, 0, 0, 0)
        header_row.setSpacing(SPACING.md)
        header_row.addWidget(self._title)
        header_row.addStretch(1)
        header_row.addWidget(self._action_button, alignment=Qt.AlignmentFlag.AlignTop)

        self._guidance = QLabel(guidance, self)
        self._guidance.setWordWrap(True)
        style_hint_text(self._guidance)

        self._summary_layout = QVBoxLayout()
        self._summary_layout.setContentsMargins(0, 0, 0, 0)
        self._summary_layout.setSpacing(SPACING.sm)
        self._summary_labels: dict[str, QLabel] = {}

        self._pinned_zone = QFrame(self)
        self._pinned_zone.setObjectName("overviewPinnedZone")
        pinned_layout = QVBoxLayout(self._pinned_zone)
        pinned_layout.setContentsMargins(card_margins())
        self._plot = _PinnedPlotWidget(sweep_kind=sweep_kind, parent=self._pinned_zone)
        pinned_layout.addWidget(self._plot)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(card_margins())
        layout.setSpacing(SPACING.sm)
        layout.addLayout(header_row)
        layout.addWidget(self._guidance)
        layout.addLayout(self._summary_layout)
        layout.addWidget(self._pinned_zone, stretch=1)

    def set_summary_rows(self, rows: list[tuple[str, str]]) -> None:
        seen_keys = {key for key, _value in rows}
        for key in list(self._summary_labels):
            if key in seen_keys:
                continue
            label = self._summary_labels.pop(key)
            self._summary_layout.removeWidget(label)
            label.deleteLater()

        for row_index, (key, value) in enumerate(rows):
            label = self._summary_labels.get(key)
            if label is None:
                label = QLabel(self)
                label.setWordWrap(True)
                label.setObjectName("overviewSummaryValue")
                self._summary_labels[key] = label
            label.setText(f"<b>{escape(key)}:</b> {escape(value)}")
            label.setAccessibleName(f"{key}: {value}")
            self._summary_layout.addWidget(label)

    def set_panel(
        self,
        *,
        summary_rows: list[tuple[str, str]],
        snapshot: Mapping[str, object] | None,
        placeholder_message: str,
    ) -> None:
        """Show ``summary_rows`` and the pinned ``snapshot``.

        A pinned plot whose snapshot names the sweep it was adopted from adds
        a ``Sweep`` row after the first row, the project default. A long name
        is cut short; the row's tooltip and accessible name give all of it.
        """

        shown = self._plot.set_snapshot(snapshot, placeholder_message=placeholder_message)
        rows = list(summary_rows)
        sweep_name = overview_snapshot_sweep_name(snapshot) if shown else None
        if sweep_name is not None:
            metrics = self.fontMetrics()
            short_name = metrics.elidedText(
                sweep_name,
                Qt.TextElideMode.ElideRight,
                metrics.averageCharWidth() * _SWEEP_NAME_CHARS,
            )
            rows.insert(1, ("Sweep", short_name))
        self.set_summary_rows(rows)
        if sweep_name is not None:
            label = self._summary_labels["Sweep"]
            label.setToolTip(sweep_name)
            label.setAccessibleName(f"Sweep: {sweep_name}")


class ConvergenceOverviewWidget(QWidget):
    """Parent workflow overview for cutoff and k-point convergence."""

    open_cutoff_requested = Signal()
    open_kpoint_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        # The cards' buttons sit above their summaries and plots, which only this stop can scroll to.
        self._scroll = reading_scroll_area(self)

        self._content = QWidget(self._scroll)
        self._content.setObjectName("convergenceOverviewContent")
        self._scroll.setWidget(self._content)

        self._header = PageHeader(
            stage_group("convergence").title,
            "Converge the plane-wave cutoff and the k-point grid before the muon workflows.",
            parent=self,
        )
        cutoff_title = stage_spec(WorkflowStage.CONVERGENCE_CUTOFF).title
        kpoint_title = stage_spec(WorkflowStage.CONVERGENCE_KPOINT).title

        self._cutoff_card = _OverviewCard(
            title=cutoff_title,
            guidance="Set a stable plane-wave cutoff and pin the adopted analysis here.",
            action_text=f"Open {cutoff_title}",
            sweep_kind="cutoff",
            parent=self._content,
        )
        self._kpoint_card = _OverviewCard(
            title=kpoint_title,
            guidance="Set a stable reciprocal-space grid and pin the adopted analysis here.",
            action_text=f"Open {kpoint_title}",
            sweep_kind="kpoint",
            parent=self._content,
        )
        self._cutoff_card._action_button.clicked.connect(self.open_cutoff_requested.emit)
        self._kpoint_card._action_button.clicked.connect(self.open_kpoint_requested.emit)

        cards_row = QHBoxLayout()
        cards_row.setSpacing(SPACING.lg)
        cards_row.addWidget(self._cutoff_card, stretch=1)
        cards_row.addWidget(self._kpoint_card, stretch=1)

        content_layout = QVBoxLayout(self._content)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.setSpacing(SPACING.md)
        content_layout.addLayout(cards_row, stretch=1)

        # The header stays put above the cards, which scroll under it.
        outer_layout = QVBoxLayout(self)
        outer_layout.setContentsMargins(page_margins())
        outer_layout.setSpacing(SPACING.md)
        outer_layout.addWidget(self._header)
        outer_layout.addWidget(self._scroll, 1)

    def set_cutoff_panel(
        self,
        *,
        summary_rows: list[tuple[str, str]],
        snapshot: Mapping[str, object] | None,
        placeholder_message: str,
    ) -> None:
        self._cutoff_card.set_panel(
            summary_rows=summary_rows, snapshot=snapshot, placeholder_message=placeholder_message
        )

    def set_kpoint_panel(
        self,
        *,
        summary_rows: list[tuple[str, str]],
        snapshot: Mapping[str, object] | None,
        placeholder_message: str,
    ) -> None:
        self._kpoint_card.set_panel(
            summary_rows=summary_rows, snapshot=snapshot, placeholder_message=placeholder_message
        )
