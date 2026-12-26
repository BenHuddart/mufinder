from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import partial
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

from matplotlib.colors import to_hex
import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPoint, Qt
from PySide6.QtGui import QColor, QHelpEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QLabel,
    QPushButton,
    QTabWidget,
    QToolTip,
    QWidget,
)

from mufinder.app import energy_barriers_widget as energy_barriers_widget_module
from mufinder.app import export_dialogs, workflow_table_utils
from mufinder.app.energy_barriers_hop_card import (
    ROUTES_CAPTION,
    ROUTES_TOOLTIP,
    HopCardAction,
    HopCardLine,
    HopCardModel,
    HopStepCard,
)
from mufinder.app.plot_canvas import hover_annotations
from mufinder.app.theme import (
    THEME_DARK,
    THEME_LIGHT,
    apply_theme,
    current_palette,
    status_brush,
    structure_overlay_colours,
)
from mufinder.app.energy_barriers_dialogs import (
    COUNTERPART_FINAL,
    COUNTERPART_INITIAL,
    CounterpartNote,
)
from mufinder.app.energy_barriers_widget import (
    _BandProfilePlot,
    EnergyBarrierEndpointRow,
    EnergyBarrierPreviewImageRow,
    EnergyBarrierSourceRow,
    EnergyBarriersWidget,
)
from mufinder.app.workflow_table_utils import RUN_SELECTED_CLUSTER_TEXT, RUN_SELECTED_LOCAL_TEXT
from mufinder.castep_io.ts_parser import parse_transition_state_file
from mufinder.science.energy_barriers import (
    HopSymmetry,
    TransitionStateDiscovery,
    band_distances_ang,
)
from mufinder.services.tabular_export import ExportProvenance
from tests.support.controllers import StubRowRemover
from tests.support.qt import (
    focus_widget,
    open_and_take_focus,
    press_key,
    pump_until,
    shown_alignment,
)
from tests.support.row_menu import (
    install_fake_menu,
    open_row_menu,
    trigger,
)
from tests.support.structures import host_structure


_sample_structure = partial(
    host_structure,
    label="preview",
    origin="energy_barriers_neb_preview",
    species=("Si", "Si", "H:mu"),
    positions=((0.0, 0.0, 0.0), (0.5, 0.5, 0.5), (0.25, 0.25, 0.25)),
)


def _as_discovery(enumerate_candidates):
    """A stand-in for candidate discovery from one that returns the candidates alone."""

    def _discover(**kwargs):
        return TransitionStateDiscovery(
            candidates=tuple(enumerate_candidates(**kwargs)),
            hop_symmetry=HopSymmetry.CONSTRAINED,
        )

    return _discover


def _path_row(key: str = "path-a", hop: str = "A → B", **fields) -> EnergyBarrierSourceRow:
    fields.setdefault("path_length", "1.2 Å")
    fields.setdefault("status", "ready")
    return EnergyBarrierSourceRow(key=key, hop=hop, **fields)


def _completed_row(key: str = "path-a", hop: str = "A → B", **fields) -> EnergyBarrierSourceRow:
    return _path_row(
        key,
        hop,
        status="completed",
        barrier_forward="+495 meV",
        barrier_reverse="+213 meV",
        delta_energy="+283 meV",
        band_key="result-a",
        transition_state_file="/projects/neb_job/neb_job.ts",
        **fields,
    )


def _path_table_cells(widget: EnergyBarriersWidget, row: int) -> list[str]:
    table = widget._sources_table
    return [table.item(row, column).text() for column in range(6)]


def _endpoints(widget: EnergyBarriersWidget, **fields) -> None:
    fields.setdefault("reactant", EnergyBarrierEndpointRow("site-a", "A"))
    fields.setdefault("product", EnergyBarrierEndpointRow("site-b", "B (+100 meV)"))
    fields.setdefault("max_path_length_text", "2.5")
    fields.setdefault("has_eligible_endpoints", True)
    widget.set_endpoints(**fields)


def _remove_through_controller(widget: EnergyBarriersWidget) -> list[list[str]]:
    """Give ``widget`` a row remover that drops the paths it is given, as the controller does.

    Returns the keys of each removal.
    """

    removed: list[list[str]] = []

    def drop(keys) -> None:
        removed.append(list(keys))
        widget.set_sources([row for row in widget._source_rows if row.key not in keys])

    widget.set_row_remover(StubRowRemover(drop))
    return removed


def _card_model(key: str, **actions: bool) -> HopCardModel:
    """A card for ``key`` whose visible actions are ``actions`` (all enabled)."""

    shown = {"choose_seed": True, **actions}
    return HopCardModel(
        key=key,
        heading=f"Hop {key}",
        subheading="1.2 Å  ·  positive muon",
        lines={
            "candidate": HopCardLine("Auto (no saddle linked)"),
            "seed": HopCardLine("Auto (IDPP)"),
            "band": HopCardLine("ready"),
        },
        actions={action: HopCardAction(visible=visible) for action, visible in shown.items()},
    )


def _sample_preview_rows() -> list[EnergyBarrierPreviewImageRow]:
    return [
        EnergyBarrierPreviewImageRow("Image 1", "0.000 Å", "0 meV", 0.0, -1.0),
        EnergyBarrierPreviewImageRow("Image 2", "0.500 Å", "+200 meV", 0.5, -0.8),
        EnergyBarrierPreviewImageRow("Image 3", "1.250 Å", "+100 meV", 1.25, -0.9),
    ]


def _delete_deferred(qapp) -> None:
    qapp.processEvents()
    qapp.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)
    qapp.processEvents()


def _profile_plot(qapp, rows: list[EnergyBarrierPreviewImageRow]) -> _BandProfilePlot:
    """A shown and fully drawn profile plot of ``rows``."""

    plot = _BandProfilePlot()
    plot.resize(480, 300)
    plot.set_profile(rows)
    plot.show()
    plot._canvas.draw()
    qapp.processEvents()
    return plot


def _image_pixel(plot: _BandProfilePlot, index: int) -> QPoint:
    """Where image ``index`` is on the canvas, in the logical pixels Qt's events use."""

    canvas = plot._canvas
    x, y = plot._axes.transData.transform(
        (plot._rows[index].distance_value, plot._energies_mev[index])
    )
    ratio = canvas.device_pixel_ratio
    return QPoint(round(x / ratio), round(canvas.height() - y / ratio))


def _annotations(plot: _BandProfilePlot) -> list[str]:
    return [text.get_text() for text in plot._axes.texts]


def _assert_label_inside_axes_and_clear_of_curve(plot: _BandProfilePlot) -> None:
    label = plot._axes.texts[0].get_window_extent(plot._canvas.get_renderer())
    box = plot._axes.bbox
    assert box.x0 <= label.x0 and label.x1 <= box.x1
    assert box.y0 <= label.y0 and label.y1 <= box.y1
    series = plot._axes.lines[0]
    points = plot._axes.transData.transform(
        np.column_stack((series.get_xdata(), series.get_ydata()))
    )
    # Densified, so a segment crossing the label between two images counts too.
    along = np.linspace(0.0, len(points) - 1.0, 2000)
    curve_x = np.interp(along, np.arange(len(points)), points[:, 0])
    curve_y = np.interp(along, np.arange(len(points)), points[:, 1])
    assert not np.any(
        (label.x0 <= curve_x)
        & (curve_x <= label.x1)
        & (label.y0 <= curve_y)
        & (curve_y <= label.y1)
    )


def _neb_source(key: str, status: str) -> EnergyBarrierSourceRow:
    return EnergyBarrierSourceRow(
        key=key,
        hop="A → B",
        path_length="1.2 ang",
        status=status,
    )


def _path_source(key: str) -> EnergyBarrierSourceRow:
    return EnergyBarrierSourceRow(
        key=key,
        hop="A → B",
        path_length="1.2 ang",
        status="ready",
    )


# --- Export profile… --------------------------------------------------------------


def _real_band_rows() -> list[EnergyBarrierPreviewImageRow]:
    """The GdRu2Si2 site 1 → site 2 band, rows as the controller builds them."""

    fixture = Path(__file__).resolve().parents[1] / "fixtures" / "gdru2si2" / "GdRu2Si2_12_neb.ts"
    images = parse_transition_state_file(fixture).images
    return [
        EnergyBarrierPreviewImageRow(
            f"Image {number}", f"{distance:.3f} Å", "", distance, image.energy
        )
        for number, (distance, image) in enumerate(zip(band_distances_ang(images), images), start=1)
    ]


_PROFILE_PROVENANCE = ExportProvenance(
    project_name="GdRu2Si2", source_jobs=("barrier_site1_site2_neb (id 1234)",)
)


def _show_finished_hop(widget: EnergyBarriersWidget) -> None:
    """Select a finished hop and show its card, as the controller does, so the band's
    profile and Export profile… are on screen."""

    widget.set_sources([_completed_row("path-a")])
    widget._sources_table.selectRow(0)
    widget.set_hop_card(_card_model("path-a", save_peak=True))


def _band_widget(qapp, rows: list[EnergyBarrierPreviewImageRow]) -> EnergyBarriersWidget:
    widget = EnergyBarriersWidget()
    widget.resize(1100, 800)
    _show_finished_hop(widget)
    widget.set_neb_preview(
        image_rows=rows,
        structures=[_sample_structure() for _ in rows],
        path_name=lambda: "8g · site 1 → 16m · site 2",
        provenance=lambda: _PROFILE_PROVENANCE,
    )
    widget.show()
    widget._profile_plot._canvas.draw()
    qapp.processEvents()
    return widget


class _SaveDialog:
    """Answers the shared save dialog with ``path`` and records what it was asked, and the reports."""

    def __init__(self, monkeypatch, path: Path | None, selected_filter: str = "") -> None:
        self.asked: list[tuple[str, str, str]] = []
        self.information: list[tuple[str, str]] = []
        self.warning: list[tuple[str, str]] = []

        def answer(_parent, title, suggested, filters):
            self.asked.append((title, suggested, filters))
            return ("", "") if path is None else (str(path), selected_filter)

        monkeypatch.setattr(export_dialogs.QFileDialog, "getSaveFileName", answer)
        monkeypatch.setattr(
            export_dialogs.QMessageBox,
            "information",
            lambda _parent, title, text: self.information.append((title, text)),
        )
        monkeypatch.setattr(
            export_dialogs.QMessageBox,
            "warning",
            lambda _parent, title, text: self.warning.append((title, text)),
        )


def _click_export(widget: EnergyBarriersWidget) -> None:
    button = widget._export_profile_button
    # A click reaches only a control on screen: the card's NEB route must show it.
    widget._card_scroll.ensureWidgetVisible(button)
    QApplication.processEvents()
    assert button.isVisible() and button.isEnabled()
    QTest.mouseClick(button, Qt.MouseButton.LeftButton)


def _menu_action(menu, text: str):
    return next(action for action in menu.actions if action.text == text)


def _rows_shown_without_scrolling(table) -> int:
    return table.viewport().height() // table.rowHeight(0)


def _scroll_area_ranges(widget) -> list[tuple[int, int]]:
    """The vertical and horizontal scroll ranges of every scroll area holding ``widget``."""

    from PySide6.QtWidgets import QScrollArea

    ranges: list[tuple[int, int]] = []
    ancestor = widget.parentWidget()
    while ancestor is not None:
        if isinstance(ancestor, QScrollArea):
            ranges.append(
                (ancestor.verticalScrollBar().maximum(), ancestor.horizontalScrollBar().maximum())
            )
        ancestor = ancestor.parentWidget()
    return ranges


def _shown_card(qapp, model: HopCardModel, width: int) -> HopStepCard:
    card = HopStepCard()
    card.set_model(model)
    card.resize(width, 400)
    card.show()
    qapp.processEvents()
    return card


def _staged_relaxation_card(key: str) -> HopCardModel:
    model = _card_model(key)
    return replace(
        model,
        lines={**model.lines, "relaxation": HopCardLine("staged, not submitted")},
        actions={
            **model.actions,
            **{
                action: HopCardAction(visible=True)
                for action in (
                    "configure_relaxation",
                    "run_relaxation_local",
                    "run_relaxation_cluster",
                    "remove_relaxation",
                    "show_relaxation",
                )
            },
        },
    )


def _hovered_tooltip(widget: QWidget) -> str:
    """The tooltip Qt shows when the pointer rests on ``widget``, ``""`` for none."""

    QToolTip.hideText()
    centre = widget.rect().center()
    event = QHelpEvent(QEvent.Type.ToolTip, centre, widget.mapToGlobal(centre))
    QApplication.sendEvent(widget, event)
    return QToolTip.text() if QToolTip.isVisible() else ""


def _band_across_the_seam() -> list:
    return [
        _sample_structure(positions=((0.0, 0.0, 0.0), (0.5, 0.5, 0.5), (x, 0.25, 0.25)))
        for x in (0.85, 0.95, 0.05)
    ]


def _grid_structure(muon: tuple[float, float, float] | None = None, *, shift: float = 0.0):
    """Si on a 4 Å grid in a 12 Å cube (27 atoms); the first moved ``shift`` along a."""

    positions = [(i / 3.0, j / 3.0, k / 3.0) for i in range(3) for j in range(3) for k in range(3)]
    positions[0] = (positions[0][0] + shift, positions[0][1], positions[0][2])
    species = ["Si"] * len(positions)
    if muon is not None:
        positions.append(muon)
        species.append("H:mu")
    return host_structure(
        label="grid", lattice=12.0, species=tuple(species), positions=tuple(positions)
    )


#: A hop across the a boundary of the grid cell, in Å.
_EDGE_HOP = ((11.0, 6.0, 6.0), (13.0, 6.0, 6.0))


class _CopyFinder:
    """Stands in for the controller's copy finder: two copies of any hop, shifted along b and c."""

    def __init__(self) -> None:
        self.calls: list[tuple[tuple[float, ...], tuple[float, ...]]] = []

    def __call__(self, start, end):
        self.calls.append((tuple(start), tuple(end)))
        return [
            (
                (start[0], start[1] + shift[0], start[2] + shift[1]),
                (end[0], end[1] + shift[0], end[2] + shift[1]),
            )
            for shift in ((4.0, 0.0), (0.0, 4.0))
        ]


def _line_ends(viewer) -> list[tuple[tuple[float, ...], tuple[float, ...]]]:
    return [
        (tuple(float(v) for v in spec.start), tuple(float(v) for v in spec.end))
        for spec in viewer._line_overlay_specs
    ]


@dataclass
class _Chooser:
    """A page, its controller and what the controller asked of the rest of the window."""

    widget: EnergyBarriersWidget
    controller: object
    service: object
    document: object
    definition: object
    record: object
    persisted: list = field(default_factory=list)
    statuses: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    refreshed: list = field(default_factory=list)

    @property
    def explorer(self):
        return self.widget.transition_state_explorer


def _chooser_with_catalogued_stopping_site(
    qapp,
    tmp_path: Path,
    *,
    hop_to_site: bool = False,
    name: str = "Site X",
    charge_state: str = "positive_muon",
    before_opening=None,
) -> _Chooser:
    """A page and its controller on hop A → B with stopping site ``name`` at its midpoint.

    With ``hop_to_site``, a second hop goes from A to that site. In ``muonium``, the
    hop and the site are muonium's, and the site is also relaxed as a positive muon.
    ``before_opening`` takes the document and the definition before the window opens
    on the hop.
    """

    from mufinder.services.project_service import ProjectService
    from tests.app.workflow_controllers.test_energy_barriers import (
        _neb_controller,
        _stub_energy_barriers_deps,
    )
    from tests.support.energy_barriers import (
        add_hop_to_site,
        muonium_hops,
        seed_energy_barriers_document,
        seed_relaxed_stopping_site,
    )

    service = ProjectService()
    document, definition, _source, output_root = seed_energy_barriers_document(service, tmp_path)
    if charge_state == "muonium":
        muonium_hops(document, definition)
    record, job, relaxed = seed_relaxed_stopping_site(
        service, document, name=name, charge_state=charge_state
    )
    if charge_state == "muonium":
        from mufinder.services.stopping_sites import reconcile_stopping_sites
        from tests.support.muon_sites import add_second_charge_state_relaxation

        add_second_charge_state_relaxation(
            document,
            document.sites[record.representative_site_id],
            charge_state="positive_muon",
            species=("Si", "Si", "H:mu"),
        )
        reconcile_stopping_sites(document)
    if hop_to_site:
        add_hop_to_site(
            document,
            definition,
            key="hop-to-x",
            record=record,
            job=job,
            relaxed=relaxed,
            end_fractional=(0.5, 0.25, 0.25),
            length_ang=1.25,
        )
    if before_opening is not None:
        before_opening(document, definition)
    widget = EnergyBarriersWidget()
    chooser = _Chooser(widget, None, service, document, definition, record)
    deps = _stub_energy_barriers_deps(
        show_warning=lambda title, text: chooser.warnings.append((title, text)),
        refresh_site_consumers=chooser.refreshed.append,
    )
    chooser.controller = _neb_controller(
        service,
        document,
        output_root,
        deps=deps,
        view_getter=lambda: widget,
        persisted=chooser.persisted,
        statuses=chooser.statuses,
    )
    chooser.controller.bind_view(widget)
    chooser.controller.refresh_view()
    widget.open_choose_dialog("source-key")
    discovered = chooser.controller.wait_for_ts_discovery(timeout_ms=30_000)
    if discovered is not True:
        # The caller's ``finally`` is not reached: close the window here.
        _close_chooser(widget, qapp)
    assert discovered is True
    qapp.processEvents()
    return chooser


def _close_chooser(widget, qapp) -> None:
    widget.choose_dialog.close()
    widget.close()
    widget.deleteLater()
    qapp.processEvents()


def _select_and_move_a_line_or_plane(explorer, qapp) -> tuple[int, object]:
    """Select a candidate on a line or plane other than the first row, and move it."""

    row = next(
        index
        for index, candidate in enumerate(explorer._candidates)
        if index > 0
        and candidate.locus_dimension in (1, 2)
        and not explorer._candidates_table.isRowHidden(index)
    )
    explorer._candidates_table.selectRow(row)
    qapp.processEvents()
    explorer._u_edit.setValue(explorer._u_edit.value() + 0.3)
    explorer._u_edit.editingFinished.emit()
    qapp.processEvents()
    edited = explorer.active_candidate_state()
    assert edited is not None and edited.candidate_index == row
    return row, edited


def _matched_row(explorer) -> int:
    return next(i for i, c in enumerate(explorer._candidates) if c.catalogue_matches)


def _answer_confirmations(monkeypatch, answer: bool) -> list[dict]:
    asked: list[dict] = []

    def _confirm(_parent, title, text, detail="", accept_label="Remove", **kwargs) -> bool:
        asked.append(
            {"title": title, "text": text, "detail": detail, "accept": accept_label, **kwargs}
        )
        return answer

    monkeypatch.setattr(workflow_table_utils, "confirm_destructive", _confirm)
    return asked


class TestEnergyBarriersWidgetTableAndControls:
    def test_energy_barriers_page_is_one_page_with_the_hops_table(self, qapp) -> None:
        widget = EnergyBarriersWidget()
        table = widget._sources_table
        assert widget.findChildren(QTabWidget) == []
        assert [
            table.horizontalHeaderItem(index).text() for index in range(table.columnCount())
        ] == [
            "Hop",
            "Status",
            "Forward",
            "Fwd + ΔZPE",
            "Reverse",
            "Method",
            "Parameters",
            "",
        ]

        widget.set_sources(
            [
                _path_row("path-b"),
                _completed_row(
                    farms="4",
                    saddle_seed="TS 1 (relaxed)",
                    barrier_forward_zpe="+432 meV",
                    method="NEB",
                ),
            ]
        )

        assert widget._sources_group.title() == "Hops (2)"
        assert _path_table_cells(widget, 0) == ["A → B · 1.2 Å", "ready", "–", "–", "–", "–"]
        # The barriers' dashes sit right, as their numbers do; Method is text and sits left.
        table = widget._sources_table
        assert shown_alignment(table, 0, 4) == Qt.AlignmentFlag.AlignRight
        assert shown_alignment(table, 0, 5) == Qt.AlignmentFlag.AlignLeft
        assert _path_table_cells(widget, 1) == [
            "A → B · 1.2 Å",
            "completed",
            "+495 meV",
            "+432 meV",
            "+213 meV",
            "NEB",
        ]
        assert (
            table.item(1, 1).foreground().color().name() == status_brush("completed").color().name()
        )
        tooltip = table.item(1, 0).toolTip()
        # Length, saddle / seed and farms live in the tooltip (and on the card), not in columns.
        assert tooltip.splitlines()[:4] == [
            "A → B",
            "Length: 1.2 Å",
            "Saddle / seed: TS 1 (relaxed)",
            "Farms: 4",
        ]
        assert "/projects/neb_job/neb_job.ts" in tooltip
        assert table.cellWidget(0, 6) is not None
        assert table.cellWidget(0, 7) is not None
        widget.close()

    def test_energy_barriers_configure_button_acts_on_the_selection(self, qapp) -> None:
        widget = EnergyBarriersWidget()
        widget.set_sources([_path_row("path-a"), _path_row("path-b")])
        configured: list[object] = []
        widget.configure_result_requested.connect(configured.append)
        assert widget._batch_configure_button.text() == "Configure…"
        assert not widget._batch_configure_button.isEnabled()

        widget._sources_table.selectRow(0)
        widget._batch_configure_button.click()

        assert configured == [["path-a"]]
        widget.close()

    def test_add_hops_dialog_adds_the_hops_and_closes(self, qapp) -> None:
        widget = EnergyBarriersWidget()
        _endpoints(widget)
        added: list[tuple[str, str, str]] = []

        def add(reactant: str, product: str, max_length: str) -> bool:
            added.append((reactant, product, max_length))
            return True

        widget.set_add_hops_handler(add)
        widget._add_hops_button.click()
        dialog = widget.add_hops_dialog()
        assert dialog is not None
        assert dialog.windowTitle() == "Add hops"
        assert dialog._reactant_label.text() == "A"
        assert dialog._product_label.text() == "B (+100 meV)"
        assert dialog.max_length_text() == "2.5"
        assert dialog._add_button.text() == "Add hops"
        assert dialog._add_button.isDefault()

        dialog._max_length_input.setText("3.0")
        dialog._add_button.click()

        assert added == [("site-a", "site-b", "3.0")]
        assert dialog.result() == QDialog.DialogCode.Accepted
        widget.close()

    def test_add_hops_dialog_stays_open_when_no_hop_is_added_and_cancel_adds_nothing(
        self, qapp
    ) -> None:
        widget = EnergyBarriersWidget()
        _endpoints(widget)
        added: list[tuple[str, str, str]] = []

        def refuse(reactant: str, product: str, max_length: str) -> bool:
            added.append((reactant, product, max_length))
            return False

        widget.set_add_hops_handler(refuse)
        widget.open_add_hops_dialog()
        dialog = widget.add_hops_dialog()
        dialog._add_button.click()
        assert added == [("site-a", "site-b", "2.5")]
        assert dialog.isVisible()

        dialog.reject()
        qapp.processEvents()
        assert added == [("site-a", "site-b", "2.5")]
        assert widget.add_hops_dialog() is None
        widget.close()

    def test_add_hops_dialog_needs_both_endpoints_and_asks_the_page_to_change_them(
        self, qapp
    ) -> None:
        widget = EnergyBarriersWidget()
        _endpoints(widget, product=None)
        widget.open_add_hops_dialog()
        dialog = widget.add_hops_dialog()
        assert not dialog._add_button.isEnabled()
        asked: list[str] = []
        widget.change_reactant_requested.connect(lambda: asked.append("initial"))
        widget.change_product_requested.connect(lambda: asked.append("final"))

        dialog._change_reactant_button.click()
        dialog._change_product_button.click()
        assert asked == ["initial", "final"]

        # The picked site reaches the open dialog.
        _endpoints(widget, preserve_edits=True)
        assert dialog._add_button.isEnabled()
        assert dialog._product_label.text() == "B (+100 meV)"
        dialog.reject()
        widget.close()

    def test_add_hops_dialog_shows_the_path_symmetry_note_only_when_set(self, qapp) -> None:
        widget = EnergyBarriersWidget()
        _endpoints(widget)
        widget.open_add_hops_dialog()
        dialog = widget.add_hops_dialog()

        assert dialog._symmetry_note.isHidden()
        widget.set_path_symmetry_note("Hops use the crystal symmetry.")
        assert not dialog._symmetry_note.isHidden()
        assert dialog._symmetry_note.text() == "Hops use the crystal symmetry."
        widget.set_path_symmetry_note("")
        assert dialog._symmetry_note.isHidden()
        dialog.reject()
        widget.close()

    def test_add_hops_dialog_shows_one_line_per_site_with_a_magnetic_counterpart(
        self, qapp
    ) -> None:
        widget = EnergyBarriersWidget()
        _endpoints(widget)
        widget.open_add_hops_dialog()
        dialog = widget.add_hops_dialog()
        initial = dialog._counterpart_notes[COUNTERPART_INITIAL]
        final = dialog._counterpart_notes[COUNTERPART_FINAL]

        assert initial.isHidden() and final.isHidden()
        assert initial.accessibleName() == "Initial site magnetic counterparts"
        assert final.accessibleName() == "Final site magnetic counterparts"
        # A note for the final site alone goes in the final site's line.
        widget.set_magnetic_counterpart_notes(
            [
                CounterpartNote(
                    "B has 1 magnetic counterpart.",
                    "Host-cell fractional position.",
                    endpoint=COUNTERPART_FINAL,
                    description="B has 1 magnetic counterpart. Host-cell fractional position.",
                )
            ]
        )
        assert initial.isHidden()
        assert not final.isHidden()
        assert final.text() == "B has 1 magnetic counterpart."
        assert final.toolTip() == "Host-cell fractional position."
        assert final.accessibleDescription() == (
            "B has 1 magnetic counterpart. Host-cell fractional position."
        )
        # A new endpoint keeps the notes until the controller sends new ones.
        _endpoints(widget, preserve_edits=True)
        assert final.text() == "B has 1 magnetic counterpart."
        widget.set_magnetic_counterpart_notes([])
        assert initial.isHidden() and final.isHidden()
        dialog.reject()
        widget.close()

    @pytest.mark.parametrize("key", [Qt.Key.Key_Delete, Qt.Key.Key_Backspace])
    @pytest.mark.parametrize("on_table", [False, True], ids=["run-button", "table"])
    def test_energy_barriers_delete_keys_in_hops_confirm_the_selected_hop(
        self, designed_text_scale, monkeypatch: pytest.MonkeyPatch, key: Qt.Key, on_table: bool
    ) -> None:
        asked: list[object] = []
        monkeypatch.setattr(
            energy_barriers_widget_module,
            "confirm_removal_with_jobs",
            lambda *args, **_kwargs: asked.append(args) or len(asked) == 2,
        )
        widget = EnergyBarriersWidget()
        widget.set_sources([_path_row("path-a"), _path_row("path-b")])
        removed = _remove_through_controller(widget)
        open_and_take_focus(widget)
        widget._sources_table.selectRow(0)
        target = widget._sources_table if on_table else widget._submit_neb_cluster_button
        assert widget._sources_group.isAncestorOf(target)
        assert focus_widget(target)

        press_key(key)

        assert len(asked) == 1
        assert removed == []
        assert widget.selected_source_keys() == ["path-a"]
        assert focus_widget(target)
        press_key(key)

        assert len(asked) == 2
        assert removed == [["path-a"]]
        widget.close()

    @pytest.mark.parametrize("key", [Qt.Key.Key_Delete, Qt.Key.Key_Backspace])
    def test_energy_barriers_delete_keys_on_the_step_card_remove_nothing(
        self, designed_text_scale, monkeypatch: pytest.MonkeyPatch, key: Qt.Key
    ) -> None:
        """The delete keys belong to the Hops table: on the card they remove no hop."""

        asked: list[object] = []
        monkeypatch.setattr(
            energy_barriers_widget_module,
            "confirm_removal_with_jobs",
            lambda *args, **_kwargs: asked.append(args) or True,
        )
        widget = EnergyBarriersWidget()
        widget.set_sources([_path_row("path-a")])
        removed = _remove_through_controller(widget)
        open_and_take_focus(widget)
        widget._sources_table.selectRow(0)
        widget.set_hop_card(_card_model("path-a"))
        button = widget.hop_card.button("choose_seed")
        assert focus_widget(button)
        assert widget.selected_source_keys() == ["path-a"]

        press_key(key)

        assert button.hasFocus()
        assert widget.selected_source_keys() == ["path-a"]

        assert removed == []
        assert asked == []
        widget.close()

    def test_energy_barriers_widget_keeps_the_table_as_it_was_when_no_path_goes(
        self, qapp, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            energy_barriers_widget_module,
            "confirm_removal_with_jobs",
            lambda *_args, **_kwargs: True,
        )
        widget = EnergyBarriersWidget()
        widget.set_sources([_path_row("path-a"), _path_row("path-b")])
        asked: list[list[str]] = []
        # The controller keeps every path (Cancel at a file question): the rows stay.
        widget.set_row_remover(StubRowRemover(lambda keys: asked.append(list(keys))))
        widget._sources_table.selectRow(1)

        widget._remove_sources_button.click()

        assert asked == [["path-b"]]
        assert [row.key for row in widget._source_rows] == ["path-a", "path-b"]
        assert widget.selected_source_keys() == ["path-b"]

    def test_energy_barriers_widget_focuses_the_row_after_the_first_path_that_went(
        self, qapp, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            energy_barriers_widget_module,
            "confirm_removal_with_jobs",
            lambda *_args, **_kwargs: True,
        )
        widget = EnergyBarriersWidget()
        widget.set_sources([_path_row(key) for key in ("path-a", "path-b", "path-c", "path-d")])

        def keep_the_first(keys) -> None:
            # path-a's files could not be updated: it stays, path-c goes.
            widget.set_sources([row for row in widget._source_rows if row.key != keys[1]])

        widget.set_row_remover(StubRowRemover(keep_the_first))
        open_and_take_focus(widget)
        table = widget._sources_table
        selection = table.selectionModel()
        table.selectRow(0)
        selection.select(
            table.model().index(2, 0), selection.SelectionFlag.Select | selection.SelectionFlag.Rows
        )
        qapp.processEvents()

        widget._remove_sources_button.click()

        assert [row.key for row in widget._source_rows] == ["path-a", "path-b", "path-d"]
        assert table.hasFocus()
        assert widget.selected_source_keys() == ["path-d"]
        widget.close()

    def test_energy_barriers_inspector_follows_the_table_selection(self, qapp) -> None:
        widget = EnergyBarriersWidget()
        widget.set_sources([_path_row("path-a"), _path_row("path-b")])
        selected: list[str] = []
        widget.path_selected.connect(selected.append)

        widget._sources_table.selectRow(1)
        widget._sources_table.selectRow(0)
        widget._sources_table.clearSelection()

        assert selected == ["path-b", "path-a", ""]
        widget.close()

    def test_energy_barriers_current_hop_is_the_current_row_while_selected(self, qapp) -> None:
        widget = EnergyBarriersWidget()
        widget.set_sources([_path_row(key) for key in ("path-a", "path-b", "path-c")])
        table = widget._sources_table
        selection = table.selectionModel()
        flags = selection.SelectionFlag.Select | selection.SelectionFlag.Rows

        table.selectRow(0)
        selection.select(table.model().index(2, 0), flags)
        selection.setCurrentIndex(table.model().index(2, 0), selection.SelectionFlag.NoUpdate)
        assert widget.current_hop_key() == "path-c"

        # The current row leaves the selection: the first selected row is the hop shown.
        selection.select(
            table.model().index(2, 0),
            selection.SelectionFlag.Deselect | selection.SelectionFlag.Rows,
        )
        assert widget.selected_source_keys() == ["path-a"]
        assert widget.current_hop_key() == "path-a"

        table.clearSelection()
        assert widget.current_hop_key() == ""
        widget.close()

    def test_energy_barriers_refresh_keeps_the_selection_and_reloads_only_a_new_band(
        self, qapp
    ) -> None:
        widget = EnergyBarriersWidget()
        rows = [_path_row("path-a"), _path_row("path-b")]
        widget.set_sources(rows)
        widget._sources_table.selectRow(1)
        selected: list[str] = []
        widget.path_selected.connect(selected.append)

        # A dashboard flush with the same rows changes nothing.
        item = widget._sources_table.item(0, 0)
        widget.set_sources(list(rows))
        assert widget._sources_table.item(0, 0) is item
        assert selected == []

        # A new row above keeps the same path selected, with no reload.
        widget.set_sources([_path_row("path-new"), *rows])
        assert widget.selected_source_keys() == ["path-b"]
        assert selected == []

        # The selected path's band finishes: the inspector loads it.
        widget.set_sources([_path_row("path-new"), rows[0], _completed_row("path-b")])
        assert selected == ["path-b"]

        # The selected path's name changes: the inspector takes the new name.
        widget.set_sources([_path_row("path-new"), rows[0], _completed_row("path-b", hop="A → C")])
        assert selected == ["path-b", "path-b"]
        selected.clear()

        # The selected path goes away: the inspector empties.
        widget.set_sources([_path_row("path-new")])
        assert widget.selected_source_keys() == []
        assert selected == [""]
        widget.close()

    def test_energy_barriers_viewer_switches_between_hop_and_band(self, qapp) -> None:
        widget = EnergyBarriersWidget()
        widget.set_sources([_path_row("path-a")])
        assert widget._preview_viewer_placeholder.text().startswith("Select a hop")
        assert not widget.shows_band()
        assert not widget._popout_viewer_button.isEnabled()

        widget.set_path_preview(
            structure=_sample_structure(),
            start_cartesian=(0.0, 0.0, 0.0),
            end_cartesian=(1.0, 0.0, 0.0),
        )

        viewer = widget._preview_viewer
        assert viewer is not None
        assert not widget.shows_band()
        assert widget._band_profile_panel.isHidden()
        assert widget._popout_viewer_button.isEnabled()
        assert len(viewer._point_overlay_specs) == 2
        assert len(viewer._line_overlay_specs) == 1
        # The hop's markers and arrow are drawn over the atoms.
        assert all(spec.on_top for spec in viewer._point_overlay_specs)
        assert all(spec.on_top for spec in viewer._line_overlay_specs)

        widget.set_neb_preview(
            image_rows=_sample_preview_rows(),
            structures=[_sample_structure(), _sample_structure(), _sample_structure()],
        )

        assert widget._preview_viewer is viewer
        assert widget.shows_band()
        # The stepper is in the viewer's own control row; the profile is on the step card.
        assert widget._band_controls.parentWidget() is viewer._controls_layout.parentWidget()
        assert widget.hop_card.isAncestorOf(widget._band_profile_panel)
        assert not widget._band_profile_panel.isHidden()
        assert widget._profile_plot.point_count() == 3
        # The band keeps its endpoints and trail, with the muon shown, all over the atoms.
        colours = structure_overlay_colours()
        point_colours = [
            QColor.fromRgbF(*spec.colors[0]).name() for spec in viewer._point_overlay_specs
        ]
        assert point_colours == [
            QColor(colours.path_start).name(),
            QColor(colours.path_end).name(),
            QColor(colours.muon).name(),
        ]
        assert len(viewer._line_overlay_specs) == 2
        assert all(spec.on_top for spec in viewer._point_overlay_specs)
        assert all(spec.on_top for spec in viewer._line_overlay_specs)

        widget.clear_neb_preview()

        assert not widget.shows_band()
        assert widget._band_profile_panel.isHidden()
        assert widget._profile_plot.point_count() == 0
        widget.close()

    def test_energy_barriers_viewer_frames_the_hop_and_the_saddle(self, qapp) -> None:
        widget = EnergyBarriersWidget()
        widget.set_path_preview(
            structure=_sample_structure(),
            start_cartesian=(0.0, 0.0, 0.0),
            end_cartesian=(1.0, 0.0, 0.0),
            saddle_cartesian=(0.5, 0.5, 0.0),
        )
        viewer = widget._preview_viewer
        shapes = [spec.shape for spec in viewer._point_overlay_specs]
        assert shapes == ["sphere", "sphere", "diamond"]
        # The camera frames the hop, not the cell; every atom stays drawn.
        (x_low, x_high), (y_low, y_high), _z = viewer._limits
        assert x_low < 0.0 < 1.0 < x_high
        assert y_low < 0.0 < 0.5 < y_high
        # A margin of host round the hop: its length, and at least 1.5 Å, across the view.
        # On a square canvas the width sets the fit; on a wide one the height would.
        viewer._canvas.resize(400, 400)
        viewer._refit_after_resize()
        width, _height = viewer.visible_extent_ang()
        assert width == pytest.approx(1.0 + 2 * 1.5)
        # The camera looks across the hop, not along it.
        assert abs(float(np.dot(viewer.current_view_direction(), (1.0, 0.0, 0.0)))) < 1e-6
        # The viewer keeps its mouse help, and its status line is hidden.
        assert not viewer._mouse_help_button.isHidden()
        assert viewer._selection_label.isHidden()
        widget.close()

    @pytest.mark.parametrize(
        ("start", "end"),
        [((0.0, 0.0, 0.0), (0.0, 0.0, 3.5)), ((0.5, 0.5, 0.25), (3.0, 1.5, 0.25))],
        ids=["along-c", "in-plane"],
    )
    def test_energy_barriers_viewer_frames_a_hop_across_with_both_endpoints(
        self, qapp, start, end
    ) -> None:
        widget = EnergyBarriersWidget()
        widget.set_path_preview(
            structure=_sample_structure(), start_cartesian=start, end_cartesian=end
        )
        viewer = widget._preview_viewer
        length = float(np.linalg.norm(np.subtract(end, start)))
        direction = np.subtract(end, start) / length
        assert abs(float(np.dot(viewer.current_view_direction(), direction))) < 1e-6
        # The hop spans about a third of the view's width, its length of host each side.
        width, height = viewer.visible_extent_ang()
        assert length / width == pytest.approx(1 / 3)
        # Both endpoints are inside the view, the hop running left to right.
        right, up = viewer._screen_axes()
        assert float(np.dot(right, direction)) == pytest.approx(1.0)
        centre = np.mean([[sum(axis) / 2 for axis in viewer._limits]], axis=0)
        for point in (start, end):
            offset = np.subtract(point, centre)
            assert abs(float(np.dot(offset, right))) <= width / 2 - 1.0
            assert abs(float(np.dot(offset, up))) <= height / 2 - 1.0
        widget.close()

    def test_energy_barriers_placeholder_says_why_before_any_viewer_exists(self, qapp) -> None:
        """A first selection that cannot be shown, before any viewer exists."""

        widget = EnergyBarriersWidget()
        # With no hops the card alone speaks: the viewer says nothing.
        assert widget._preview_viewer_placeholder.text() == ""
        assert widget.hop_card.empty_message().startswith("No hops yet")
        widget.set_sources([_path_row("path-a")])
        hint = widget._preview_viewer_placeholder.text()
        assert hint.startswith("Select a hop")

        widget.clear_neb_preview(message="The band file was not found.")

        assert widget._preview_viewer is None
        assert widget._preview_viewer_placeholder.text() == "The band file was not found."

        # Deselecting asks for a selection again.
        widget.clear_neb_preview()
        assert widget._preview_viewer_placeholder.text() == hint
        widget.close()

    def test_energy_barriers_empty_viewer_says_something_true(self, qapp) -> None:
        """Deselecting never tells a project with a host to load one."""

        widget = EnergyBarriersWidget()
        widget.set_sources([_path_row("path-a")])
        widget.set_path_preview(
            structure=_sample_structure(),
            start_cartesian=(0.0, 0.0, 0.0),
            end_cartesian=(1.0, 0.0, 0.0),
        )
        qapp.processEvents()
        qapp.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)
        viewer = widget._preview_viewer

        widget.clear_neb_preview()

        assert viewer._structure is None
        assert viewer._empty_message.startswith("Select a hop")

        # A selected hop that cannot be shown says why.
        widget.clear_neb_preview(message="The band file was not found.")
        assert viewer._empty_message == "The band file was not found."
        widget.close()

    def test_energy_barriers_widget_stepper_and_plot_navigate_neb_preview(self, qapp) -> None:
        widget = EnergyBarriersWidget()

        widget.set_neb_preview(
            image_rows=_sample_preview_rows(),
            structures=[_sample_structure(), _sample_structure(), _sample_structure()],
        )

        assert widget._preview_position_label.text() == "Image 1 / 3"
        assert not widget._preview_prev_button.isEnabled()
        assert widget._preview_next_button.isEnabled()

        widget._preview_next_button.click()

        assert widget._preview_summary.text() == "0.500 Å along the band  ·  E − E₀ +200 meV"
        assert widget._preview_position_label.text() == "Image 2 / 3"
        assert widget._profile_plot.selected_index() == 1

        QTest.keyClick(widget._profile_plot._canvas, Qt.Key.Key_Right)

        assert widget._preview_position_label.text() == "Image 3 / 3"
        assert not widget._preview_next_button.isEnabled()

        QTest.keyClick(widget._profile_plot._canvas, Qt.Key.Key_Right)

        assert widget._preview_position_label.text() == "Image 3 / 3"

        QTest.keyClick(widget._profile_plot._canvas, Qt.Key.Key_Left)

        assert widget._preview_position_label.text() == "Image 2 / 3"
        widget.close()

    def test_energy_barriers_widget_preserves_viewer_camera_while_scrubbing(self, qapp) -> None:
        from mufinder.app.atomic_structure_viewer import _CameraState

        widget = EnergyBarriersWidget()
        widget.set_neb_preview(
            image_rows=_sample_preview_rows(),
            structures=[_sample_structure(), _sample_structure(), _sample_structure()],
        )
        viewer = widget._preview_viewer
        assert viewer is not None
        viewer._camera_state = _CameraState(17.0, 38.0, 9.0)
        viewer._axis.set_from_state(viewer._camera_state)
        viewer._view = (17.0, 38.0)
        viewer._view_roll = 9.0

        widget._preview_next_button.click()

        assert "0.500 Å" in widget._preview_summary.text()
        assert viewer._camera_state == _CameraState(17.0, 38.0, 9.0)
        widget.close()

    def test_energy_barriers_widget_viewer_popout_and_restore(self, qapp) -> None:
        widget = EnergyBarriersWidget()
        widget.set_neb_preview(
            image_rows=_sample_preview_rows(),
            structures=[_sample_structure(), _sample_structure(), _sample_structure()],
        )
        viewer = widget._preview_viewer
        assert viewer is not None
        column = widget._viewer_column.layout()
        assert widget._popout_viewer_button.text() == "Pop out"
        assert widget._popout_viewer_button.accessibleName() == "Pop out viewer"
        assert widget._popout_viewer_button.toolTip().startswith("Open the structure viewer")

        widget._popout_viewer_button.click()

        window = widget._viewer_popout_window
        assert window is not None
        assert viewer.window() is window
        # Named as the other pop-out windows are: the page, then what the window holds.
        assert window.windowTitle() == "Energy Barriers - Structure viewer"
        # Tool windows float above the main window, so scrubbing from the main
        # window never buries the popped-out viewer.
        assert window.windowFlags() & Qt.WindowType.Tool
        assert column.itemAt(0).widget() is widget._viewer_popout_placeholder
        assert widget._popout_viewer_button.text() == "Restore viewer"
        assert widget._popout_viewer_button.accessibleName() == "Restore viewer"
        assert widget._popout_viewer_button.toolTip() == (
            "Put the structure viewer back on this page and close its window."
        )
        # The stepper goes with the viewer, in its control row.
        assert window.isAncestorOf(widget._preview_next_button)

        widget._preview_next_button.click()
        assert "0.500 Å" in widget._preview_summary.text()
        assert widget._preview_position_label.text() == "Image 2 / 3"
        # The profile on the page still steps the popped-out viewer.
        QTest.keyClick(widget._profile_plot._canvas, Qt.Key.Key_Right)
        assert widget._preview_position_label.text() == "Image 3 / 3"
        assert not widget._preview_next_button.isEnabled()

        widget._popout_viewer_button.click()

        assert widget._viewer_popout_window is None
        assert widget._viewer_popout_placeholder is None
        assert column.itemAt(0).widget() is viewer
        assert widget._popout_viewer_button.text() == "Pop out"
        assert widget._popout_viewer_button.accessibleName() == "Pop out viewer"
        assert widget.isAncestorOf(widget._preview_next_button)
        widget.close()

    def test_restoring_the_viewer_gives_the_keyboard_back_to_the_page(self, qapp) -> None:
        widget = EnergyBarriersWidget()
        widget.set_neb_preview(
            image_rows=_sample_preview_rows(),
            structures=[_sample_structure(), _sample_structure(), _sample_structure()],
        )
        open_and_take_focus(widget)
        widget._popout_viewer_button.click()
        window = widget._viewer_popout_window
        open_and_take_focus(window)

        window.close()

        # The pop-out button docked back with the viewer, and the keyboard with it once
        # the window manager has given the page's window back its activation.
        assert pump_until(widget.isActiveWindow)
        assert widget.isAncestorOf(widget._popout_viewer_button)
        assert widget._popout_viewer_button.hasFocus()
        widget.close()

    def test_energy_barriers_viewer_survives_popping_out_and_restoring_twice(self, qapp) -> None:
        widget = EnergyBarriersWidget()
        widget.set_neb_preview(
            image_rows=_sample_preview_rows(),
            structures=[_sample_structure(), _sample_structure(), _sample_structure()],
        )
        viewer = widget._preview_viewer
        widget.show()

        for _cycle in range(2):
            widget._popout_viewer_button.click()
            assert widget._viewer_popout_window is not None
            assert viewer.window() is widget._viewer_popout_window
            widget._popout_viewer_button.click()
            assert widget._viewer_popout_window is None
            _delete_deferred(qapp)

            assert viewer.window() is widget
            # The controls' layout items outlive the window that held the viewer.
            controls = viewer._controls_layout
            assert [controls.itemAt(index).isEmpty() for index in range(controls.count())]
            assert controls.heightForWidth(400) > 0
            viewer.resize(viewer.width() + 40, viewer.height() + 40)
            qapp.processEvents()
        widget.hide()
        widget.close()

    def test_energy_barriers_stepper_shows_only_for_a_band(self, qapp) -> None:
        widget = EnergyBarriersWidget()
        widget.set_path_preview(
            structure=_sample_structure(),
            start_cartesian=(0.0, 0.0, 0.0),
            end_cartesian=(1.0, 0.0, 0.0),
        )
        widget._popout_viewer_button.click()
        assert widget._band_controls.isHidden()

        widget.set_neb_preview(
            image_rows=_sample_preview_rows(),
            structures=[_sample_structure(), _sample_structure(), _sample_structure()],
        )
        assert not widget._band_controls.isHidden()
        assert widget._preview_position_label.text() == "Image 1 / 3"

        widget.set_path_preview(
            structure=_sample_structure(),
            start_cartesian=(0.0, 0.0, 0.0),
            end_cartesian=(1.0, 0.0, 0.0),
        )
        assert widget._band_controls.isHidden()
        widget.close()

    def test_band_profile_plots_energy_in_mev_against_distance_in_angstrom(self, qapp) -> None:
        # Absolute CASTEP energies (~1.8e5 eV) must not leak into the axis.
        plot = _profile_plot(
            qapp,
            [
                EnergyBarrierPreviewImageRow("Image 1", "0.000 Å", "0 meV", 0.0, -181556.5),
                EnergyBarrierPreviewImageRow("Image 2", "0.700 Å", "+600 meV", 0.7, -181555.9),
                EnergyBarrierPreviewImageRow("Image 3", "1.900 Å", "+200 meV", 1.9, -181556.3),
            ],
        )

        series = plot._axes.lines[0]
        assert list(series.get_xdata()) == [0.0, 0.7, 1.9]
        assert series.get_ydata() == pytest.approx([0.0, 600.0, 200.0], abs=1e-6)
        assert plot._axes.get_xlabel() == "Distance along band (Å)"
        assert plot._axes.get_ylabel() == "E − E₀ (meV)"
        plot.close()

    def test_band_profile_marks_the_transition_state_with_the_forward_barrier(self, qapp) -> None:
        plot = _profile_plot(qapp, _sample_preview_rows())

        assert _annotations(plot) == ["Forward +200 meV"]
        transition_state = next(line for line in plot._axes.lines if line.get_marker() == "D")
        assert list(transition_state.get_xdata()) == [0.5]
        assert transition_state.get_ydata()[0] == pytest.approx(200.0)
        plot.close()

    @pytest.mark.parametrize(
        "energies_mev",
        [
            (0.0, 1.0, 0.0, 0.0, 0.0),  # Peak early.
            (0.0, 0.0, 1.0, 0.0, 0.0),  # Peak central.
            (0.0, 0.0, 0.0, 1.0, 0.0),  # Peak late.
            (0.0, 20.0, -100.0, -400.0, -800.0),  # A small rise before a deep drop.
            (0.0, 5.0, -500.0, -1000.0, -1000.0),
            (0.0, 100.0, 200.0, 300.0, 400.0),  # Uphill to the last image.
        ],
    )
    def test_band_profile_keeps_the_barrier_label_readable(self, qapp, energies_mev) -> None:
        plot = _profile_plot(
            qapp,
            [
                EnergyBarrierPreviewImageRow(f"Image {n}", "", "", 0.25 * n, energy / 1000.0)
                for n, energy in enumerate(energies_mev)
            ],
        )

        _assert_label_inside_axes_and_clear_of_curve(plot)

        # The smallest the inspector's splitter can make the plot.
        plot.resize(plot._canvas.minimumSize())
        qapp.processEvents()
        plot._canvas.draw()
        assert plot._canvas.width() == plot._canvas.minimumWidth()
        _assert_label_inside_axes_and_clear_of_curve(plot)
        plot.close()

    @pytest.mark.parametrize("peak", [0.76, 0.74, 0.5, 0.26, 0.24])
    def test_band_profile_barrier_label_fits_the_minimum_width_wherever_the_peak_is(
        self, qapp, peak: float
    ) -> None:
        plot = _profile_plot(
            qapp,
            [
                EnergyBarrierPreviewImageRow("Image 1", "", "", 0.0, 0.0),
                EnergyBarrierPreviewImageRow("Image 2", "", "", peak, 0.495),
                EnergyBarrierPreviewImageRow("Image 3", "", "", 1.0, 0.283),
            ],
        )
        plot.resize(plot._canvas.minimumSize())
        qapp.processEvents()
        plot._canvas.draw()

        label = plot._axes.texts[0].get_window_extent(plot._canvas.get_renderer())
        assert plot._axes.bbox.x0 <= label.x0 and label.x1 <= plot._axes.bbox.x1
        plot.close()

    @pytest.mark.parametrize("file_format", ["png", "svg", "pdf"])
    def test_band_profile_saves_and_keeps_stepping_afterwards(self, qapp, file_format: str) -> None:
        plot = _profile_plot(qapp, _sample_preview_rows())
        background = plot._background

        saved = BytesIO()
        plot._figure.savefig(saved, format=file_format)

        assert saved.getvalue()
        assert plot._background is background
        plot.set_selected_index(2)
        qapp.processEvents()
        assert list(plot._selected_marker.get_xdata()) == [1.25]
        plot.close()

    def test_band_profile_barrier_label_stays_clear_of_the_real_band(self, qapp) -> None:
        fixture = (
            Path(__file__).resolve().parents[1] / "fixtures" / "gdru2si2" / "GdRu2Si2_12_neb.ts"
        )
        images = parse_transition_state_file(fixture).images
        plot = _profile_plot(
            qapp,
            [
                EnergyBarrierPreviewImageRow(f"Image {number}", "", "", distance, image.energy)
                for number, (distance, image) in enumerate(
                    zip(band_distances_ang(images), images), start=1
                )
            ],
        )

        assert _annotations(plot) == ["Forward +495 meV"]
        _assert_label_inside_axes_and_clear_of_curve(plot)
        plot.close()

    def test_band_profile_marks_no_transition_state_on_a_band_that_only_falls(self, qapp) -> None:
        plot = _profile_plot(
            qapp,
            [
                EnergyBarrierPreviewImageRow("Image 1", "0 Å", "0 meV", 0.0, -1.0),
                EnergyBarrierPreviewImageRow("Image 2", "1 Å", "-200 meV", 1.0, -1.2),
            ],
        )

        assert _annotations(plot) == []
        assert all(line.get_marker() != "D" for line in plot._axes.lines)
        plot.close()


class TestEnergyBarriersWidgetBandProfileAndExport:
    def test_band_profile_shows_a_band_with_a_diverged_image(self, qapp) -> None:
        plot = _profile_plot(
            qapp,
            [
                EnergyBarrierPreviewImageRow("Image 1", "0 Å", "0 meV", 0.0, -1.0),
                EnergyBarrierPreviewImageRow("Image 2", "1 Å", "–", 1.0, float("nan")),
                EnergyBarrierPreviewImageRow("Image 3", "2 Å", "+100 meV", 2.0, -0.9),
            ],
        )
        selected: list[int] = []
        plot.point_selected.connect(selected.append)

        assert _annotations(plot) == ["Forward +100 meV"]
        QTest.mouseClick(plot._canvas, Qt.MouseButton.LeftButton, pos=_image_pixel(plot, 2))

        assert selected == [2]
        plot.close()

    def test_band_profile_click_selects_the_nearest_image(self, qapp) -> None:
        plot = _profile_plot(qapp, _sample_preview_rows())
        selected: list[int] = []
        plot.point_selected.connect(selected.append)

        QTest.mouseClick(
            plot._canvas, Qt.MouseButton.LeftButton, pos=_image_pixel(plot, 2) + QPoint(-4, 3)
        )

        assert selected == [2]
        plot.close()

    def test_band_profile_ignores_other_mouse_buttons(self, qapp) -> None:
        plot = _profile_plot(qapp, _sample_preview_rows())
        selected: list[int] = []
        plot.point_selected.connect(selected.append)

        QTest.mouseClick(plot._canvas, Qt.MouseButton.RightButton, pos=_image_pixel(plot, 2))

        assert selected == []
        plot.close()

    def test_band_profile_drag_follows_the_pointer_along_the_band(self, qapp) -> None:
        plot = _profile_plot(qapp, _sample_preview_rows())
        plot.point_selected.connect(plot.set_selected_index)
        canvas = plot._canvas

        QTest.mousePress(canvas, Qt.MouseButton.LeftButton, pos=_image_pixel(plot, 0))
        # A drag goes by the distance alone: this point is far below image 2.
        QTest.mouseMove(canvas, QPoint(_image_pixel(plot, 1).x(), canvas.height() - 2))
        qapp.processEvents()
        assert plot.selected_index() == 1
        QTest.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=_image_pixel(plot, 1))

        # Released: the pointer moving on selects nothing.
        QTest.mouseMove(canvas, _image_pixel(plot, 2))
        qapp.processEvents()
        assert plot.selected_index() == 1
        plot.close()

    def test_band_profile_hover_points_at_an_image_only_close_to_it(self, qapp) -> None:
        plot = _profile_plot(qapp, _sample_preview_rows())
        canvas = plot._canvas

        QTest.mouseMove(canvas, _image_pixel(plot, 1))
        qapp.processEvents()
        assert canvas.cursor().shape() == Qt.CursorShape.PointingHandCursor

        QTest.mouseMove(canvas, QPoint(canvas.width() // 2, canvas.height() - 1))
        qapp.processEvents()
        assert canvas.cursor().shape() != Qt.CursorShape.PointingHandCursor
        plot.close()

    def test_band_profile_hover_note_is_a_tooltip_drawn_outside_the_plot(
        self, qapp, monkeypatch
    ) -> None:
        """The profile's hover note is a Qt tooltip: it adds nothing to the figure or its layout."""

        plot = _profile_plot(qapp, _sample_preview_rows())
        canvas = plot._canvas
        shown: list[str] = []
        monkeypatch.setattr(
            energy_barriers_widget_module.QToolTip,
            "showText",
            lambda _pos, text, *_args: shown.append(text),
        )
        draws: list[object] = []
        canvas.mpl_connect("draw_event", draws.append)
        texts = list(plot._axes.texts)
        position = plot._axes.get_position().bounds

        images = sorted({0, len(plot._rows) // 2, len(plot._rows) - 1})
        for index in images:
            QTest.mouseMove(canvas, _image_pixel(plot, index))
            qapp.processEvents()

        assert [text.splitlines()[0] for text in shown] == [plot._rows[i].label for i in images]
        assert draws == []
        assert hover_annotations(canvas.figure) == []
        assert list(plot._axes.texts) == texts
        assert plot._axes.get_position().bounds == position
        plot.close()

    def test_band_profile_stepping_repaints_only_the_selected_marker(self, qapp) -> None:
        plot = _profile_plot(qapp, _sample_preview_rows())
        canvas = plot._canvas
        full_draws: list[object] = []
        canvas.mpl_connect("draw_event", full_draws.append)
        before = np.array(canvas.buffer_rgba())

        plot.set_selected_index(2)
        qapp.processEvents()

        assert full_draws == []
        assert list(plot._selected_marker.get_xdata()) == [1.25]
        after = np.array(canvas.buffer_rgba())
        changed_rows, changed_columns = np.nonzero(np.any(before != after, axis=2))
        assert changed_rows.size
        # The change is two marker-sized spots, inside the plot area and nowhere else.
        box = plot._axes.bbox
        height = canvas.get_renderer().height
        assert changed_columns.min() >= box.x0 - 1 and changed_columns.max() <= box.x1 + 1
        assert (
            height - changed_rows.max() >= box.y0 - 1 and height - changed_rows.min() <= box.y1 + 1
        )

        # The same rows again, as a repeated selection sends them, draw nothing either.
        plot.set_profile(_sample_preview_rows(), selected_index=1)
        qapp.processEvents()
        assert full_draws == []
        assert plot.selected_index() == 1

        # A full draw keeps the marker where the steps left it.
        canvas.draw()
        assert len(full_draws) == 1
        assert list(plot._selected_marker.get_xdata()) == [0.5]
        plot.close()

    def test_band_page_stepping_does_not_redraw_the_plot(self, qapp) -> None:
        widget = EnergyBarriersWidget()
        widget.set_neb_preview(
            image_rows=_sample_preview_rows(),
            structures=[_sample_structure(), _sample_structure(), _sample_structure()],
        )
        canvas = widget._profile_plot._canvas
        # The draw the new band asked for.
        qapp.processEvents()
        full_draws: list[object] = []
        canvas.mpl_connect("draw_event", full_draws.append)

        widget._preview_next_button.click()
        QTest.keyClick(canvas, Qt.Key.Key_Right)
        qapp.processEvents()

        assert widget._profile_plot.selected_index() == 2
        assert full_draws == []
        widget.close()

    def test_band_profile_click_on_the_page_moves_the_stepper(self, qapp) -> None:
        widget = EnergyBarriersWidget()
        widget.set_neb_preview(
            image_rows=_sample_preview_rows(),
            structures=[_sample_structure(), _sample_structure(), _sample_structure()],
        )
        widget.resize(1100, 800)
        widget.show()
        qapp.processEvents()
        plot = widget._profile_plot
        plot._canvas.draw()

        QTest.mouseClick(plot._canvas, Qt.MouseButton.LeftButton, pos=_image_pixel(plot, 2))

        assert widget._preview_position_label.text() == "Image 3 / 3"
        assert plot.selected_index() == 2
        widget.close()

    def test_band_profile_popped_out_steps_and_leaves_the_mouse_to_its_tools(self, qapp) -> None:
        widget = EnergyBarriersWidget()
        widget.set_neb_preview(
            image_rows=_sample_preview_rows(),
            structures=[_sample_structure(), _sample_structure(), _sample_structure()],
        )
        widget.resize(1100, 800)
        widget.show()
        qapp.processEvents()
        plot = widget._profile_plot
        plot._frame.pop_out()
        window = plot._frame.popped_out_window
        assert window is not None
        plot._canvas.draw()
        qapp.processEvents()

        QTest.keyClick(plot._canvas, Qt.Key.Key_Right)
        assert widget._preview_position_label.text() == "Image 2 / 3"

        window.toolbar.zoom()
        QTest.mouseClick(plot._canvas, Qt.MouseButton.LeftButton, pos=_image_pixel(plot, 2))
        assert widget._preview_position_label.text() == "Image 2 / 3"
        # Moving the pointer leaves the zoom tool's cursor alone.
        zoom_cursor = plot._canvas.cursor().shape()
        QTest.mouseMove(plot._canvas, _image_pixel(plot, 2))
        qapp.processEvents()
        assert plot._canvas.cursor().shape() == zoom_cursor
        window.toolbar.zoom()

        # A drag cut short by the plot going home scrubs nothing afterwards.
        QTest.mousePress(plot._canvas, Qt.MouseButton.LeftButton, pos=_image_pixel(plot, 1))
        plot._frame.show_here()
        QTest.mouseMove(plot._canvas, _image_pixel(plot, 2))
        qapp.processEvents()
        assert widget._preview_position_label.text() == "Image 2 / 3"
        QTest.mouseRelease(plot._canvas, Qt.MouseButton.LeftButton, pos=_image_pixel(plot, 2))

        # A path without a band brings the plot home rather than leaving an empty window.
        widget.clear_neb_preview()
        assert not plot._frame.is_popped_out()
        widget.close()

    def test_band_profile_follows_the_theme(self, qapp) -> None:
        plot = _profile_plot(qapp, _sample_preview_rows())
        previous_mode = current_palette().mode
        other_mode = THEME_LIGHT if previous_mode == THEME_DARK else THEME_DARK
        try:
            apply_theme(qapp, other_mode)
            qapp.processEvents()
            palette = current_palette()
            assert to_hex(plot._figure.get_facecolor()) == palette.bg_primary.lower()
            assert to_hex(plot._selected_marker.get_markeredgecolor()) == palette.bg_primary.lower()
            assert plot.point_count() == 3
        finally:
            apply_theme(qapp, previous_mode)
            plot.close()

    def test_energy_barriers_profile_on_the_narrowest_card_keeps_its_labels(self, qapp) -> None:
        """The step card at its narrowest still shows the whole profile: no clipped tick label."""

        widget = EnergyBarriersWidget()
        widget.set_sources([_completed_row()])
        widget._sources_table.selectRow(0)
        widget.set_hop_card(_card_model("path-a"))
        widget.set_neb_preview(
            image_rows=_sample_preview_rows(),
            structures=[_sample_structure(), _sample_structure(), _sample_structure()],
        )
        widget.resize(1100, 640)
        widget.show()
        widget._lower_splitter.setSizes([10_000, 1])
        for _ in range(3):
            qapp.processEvents()

        assert widget._hop_card.width() == widget._hop_card.minimumWidth()
        assert widget._card_scroll.horizontalScrollBar().maximum() == 0
        plot = widget._profile_plot
        figure = plot._figure
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        for axes in figure.axes:
            tight = axes.get_tightbbox(renderer)
            assert tight.x0 >= 0 and tight.y0 >= 0
            assert tight.x1 <= figure.bbox.x1 and tight.y1 <= figure.bbox.y1
        widget.close()

    def test_energy_barriers_row_tooltip_gives_the_farm_count(self, qapp) -> None:
        """Farming changes the runtime cost and the output names: the row tooltip says it."""

        widget = EnergyBarriersWidget()
        widget.set_sources(
            [
                _path_row("path-a", farms="3"),
                _path_row("path-b", hop="A → C", farms="Off"),
            ]
        )

        assert "Farms: 3" in widget._sources_table.item(0, 0).toolTip().splitlines()
        assert "Farms: Off" in widget._sources_table.item(1, 0).toolTip().splitlines()
        widget.close()

    def test_energy_barriers_remove_selected_confirms_with_path_wording(
        self, qapp, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        widget = EnergyBarriersWidget()
        widget.set_sources(
            [
                EnergyBarrierSourceRow(
                    key="path-a",
                    hop="A → B",
                    path_length="1.0",
                    status="ready",
                ),
                EnergyBarrierSourceRow(
                    key="path-b",
                    hop="A → C",
                    path_length="1.0",
                    status="completed",
                ),
            ]
        )
        removed: list[list[str]] = []
        widget.set_row_remover(StubRowRemover(lambda keys: removed.append(list(keys))))
        prompts: list[tuple[str, ...]] = []
        answers = [False, True]
        monkeypatch.setattr(
            workflow_table_utils,
            "confirm_destructive",
            lambda _parent, *prompt: prompts.append(prompt) or answers.pop(0),
        )
        widget._sources_table.selectAll()

        widget._remove_sources_button.click()
        assert removed == []
        assert widget._sources_table.rowCount() == 2

        widget._delete_shortcut.activated.emit()
        assert removed == [["path-a", "path-b"]]
        assert prompts[1] == (
            "Remove hops",
            "Remove 2 hops?",
            "1 hop already has a submitted job.",
            "Remove 2 hops",
        )

    def test_energy_barriers_remove_selected_says_how_many_jobs_it_cancels(
        self, qapp, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        widget = EnergyBarriersWidget()
        widget.set_sources([_neb_source("path-a", "running"), _neb_source("path-b", "completed")])
        # The controller counts the paths' queued or running jobs, and ends with its note.
        widget.set_row_remover(
            StubRowRemover(
                cancelling=lambda keys: int("path-a" in keys),
                note=lambda keys: (
                    f"The output of 1 of these {len(keys)} jobs may still be on SCARF."
                ),
            )
        )
        prompts: list[tuple[str, ...]] = []
        monkeypatch.setattr(
            workflow_table_utils,
            "confirm_destructive",
            lambda _parent, *prompt: prompts.append(prompt) or False,
        )
        widget._sources_table.selectAll()

        widget._remove_sources_button.click()

        assert prompts == [
            (
                "Remove hops",
                "Remove 2 hops?",
                "1 job is queued or running and will be cancelled. 1 hop already has a submitted job. "
                "The output of 1 of these 2 jobs may still be on SCARF.",
                "Remove 2 hops",
            )
        ]
        # The scope question a row's x asks over the selection says it for each choice.
        assert widget._path_removal_consequence(["path-b"]) == (
            "1 submitted job will be removed. The output of 1 of these 1 jobs may still be on SCARF."
        )

    def test_energy_barriers_run_all_when_nothing_selected_and_shared_menu(
        self, qapp, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from tests.support.row_menu import install_fake_menu, open_row_menu

        widget = EnergyBarriersWidget()
        widget.set_sources(
            [
                EnergyBarrierSourceRow(
                    key="path-a",
                    hop="A → B",
                    path_length="1.0",
                    status="failed",
                ),
                EnergyBarrierSourceRow(
                    key="path-b",
                    hop="A → C",
                    path_length="1.0",
                    status="failed",
                ),
            ]
        )
        submitted: list[list[str]] = []
        inspected: list[object] = []
        widget.submit_neb_local_requested.connect(submitted.append)
        widget.inspect_failed_requested.connect(inspected.append)

        assert widget._remove_sources_button.text() == "Remove selected"
        assert not widget._remove_sources_button.isEnabled()
        assert widget._submit_neb_local_button.text() == "Run all locally"
        widget._submit_neb_local_button.click()
        assert submitted == [["path-a", "path-b"]]

        install_fake_menu(monkeypatch)
        widget._sources_table.selectAll()
        assert widget._selection_count_label.text() == "2 selected"
        assert widget._submit_neb_cluster_button.text() == "Run selected on cluster"
        menu = open_row_menu(widget._sources_table)
        assert [action.text for action in menu.actions] == [
            "Run local",
            "Run on cluster",
            "Cancel",
            "Inspect failure",
            "Configure…",
            "Remove",
            "Choose saddle / seed…",
            "Save peak as transition state",
            "Open containing folder",
            "Export inputs/outputs…",
        ]
        menu.action("Inspect failure").triggered.emit()
        assert inspected == [["path-a", "path-b"]]

    @pytest.mark.parametrize(
        ("widget_type", "make_row", "configure_signal", "run_signal", "run_button"),
        [
            (
                EnergyBarriersWidget,
                _path_source,
                "configure_result_requested",
                "submit_neb_local_requested",
                "_submit_neb_local_button",
            ),
        ],
    )
    def test_source_table_widgets_share_targeting_and_action_state(
        self, qapp, widget_type, make_row, configure_signal, run_signal, run_button
    ) -> None:
        widget = widget_type()
        widget.set_sources([make_row("first"), make_row("second")])
        configured: list[object] = []
        run: list[object] = []
        getattr(widget, configure_signal).connect(configured.append)
        getattr(widget, run_signal).connect(run.append)

        assert widget._batch_configure_button.isEnabled() is False
        getattr(widget, run_button).click()

        widget._sources_table.selectRow(1)
        assert widget.selected_source_keys() == ["second"]
        assert widget._batch_configure_button.isEnabled() is True
        widget._batch_configure_button.click()

        assert run == [["first", "second"]]
        assert configured == [["second"]]

    def test_export_profile_is_enabled_only_while_a_finished_band_is_shown(self, qapp) -> None:
        widget = EnergyBarriersWidget()
        button = widget._export_profile_button

        assert button.text() == "Export profile…"
        assert button.accessibleName() == "Export reaction profile"
        assert not button.isEnabled()
        assert "finished" in button.toolTip()

        widget.set_path_preview(
            structure=_sample_structure(),
            start_cartesian=(0.0, 0.0, 0.0),
            end_cartesian=(1.0, 0.0, 0.0),
        )
        assert not button.isEnabled()

        widget.set_neb_preview(
            image_rows=_sample_preview_rows(), structures=[_sample_structure()] * 3
        )
        assert button.isEnabled()
        assert button.toolTip().endswith(".dat or .csv file.")

        widget.clear_neb_preview(message="The band file was not found.")
        assert not button.isEnabled()
        widget.close()

    @pytest.mark.parametrize(
        ("name", "selected_filter", "delimiter"),
        [("profile.dat", "DAT files (*.dat)", None), ("profile.csv", "CSV files (*.csv)", ",")],
    )
    def test_export_profile_writes_the_plotted_values_and_round_trips(
        self,
        qapp,
        monkeypatch,
        tmp_path: Path,
        name: str,
        selected_filter: str,
        delimiter: str | None,
    ) -> None:
        rows = _real_band_rows()
        widget = _band_widget(qapp, rows)
        target = tmp_path / name
        dialog = _SaveDialog(monkeypatch, target, selected_filter)

        _click_export(widget)

        assert dialog.asked == [
            (
                "Export reaction profile",
                "8g_site_1_16m_site_2_profile.dat",
                "DAT files (*.dat);;CSV files (*.csv)",
            )
        ]
        assert dialog.information == [("Export complete", f"Saved to:\n{target}")]
        data = np.loadtxt(target, delimiter=delimiter)
        curve = widget._profile_plot._axes.lines[0]
        assert data.shape == (42, 4)
        assert data[:, 0].tolist() == list(range(1, 43))
        # Exactly the plotted numbers, not a rounding of them.
        assert np.array_equal(data[:, 1], np.asarray(curve.get_xdata(), dtype=float))
        assert np.array_equal(data[:, 2], np.asarray(curve.get_ydata(), dtype=float))
        assert np.array_equal(data[:, 3], [row.energy_value for row in rows])
        # The axis the relative column matches is in meV, as its header says.
        assert widget._profile_plot._axes.get_ylabel() == "E − E₀ (meV)"
        assert max(data[:, 2]) == pytest.approx(495, abs=1)
        widget.close()

    def test_export_profile_header_names_the_project_job_path_reference_and_units(
        self, qapp, monkeypatch, tmp_path: Path
    ) -> None:
        widget = _band_widget(qapp, _real_band_rows())
        target = tmp_path / "profile.dat"
        _SaveDialog(monkeypatch, target, "DAT files (*.dat)")

        _click_export(widget)

        header = [
            line for line in target.read_text(encoding="utf-8").splitlines() if line[0] == "#"
        ]
        assert header[0] == "# MuFinder NEB reaction profile export"
        assert header[1] == "# Project: GdRu2Si2"
        assert header[2] == "# Source jobs: barrier_site1_site2_neb (id 1234)"
        assert header[3].startswith("# Exported: ")
        assert header[4] == "# Path: 8g · site 1 → 16m · site 2"
        assert "image 1, the initial endpoint" in header[5]
        assert header[6] == "# Columns: image distance_A E_minus_E0_meV E_eV"
        assert header[7] == "# Units: - Å meV eV"
        assert len(header) == 8
        widget.close()

    def test_export_profile_cancelled_writes_nothing(
        self, qapp, monkeypatch, tmp_path: Path
    ) -> None:
        widget = _band_widget(qapp, _sample_preview_rows())
        dialog = _SaveDialog(monkeypatch, None)

        _click_export(widget)

        assert len(dialog.asked) == 1
        assert dialog.information == dialog.warning == []
        assert list(tmp_path.iterdir()) == []
        widget.close()

    def test_export_profile_into_a_missing_folder_creates_it_and_saves(
        self, qapp, monkeypatch, tmp_path: Path
    ) -> None:
        widget = _band_widget(qapp, _sample_preview_rows())
        target = tmp_path / "new" / "deeper" / "profile.dat"
        dialog = _SaveDialog(monkeypatch, target, "DAT files (*.dat)")

        _click_export(widget)

        assert dialog.warning == []
        assert dialog.information == [("Export complete", f"Saved to:\n{target}")]
        assert target.is_file()
        widget.close()

    def test_export_profile_reports_a_failed_write_in_plain_words(
        self, qapp, monkeypatch, tmp_path: Path
    ) -> None:
        widget = _band_widget(qapp, _sample_preview_rows())
        blocker = tmp_path / "not_a_folder"
        blocker.write_text("", encoding="utf-8")
        target = blocker / "profile.dat"
        dialog = _SaveDialog(monkeypatch, target, "DAT files (*.dat)")

        _click_export(widget)

        assert dialog.information == []
        assert dialog.warning == [
            ("Export failed", f"Could not save 'profile.dat': {blocker} is a file, not a folder.")
        ]
        widget.close()

    def test_export_profile_of_a_band_with_an_image_without_energy_writes_what_the_plot_shows(
        self, qapp, monkeypatch, tmp_path: Path
    ) -> None:
        """An image whose energy did not converge (NaN) is a gap in the curve and ``nan`` in the file."""

        rows = _sample_preview_rows()
        rows[1] = EnergyBarrierPreviewImageRow("Image 2", "0.500 Å", "–", 0.5, float("nan"))
        widget = _band_widget(qapp, rows)
        target = tmp_path / "profile.dat"
        _SaveDialog(monkeypatch, target, "DAT files (*.dat)")

        _click_export(widget)

        data = np.loadtxt(target)
        curve = widget._profile_plot._axes.lines[0]
        assert data[:, 0].tolist() == [1, 2, 3]
        assert np.array_equal(
            data[:, 2], np.asarray(curve.get_ydata(), dtype=float), equal_nan=True
        )
        assert np.isnan(data[1, 2]) and np.isnan(data[1, 3])
        assert np.isfinite(data[[0, 2], 2]).all()
        widget.close()

    def test_export_profile_names_the_path_as_the_page_does_when_exporting(
        self, qapp, monkeypatch, tmp_path: Path
    ) -> None:
        names = ["8g · site 1 → 16m · site 2"]
        widget = EnergyBarriersWidget()
        _show_finished_hop(widget)
        widget.set_neb_preview(
            image_rows=_sample_preview_rows(),
            structures=[_sample_structure()] * 3,
            path_name=lambda: names[-1],
        )
        widget.show()
        target = tmp_path / "profile.dat"
        dialog = _SaveDialog(monkeypatch, target, "DAT files (*.dat)")
        # The page renames the path after the band was shown (another site scope, a regrouping).
        names.append("16m · site 2 → 16m · site 2 along c")

        _click_export(widget)

        assert dialog.asked[0][1] == "16m_site_2_16m_site_2_along_c_profile.dat"
        assert "# Path: 16m · site 2 → 16m · site 2 along c" in target.read_text(encoding="utf-8")
        widget.close()

    def test_add_hops_dialog_endpoint_pickers_follow_the_project(self, qapp) -> None:
        widget = EnergyBarriersWidget()
        changes: list[str] = []
        widget.change_reactant_requested.connect(lambda: changes.append("reactant"))
        widget.change_product_requested.connect(lambda: changes.append("product"))

        widget.set_endpoints(
            reactant=None,
            product=None,
            has_project=False,
            has_eligible_endpoints=False,
        )
        assert not widget._add_hops_button.isEnabled()

        widget.set_endpoints(
            reactant=EnergyBarrierEndpointRow("s1", "4c · site 1"),
            product=EnergyBarrierEndpointRow("s2", "8g · site 2"),
            has_project=True,
            has_eligible_endpoints=True,
        )
        assert widget._add_hops_button.isEnabled()
        widget.open_add_hops_dialog()
        dialog = widget.add_hops_dialog()
        assert dialog._change_reactant_button.isEnabled()
        assert dialog._change_product_button.isEnabled()
        assert dialog._add_button.isEnabled()
        dialog._change_reactant_button.click()
        dialog._change_product_button.click()
        assert changes == ["reactant", "product"]

        # The project closes under the open dialog: nothing can be picked or added.
        widget.set_endpoints(
            reactant=None, product=None, has_project=False, has_eligible_endpoints=False
        )
        assert not dialog._change_reactant_button.isEnabled()
        assert not dialog._add_button.isEnabled()
        assert dialog._reactant_label.text() == "No relaxed stopping sites yet"
        dialog.reject()
        widget.close()

    def test_energy_barriers_select_rows_for_keys_selects_the_hop(self, qapp) -> None:
        widget = EnergyBarriersWidget()
        widget.set_sources([_path_row("path-a"), _path_row("path-b")])

        assert widget.select_rows_for_keys(["path-b"]) is True
        assert widget.selected_source_keys() == ["path-b"]
        assert widget.current_hop_key() == "path-b"
        widget.close()

    def test_energy_barriers_direct_result_row_keeps_configure_unlocked_and_shows_zpe(
        self, qapp
    ) -> None:
        widget = EnergyBarriersWidget()
        widget.set_sources(
            [
                EnergyBarrierSourceRow(
                    key="path-linked",
                    hop="A → B",
                    path_length="1.5 Å",
                    status="ready",
                    saddle_seed="TS 1 (relaxed)",
                    barrier_forward="+120 meV",
                    barrier_forward_zpe="−18 meV*",
                    barrier_reverse="+90 meV",
                    method="direct",
                    tooltip="Reverse + ΔZPE: −48 meV*\n* Mixed phonon scope.",
                    configured=False,
                )
            ]
        )
        table = widget._sources_table
        assert _path_table_cells(widget, 0) == [
            "A → B · 1.5 Å",
            "ready",
            "+120 meV",
            "−18 meV*",
            "+90 meV",
            "direct",
        ]
        # The numbers are right-aligned so their signs and units line up.
        for column in (2, 3, 4):
            assert shown_alignment(table, 0, column) == Qt.AlignmentFlag.AlignRight
        assert "Reverse + ΔZPE: −48 meV*" in table.item(0, 0).toolTip()
        assert "* Mixed phonon scope." in table.item(0, 0).toolTip()

        configured: list[list[str]] = []
        widget.configure_result_requested.connect(configured.append)
        configure_button = table.cellWidget(0, 6)
        assert configure_button.text() == "Configure…"
        assert configure_button.isEnabled()
        configure_button.click()
        assert configured == [["path-linked"]]
        assert widget._submit_neb_local_button.isEnabled()
        widget.close()

    def test_energy_barriers_row_menu_offers_choose_saddle_and_save_peak_and_stale_rows_stay(
        self, qapp, monkeypatch
    ) -> None:
        widget = EnergyBarriersWidget()
        widget.set_sources(
            [
                _completed_row("path-peak", can_promote_peak=True),
                _path_row("path-running", status="running"),
                _path_row("path-stale", stale=True, stale_reason="Endpoint reclassified."),
                _path_row(
                    "path-stale-saddle",
                    status="stale saddle",
                    saddle_seed="TS 2 (reclassified)",
                    saddle_stale=True,
                    tooltip="Linked saddle was reclassified.",
                ),
            ]
        )
        chosen: list[list[str]] = []
        promoted: list[str] = []
        widget.choose_saddle_requested.connect(chosen.append)
        widget.save_peak_requested.connect(promoted.append)
        install_fake_menu(monkeypatch)

        table = widget._sources_table
        assert not table.cellWidget(2, 6).isEnabled()
        assert "Endpoint reclassified." in table.item(2, 0).toolTip()
        assert "Linked saddle was reclassified." in table.item(3, 0).toolTip()
        warning = current_palette().warning.lower()
        assert table.item(2, 1).foreground().color().name() == warning
        assert table.item(3, 1).foreground().color().name() == warning

        table.selectRow(0)
        menu = open_row_menu(table, row=0)
        trigger(menu, "Choose saddle / seed…")
        trigger(menu, "Save peak as transition state")
        assert chosen == [["path-peak"]]
        assert promoted == ["path-peak"]

        table.selectRow(1)
        menu = open_row_menu(table, row=1)
        assert not _menu_action(menu, "Choose saddle / seed…").enabled
        assert not _menu_action(menu, "Save peak as transition state").enabled

        table.selectRow(2)
        assert not widget._batch_configure_button.isEnabled()
        assert not widget._submit_neb_local_button.isEnabled()
        menu = open_row_menu(table, row=2)
        assert not _menu_action(menu, "Choose saddle / seed…").enabled

        table.selectRow(3)
        menu = open_row_menu(table, row=3)
        assert _menu_action(menu, "Choose saddle / seed…").enabled
        assert not widget._submit_neb_local_button.isEnabled()
        widget.close()

    def test_energy_barriers_backspace_in_max_length_does_not_remove_hops(
        self, qapp, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            energy_barriers_widget_module, "confirm_removal_with_jobs", lambda *_a, **_k: True
        )
        widget = EnergyBarriersWidget()
        _endpoints(widget)
        widget.set_sources([_path_row("path-a"), _path_row("path-b")])
        removed = _remove_through_controller(widget)
        open_and_take_focus(widget)
        widget._sources_table.selectRow(0)
        widget.open_add_hops_dialog()
        dialog = widget.add_hops_dialog()
        field = dialog._max_length_input
        field.setText("2.5")
        field.setFocus()
        qapp.processEvents()

        QTest.keyClick(field, Qt.Key.Key_Backspace)

        assert removed == []
        assert field.text() == "2."
        assert widget._sources_table.rowCount() == 2
        dialog.reject()
        widget.close()

    @pytest.mark.parametrize("theme_mode", [THEME_LIGHT, THEME_DARK])
    def test_energy_barriers_page_fits_1160x776_cleanly(
        self, qapp, restore_app_theme, theme_mode: str
    ) -> None:
        from PySide6.QtWidgets import QPushButton
        from tests.support.accessible_names import buddy_addresses, unnamed_controls

        apply_theme(qapp, theme_mode)
        widget = EnergyBarriersWidget()
        _endpoints(widget)
        widget.set_path_symmetry_note("Hops use the crystal symmetry.")
        widget.set_sources(
            [
                _path_row("path-1", saddle_seed="TS 1 (relaxed)", method="direct"),
                _completed_row("path-2", barrier_forward_zpe="+430 meV", can_promote_peak=True),
            ]
        )
        widget.resize(1160, 776)
        widget.show()
        widget._sources_table.selectRow(1)
        widget.set_hop_card(_card_model("path-2", configure=True, save_peak=True))
        widget.set_neb_preview(
            image_rows=_sample_preview_rows(),
            structures=[_sample_structure(), _sample_structure(), _sample_structure()],
        )
        qapp.processEvents()

        try:
            assert unnamed_controls(widget, buddy_addresses(widget)) == []
            rect = widget.rect()
            for button in widget.findChildren(QPushButton):
                if not button.isVisible() or widget._card_scroll.isAncestorOf(button):
                    continue
                tl = button.mapTo(widget, button.rect().topLeft())
                br = button.mapTo(widget, button.rect().bottomRight())
                assert tl.x() >= rect.left() and br.x() <= rect.right() + 1
                assert tl.y() >= rect.top() and br.y() <= rect.bottom() + 1
        finally:
            widget.close()

    def test_energy_barriers_controller_async_ts_discovery_populates_selected_hop(
        self, qapp, tmp_path: Path, monkeypatch
    ) -> None:
        """Interactive Qt views discover only the selected hop off-thread and settle via wait_for_ts_discovery."""

        from tests.app.workflow_controllers.test_energy_barriers import (
            _neb_controller,
            _seed_energy_barriers_document,
        )
        from mufinder.services.project_service import ProjectService

        import mufinder.app.workflow_controllers.energy_barriers as controller_module

        discoveries: list[object] = []
        real_discover = controller_module.discover_transition_state_candidates

        def _counting(**kwargs):
            discoveries.append(kwargs)
            return real_discover(**kwargs)

        monkeypatch.setattr(controller_module, "discover_transition_state_candidates", _counting)
        service = ProjectService()
        document, _definition, _source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        widget = EnergyBarriersWidget()
        controller = _neb_controller(service, document, output_root, view_getter=lambda: widget)
        controller.bind_view(widget)
        try:
            # With the Choose transition state dialog closed, no discovery runs.
            controller.refresh_view()
            assert widget.transition_state_explorer._candidates_table.rowCount() == 0

            # Opening it dispatches off-thread discovery for the hop it shows.
            widget.open_choose_dialog()
            assert controller.wait_for_ts_discovery(timeout_ms=30_000) is True
            qapp.processEvents()
            assert widget.transition_state_explorer._candidates_table.rowCount() >= 1
            explorer = widget.transition_state_explorer
            rows = explorer._candidates_table.rowCount()
            hop_line = explorer._hop_symmetry_label.text()
            assert len(discoveries) == 1

            # Reopening the hop answers from the cache: no new discovery, the same list
            # and the same hop line.
            widget.choose_dialog.close()
            qapp.processEvents()
            widget.open_choose_dialog()
            assert controller.wait_for_ts_discovery(timeout_ms=30_000) is True
            qapp.processEvents()
            assert len(discoveries) == 1
            assert explorer._candidates_table.rowCount() == rows
            assert explorer._hop_symmetry_label.text() == hop_line
        finally:
            widget.close()
            widget.deleteLater()
            qapp.processEvents()


class TestEnergyBarriersWidgetDiscoveryAndChooser:
    def test_closing_the_chooser_drops_discovery_it_asked_for(
        self, qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import threading

        import mufinder.app.workflow_controllers.energy_barriers as eb_mod
        from mufinder.services.project_service import ProjectService
        from tests.app.workflow_controllers.test_energy_barriers import (
            _neb_controller,
            _seed_energy_barriers_document,
        )

        release = threading.Event()
        started = threading.Event()
        real_enumerate = eb_mod.discover_transition_state_candidates

        def _slow_enumerate(**kwargs):
            started.set()
            release.wait(timeout=30)
            return real_enumerate(**kwargs)

        monkeypatch.setattr(eb_mod, "discover_transition_state_candidates", _slow_enumerate)
        service = ProjectService()
        document, _definition, _source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        widget = EnergyBarriersWidget()
        controller = _neb_controller(service, document, output_root, view_getter=lambda: widget)
        controller.bind_view(widget)
        explorer = widget.transition_state_explorer
        try:
            controller.refresh_view()
            widget.open_choose_dialog()
            assert started.wait(timeout=30)

            # Closed while the search runs: its answer is not shown in the hidden window.
            widget.choose_dialog.close()
            release.set()
            assert controller.wait_for_ts_discovery(timeout_ms=30_000) is True
            qapp.processEvents()
            assert explorer._candidates_table.rowCount() == 0

            # Opening the window again shows the hop's loci.
            widget.open_choose_dialog()
            assert controller.wait_for_ts_discovery(timeout_ms=30_000) is True
            qapp.processEvents()
            assert explorer._candidates_table.rowCount() >= 1
        finally:
            release.set()
            widget.choose_dialog.close()
            widget.close()
            widget.deleteLater()
            qapp.processEvents()

    def test_add_hops_closes_when_its_site_picker_goes_to_another_page(
        self, qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from mufinder.app import muon_sites_dialog
        from mufinder.services.project_service import ProjectService
        from tests.app.workflow_controllers.test_energy_barriers import (
            _neb_controller,
            _seed_energy_barriers_document,
            _stub_energy_barriers_deps,
        )

        service = ProjectService()
        document, _definition, _source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        widget = EnergyBarriersWidget()
        shown: list[str] = []
        controller = _neb_controller(
            service,
            document,
            output_root,
            view_getter=lambda: widget,
            deps=_stub_energy_barriers_deps(show_page=lambda route: shown.append(route) or True),
        )
        controller.bind_view(widget)
        monkeypatch.setattr(
            muon_sites_dialog,
            "choose_sites",
            lambda *_args, **_kwargs: muon_sites_dialog.SiteChoice(requested_route="muon_sites"),
        )
        try:
            controller.refresh_view()
            widget.open_add_hops_dialog()
            dialog = widget.add_hops_dialog()
            assert dialog is not None

            # The catalogue's empty state sends the user to Muon Sites: Add hops must not
            # stay over that page.
            dialog._change_reactant_button.click()
            qapp.processEvents()

            assert shown == ["muon_sites"]
            assert widget.add_hops_dialog() is None
        finally:
            widget.close()
            widget.deleteLater()
            qapp.processEvents()

    def test_failed_discovery_waits_for_retry_through_refreshes(
        self, qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import mufinder.app.workflow_controllers.energy_barriers as eb_mod
        from mufinder.services.project_service import ProjectService
        from tests.app.workflow_controllers.test_energy_barriers import (
            _neb_controller,
            _seed_energy_barriers_document,
        )

        attempts: list[int] = []

        def _flaky_enumerate(**_kwargs):
            attempts.append(1)
            if len(attempts) == 1:
                raise ValueError("The hop's endpoints coincide.")
            return ()

        monkeypatch.setattr(
            eb_mod, "discover_transition_state_candidates", _as_discovery(_flaky_enumerate)
        )
        service = ProjectService()
        document, _definition, _source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        widget = EnergyBarriersWidget()
        controller = _neb_controller(service, document, output_root, view_getter=lambda: widget)
        controller.bind_view(widget)
        explorer = widget.transition_state_explorer
        try:
            controller.refresh_view()
            widget.open_choose_dialog()
            assert controller.wait_for_ts_discovery(timeout_ms=30_000) is True
            qapp.processEvents()
            assert attempts == [1]
            assert explorer._retry_discovery_button.isVisibleTo(explorer)

            # A refresh that changes nothing the hop's loci depend on does not try again.
            controller.refresh_view()
            assert controller.wait_for_ts_discovery(timeout_ms=30_000) is True
            qapp.processEvents()
            assert attempts == [1]
            assert explorer._retry_discovery_button.isVisibleTo(explorer)

            explorer._retry_discovery_button.click()
            assert controller.wait_for_ts_discovery(timeout_ms=30_000) is True
            qapp.processEvents()
            assert attempts == [1, 1]
            assert not explorer._retry_discovery_button.isVisibleTo(explorer)
        finally:
            widget.choose_dialog.close()
            widget.close()
            widget.deleteLater()
            qapp.processEvents()

    def test_hop_list_change_while_ts_discovery_in_flight_drains_and_runs_new_hop(
        self, qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Changing the hop list while discovery is in flight keeps polling until the new hop runs."""

        import threading
        import time

        import mufinder.app.workflow_controllers.energy_barriers as eb_mod
        from mufinder.services.project_service import ProjectService
        from mufinder.services.source_candidates import ENERGY_BARRIERS_FORM_STATE_KEY
        from tests.app.workflow_controllers.test_energy_barriers import (
            _neb_controller,
            _seed_energy_barriers_document,
        )

        service = ProjectService()
        document, definition, source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )

        first_started = threading.Event()
        release_first = threading.Event()
        seen_ends: list[tuple[float, float, float]] = []
        import numpy as np
        from mufinder.science.energy_barriers import TransitionStateCandidate
        from mufinder.science.wyckoff_analysis import SymmetryLocus

        def _fast_candidate(start_frac, end_frac) -> TransitionStateCandidate:
            mid = tuple(
                0.5 * (float(a) + float(b)) for a, b in zip(start_frac, end_frac, strict=True)
            )
            cart = tuple(5.0 * v for v in mid)
            locus = SymmetryLocus(
                dimension=0,
                fractional_position=mid,
                cartesian_position_ang=cart,
                distance_ang=0.0,
                basis_cartesian=np.zeros((0, 3), dtype=float),
                constraint_normals_cartesian=np.eye(3, dtype=float),
                operation_count=1,
            )
            return TransitionStateCandidate(
                start_fractional=start_frac,
                end_fractional=end_frac,
                fractional_position=mid,
                unwrapped_fractional_position=mid,
                cartesian_position_ang=cart,
                locus=locus,
                locus_dimension=0,
                symmetry_constraint_count=3,
                stabilizer_order=1,
                exchanges_endpoints=True,
                wyckoff_label="2a",
                site_symmetry_symbol="m-3m",
                clearance_ang=1.5,
                path_length_ang=2.5,
                reaction_coordinate=0.5,
                lateral_offset_ang=0.0,
                source="symmetry_locus",
            )

        def _blocking_enumerate(**kwargs):
            start_frac = tuple(float(v) for v in kwargs["start_fractional"])
            end_frac = tuple(float(v) for v in kwargs["end_fractional"])
            seen_ends.append(end_frac)
            if len(seen_ends) == 1:
                first_started.set()
                release_first.wait(timeout=5.0)
            return (_fast_candidate(start_frac, end_frac),)

        monkeypatch.setattr(
            eb_mod, "discover_transition_state_candidates", _as_discovery(_blocking_enumerate)
        )

        widget = EnergyBarriersWidget()
        controller = _neb_controller(service, document, output_root, view_getter=lambda: widget)
        controller.bind_view(widget)
        try:
            controller.refresh_view()
            widget.open_choose_dialog()
            assert first_started.wait(timeout=5.0) is True

            # Change the hop list while the first worker is still blocked in flight.
            updated_source = {
                **source,
                "key": "source-key-updated",
                "path_start_fractional": [0.25, 0.25, 0.25],
                "path_end_fractional": [0.25, 0.75, 0.25],
            }
            document.ui_state[ENERGY_BARRIERS_FORM_STATE_KEY]["generated_sources"] = [
                updated_source
            ]
            definition.parameters["configuration"]["sources"] = [updated_source]
            controller.refresh_view()

            # Timer must stay active so the invalidated worker drains and dispatches the new hop.
            assert controller._ts_discovery_timer is not None
            assert controller._ts_discovery_timer.isActive() is True

            release_first.set()
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                qapp.processEvents()
                if (
                    not controller._ts_discovery_in_flight
                    and controller._ts_discovery_pending is None
                    and len(seen_ends) >= 2
                    and widget.transition_state_explorer._candidates_table.rowCount() >= 1
                ):
                    break
                time.sleep(0.01)

            assert len(seen_ends) == 2
            assert seen_ends[1] == pytest.approx((0.25, 0.75, 0.25))
            assert widget.transition_state_explorer.selected_hop_key() == "source-key-updated"
            assert widget.transition_state_explorer._candidates_table.rowCount() >= 1
        finally:
            release_first.set()
            controller.wait_for_ts_discovery(timeout_ms=5_000)
            widget.close()
            widget.deleteLater()
            qapp.processEvents()

    def test_cached_hop_refresh_and_tab_switch_preserve_edited_locus(
        self, qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Refreshing, or closing and reopening Choose transition state, keeps the edited locus."""

        import numpy as np

        import mufinder.app.workflow_controllers.energy_barriers as eb_mod
        from mufinder.science.energy_barriers import TransitionStateCandidate
        from mufinder.science.wyckoff_analysis import SymmetryLocus
        from mufinder.services.project_service import ProjectService
        from tests.app.workflow_controllers.test_energy_barriers import (
            _neb_controller,
            _seed_energy_barriers_document,
        )

        def _fast_candidates(**kwargs) -> tuple[TransitionStateCandidate, ...]:
            start_frac = tuple(float(v) for v in kwargs["start_fractional"])
            end_frac = tuple(float(v) for v in kwargs["end_fractional"])
            mid = tuple(0.5 * (a + b) for a, b in zip(start_frac, end_frac, strict=True))
            cart = tuple(5.0 * v for v in mid)
            fixed_locus = SymmetryLocus(
                dimension=0,
                fractional_position=mid,
                cartesian_position_ang=cart,
                distance_ang=0.0,
                basis_cartesian=np.zeros((0, 3), dtype=float),
                constraint_normals_cartesian=np.eye(3, dtype=float),
                operation_count=1,
            )
            line_locus = SymmetryLocus(
                dimension=1,
                fractional_position=mid,
                cartesian_position_ang=cart,
                distance_ang=0.0,
                basis_cartesian=np.array([[0.0, 0.0, 1.0]], dtype=float),
                constraint_normals_cartesian=np.array(
                    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=float
                ),
                operation_count=2,
            )
            return (
                TransitionStateCandidate(
                    start_fractional=start_frac,
                    end_fractional=end_frac,
                    fractional_position=mid,
                    unwrapped_fractional_position=mid,
                    cartesian_position_ang=cart,
                    locus=fixed_locus,
                    locus_dimension=0,
                    symmetry_constraint_count=3,
                    stabilizer_order=1,
                    exchanges_endpoints=True,
                    wyckoff_label="2a",
                    site_symmetry_symbol="m-3m",
                    clearance_ang=1.5,
                    path_length_ang=2.5,
                    reaction_coordinate=0.5,
                    lateral_offset_ang=0.0,
                    source="symmetry_locus",
                ),
                TransitionStateCandidate(
                    start_fractional=start_frac,
                    end_fractional=end_frac,
                    fractional_position=mid,
                    unwrapped_fractional_position=mid,
                    cartesian_position_ang=cart,
                    locus=line_locus,
                    locus_dimension=1,
                    symmetry_constraint_count=2,
                    stabilizer_order=2,
                    exchanges_endpoints=True,
                    wyckoff_label="4e",
                    site_symmetry_symbol="4mm",
                    clearance_ang=1.4,
                    path_length_ang=2.5,
                    reaction_coordinate=0.5,
                    lateral_offset_ang=0.0,
                    source="symmetry_locus",
                ),
            )

        monkeypatch.setattr(
            eb_mod, "discover_transition_state_candidates", _as_discovery(_fast_candidates)
        )

        service = ProjectService()
        document, _definition, _source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        widget = EnergyBarriersWidget()
        controller = _neb_controller(service, document, output_root, view_getter=lambda: widget)
        controller.bind_view(widget)
        try:
            controller.refresh_view()
            widget.open_choose_dialog()
            assert controller.wait_for_ts_discovery(timeout_ms=10_000) is True
            qapp.processEvents()

            explorer = widget.transition_state_explorer
            movable_index = next(
                idx for idx, cand in enumerate(explorer._candidates) if cand.locus_dimension >= 1
            )
            explorer._candidates_table.selectRow(movable_index)
            qapp.processEvents()
            initial_state = explorer.active_candidate_state()
            assert initial_state is not None

            # Edit the locus coordinate away from its initial value.
            if explorer._candidates[movable_index].locus_dimension in (1, 2):
                explorer._u_slider.setValue(explorer._u_slider.value() + 25)
            else:
                explorer._frac_edits[0].setValue(initial_state.fractional_position[0] + 0.05)
            qapp.processEvents()
            edited_state = explorer.active_candidate_state()
            assert edited_state is not None
            assert edited_state.fractional_position != initial_state.fractional_position

            # Refreshing with the dialog open preserves both row selection and edited coordinates.
            controller.refresh_view()
            qapp.processEvents()
            after_refresh = explorer.active_candidate_state()
            assert after_refresh is not None
            assert explorer._active_candidate_index == movable_index
            assert after_refresh.fractional_position == pytest.approx(
                edited_state.fractional_position
            )

            # Closing the dialog and opening it again also preserves the edits.
            widget.choose_dialog.close()
            qapp.processEvents()
            widget.open_choose_dialog(explorer.selected_hop_key())
            qapp.processEvents()
            after_tab_roundtrip = explorer.active_candidate_state()
            assert after_tab_roundtrip is not None
            assert explorer._active_candidate_index == movable_index
            assert after_tab_roundtrip.fractional_position == pytest.approx(
                edited_state.fractional_position
            )
        finally:
            widget.close()
            widget.deleteLater()
            qapp.processEvents()

    def test_uep_field_loading_is_deferred_off_ui_thread_until_explorer_discovers_hop(
        self, qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """refresh_view must not parse UEP density on the UI thread; worker loads and caches it."""

        import threading

        import mufinder.app.workflow_controllers.energy_barriers as eb_mod
        from mufinder.domain.enums import JobStatus, WorkflowStage
        from mufinder.domain.models import CalculationDefinition
        from mufinder.domain.workflows import UEP_SOURCE_CALC_TYPE
        from mufinder.services.project_service import ProjectService
        from mufinder.services.source_candidates import ENERGY_BARRIERS_FORM_STATE_KEY
        from tests.app.workflow_controllers.test_energy_barriers import (
            _neb_controller,
            _seed_energy_barriers_document,
        )

        service = ProjectService()
        document, _definition, source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        host_id = document.project.host_structure_id

        uep_dir = tmp_path / "uep_deferred"
        uep_dir.mkdir()
        (uep_dir / "uep.den_fmt").write_text("dummy", encoding="utf-8")
        (uep_dir / "uep.castep").write_text("dummy", encoding="utf-8")
        uep_job = service.add_job(
            document,
            label="uep",
            workflow_stage=WorkflowStage.UEP,
            calc_type=UEP_SOURCE_CALC_TYPE,
        )
        uep_job.status = JobStatus.COMPLETED
        uep_def = CalculationDefinition(
            workflow_stage=WorkflowStage.UEP,
            calc_type="castep_uep_source_set",
            input_structure_ids=[host_id],
            parameters={"job_ids_by_label": {"uep": str(uep_job.id)}},
        )
        document.calculations[uep_def.id] = uep_def

        load_calls: list[tuple[int, Path]] = []
        # A loaded field in the host's cell, the cell the hop is in.
        sentinel_field = SimpleNamespace(
            lattice_vectors=document.structures[host_id].lattice_vectors
        )
        seen_fields: list[object] = []

        def _spy_load_uep_source(*, den_fmt_path, **_kwargs):
            load_calls.append((threading.get_ident(), Path(den_fmt_path)))
            return object()

        def _spy_uep_field(_source):
            return sentinel_field

        def _spy_enumerate(**kwargs):
            seen_fields.append(kwargs.get("uep_field"))
            return ()

        monkeypatch.setattr(eb_mod, "load_uep_source", _spy_load_uep_source)
        monkeypatch.setattr(eb_mod, "UepField", _spy_uep_field)
        monkeypatch.setattr(
            eb_mod, "discover_transition_state_candidates", _as_discovery(_spy_enumerate)
        )

        ui_thread_id = threading.get_ident()
        widget = EnergyBarriersWidget()
        controller = _neb_controller(
            service,
            document,
            output_root,
            view_getter=lambda: widget,
            job_output_directory=lambda job: (
                uep_dir if job.id == uep_job.id else output_root / job.label
            ),
        )
        controller.bind_view(widget)
        try:
            # 1. With Choose transition state closed: zero UEP file parsing during refresh_view.
            controller.refresh_view()
            assert load_calls == []

            # 2. With the dialog open and zero hops: still zero UEP file parsing.
            saved_sources = list(
                document.ui_state[ENERGY_BARRIERS_FORM_STATE_KEY]["generated_sources"]
            )
            document.ui_state[ENERGY_BARRIERS_FORM_STATE_KEY]["generated_sources"] = []
            controller.refresh_view()
            widget.open_choose_dialog()
            controller.refresh_view()
            assert load_calls == []

            # 3. Restore a hop with the dialog open: UEP loads off the UI thread in the worker.
            document.ui_state[ENERGY_BARRIERS_FORM_STATE_KEY]["generated_sources"] = saved_sources
            controller.refresh_view()
            assert controller.wait_for_ts_discovery(timeout_ms=10_000) is True
            qapp.processEvents()
            assert len(load_calls) == 1
            assert load_calls[0][0] != ui_thread_id
            assert seen_fields == [sentinel_field]
            assert widget.transition_state_explorer._uep_field is sentinel_field

            # 4. Subsequent refreshes hit the UEP cache (no second disk parse).
            controller.refresh_view()
            assert len(load_calls) == 1
        finally:
            widget.close()
            widget.deleteLater()
            qapp.processEvents()

    @pytest.mark.parametrize("closed_by", ["muonium", "unregistered cell", "supercell source"])
    def test_uep_is_not_loaded_or_offered_for_a_hop_it_does_not_apply_to(
        self, qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, closed_by: str
    ) -> None:
        """A muonium hop, or a UEP run on a cell the hop's supercell is not built from, gets
        no UEP: none is loaded, discovery is run without it and the explorer shows none."""

        import mufinder.app.workflow_controllers.energy_barriers as eb_mod
        from mufinder.domain.enums import JobStatus, WorkflowStage
        from mufinder.domain.models import CalculationDefinition, Structure
        from mufinder.domain.workflows import UEP_SOURCE_CALC_TYPE
        from mufinder.services.project_service import ProjectService
        from tests.app.workflow_controllers.test_energy_barriers import (
            _neb_controller,
            _seed_energy_barriers_document,
        )
        from tests.support.energy_barriers import muonium_hops

        service = ProjectService()
        document, definition, source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        host_id = document.project.host_structure_id
        uep_structure_id = host_id
        uep_dir = tmp_path / "uep_closed"
        uep_dir.mkdir()
        if closed_by == "muonium":
            muonium_hops(document, definition)
        elif closed_by == "supercell source":
            # The UEP row ran on a 2×1×1 supercell of the host; the hop is in one host cell.
            (uep_dir / "uep.cell").write_text(
                "%BLOCK LATTICE_CART\n10.0 0.0 0.0\n0.0 5.0 0.0\n0.0 0.0 5.0\n%ENDBLOCK LATTICE_CART\n"
                "%BLOCK POSITIONS_FRAC\nSi 0.0 0.0 0.0\nSi 0.5 0.0 0.0\n%ENDBLOCK POSITIONS_FRAC\n",
                encoding="utf-8",
            )
        else:
            host = document.structures[host_id]
            stretched = Structure(
                label="host stretched",
                origin="pristine_relaxation",
                lattice_vectors=[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 6.5]],
                species=list(host.species),
                fractional_positions=[list(p) for p in host.fractional_positions],
                parent_structure_id=host_id,
            )
            document.structures[stretched.id] = stretched
            uep_structure_id = stretched.id

        (uep_dir / "uep.den_fmt").write_text("dummy", encoding="utf-8")
        (uep_dir / "uep.castep").write_text("dummy", encoding="utf-8")
        uep_job = service.add_job(
            document, label="uep", workflow_stage=WorkflowStage.UEP, calc_type=UEP_SOURCE_CALC_TYPE
        )
        uep_job.status = JobStatus.COMPLETED
        uep_def = CalculationDefinition(
            workflow_stage=WorkflowStage.UEP,
            calc_type="castep_uep_source_set",
            input_structure_ids=[uep_structure_id],
            parameters={"job_ids_by_label": {"uep": str(uep_job.id)}},
        )
        document.calculations[uep_def.id] = uep_def

        load_calls: list[Path] = []
        seen_fields: list[object] = []

        def _spy_load_uep_source(*, den_fmt_path, **_kwargs):
            load_calls.append(Path(den_fmt_path))
            return object()

        def _spy_enumerate(**kwargs):
            seen_fields.append(kwargs.get("uep_field"))
            return ()

        monkeypatch.setattr(eb_mod, "load_uep_source", _spy_load_uep_source)
        monkeypatch.setattr(eb_mod, "UepField", lambda _source: object())
        monkeypatch.setattr(
            eb_mod, "discover_transition_state_candidates", _as_discovery(_spy_enumerate)
        )

        widget = EnergyBarriersWidget()
        controller = _neb_controller(
            service,
            document,
            output_root,
            view_getter=lambda: widget,
            job_output_directory=lambda job: (
                uep_dir if job.id == uep_job.id else output_root / job.label
            ),
        )
        controller.bind_view(widget)
        try:
            controller.refresh_view()
            widget.open_choose_dialog()
            controller.refresh_view()
            assert controller.wait_for_ts_discovery(timeout_ms=10_000) is True
            qapp.processEvents()
            explorer = widget.transition_state_explorer
            expected = (
                eb_mod.UEP_MUONIUM_REASON
                if closed_by == "muonium"
                else eb_mod.UEP_UNREGISTERED_REASON
            )
            assert load_calls == []
            assert seen_fields == [None]
            assert explorer._uep_field is None
            assert not explorer.is_uep_busy()
            assert explorer.profile_plot.uep_axes is None
            assert explorer._snap_uep_button.toolTip() == expected
        finally:
            widget.close()
            widget.deleteLater()
            qapp.processEvents()

    @pytest.mark.parametrize("theme_mode", [THEME_LIGHT, THEME_DARK])
    def test_energy_barriers_main_window_1160x776_keeps_the_viewer_large(
        self, qapp, restore_app_theme, tmp_path: Path, theme_mode: str
    ) -> None:
        """At 1160×776 with the Job Dashboard open the viewer stays at least 560 × 350.

        That holds with and without a finished band, with no page scrollbar, no elided
        number and no rise in the window's minimum height; the Choose transition state
        dialog shows 50 candidate loci without a horizontal scrollbar.
        """

        from mufinder.app.main_window import MainWindow
        from mufinder.app.transition_state_explorer_widget import ExplorerHopOption
        from mufinder.domain.models import Structure
        from mufinder.science.energy_barriers import enumerate_transition_state_candidates
        from mufinder.services.project_service import ProjectService

        project_dir = tmp_path / f"eb_fit_{theme_mode}"
        ProjectService().create_project(project_dir, "Energy Barriers fit")

        host = Structure(
            lattice_vectors=((4.16, 0.0, 0.0), (0.0, 4.16, 0.0), (0.0, 0.0, 9.61)),
            species=("Gd", "Gd", "Ru", "Ru", "Ru", "Ru", "Si", "Si", "Si", "Si"),
            fractional_positions=(
                (0.0, 0.0, 0.0),
                (0.5, 0.5, 0.5),
                (0.0, 0.5, 0.25),
                (0.5, 0.0, 0.25),
                (0.5, 0.0, 0.75),
                (0.0, 0.5, 0.75),
                (0.0, 0.0, 0.37),
                (0.0, 0.0, 0.63),
                (0.5, 0.5, 0.87),
                (0.5, 0.5, 0.13),
            ),
        )
        reactant = Structure(
            lattice_vectors=host.lattice_vectors,
            species=host.species + ("H:mu",),
            fractional_positions=host.fractional_positions + ((0.0, 0.0, 0.2),),
        )
        product = Structure(
            lattice_vectors=host.lattice_vectors,
            species=host.species + ("H:mu",),
            fractional_positions=host.fractional_positions + ((0.5, 0.0, 0.2),),
        )
        candidates = list(
            enumerate_transition_state_candidates(
                pristine_structure=host,
                reactant_structure=reactant,
                product_structure=product,
                start_fractional=(0.0, 0.0, 0.2),
                end_fractional=(0.5, 0.0, 0.2),
            )
        )
        while len(candidates) < 50:
            candidates.extend(candidates)
        candidates = candidates[:50]

        window = MainWindow()
        try:
            assert window.open_project(project_dir) is True
            apply_theme(qapp, theme_mode)
            window.resize(1160, 776)
            window.show()
            for _ in range(4):
                qapp.processEvents()
            minimum_height_without_the_page = window.minimumSizeHint().height()
            assert window.show_page("energy_barriers") is True
            for _ in range(4):
                qapp.processEvents()

            eb = window._energy_barriers_view
            assert eb is not None
            eb.set_sources(
                [
                    EnergyBarrierSourceRow(
                        key=f"p{index}",
                        hop="Site 1 → Site 2 along [1 0.72 -0.31] · muonium",
                        path_length="1.719 Å",
                        status=("completed", "stale endpoint", "running")[index % 3],
                        saddle_seed="Auto (IDPP)",
                        barrier_forward="+1263 meV*",
                        barrier_forward_zpe="−1048 meV*",
                        barrier_reverse="+1000 meV*",
                        method="NEB",
                        band_key=f"band-{index}",
                        stale=index % 3 == 1,
                        stale_reason="Reclassified as a transition state."
                        if index % 3 == 1
                        else "",
                        configured=True,
                    )
                    for index in range(6)
                ]
            )
            eb._sources_table.selectRow(0)
            eb.set_hop_card(_card_model("p0", configure=True, save_peak=True))
            for _ in range(4):
                qapp.processEvents()
            table = eb._sources_table
            assert table.horizontalScrollBar().maximum() == 0
            assert _rows_shown_without_scrolling(table) == 3
            for column in range(1, 6):
                needed = max(
                    table.sizeHintForColumn(column),
                    table.horizontalHeader().sectionSizeHint(column),
                )
                assert table.columnWidth(column) >= needed
            assert (
                table.item(1, eb._SOURCE_STATUS_COLUMN).foreground().color().name()
                == current_palette().warning.lower()
            )

            image_rows = [
                EnergyBarrierPreviewImageRow(
                    label=f"Image {index + 1}",
                    distance=f"{index * 0.05:.3f} Å",
                    energy=f"{index * 5} meV",
                    distance_value=index * 0.05,
                    energy_value=index * 0.005,
                )
                for index in range(42)
            ]
            states = (
                lambda: eb.set_path_preview(
                    structure=host,
                    start_cartesian=(0.0, 0.0, 1.92),
                    end_cartesian=(2.08, 0.0, 1.92),
                ),
                lambda: eb.set_neb_preview(image_rows=image_rows, structures=[host] * 42),
            )
            for show in states:
                show()
                for _ in range(4):
                    qapp.processEvents()
                viewer = eb._preview_viewer
                assert viewer.width() >= 560
                assert viewer.height() >= 350
                assert all(extent == (0, 0) for extent in _scroll_area_ranges(eb))
                assert window.minimumSizeHint().height() <= minimum_height_without_the_page

            dialog = eb.choose_dialog
            eb.open_choose_dialog()
            eb.transition_state_explorer.set_hops(
                [
                    ExplorerHopOption(
                        key="hop-1",
                        label="Site 1 → Site 1 along [1 -1 0] (2.08 Å)",
                        start_fractional=(0.0, 0.0, 0.2),
                        end_fractional=(0.5, 0.0, 0.2),
                        length_ang=2.08,
                        structure=host,
                        candidates=tuple(candidates),
                    )
                ]
            )
            for _ in range(4):
                qapp.processEvents()
            cand_table = eb.transition_state_explorer._candidates_table
            assert cand_table.rowCount() == 50
            assert cand_table.horizontalScrollBar().maximum() == 0
            dialog.close()
        finally:
            window.close()
            window.deleteLater()
            qapp.processEvents()

    def test_energy_barriers_1160x776_keeps_the_viewer_large_with_a_job_listed(
        self, restore_app_theme, qapp, tmp_path: Path
    ) -> None:
        """With a job listed the Job Dashboard is open, and the viewer still keeps 350 px.

        The run buttons end the Hops row rather than taking a box of their own, so
        the open tray is the only thing that shares the height with the viewer.
        """

        from mufinder.app.main_window import MainWindow
        from mufinder.services.project_service import ProjectService
        from tests.support.dashboard import add_dashboard_job

        project_dir = tmp_path / "eb_small"
        ProjectService().create_project(project_dir, "Energy Barriers small")
        host = host_structure()
        window = MainWindow()
        try:
            assert window.open_project(project_dir) is True
            add_dashboard_job(ProjectService(), window._document, "j0", "failed")
            window._refresh_jobs_table()
            window.resize(1160, 776)
            window.show()
            for _ in range(4):
                qapp.processEvents()
            assert window.show_page("energy_barriers") is True
            eb = window._energy_barriers_view
            eb.set_sources(
                [
                    EnergyBarrierSourceRow(
                        key=f"p{index}",
                        hop=f"Site 1 → Site {index + 2}",
                        path_length="1.719 Å",
                        status="completed",
                        saddle_seed="Auto (IDPP)",
                        barrier_forward="+1263 meV",
                        barrier_forward_zpe="−1048 meV",
                        barrier_reverse="+1000 meV",
                        method="NEB",
                        band_key=f"band-{index}",
                        configured=True,
                    )
                    for index in range(6)
                ]
            )
            eb._sources_table.selectRow(0)
            eb.set_hop_card(_card_model("p0", configure=True, save_peak=True))
            eb.set_neb_preview(
                image_rows=[
                    EnergyBarrierPreviewImageRow(
                        label=f"Image {index + 1}",
                        distance=f"{index * 0.05:.3f} Å",
                        energy=f"{index * 5} meV",
                        distance_value=index * 0.05,
                        energy_value=index * 0.005,
                    )
                    for index in range(12)
                ],
                structures=[host] * 12,
            )
            for _ in range(4):
                qapp.processEvents()
            assert not window._job_tray.is_collapsed()
            assert window._job_tray.dock.height() > window._job_tray.dock.minimumSizeHint().height()
            assert eb._preview_viewer.width() >= 560
            assert eb._preview_viewer.height() >= 350

            # At the smallest window the Hops row keeps all five buttons whole on one line.
            window.resize(window.minimumSizeHint())
            for _ in range(4):
                qapp.processEvents()
            row = [
                eb._add_hops_button,
                eb._batch_configure_button,
                eb._remove_sources_button,
                eb._submit_neb_local_button,
                eb._submit_neb_cluster_button,
            ]
            assert [button.text() for button in row[3:]] == [
                RUN_SELECTED_LOCAL_TEXT,
                RUN_SELECTED_CLUSTER_TEXT,
            ]
            group = eb._sources_group.contentsRect()
            for left, right in zip(row, row[1:], strict=False):
                assert left.geometry().right() < right.geometry().left()
                assert left.geometry().top() == right.geometry().top()
            for button in row:
                assert button.isVisible()
                assert button.width() >= button.sizeHint().width()
                assert group.contains(button.geometry())
        finally:
            window.hide()
            window.close()

    def test_wait_for_ts_discovery_dispatches_pending_request_when_idle(
        self, qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An idle pending TS discovery request dispatches and completes during wait_for_ts_discovery."""

        import mufinder.app.workflow_controllers.energy_barriers as eb_mod
        from mufinder.services.project_service import ProjectService
        from tests.app.workflow_controllers.test_energy_barriers import (
            _neb_controller,
            _seed_energy_barriers_document,
        )

        calls: list[str] = []

        def _spy_enumerate(**kwargs):
            calls.append(str(kwargs["start_fractional"]))
            return ()

        monkeypatch.setattr(
            eb_mod, "discover_transition_state_candidates", _as_discovery(_spy_enumerate)
        )

        service = ProjectService()
        document, _definition, _source, output_root = _seed_energy_barriers_document(
            service, tmp_path
        )
        widget = EnergyBarriersWidget()
        controller = _neb_controller(service, document, output_root, view_getter=lambda: widget)
        controller.bind_view(widget)
        try:
            controller.refresh_view()
            spec = next(iter(controller._explorer_hop_specs.values()))
            controller._ts_discovery_generation += 1
            controller._ts_discovery_in_flight = False
            controller._ts_discovery_pending = eb_mod._TsDiscoveryRequest(
                generation=controller._ts_discovery_generation,
                spec=spec,
            )
            assert controller.wait_for_ts_discovery(timeout_ms=5_000) is True
            assert len(calls) == 1
            assert controller._ts_discovery_pending is None
            assert controller._ts_discovery_in_flight is False
        finally:
            widget.close()
            widget.deleteLater()
            qapp.processEvents()

    def test_energy_barriers_empty_card_points_to_the_add_hops_button(self, qapp) -> None:
        widget = EnergyBarriersWidget()
        _endpoints(widget)
        card = widget.hop_card

        assert card.empty_message() == (
            "No hops yet. Choose Add hops… to generate hops between two relaxed stopping sites."
        )
        # One call to action: the button below the table, which the message names.
        assert not any(b.text() == "Add hops…" for b in card.findChildren(QPushButton))
        assert widget._add_hops_button.text() == "Add hops…"
        widget._add_hops_button.click()
        assert widget.add_hops_dialog() is not None
        widget.add_hops_dialog().reject()

        # With hops but none selected, the viewer asks for a selection and the card is blank,
        # so the page says it once.
        widget.set_sources([_path_row("path-a")])
        assert card.empty_message() == ""
        assert not card._heading_row.isVisibleTo(card)
        assert widget._viewer_hint() == "Select a hop to see it, or its band once it has run."
        widget.close()

    def test_energy_barriers_card_says_a_hop_warning_once_in_the_warning_colour(self, qapp) -> None:
        from dataclasses import replace

        widget = EnergyBarriersWidget()
        widget.set_sources([_path_row("path-a")])
        widget._sources_table.selectRow(0)
        card = widget.hop_card
        widget.set_hop_card(_card_model("path-a"))
        assert card.warning_text() == ""

        reason = "This hop is not valid under spin-preserving symmetry."
        widget.set_hop_card(replace(_card_model("path-a"), warning=reason))

        assert card.warning_text() == reason
        assert reason not in card.subheading_text()
        warnings = [w for w in card.findChildren(QLabel) if w.accessibleName() == "Hop warning"]
        assert len(warnings) == 1
        assert warnings[0].objectName() == "warningText"
        widget.close()

    def test_energy_barriers_card_shows_the_hop_and_sends_its_actions(self, qapp) -> None:
        widget = EnergyBarriersWidget()
        widget.set_sources([_path_row("path-a")])
        widget._sources_table.selectRow(0)
        requested: list[tuple[str, str]] = []
        widget.card_action_requested.connect(lambda action, key: requested.append((action, key)))

        widget.set_hop_card(_card_model("path-a", configure=True, unlink=False))
        card = widget.hop_card

        assert card.heading_text() == "Hop path-a"
        assert card.subheading_text() == "1.2 Å  ·  positive muon"
        assert card.line_text("candidate") == ("Auto (no saddle linked)", "")
        assert card.line_shown("band")
        assert not card.line_shown("hessian")
        assert card.visible_action_ids() == ["choose_seed", "configure"]
        for action in ("choose_seed", "configure"):
            assert card.button(action).accessibleName()
        card.button("configure").click()
        card.button("choose_seed").click()
        assert requested == [("configure", "path-a"), ("choose_seed", "path-a")]
        widget.close()

    def test_energy_barriers_card_keeps_its_heading_above_the_scrolling_steps(self, qapp) -> None:
        card = _shown_card(qapp, _card_model("path-a"), 420)
        scroll = card.scroll_area()

        assert scroll.accessibleName() == "Hop route steps"
        assert not scroll.isAncestorOf(card._heading)
        assert not scroll.isAncestorOf(card._subheading)
        assert scroll.isAncestorOf(card._lines["band"].container)
        # Room to spare: the length and charge state share the heading's row.
        assert card._subheading.geometry().top() < card._heading.geometry().bottom()
        card.close()

        narrow = _shown_card(qapp, _card_model("path-a"), 120)
        # No room: they go under it.
        assert narrow._subheading.geometry().top() >= narrow._heading.geometry().bottom()
        narrow.close()

    def test_energy_barriers_card_puts_buttons_beside_the_status_where_they_fit(self, qapp) -> None:
        card = _shown_card(qapp, _card_model("path-a", configure=True), 640)
        seed = card._lines["seed"]
        band = card._lines["band"]

        assert card.button("choose_seed").parentWidget() is seed.inline_row
        assert card.button("configure").parentWidget() is band.inline_row
        assert seed.buttons_row.isHidden()
        # One row: the button sits level with the caption.
        button = card.button("choose_seed")
        assert button.geometry().top() <= seed.caption.geometry().center().y() - seed.inline_row.y()

        card.resize(220, 400)
        qapp.processEvents()
        # Too narrow: the buttons go on a row of their own under the line.
        assert card.button("choose_seed").parentWidget() is seed.buttons_row
        assert not seed.buttons_row.isHidden()
        assert seed.inline_row.isHidden()
        # The button still sends its action from its new row.
        requested: list[tuple[str, str]] = []
        card.action_requested.connect(lambda action, key: requested.append((action, key)))
        card.button("choose_seed").click()
        assert requested == [("choose_seed", "path-a")]
        card.close()

    def test_energy_barriers_card_keeps_run_local_and_run_on_cluster_together(self, qapp) -> None:
        card = _shown_card(
            qapp, _card_model("path-a", configure=True, run_local=True, run_cluster=True), 900
        )
        band = card._lines["band"]
        local, cluster = card.button("run_local"), card.button("run_cluster")

        def top(button) -> int:
            return button.mapTo(card, QPoint(0, 0)).y()

        assert band.inline_row.isAncestorOf(local) and band.inline_row.isAncestorOf(cluster)
        rows = set()
        # Whatever the width, the two share a row: beside the status or below, together.
        for width in range(900, 150, -4):
            card.resize(width, 400)
            qapp.processEvents()
            assert top(local) == top(cluster), width
            assert local.mapTo(card, QPoint(0, 0)).x() < cluster.mapTo(card, QPoint(0, 0)).x()
            rows.add(band.inline_row.isAncestorOf(local))
        assert rows == {True, False}
        assert band.buttons_row.isAncestorOf(local)
        card.close()

    def test_energy_barriers_card_keeps_a_link_under_the_status_when_its_line_asks(
        self, qapp
    ) -> None:
        model = _staged_relaxation_card("path-a")
        beside = _shown_card(qapp, model, 1400)
        line = beside._lines["relaxation"]
        assert not line.link_row.isAncestorOf(beside.button("show_relaxation"))
        beside.close()

        under = replace(
            model,
            lines={
                **model.lines,
                "relaxation": HopCardLine("staged, not submitted", link_under_status=True),
            },
        )
        card = _shown_card(qapp, under, 1400)
        line = card._lines["relaxation"]
        link = card.button("show_relaxation")
        assert line.link_row.isAncestorOf(link)
        assert link.mapTo(line.container, QPoint(0, 0)).y() > line.status.geometry().bottom()
        card.close()

    def test_energy_barriers_card_moves_the_relaxation_buttons_as_one(self, qapp) -> None:
        card = _shown_card(qapp, _staged_relaxation_card("path-a"), 1400)
        line = card._lines["relaxation"]
        buttons = [
            card.button(action)
            for action in (
                "configure_relaxation",
                "run_relaxation_local",
                "run_relaxation_cluster",
                "remove_relaxation",
            )
        ]
        link = card.button("show_relaxation")
        rows = set()
        links = set()
        # Whatever the width, the buttons sit all beside the status or all below it.
        for width in range(1400, 200, -20):
            card.resize(width, 400)
            qapp.processEvents()
            inline = {line.inline_row.isAncestorOf(button) for button in buttons}
            assert len(inline) == 1, width
            rows |= inline
            # The link is never among the buttons: at the right end of the status's row
            # where it fits there, else on its own row under the status, in its column.
            assert not line.inline_row.isAncestorOf(link), width
            assert not line.buttons_row.isAncestorOf(link), width
            at = link.mapTo(line.container, QPoint(0, 0))
            status = line.status.geometry()
            if line.link_row.isAncestorOf(link):
                links.add("under")
                assert at.y() > status.bottom(), width
                assert at.x() == status.left(), width
            else:
                links.add("beside")
                assert at.y() <= status.bottom() and at.x() >= status.right(), width
                for button in buttons:
                    if line.inline_row.isAncestorOf(button):
                        assert button.mapTo(line.container, QPoint(0, 0)).x() < at.x(), width
        assert rows == {True, False}
        assert links == {"beside", "under"}
        card.close()

    def test_energy_barriers_tab_follows_the_relaxation_link_as_it_moves(self, qapp) -> None:
        widget = EnergyBarriersWidget()
        widget.resize(1400, 640)
        open_and_take_focus(widget)
        widget.set_sources([_path_row("path-a")])
        widget._sources_table.selectRow(0)
        widget.set_hop_card(_staged_relaxation_card("path-a"))
        qapp.processEvents()
        card = widget.hop_card
        controls = [
            card.button(action)
            for action in (
                "configure_relaxation",
                "run_relaxation_local",
                "remove_relaxation",
                "show_relaxation",
            )
        ]

        def place(button):
            point = button.mapTo(card, QPoint(0, 0))
            return (point.y(), point.x())

        def on_screen() -> list[str]:
            return [button.text() for button in sorted(controls, key=place)]

        def in_tab_order() -> list[str]:
            # Walked from the control first on screen, so the chain need not wrap.
            first = min(controls, key=place)
            order, current = [], first
            for _ in range(300):
                if current in controls and current.text() not in order:
                    order.append(current.text())
                current = current.nextInFocusChain()
                if current is first:
                    break
            return order

        placements = set()
        link = card.button("show_relaxation")
        assert focus_widget(link)
        for width in (card.minimumWidth(), 1100):
            widget._lower_splitter.setSizes([max(1, widget._lower_splitter.width() - width), width])
            qapp.processEvents()
            assert link.hasFocus()
            placements.add(tuple(on_screen()))
            assert in_tab_order() == on_screen()
        # The link is under the status at one width and beside it at the other.
        assert len(placements) == 2
        widget.close()

    def test_energy_barriers_card_focuses_a_lines_next_button(self, qapp) -> None:
        card = _shown_card(qapp, _staged_relaxation_card("path-a"), 900)
        card.activateWindow()

        assert card.focus_line_action("relaxation", ("cancel_relaxation", "run_relaxation_local"))
        assert card.focusWidget() is card.button("run_relaxation_local")
        # None of the preferred buttons shown: the line's first.
        assert card.focus_line_action("relaxation", ("cancel_relaxation",))
        assert card.focusWidget() is card.button("configure_relaxation")
        # A line that is not shown takes nothing.
        assert not card.focus_line_action("hessian")
        # A line with only its link left gives it the focus.
        model = _staged_relaxation_card("path-a")
        card.set_model(
            replace(
                model,
                actions={
                    **{action: HopCardAction() for action in model.actions},
                    "show_relaxation": HopCardAction(visible=True),
                },
            )
        )
        assert card.focus_line_action("relaxation", ("cancel_relaxation",))
        assert card.focusWidget() is card.button("show_relaxation")
        card.close()

    def test_energy_barriers_card_statuses_start_in_one_column(self, qapp) -> None:
        model = _card_model("path-a")
        model = replace(
            model,
            lines={
                **model.lines,
                "hessian": HopCardLine("completed"),
                "result": HopCardLine("+120 meV"),
            },
        )
        card = _shown_card(qapp, model, 640)

        lefts = {
            line_id: line.status.mapTo(card, QPoint(0, 0)).x()
            for line_id, line in card._lines.items()
            if not line.container.isHidden()
        }
        assert {"candidate", "seed", "band"} <= lefts.keys()
        # The direct route's and the NEB's statuses line up.
        assert len(set(lefts.values())) == 1, lefts
        card.close()

    def test_energy_barriers_card_names_one_endpoint_line_for_a_same_site_hop(self, qapp) -> None:
        def label(card, text: str) -> QLabel:
            return next(item for item in card.findChildren(QLabel) if item.text() == text)

        def status(card, name: str) -> QLabel:
            return next(item for item in card.findChildren(QLabel) if item.accessibleName() == name)

        model = _card_model("path-a")
        two_sites = replace(
            model,
            lines={
                **model.lines,
                "initial_hessian": HopCardLine(
                    "Minimum · ZPE 600 meV", tooltip="Minimum with the host fixed"
                ),
                "final_hessian": HopCardLine("not run"),
            },
            actions={**model.actions, "open_initial_modes": HopCardAction(visible=True)},
        )
        card = _shown_card(qapp, two_sites, 640)

        assert label(card, "Initial Hessian").isVisible()
        assert card.line_shown("final_hessian")
        assert card.button("open_initial_modes").accessibleName() == "Open initial Hessian modes"
        initial_status = status(card, "Initial Hessian status")
        # The line keeps to one row and gives the full wording in its tooltip.
        assert initial_status.toolTip() == "Minimum with the host fixed"

        def left(label: QLabel) -> int:
            return label.mapTo(card, QPoint(0, 0)).x()

        # Every status starts in one column, as wide as the captions shown need.
        assert left(initial_status) == left(status(card, "Band status"))
        two_site_column = left(initial_status)

        one_site = replace(
            model,
            lines={
                **model.lines,
                "initial_hessian": HopCardLine("Minimum · ZPE 600 meV", caption="Endpoint Hessian"),
            },
            actions={
                **model.actions,
                "open_initial_modes": HopCardAction(
                    visible=True, accessible_name="Open endpoint Hessian modes"
                ),
            },
        )
        card.set_model(one_site)
        qapp.processEvents()

        assert label(card, "Endpoint Hessian").isVisible()
        assert status(card, "Endpoint Hessian status") is initial_status
        assert not card.line_shown("final_hessian")
        assert card.button("open_initial_modes").accessibleName() == "Open endpoint Hessian modes"
        # The longer caption widens the column for every line alike.
        assert left(initial_status) == left(status(card, "Band status")) > two_site_column

        card.set_model(two_sites)
        qapp.processEvents()
        assert label(card, "Initial Hessian").isVisible()
        assert left(initial_status) == two_site_column
        assert card.button("open_initial_modes").accessibleName() == "Open initial Hessian modes"
        card.close()

    def test_energy_barriers_card_lines_do_not_borrow_the_routes_tooltip(self, qapp) -> None:
        model = _card_model("path-a")
        with_tooltip = replace(
            model,
            lines={**model.lines, "seed": HopCardLine("Minimum · ZPE 600 meV", tooltip="In full")},
            actions={
                **model.actions,
                "choose_seed": HopCardAction(visible=True, tooltip="Link one"),
            },
        )
        card = _shown_card(qapp, with_tooltip, 420)

        band = next(
            item for item in card.findChildren(QLabel) if item.accessibleName() == "Band status"
        )
        seed = next(
            item for item in card.findChildren(QLabel) if item.accessibleName() == "Seed status"
        )
        # A status with no tooltip of its own shows none; the routes' tooltip stays on the routes.
        assert _hovered_tooltip(band) == ""
        assert _hovered_tooltip(seed) == "In full"
        assert _hovered_tooltip(card.button("choose_seed")) == "Link one"
        assert _hovered_tooltip(card._routes_caption) == ROUTES_TOOLTIP
        QToolTip.hideText()
        card.close()

    def test_energy_barriers_card_says_the_routes_are_alternatives(self, qapp) -> None:
        card = _shown_card(qapp, _card_model("path-a"), 420)

        for group in (card._direct_group, card._neb_group):
            assert group.toolTip() == ROUTES_TOOLTIP
        assert "Either can be run on its own, or both" in ROUTES_TOOLTIP
        # It also says so in a muted line under the heading, always in view.
        assert not card._routes_caption.isHidden()
        assert card._routes_caption.text() == ROUTES_CAPTION
        assert card._routes_caption.y() > card._heading_row.y()
        card.set_model(HopCardModel.empty("No hops yet."))
        assert card._routes_caption.isHidden()
        # A result-only band has no direct route to run, so no choice to describe.
        result_only = replace(_card_model("path-a"), lines={"band": HopCardLine("completed")})
        card.set_model(result_only)
        assert card._direct_group.isHidden()
        assert card._routes_caption.isHidden()
        card.close()

    def test_energy_barriers_card_shows_the_profile_under_the_band_status(self, qapp) -> None:
        widget = EnergyBarriersWidget()
        widget.set_sources([_path_row("path-a")])
        widget._sources_table.selectRow(0)
        widget.set_hop_card(_card_model("path-a"))
        widget.set_neb_preview(
            image_rows=_sample_preview_rows(),
            structures=[_sample_structure(), _sample_structure(), _sample_structure()],
        )
        band = widget.hop_card._lines["band"]

        panel = widget._band_profile_panel
        assert panel.parentWidget() is band.container
        # Under the status row, before the band's numbers and buttons.
        assert band.layout.indexOf(panel) == 1
        assert band.layout.indexOf(band.details) > band.layout.indexOf(panel)

        # Popped out, the profile is named as the other pop-out windows are.
        frame = widget._profile_plot._frame
        frame.pop_out_button.click()
        qapp.processEvents()
        window = frame.popped_out_window
        assert window is not None
        assert window.windowTitle() == "Energy Barriers - Reaction profile"
        frame.show_here()
        widget.close()

    def test_energy_barriers_page_minimum_height_does_not_grow_with_a_band(
        self, qapp, restore_app_theme
    ) -> None:
        # Measured as the app runs, themed: an unthemed application's native style and
        # font can make the page a pixel taller, so the result would depend on whether an
        # earlier test on the same worker had applied the theme.
        apply_theme(qapp, THEME_LIGHT)
        widget = EnergyBarriersWidget()
        widget.resize(1000, 640)
        widget.show()
        widget.set_sources([_path_row("path-a")])
        widget._sources_table.selectRow(0)
        widget.set_hop_card(_card_model("path-a"))
        widget.set_path_preview(
            structure=_sample_structure(),
            start_cartesian=(0.0, 0.0, 0.0),
            end_cartesian=(1.0, 0.0, 0.0),
        )
        qapp.processEvents()
        without_band = widget.minimumSizeHint().height()

        widget.set_neb_preview(
            image_rows=_sample_preview_rows(),
            structures=[_sample_structure(), _sample_structure(), _sample_structure()],
        )
        qapp.processEvents()
        # The profile scrolls with the card, so showing it asks the window for no more height.
        assert not widget._band_profile_panel.isHidden()
        assert widget.minimumSizeHint().height() <= without_band
        widget.close()

    def test_energy_barriers_viewer_keeps_its_width_when_the_card_is_dragged_wide(
        self, qapp
    ) -> None:
        widget = EnergyBarriersWidget()
        widget.resize(1000, 640)
        widget.show()
        qapp.processEvents()
        splitter = widget._lower_splitter
        assert splitter.width() >= 936 - 2 * splitter.handleWidth()

        # Drag the handle as far left as it goes.
        splitter.moveSplitter(0, 1)
        qapp.processEvents()
        assert widget._viewer_column.width() >= 560
        assert widget._hop_card.width() > widget._hop_card.minimumWidth()
        widget.close()

    def test_energy_barriers_card_width_is_remembered(self, qapp, tmp_path: Path) -> None:
        from PySide6.QtCore import QSettings

        settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
        widget = EnergyBarriersWidget(settings=settings)
        widget.resize(1100, 640)
        widget.show()
        qapp.processEvents()
        default_width = widget._hop_card.width()
        handle = widget._lower_splitter.handle(1)
        # A drag on the handle (moveSplitter is what a drag calls) is remembered.
        widget._lower_splitter.moveSplitter(handle.x() - 60, 1)
        qapp.processEvents()
        dragged = widget._hop_card.width()
        assert dragged > default_width
        assert int(settings.value(energy_barriers_widget_module.CARD_WIDTH_SETTINGS_KEY)) == dragged
        widget.close()

        again = EnergyBarriersWidget(settings=settings)
        again.resize(1100, 640)
        again.show()
        qapp.processEvents()
        assert again._hop_card.width() == dragged
        again.close()

    def test_choose_dialog_scrolls_the_explorer_sideways_rather_than_clipping_it(
        self, qapp
    ) -> None:
        from mufinder.app.energy_barriers_dialogs import ChooseTransitionStateDialog

        dialog = ChooseTransitionStateDialog()
        explorer = dialog.explorer
        try:
            dialog.show()
            dialog.resize(300, 400)
            qapp.processEvents()
            needed = explorer.minimumSizeHint().width()
            assert dialog.width() < needed
            assert explorer.width() >= needed
            # The part the window cuts off is reachable: a sideways scroll bar is shown.
            bar = dialog._scroll.horizontalScrollBar()
            assert bar.isVisible()
            assert bar.maximum() >= needed - dialog._scroll.viewport().width()
        finally:
            explorer.shutdown()
            dialog.close()

    def test_choose_dialog_links_the_saved_transition_state_selected_by_a_save(self, qapp) -> None:
        from mufinder.app.energy_barriers_dialogs import ChooseTransitionStateDialog
        from mufinder.app.transition_state_explorer_widget import ExplorerHopOption
        from tests.app.test_transition_state_explorer_widget import (
            _all_dimension_candidates,
            _sample_saved_rows,
        )

        dialog = ChooseTransitionStateDialog()
        explorer = dialog.explorer
        try:
            explorer.set_hops(
                [
                    ExplorerHopOption(
                        key="hop-1",
                        label="Site 1 → Site 2",
                        start_fractional=(0.5, 0.5, 0.0),
                        end_fractional=(0.5, 0.5, 0.5),
                        structure=host_structure(),
                        candidates=_all_dimension_candidates(),
                    )
                ]
            )
            dialog.show_for_hop("hop-1")
            rows = _sample_saved_rows()
            explorer.set_saved_transition_states(rows)
            assert not dialog._link_button.isEnabled()

            # Saving selects the new record without a click; Link follows the selection.
            explorer.set_saved_transition_states(rows, selected_site_id="ts-saddle")
            assert dialog._link_button.isEnabled()
            linked: list[tuple[str, str]] = []
            dialog.link_requested.connect(lambda hop, site: linked.append((hop, site)))
            dialog._link_button.click()
            assert linked == [("hop-1", "ts-saddle")]
        finally:
            explorer.shutdown()
            dialog.close()

    def test_energy_barriers_band_draws_the_muon_where_its_marker_is_across_the_seam(
        self, qapp
    ) -> None:
        widget = EnergyBarriersWidget()
        widget.set_neb_preview(
            image_rows=_sample_preview_rows(), structures=_band_across_the_seam()
        )
        viewer = widget._preview_viewer
        assert viewer is not None

        widget._apply_preview_index(2)

        # The band leaves the cell at x = 1: the drawn muon and its marker go on together,
        # rather than the atom jumping back to x = 0.05 while the marker sits at 1.05.
        shown = viewer._structure
        assert shown is not None
        assert shown.fractional_positions[2][0] == pytest.approx(1.05)
        muon_marker = viewer._point_overlay_specs[-1].positions[0]
        assert muon_marker[0] == pytest.approx(1.05 * 5.0)
        trail_end = viewer._line_overlay_specs[-1].end
        assert trail_end[0] == pytest.approx(1.05 * 5.0)
        widget.close()

    def test_energy_barriers_band_trail_returns_after_an_image_loads_afresh(
        self, qapp, monkeypatch
    ) -> None:
        widget = EnergyBarriersWidget()
        widget.set_neb_preview(
            image_rows=_sample_preview_rows(),
            structures=[_sample_structure(), _sample_structure(), _sample_structure()],
        )
        viewer = widget._preview_viewer
        assert viewer is not None
        assert len(viewer._line_overlay_specs) == 2
        # An image the viewer cannot move into place loads as new, clearing the overlays.
        monkeypatch.setattr(viewer, "_can_update_structure_geometry_in_place", lambda _s: False)

        widget._apply_preview_index(1)

        assert len(viewer._line_overlay_specs) == 2
        assert viewer._selected_indexes == [2]
        widget.close()


class TestEnergyBarriersWidgetHopClipping:
    def test_energy_barriers_hop_overlays_take_the_new_theme_colours(
        self, qapp, restore_app_theme
    ) -> None:
        apply_theme(qapp, THEME_LIGHT)
        widget = EnergyBarriersWidget()
        widget.set_path_preview(
            structure=_sample_structure(),
            start_cartesian=(0.0, 0.0, 0.0),
            end_cartesian=(2.0, 0.0, 0.0),
        )
        viewer = widget._preview_viewer
        assert viewer is not None
        light = QColor(structure_overlay_colours().path_arrow).name()
        assert QColor.fromRgbF(*viewer._line_overlay_specs[0].color).name() == light

        apply_theme(qapp, THEME_DARK)
        qapp.processEvents()

        dark = QColor(structure_overlay_colours().path_arrow).name()
        assert dark != light
        assert QColor.fromRgbF(*viewer._line_overlay_specs[0].color).name() == dark
        widget.close()

    def test_energy_barriers_tab_follows_card_buttons_that_move(self, qapp) -> None:
        widget = EnergyBarriersWidget()
        # Wide enough that the card, beside the viewer's kept width, fits every button inline.
        widget.resize(1200, 640)
        widget.show()
        widget.set_sources([_path_row("path-a")])
        widget._sources_table.selectRow(0)
        widget.set_hop_card(_card_model("path-a", configure=True, save_peak=True))
        widget.set_neb_preview(
            image_rows=_sample_preview_rows(),
            structures=[_sample_structure(), _sample_structure(), _sample_structure()],
        )
        qapp.processEvents()
        card = widget.hop_card
        controls = [
            card.button("configure"),
            card.button("save_peak"),
            widget._export_profile_button,
        ]

        def in_tab_order() -> list[str]:
            order, current = [], controls[0]
            for _ in range(200):
                if current in controls and current.text() not in order:
                    order.append(current.text())
                current = current.nextInFocusChain()
                if current is controls[0]:
                    break
            return order

        def on_screen() -> list[str]:
            def place(button):
                point = button.mapTo(card, QPoint(0, 0))
                return (point.y(), point.x())

            return [button.text() for button in sorted(controls, key=place)]

        placements = set()
        for width in (card.minimumWidth(), 900):
            widget._lower_splitter.setSizes([max(1, widget._lower_splitter.width() - width), width])
            qapp.processEvents()
            placements.add(tuple(on_screen()))
            assert in_tab_order() == on_screen()
        # The two widths place the buttons differently, so Tab had to follow a move.
        assert len(placements) == 2
        widget.close()

    def test_clip_to_hop_is_on_by_default_and_keeps_the_atoms_near_the_hop(self, qapp) -> None:
        from mufinder.science.energy_barriers import periodic_images_near_path

        widget = EnergyBarriersWidget()
        check = widget._clip_to_hop_check
        assert check.text() == "Clip"
        assert check.accessibleName() == "Clip to hop"
        assert check.isChecked()
        # Nothing shown yet: the control says why it cannot clip.
        assert not check.isEnabled()
        assert check.toolTip() == "Available when the viewer shows a hop."

        widget.show()
        structure = _grid_structure()
        widget.set_path_preview(
            structure=structure, start_cartesian=_EDGE_HOP[0], end_cartesian=_EDGE_HOP[1]
        )
        # The viewer joins the shown page, and draws, once events run.
        qapp.processEvents()

        viewer = widget._preview_viewer
        expected = periodic_images_near_path(
            structure.fractional_positions, structure.lattice_vectors, list(_EDGE_HOP), 4.0
        )
        assert viewer.atom_focus() == expected
        # The hop crosses the cell boundary: atoms beyond it are kept at their images there.
        assert any(any(shift) for _index, shift in expected)
        assert 0 < len({index for index, _shift in expected}) < len(structure.species)
        assert len(viewer._pyvista_ghost_indices) > 0
        assert check.isEnabled()
        assert check.toolTip() == "Show only the atoms within 4 Å of the hop; the rest are ghosted."
        # The control is in the viewer's own control row, before Pop out.
        assert check.parentWidget() is viewer._controls_layout.parentWidget()
        widget.close()

    def test_clip_to_hop_toggles_the_viewer_without_moving_its_camera(self, qapp) -> None:
        from mufinder.app.atomic_structure_viewer import _CameraState

        widget = EnergyBarriersWidget()
        widget.set_path_preview(
            structure=_grid_structure(), start_cartesian=_EDGE_HOP[0], end_cartesian=_EDGE_HOP[1]
        )
        viewer = widget._preview_viewer
        kept = viewer.atom_focus()
        limits = viewer._limits
        viewer._camera_state = _CameraState(17.0, 38.0, 9.0)
        viewer._axis.set_from_state(viewer._camera_state)

        widget._clip_to_hop_check.setChecked(False)

        assert viewer.atom_focus() is None
        assert viewer._camera_state == _CameraState(17.0, 38.0, 9.0)
        assert viewer._limits == limits

        widget._clip_to_hop_check.setChecked(True)

        assert viewer.atom_focus() == kept
        assert viewer._camera_state == _CameraState(17.0, 38.0, 9.0)
        widget.close()

    def test_clip_to_hop_follows_the_hop_shown_and_stays_off_once_unticked(self, qapp) -> None:
        from mufinder.science.energy_barriers import periodic_images_near_path

        widget = EnergyBarriersWidget()
        structure = _grid_structure()
        widget.set_path_preview(
            structure=structure, start_cartesian=_EDGE_HOP[0], end_cartesian=_EDGE_HOP[1]
        )
        viewer = widget._preview_viewer
        first = viewer.atom_focus()

        # Another hop, through a saddle off its line.
        start, saddle, end = (2.0, 2.0, 2.0), (3.0, 4.0, 2.0), (4.0, 2.0, 2.0)
        widget.set_path_preview(
            structure=structure, start_cartesian=start, end_cartesian=end, saddle_cartesian=saddle
        )

        expected = periodic_images_near_path(
            structure.fractional_positions, structure.lattice_vectors, [start, saddle, end], 4.0
        )
        assert viewer.atom_focus() == expected != first

        widget._clip_to_hop_check.setChecked(False)
        widget.set_path_preview(
            structure=structure, start_cartesian=_EDGE_HOP[0], end_cartesian=_EDGE_HOP[1]
        )

        assert viewer.atom_focus() is None
        assert widget._clip_to_hop_check.isEnabled()

        widget.clear_neb_preview()

        assert not widget._clip_to_hop_check.isEnabled()
        assert widget._clip_to_hop_check.toolTip() == "Available when the viewer shows a hop."
        widget.close()

    def test_clip_to_hop_keeps_one_set_of_atoms_and_the_zoom_while_the_band_steps(
        self, qapp
    ) -> None:
        widget = EnergyBarriersWidget()
        # The muon crosses the a boundary; the first Si moves 1 Å towards it by the last image.
        muons = [(11.0 / 12.0, 0.5, 0.5), (1.0 / 24.0, 0.5, 0.5), (1.0 / 12.0, 0.5, 0.5)]
        structures = [
            _grid_structure(muon, shift=shift / 12.0)
            for muon, shift in zip(muons, (0.0, 0.5, 1.0), strict=True)
        ]
        widget.show()
        widget.set_neb_preview(image_rows=_sample_preview_rows(), structures=structures)
        qapp.processEvents()
        viewer = widget._preview_viewer
        kept = viewer.atom_focus()
        muon = len(structures[0].species) - 1
        assert (muon, (0, 0, 0)) in kept
        first_si = viewer._pyvista_all_atom_positions[0].copy()
        camera = viewer._canvas.plotter.camera
        camera.parallel_scale = 0.5 * camera.parallel_scale
        viewer._poll_pyvista_camera()
        zoomed = camera.parallel_scale

        for _step in range(2):
            widget._preview_next_button.click()
            assert viewer.atom_focus() == kept
            # A zoom the user made stays while the band steps.
            assert camera.parallel_scale == pytest.approx(zoomed)

        # The host still moves frame to frame.
        np.testing.assert_allclose(
            viewer._pyvista_all_atom_positions[0] - first_si, [1.0, 0.0, 0.0], atol=1e-9
        )
        widget.close()

    @pytest.mark.parametrize("band", [False, True], ids=["hop", "band"])
    def test_view_hop_restores_the_first_view_from_any_side(self, qapp, band) -> None:
        widget = EnergyBarriersWidget()
        button = widget._view_hop_button
        assert not button.isEnabled()
        if band:
            structures = [_grid_structure((x, 0.5, 0.5)) for x in (0.3, 0.4, 0.5)]
            widget.set_neb_preview(image_rows=_sample_preview_rows(), structures=structures)
            widget._preview_next_button.click()
        else:
            widget.set_path_preview(
                structure=_grid_structure(),
                start_cartesian=_EDGE_HOP[0],
                end_cartesian=_EDGE_HOP[1],
            )
        assert button.isEnabled()
        viewer = widget._preview_viewer
        image, kept = widget._preview_index, viewer.atom_focus()
        direction, extent = viewer.current_view_direction(), viewer.visible_extent_ang()

        def look_from_the_far_side() -> None:
            # Another side of the hop is nearest from there than when it was first shown.
            viewer._axis.view_init(elev=-20.0, azim=225.0, roll=30.0)
            viewer._store_view()
            viewer._render()

        for turn in (
            viewer._view_x_button.click,
            viewer._view_z_button.click,
            viewer._reset_view_button.click,
            look_from_the_far_side,
        ):
            turn()
            assert viewer.current_view_direction() != pytest.approx(direction)
            button.click()
            assert viewer.current_view_direction() == pytest.approx(direction)
            assert viewer.visible_extent_ang() == pytest.approx(extent)
        assert (widget._preview_index, viewer.atom_focus()) == (image, kept)

        widget.clear_neb_preview()
        assert not button.isEnabled()
        widget.close()

    def test_clip_to_hop_goes_with_the_popped_out_viewer(self, qapp) -> None:
        widget = EnergyBarriersWidget()
        widget.set_path_preview(
            structure=_grid_structure(), start_cartesian=_EDGE_HOP[0], end_cartesian=_EDGE_HOP[1]
        )
        viewer = widget._preview_viewer
        kept = viewer.atom_focus()

        widget._popout_viewer_button.click()
        window = widget._viewer_popout_window
        assert window.isAncestorOf(widget._clip_to_hop_check)

        widget._clip_to_hop_check.setChecked(False)
        assert viewer.atom_focus() is None

        widget._popout_viewer_button.click()

        assert widget.isAncestorOf(widget._clip_to_hop_check)
        assert not widget._clip_to_hop_check.isChecked()
        assert viewer.atom_focus() is None
        widget._clip_to_hop_check.setChecked(True)
        assert viewer.atom_focus() == kept
        widget.close()

    def test_clip_to_hop_takes_tab_after_view_hop_and_space_toggles_it(self, qapp) -> None:
        widget = EnergyBarriersWidget()
        widget.set_sources([_path_row("path-a")])
        widget.set_path_preview(
            structure=_grid_structure(),
            start_cartesian=_EDGE_HOP[0],
            end_cartesian=_EDGE_HOP[1],
            copies=_CopyFinder(),
        )
        open_and_take_focus(widget)
        viewer = widget._preview_viewer
        check = widget._clip_to_hop_check
        viewer._reset_view_button.setFocus(Qt.FocusReason.TabFocusReason)

        QTest.keyClick(QApplication.focusWidget(), Qt.Key.Key_Tab)
        assert widget._view_hop_button.hasFocus()
        QTest.keyClick(widget._view_hop_button, Qt.Key.Key_Tab)

        assert check.hasFocus()
        QTest.keyClick(check, Qt.Key.Key_Space)
        assert not check.isChecked()
        assert viewer.atom_focus() is None

        QTest.keyClick(check, Qt.Key.Key_Tab)

        assert widget._popout_viewer_button.hasFocus()
        # Show copies comes after Pop out.
        QTest.keyClick(widget._popout_viewer_button, Qt.Key.Key_Tab)
        assert widget._show_copies_check.hasFocus()
        QTest.keyClick(widget._show_copies_check, Qt.Key.Key_Space)
        assert widget._show_copies_check.isChecked()
        widget.close()

    def test_clip_to_hop_ghosts_every_atom_for_a_hop_through_a_void(self, qapp) -> None:
        widget = EnergyBarriersWidget()
        # One Si in a 20 Å cube; the hop runs 9 Å away from it and all its images.
        structure = host_structure(lattice=20.0, species=("Si",), positions=((0.0, 0.0, 0.0),))

        widget.set_path_preview(
            structure=structure, start_cartesian=(9.0, 9.0, 9.0), end_cartesian=(11.0, 9.0, 9.0)
        )

        check = widget._clip_to_hop_check
        assert check.isEnabled()
        assert check.toolTip() == "Show only the atoms within 4 Å of the hop; the rest are ghosted."
        assert widget._preview_viewer.atom_focus() == []
        widget.close()

    def test_clip_to_hop_never_shows_outside_the_viewer_control_row(self, qapp) -> None:
        widget = EnergyBarriersWidget()
        widget.set_sources([_path_row("path-a")])
        widget.show()
        qapp.processEvents()

        assert widget._preview_viewer is None
        assert not widget._clip_to_hop_check.isVisible()
        widget.close()

    def test_clip_to_hop_keeps_a_host_atom_on_one_side_as_it_wraps_during_the_band(
        self, qapp
    ) -> None:
        widget = EnergyBarriersWidget()
        # A host Si beside the track crosses x = 12 Å: the band file wraps it to x = 0.12 Å.
        lattice = 12.0
        muons = [(10.0 / 12.0, 0.5, 0.5), (10.5 / 12.0, 0.5, 0.5), (11.0 / 12.0, 0.5, 0.5)]
        hosts = [(11.88 / 12.0, 0.5, 0.6), (0.01, 0.5, 0.6), (0.12 / lattice, 0.5, 0.6)]
        structures = [
            host_structure(
                label="wrap", lattice=lattice, species=("Si", "H:mu"), positions=(host, muon)
            )
            for host, muon in zip(hosts, muons, strict=True)
        ]
        widget.show()
        widget.set_neb_preview(image_rows=_sample_preview_rows(), structures=structures)
        qapp.processEvents()
        viewer = widget._preview_viewer

        # One image of the host is kept, in the cell where the band starts it.
        assert [image for image in viewer.atom_focus() if image[0] == 0] == [(0, (0, 0, 0))]
        for _step in range(2):
            widget._preview_next_button.click()
            drawn = viewer._pyvista_atom_positions[
                viewer._pyvista_atom_lookup_indices.tolist().index(0)
            ]
            assert drawn[0] > 11.0
        widget.close()

    def test_clip_to_hop_finds_the_band_atoms_only_once_ticked(self, qapp, monkeypatch) -> None:
        calls: list[int] = []
        original = energy_barriers_widget_module.periodic_images_near_band

        def counted(*args, **kwargs):
            calls.append(1)
            return original(*args, **kwargs)

        monkeypatch.setattr(energy_barriers_widget_module, "periodic_images_near_band", counted)
        widget = EnergyBarriersWidget()
        widget._clip_to_hop_check.setChecked(False)
        muons = [(10.0 / 12.0, 0.5, 0.5), (10.5 / 12.0, 0.5, 0.5), (11.0 / 12.0, 0.5, 0.5)]

        widget.set_neb_preview(
            image_rows=_sample_preview_rows(),
            structures=[_grid_structure(muon) for muon in muons],
        )
        widget._preview_next_button.click()

        assert calls == []
        assert widget._clip_to_hop_check.isEnabled()

        widget._clip_to_hop_check.setChecked(True)
        widget._preview_next_button.click()

        assert calls == [1]
        assert widget._preview_viewer.atom_focus()
        widget.close()


class TestEnergyBarriersWidgetHopCopies:
    def test_show_copies_is_off_by_default_and_finds_no_copies_until_ticked(self, qapp) -> None:
        widget = EnergyBarriersWidget()
        check = widget._show_copies_check
        assert check.text() == "Show copies"
        assert check.accessibleName() == "Show copies"
        assert not check.isChecked()
        assert not check.isEnabled()
        assert check.toolTip() == "Available when the viewer shows a hop."
        finder = _CopyFinder()

        widget.set_path_preview(
            structure=_grid_structure(),
            start_cartesian=_EDGE_HOP[0],
            end_cartesian=_EDGE_HOP[1],
            copies=finder,
        )

        viewer = widget._preview_viewer
        assert check.isEnabled()
        assert check.toolTip() == "Draw the hop's symmetry copies in this supercell."
        assert check.parentWidget() is viewer._controls_layout.parentWidget()
        assert finder.calls == []
        assert _line_ends(viewer) == [_EDGE_HOP]
        widget.close()

    def test_show_copies_draws_each_copy_as_a_faint_arrow_under_the_hop(self, qapp) -> None:
        widget = EnergyBarriersWidget()
        finder = _CopyFinder()
        widget.set_path_preview(
            structure=_grid_structure(),
            start_cartesian=_EDGE_HOP[0],
            end_cartesian=_EDGE_HOP[1],
            copies=finder,
        )
        viewer = widget._preview_viewer
        check = widget._show_copies_check

        check.setChecked(True)

        assert finder.calls == [_EDGE_HOP]
        copies = finder(*_EDGE_HOP)
        # The copies come first, so the hop's own arrow draws over them.
        assert _line_ends(viewer) == [*copies, _EDGE_HOP]
        copy_spec, hop_spec = viewer._line_overlay_specs[0], viewer._line_overlay_specs[-1]
        assert to_hex(copy_spec.color) == structure_overlay_colours().path_copy.lower()
        assert copy_spec.width < hop_spec.width
        assert copy_spec.alpha < hop_spec.alpha
        assert copy_spec.arrow
        # The hop keeps its endpoint markers; the copies have none.
        assert len(viewer._point_overlay_specs) == 2
        assert check.toolTip() == "2 copies of this hop"

        check.setChecked(False)

        assert _line_ends(viewer) == [_EDGE_HOP]
        assert check.toolTip() == "Draw the hop's symmetry copies in this supercell."
        check.setChecked(True)
        # Found once for the hop shown.
        assert len(finder.calls) == 2
        widget.close()

    def test_show_copies_follows_the_hop_shown_only_while_ticked(self, qapp) -> None:
        widget = EnergyBarriersWidget()
        finder = _CopyFinder()
        structure = _grid_structure()
        other = ((2.0, 2.0, 2.0), (4.0, 2.0, 2.0))
        widget.set_path_preview(
            structure=structure,
            start_cartesian=_EDGE_HOP[0],
            end_cartesian=_EDGE_HOP[1],
            copies=finder,
        )
        widget._show_copies_check.setChecked(True)

        widget.set_path_preview(
            structure=structure, start_cartesian=other[0], end_cartesian=other[1], copies=finder
        )

        assert finder.calls == [_EDGE_HOP, other]
        assert _line_ends(widget._preview_viewer)[-1] == other
        assert widget._show_copies_check.toolTip() == "2 copies of this hop"

        widget._show_copies_check.setChecked(False)
        widget.set_path_preview(
            structure=structure,
            start_cartesian=_EDGE_HOP[0],
            end_cartesian=_EDGE_HOP[1],
            copies=finder,
        )

        assert len(finder.calls) == 2
        assert _line_ends(widget._preview_viewer) == [_EDGE_HOP]
        # A hop the page cannot find copies for leaves the box unavailable.
        widget.set_path_preview(
            structure=structure, start_cartesian=other[0], end_cartesian=other[1]
        )
        assert not widget._show_copies_check.isEnabled()
        widget.clear_neb_preview()
        assert not widget._show_copies_check.isEnabled()
        widget.close()

    @pytest.mark.parametrize(
        ("count", "text"),
        [
            (0, "No other copies of this hop"),
            (1, "1 copy of this hop"),
            (5, "5 copies of this hop"),
        ],
    )
    def test_show_copies_counts_the_copies_in_its_tooltip(
        self, qapp, count: int, text: str
    ) -> None:
        widget = EnergyBarriersWidget()
        widget._show_copies_check.setChecked(True)

        widget.set_path_preview(
            structure=_grid_structure(),
            start_cartesian=_EDGE_HOP[0],
            end_cartesian=_EDGE_HOP[1],
            copies=lambda start, end: [(start, end)] * count,
        )

        assert widget._show_copies_check.toolTip() == text
        assert len(widget._preview_viewer._line_overlay_specs) == count + 1
        widget.close()

    def test_show_copies_draws_straight_copies_of_a_bands_hop(self, qapp) -> None:
        widget = EnergyBarriersWidget()
        finder = _CopyFinder()
        widget._show_copies_check.setChecked(True)
        muons = [(10.0 / 12.0, 0.5, 0.5), (10.5 / 12.0, 0.6, 0.5), (11.0 / 12.0, 0.5, 0.5)]

        widget.set_neb_preview(
            image_rows=_sample_preview_rows(),
            structures=[_grid_structure(muon) for muon in muons],
            copies=finder,
        )
        first, last = widget._preview_trail[0], widget._preview_trail[-1]

        # The copies are of the band's hop, from its first muon to its last.
        assert finder.calls == [(first, last)]
        viewer = widget._preview_viewer
        assert _line_ends(viewer)[:2] == finder(first, last)
        widget._preview_next_button.click()
        assert _line_ends(viewer)[:2] == finder(first, last)
        assert len(finder.calls) == 3
        widget.close()

    @pytest.mark.parametrize("light_theme_at_text_scale", [1.0], indirect=True)
    def test_the_viewer_controls_share_one_row_at_the_smallest_window(
        self, qapp, light_theme_at_text_scale
    ) -> None:
        widget = EnergyBarriersWidget()
        widget.set_path_preview(
            structure=_grid_structure(), start_cartesian=_EDGE_HOP[0], end_cartesian=_EDGE_HOP[1]
        )
        widget.show()
        qapp.processEvents()
        viewer = widget._preview_viewer
        # The viewer's width in a 1160 × 776 window with the job dashboard open.
        viewer.setFixedWidth(565)
        qapp.processEvents()

        spans = [
            (control.mapTo(viewer, control.rect().topLeft()).y(), control.height())
            for control in (
                viewer._show_cell,
                viewer._reset_view_button,
                widget._view_hop_button,
                widget._clip_to_hop_check,
                widget._popout_viewer_button,
            )
        ]

        # Every control's vertical extent overlaps every other's: one row.
        assert max(top for top, _height in spans) < min(top + height for top, height in spans)
        widget.close()

    def test_a_band_whose_atoms_change_order_gets_no_clip_or_track(self, qapp) -> None:
        widget = EnergyBarriersWidget()
        first = _grid_structure((10.0 / 12.0, 0.5, 0.5))
        # The same atoms in another order: the rows no longer follow one atom each.
        reordered = replace(
            first,
            species=[first.species[-1], *first.species[:-1]],
            fractional_positions=[first.fractional_positions[-1], *first.fractional_positions[:-1]],
        )

        widget.set_neb_preview(image_rows=_sample_preview_rows(), structures=[first, reordered])

        assert widget._preview_trail == []
        assert not widget._clip_to_hop_check.isEnabled()
        widget.close()


class TestEnergyBarriersWidgetReclassificationAndLayout:
    @pytest.mark.parametrize("size", [(1160, 776), (1180, 820)])
    def test_a_catalogue_note_never_grows_the_verdict_card(
        self, qapp, restore_app_theme, tmp_path: Path, size: tuple[int, int]
    ) -> None:
        """With a long catalogued name, every verdict's card keeps its height and the list
        its rows: the note's name is cut short, or the note left to the tooltip."""

        from mufinder.app.main_window import MainWindow
        from mufinder.app.transition_state_explorer_widget import (
            CatalogueSiteNote,
            ExplorerHopOption,
        )
        from mufinder.science.energy_barriers import CatalogueMatch
        from mufinder.science.site_symmetry import (
            EndpointElement,
            Exclusion,
            OperationKind,
            SiteJudgement,
            SiteVerdict,
        )
        from mufinder.services.project_service import ProjectService
        from tests.support.energy_barriers import make_transition_state_candidate

        judgements = [
            SiteJudgement(
                verdict=verdict,
                free_force_components=1,
                along_hop_force_zero=True,
                # The exchange verdicts with the plane-through-both note: the longest text.
                through_both_dimension=2,
                operation_count=4,
                swaps_endpoints=True,
            )
            for verdict in SiteVerdict
            if verdict is not SiteVerdict.NOT_A_DIRECT_SADDLE
        ] + [
            SiteJudgement(
                verdict=SiteVerdict.NOT_A_DIRECT_SADDLE,
                exclusion=Exclusion.PAIR_MOVED,
                moving_operation=(OperationKind.ROTOINVERSION, 4),
                free_force_components=0,
                along_hop_force_zero=True,
                endpoint_elements=(
                    EndpointElement(OperationKind.MIRROR, 1, "initial"),
                    EndpointElement(OperationKind.ROTATION, 2, "final"),
                ),
                operation_count=8,
                swaps_endpoints=True,
            ),
            SiteJudgement(
                verdict=SiteVerdict.NOT_A_DIRECT_SADDLE,
                exclusion=Exclusion.ON_INITIAL_SITE,
                free_force_components=1,
                along_hop_force_zero=True,
                operation_count=2,
            ),
        ]
        sites = {
            "ts": CatalogueSiteNote(
                name=(
                    "Saddle on the twofold axis between the two sites by the silicon plane, "
                    "relaxed with the muon held on the axis and the host free, second try"
                ),
                is_transition_state=True,
                detail="catalogued transition state, positive muon; relaxed.",
            ),
            "other": CatalogueSiteNote(name="Site 7", detail="catalogued stopping site."),
        }
        matches = (CatalogueMatch("ts", 0.0, True), CatalogueMatch("other", 0.04, False))
        fillers = tuple(
            make_transition_state_candidate(
                dim=3, frac=(0.1 + 0.02 * index, 0.5, 0.3), wyckoff="", sym=None
            )
            for index in range(16)
        )

        project_dir = tmp_path / "card_fit"
        ProjectService().create_project(project_dir, "Card fit")
        window = MainWindow()
        try:
            assert window.open_project(project_dir) is True
            window.resize(*size)
            window.show()
            assert window.show_page("energy_barriers") is True
            eb = window._energy_barriers_view
            assert eb is not None
            eb.open_choose_dialog()
            # The chooser is a window of its own: it is the one sized.
            eb.choose_dialog.resize(*size)
            qapp.processEvents()
            assert (eb.choose_dialog.width(), eb.choose_dialog.height()) == size
            explorer = eb.transition_state_explorer
            card = explorer._verdict_card
            table = explorer._candidates_table

            def shown(candidate) -> tuple[int, int, str]:
                explorer.set_hops(
                    [
                        ExplorerHopOption(
                            key="hop",
                            label="Site 1 → Site 1 along b (2.50 Å)",
                            start_fractional=(0.5, 0.25, 0.25),
                            end_fractional=(0.5, 0.75, 0.25),
                            structure=host_structure(),
                            candidates=(candidate, *fillers),
                            catalogue_sites=sites,
                        )
                    ]
                )
                table.selectRow(0)
                for _ in range(4):
                    qapp.processEvents()
                return (
                    card.height(),
                    _rows_shown_without_scrolling(table),
                    card.sentence_label.text(),
                )

            elided = 0
            for judgement in judgements:
                plain = replace(make_transition_state_candidate(dim=1), site=judgement)
                height, rows, sentence = shown(plain)
                noted_height, noted_rows, noted = shown(replace(plain, catalogue_matches=matches))
                assert (noted_height, noted_rows) == (height, rows), judgement.verdict
                assert noted.startswith(sentence)
                # Kept to the card's lines by cutting the name short, or left out.
                elided += "…' is here." in noted
                # All the card leaves out is in its tooltip, the full name first among it.
                assert sites["ts"].name in card.sentence_label.toolTip()
            assert elided
            eb.choose_dialog.close()
        finally:
            window.close()
            window.deleteLater()
            qapp.processEvents()

    @pytest.mark.slow
    def test_a_search_finishing_for_a_hop_no_longer_shown_leaves_the_shown_hop(
        self, qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import threading

        import mufinder.app.workflow_controllers.energy_barriers as eb_mod
        from mufinder.services.project_service import ProjectService
        from tests.app.workflow_controllers.test_energy_barriers import (
            _neb_controller,
            _seed_energy_barriers_document,
        )

        release = threading.Event()
        started = threading.Event()
        real_enumerate = eb_mod.discover_transition_state_candidates
        real_match = eb_mod.transition_state_catalogue_matches
        matched_hops: list[str] = []

        def _enumerate(**kwargs):
            # The second hop's search waits; the first answers at once.
            if tuple(round(float(v), 6) for v in kwargs["end_fractional"]) == (0.25, 0.75, 0.25):
                started.set()
                release.wait(timeout=30)
            return real_enumerate(**kwargs)

        def _match(document, hop, discovery, **kwargs):
            matched_hops.append(hop.key)
            return real_match(document, hop, discovery, **kwargs)

        monkeypatch.setattr(eb_mod, "discover_transition_state_candidates", _enumerate)
        monkeypatch.setattr(eb_mod, "transition_state_catalogue_matches", _match)
        service = ProjectService()
        document, definition, _source, output_root = _seed_energy_barriers_document(
            service, tmp_path, paths=2
        )
        # The second hop goes to another image of the final site.
        for sources in (
            document.ui_state["energy_barriers_form"]["generated_sources"],
            definition.parameters["configuration"]["sources"],
        ):
            sources[1]["path_end_fractional"] = [0.25, 0.75, 0.25]
        widget = EnergyBarriersWidget()
        controller = _neb_controller(service, document, output_root, view_getter=lambda: widget)
        controller.bind_view(widget)
        explorer = widget.transition_state_explorer
        combo = explorer._hop_combo
        try:
            controller.refresh_view()
            widget.open_choose_dialog()
            assert controller.wait_for_ts_discovery(timeout_ms=30_000) is True
            qapp.processEvents()
            first = explorer.selected_hop_key()
            shown = [explorer._candidates_table.item(r, 0).text() for r in range(3)]

            # Show the other hop, whose search waits, then go back to the first.
            combo.setCurrentIndex(1 - combo.currentIndex())
            assert started.wait(timeout=30)
            combo.setCurrentIndex(combo.findData(first))
            qapp.processEvents()
            matched_hops.clear()
            release.set()
            assert controller.wait_for_ts_discovery(timeout_ms=30_000) is True
            qapp.processEvents()

            # The hidden hop's answer is kept for later, not matched or shown now.
            assert explorer.selected_hop_key() == first
            assert all(key == first for key in matched_hops)
            assert [explorer._candidates_table.item(r, 0).text() for r in range(3)] == shown
        finally:
            release.set()
            widget.choose_dialog.close()
            widget.close()
            widget.deleteLater()
            qapp.processEvents()

    @pytest.mark.parametrize("hop_to_site", [False, True])
    def test_reclassifying_a_site_keeps_the_chooser_s_selection_and_edit(
        self, qapp, tmp_path: Path, hop_to_site: bool
    ) -> None:
        """Reclassifying a site, an endpoint of another hop or not, keeps the shown hop's
        selected candidate and where it was moved to, though the hop list changes (the
        site's default name, and so the other hop's, says what it is)."""

        from mufinder.services.stopping_sites import set_stopping_site_kind

        chooser = _chooser_with_catalogued_stopping_site(
            qapp, tmp_path, hop_to_site=hop_to_site, name=""
        )
        widget, controller, document, record = (
            chooser.widget,
            chooser.controller,
            chooser.document,
            chooser.record,
        )
        explorer = chooser.explorer
        try:
            assert explorer.selected_hop_key() == "source-key"
            row, edited = _select_and_move_a_line_or_plane(explorer, qapp)

            set_stopping_site_kind(document, record.id, "transition_state")
            controller.refresh_view()
            qapp.processEvents()

            assert explorer.selected_hop_key() == "source-key"
            state = explorer.active_candidate_state()
            assert state is not None
            assert state.candidate.unwrapped_fractional_position == (
                edited.candidate.unwrapped_fractional_position
            )
            assert state.cartesian_position_ang == pytest.approx(edited.cartesian_position_ang)
        finally:
            _close_chooser(widget, qapp)

    def test_declining_to_reclassify_a_catalogued_site_changes_nothing(
        self, qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from mufinder.app.transition_state_explorer_widget import RECLASSIFY_SITE_TOOLTIP
        from mufinder.domain.models import STOPPING_SITE_SINGLE_RELAXATION_ORIGIN

        chooser = _chooser_with_catalogued_stopping_site(qapp, tmp_path)
        explorer = chooser.explorer
        try:
            row = _matched_row(explorer)
            explorer._candidates_table.selectRow(row)
            qapp.processEvents()
            button = explorer._reclassify_site_button
            assert button.isEnabled()
            assert button.toolTip() == RECLASSIFY_SITE_TOOLTIP.format(where="at", name="Site X")
            asked = _answer_confirmations(monkeypatch, False)
            journal = chooser.document.project_root / "provenance.jsonl"
            on_disk = journal.read_bytes() if journal.exists() else b""
            provenance = list(chooser.document.provenance)

            button.click()

            # Wording the question writes nothing: no provenance, in memory or on disk.
            assert (journal.read_bytes() if journal.exists() else b"") == on_disk
            assert chooser.document.provenance == provenance
            (question,) = asked
            assert question["title"] == "Reclassify site as transition state"
            assert question["text"] == "Reclassify 'Site X' as a transition state?"
            assert question["accept"] == "Reclassify as transition state"
            assert question["reject_label"] == "Cancel"
            assert "will go stale" not in question["detail"]
            record = chooser.document.stopping_sites[chooser.record.id]
            assert record.origin_kind == STOPPING_SITE_SINGLE_RELAXATION_ORIGIN
            assert (chooser.persisted, chooser.refreshed, chooser.statuses) == ([], [], [])
            assert button.isEnabled()
        finally:
            _close_chooser(chooser.widget, qapp)

    def test_reclassifying_a_grouped_catalogued_site_keeps_its_siblings(
        self, qapp, tmp_path: Path, confirmed_destructive_actions: list[dict[str, str]]
    ) -> None:
        """Reclassifying a site grouped with others, from the chooser, keeps each sibling the
        same site, with its name, notes and the rows that use it, through a reload."""

        from mufinder.domain.models import STOPPING_SITE_TRANSITION_STATE_ORIGIN
        from mufinder.services.magnetic_field_rows import magnetic_field_row_status_detail
        from mufinder.services.project_service import ProjectService
        from mufinder.services.site_reclassification import site_reclassification_impact
        from mufinder.services.stopping_sites import (
            preview_stopping_site_kind_change,
            stopping_sites,
        )
        from tests.support.energy_barriers import group_site_with_siblings

        grouped = {}

        def _group(document, definition) -> None:
            record = next(r for r in stopping_sites(document) if r.name == "Site X")
            job = document.jobs[record.representative_job_id]
            grouped.update(
                vars(group_site_with_siblings(ProjectService(), document, definition, job))
            )

        chooser = _chooser_with_catalogued_stopping_site(qapp, tmp_path, before_opening=_group)
        explorer = chooser.explorer
        document = chooser.document
        custom, noted = grouped["custom"], grouped["noted"]
        try:
            explorer._candidates_table.selectRow(_matched_row(explorer))
            qapp.processEvents()
            confirmed_destructive_actions.clear()
            expected = site_reclassification_impact(
                document,
                preview_stopping_site_kind_change(document, grouped["site"].id, "transition_state"),
                shown_hop_key=explorer.selected_hop_key(),
            )

            explorer._reclassify_site_button.click()
            qapp.processEvents()

            (question,) = confirmed_destructive_actions
            # The chooser shows the Site catalogue's confirmation as it is.
            assert (question["detail"], question["detailed_text"]) == (
                expected.detail,
                expected.names,
            )
            details = question["detailed_text"].splitlines()
            assert (
                "Sibling sites become ungrouped relaxations and keep their notes and the rows that "
                "use them"
            ) in details
            assert not any(line.startswith("Loses its site:") for line in details)
            site = document.stopping_sites[grouped["site"].id]
            assert site.origin_kind == STOPPING_SITE_TRANSITION_STATE_ORIGIN
            chooser.service.save_project(document)
            for reopened in (document, chooser.service.load_project(document.project_root)):
                assert reopened.stopping_sites[custom.id].name == "Sibling custom"
                assert reopened.stopping_sites[noted.id].notes == "notes on sib three"
                field_row = reopened.magnetic_field_rows[grouped["field_row"].id]
                assert field_row.stopping_site_id == custom.id
                assert str(magnetic_field_row_status_detail(reopened, field_row).status) == "ready"
        finally:
            _close_chooser(chooser.widget, qapp)

    def test_reclassifying_a_catalogued_site_then_linking_it_survives_a_reload(
        self, qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from mufinder.app.transition_state_explorer_widget import RECLASSIFY_ALREADY_TEXT
        from mufinder.domain.models import STOPPING_SITE_TRANSITION_STATE_ORIGIN
        from mufinder.services.stopping_sites import set_site_notes

        chooser = _chooser_with_catalogued_stopping_site(qapp, tmp_path)
        explorer = chooser.explorer
        document = chooser.document
        record_id = chooser.record.id
        set_site_notes(document, record_id, "Keep this note")
        try:
            row = _matched_row(explorer)
            explorer._candidates_table.selectRow(row)
            qapp.processEvents()
            selected = explorer.active_candidate_state().candidate.unwrapped_fractional_position
            card = explorer._verdict_card.sentence_label
            assert "Catalogued stopping site 'Site X' is here." in card.text()
            _answer_confirmations(monkeypatch, True)

            explorer._reclassify_site_button.click()
            qapp.processEvents()

            record = document.stopping_sites[record_id]
            assert record.origin_kind == STOPPING_SITE_TRANSITION_STATE_ORIGIN
            assert (record.name, record.notes) == ("Site X", "Keep this note")
            assert chooser.refreshed == [True]
            assert len(chooser.persisted) == 1
            assert chooser.statuses[-1] == "Marked 'Site X' as a transition state"
            # The same hop and candidate stay shown, and the card follows the catalogue.
            assert explorer.selected_hop_key() == "source-key"
            state = explorer.active_candidate_state()
            assert state.candidate.unwrapped_fractional_position == selected
            assert "Catalogued transition state 'Site X' is here." in card.text()
            button = explorer._reclassify_site_button
            assert not button.isEnabled()
            assert button.toolTip() == RECLASSIFY_ALREADY_TEXT.format(name="Site X")
            # Linking is its own step: the record is listed and selected for Link to this hop.
            assert not chooser.definition.parameters["configuration"].get("row_settings")
            assert explorer.selected_saved_site_id() == str(record_id)
            link = chooser.widget.choose_dialog._link_button
            assert link.isEnabled()

            link.click()
            qapp.processEvents()

            projection = chooser.controller.hop_projection("source-key")
            assert projection.link.site_id == record_id
            assert projection.link.stale_reason == ""
            chooser.service.save_project(document)
            reopened = chooser.service.load_project(document.project_root)
            reloaded = reopened.stopping_sites[record_id]
            assert reloaded.origin_kind == STOPPING_SITE_TRANSITION_STATE_ORIGIN
            assert (reloaded.name, reloaded.notes) == ("Site X", "Keep this note")
            reopened_definition = reopened.calculations[chooser.definition.id]
            settings = reopened_definition.parameters["configuration"]["row_settings"]["source-key"]
            assert settings["saddle_site_id"] == str(record_id)
        finally:
            _close_chooser(chooser.widget, qapp)

    def test_a_refused_reclassification_says_why_and_changes_nothing(
        self, qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from mufinder.domain.models import STOPPING_SITE_SINGLE_RELAXATION_ORIGIN
        import mufinder.services.site_reclassification as reclassification
        from mufinder.services.stopping_sites import SiteKindChangePreview

        reason = "This site has no underlying muon site record to reclassify."
        chooser = _chooser_with_catalogued_stopping_site(qapp, tmp_path)
        explorer = chooser.explorer
        try:
            explorer._candidates_table.selectRow(_matched_row(explorer))
            qapp.processEvents()
            assert explorer._reclassify_site_button.isEnabled()

            def _refuse(_document, site_id, target_kind):
                return SiteKindChangePreview(
                    site_id, "stopping_site", target_kind, can_change=False, reason=reason
                )

            monkeypatch.setattr(reclassification, "preview_stopping_site_kind_change", _refuse)
            asked = _answer_confirmations(monkeypatch, True)
            # The catalogue changes meanwhile: the button says why it cannot.
            chooser.controller.refresh_view()
            qapp.processEvents()
            assert not explorer._reclassify_site_button.isEnabled()
            assert explorer._reclassify_site_button.toolTip() == reason

            # Asked anyway (as a press raced with the change would), it says why.
            assert not chooser.controller.reclassify_site_as_transition_state(
                "source-key", chooser.record.source_key
            )
            assert chooser.warnings == [("Cannot reclassify site", reason)]
            assert asked == []
            record = chooser.document.stopping_sites[chooser.record.id]
            assert record.origin_kind == STOPPING_SITE_SINGLE_RELAXATION_ORIGIN
        finally:
            _close_chooser(chooser.widget, qapp)


class TestEnergyBarriersWidgetReclassificationEffects:
    def test_reclassifying_the_shown_hop_s_site_says_it_goes_stale(
        self, qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The shown hop's own final site, reclassified: the confirmation says the hop goes
        stale and the chooser shows the hop's plain state."""

        from mufinder.app.transition_state_explorer_widget import RECLASSIFY_HOP_NOT_VALID_TEXT
        from mufinder.app.workflow_controllers.energy_barriers import STALE_HOP_CHOOSER_TEXT
        from mufinder.services.stopping_sites import set_stopping_site_kind, stopping_site_by_key

        chooser = _chooser_with_catalogued_stopping_site(qapp, tmp_path)
        explorer = chooser.explorer
        try:
            (hop,) = [c for c in chooser.controller.candidates() if c.key == "source-key"]
            name = chooser.controller.hop_projection("source-key").name
            asked = _answer_confirmations(monkeypatch, True)

            assert chooser.controller.reclassify_site_as_transition_state(
                "source-key", hop.product.key
            )
            qapp.processEvents()

            assert (
                asked[0]["detail"] == "This changes 1 downstream row. The hop shown will go stale."
            )
            names = asked[0]["detailed_text"].splitlines()
            assert f"Reads stale: Energy Barriers: '{name} · 2.5 Å'" in names
            assert explorer.selected_hop_key() == "source-key"
            assert chooser.controller.hop_projection("source-key").row_state.status == (
                "stale endpoint"
            )
            assert explorer.unavailable_reason_for("source-key") == STALE_HOP_CHOOSER_TEXT
            assert explorer._candidates_table.isHidden()
            assert explorer._candidates_empty_label.text() == STALE_HOP_CHOOSER_TEXT
            assert not explorer._save_ts_button.isEnabled()
            assert not explorer._reclassify_site_button.isEnabled()
            assert explorer._reclassify_site_button.toolTip() == RECLASSIFY_HOP_NOT_VALID_TEXT
            # The reclassified site is selected, but a stale hop takes no link.
            final = stopping_site_by_key(chooser.document, hop.product.key)
            assert explorer.selected_saved_site_id() == str(final.id)
            link = chooser.widget.choose_dialog._link_button
            assert not link.isEnabled()
            assert link.toolTip() == (
                "This hop is not valid, so no transition state can be linked to it."
            )

            # Marked as a stopping site again (in the Site catalogue), the hop's candidates
            # come back without a new search.
            set_stopping_site_kind(chooser.document, final.id, "stopping_site")
            chooser.controller.refresh_view()
            qapp.processEvents()
            assert explorer.unavailable_reason_for("source-key") == ""
            assert explorer._candidates_table.rowCount() > 0
            assert not explorer._candidates_table.isHidden()
            # The buttons follow at once, without another selection.
            assert explorer._reclassify_site_button.toolTip() != RECLASSIFY_HOP_NOT_VALID_TEXT
            assert link.toolTip() != (
                "This hop is not valid, so no transition state can be linked to it."
            )
        finally:
            _close_chooser(chooser.widget, qapp)

    def test_a_hop_with_a_completed_band_keeps_it_when_its_site_is_reclassified(
        self, qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A hop with a finished band keeps its band and its status, as its row does, so the
        confirmation does not call it stale and the chooser still offers its candidates."""

        from mufinder.services.project_service import ProjectService
        from tests.support.energy_barriers import add_band

        def _band(document, definition) -> None:
            job, _result = add_band(ProjectService(), document)
            definition.parameters["job_ids_by_label"]["source-key"] = str(job.id)

        chooser = _chooser_with_catalogued_stopping_site(qapp, tmp_path, before_opening=_band)
        explorer = chooser.explorer
        try:
            (hop,) = [c for c in chooser.controller.candidates() if c.key == "source-key"]
            before = chooser.controller.hop_projection("source-key")
            assert before.band_key
            asked = _answer_confirmations(monkeypatch, True)

            assert chooser.controller.reclassify_site_as_transition_state(
                "source-key", hop.product.key
            )
            qapp.processEvents()

            assert asked[0]["detail"] == "No downstream row changes status."
            assert asked[0]["detailed_text"].splitlines()[-1] == (
                "Completed downstream results are kept"
            )
            after = chooser.controller.hop_projection("source-key")
            assert (after.band_key, after.band_job_id) == (before.band_key, before.band_job_id)
            assert after.row_state.status == before.row_state.status
            assert explorer.unavailable_reason_for("source-key") == ""
            assert explorer._candidates_table.rowCount() > 0
        finally:
            _close_chooser(chooser.widget, qapp)

    def test_a_muonium_hop_reclassifies_its_own_charge_state_s_site_only(
        self, qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from mufinder.domain.models import (
            STOPPING_SITE_SINGLE_RELAXATION_ORIGIN,
            STOPPING_SITE_TRANSITION_STATE_ORIGIN,
        )

        chooser = _chooser_with_catalogued_stopping_site(qapp, tmp_path, charge_state="muonium")
        explorer = chooser.explorer
        document = chooser.document
        muon_site_id = chooser.record.representative_site_id
        (positive,) = [
            record
            for record in document.stopping_sites.values()
            if record.representative_site_id == muon_site_id
            and record.charge_state == "positive_muon"
        ]
        try:
            explorer._candidates_table.selectRow(_matched_row(explorer))
            qapp.processEvents()
            assert chooser.record.charge_state == "muonium"
            _answer_confirmations(monkeypatch, True)

            explorer._reclassify_site_button.click()
            qapp.processEvents()

            assert document.stopping_sites[chooser.record.id].origin_kind == (
                STOPPING_SITE_TRANSITION_STATE_ORIGIN
            )
            # The positive muon's relaxation of the same site stays a stopping site.
            assert document.stopping_sites[positive.id].origin_kind == (
                STOPPING_SITE_SINGLE_RELAXATION_ORIGIN
            )
            assert "Catalogued transition state 'Site X' is here." in (
                explorer._verdict_card.sentence_label.text()
            )
        finally:
            _close_chooser(chooser.widget, qapp)

    def test_a_failed_autosave_after_reclassifying_keeps_its_message(
        self, qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import dataclasses

        chooser = _chooser_with_catalogued_stopping_site(qapp, tmp_path)
        explorer = chooser.explorer
        try:
            failures: list[str] = []

            def fail(**kwargs):
                failures.append(kwargs["failure_message"])
                return False

            controller = chooser.controller
            controller._context = dataclasses.replace(controller._context, persist_ui_state=fail)
            explorer._candidates_table.selectRow(_matched_row(explorer))
            qapp.processEvents()
            _answer_confirmations(monkeypatch, True)

            explorer._reclassify_site_button.click()
            qapp.processEvents()

            assert failures == ["The site was reclassified, but autosave failed."]
            # No success message hides the failure; the pages still follow the change.
            assert "Marked 'Site X' as a transition state" not in chooser.statuses
            assert chooser.refreshed == [True]
            assert "Catalogued transition state 'Site X' is here." in (
                explorer._verdict_card.sentence_label.text()
            )
        finally:
            _close_chooser(chooser.widget, qapp)

    def test_reclassifying_from_a_hop_that_is_not_valid_is_refused(
        self, qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The controller checks the hop itself, not only the button's state."""

        chooser = _chooser_with_catalogued_stopping_site(qapp, tmp_path)
        try:
            asked = _answer_confirmations(monkeypatch, True)
            kind = chooser.document.stopping_sites[chooser.record.id].origin_kind

            assert not chooser.controller.reclassify_site_as_transition_state(
                "no-such-hop", chooser.record.source_key
            )

            assert asked == []
            assert chooser.warnings == [
                (
                    "Cannot reclassify site",
                    "This hop is not valid, so it has no candidate to reclassify.",
                )
            ]
            assert chooser.document.stopping_sites[chooser.record.id].origin_kind == kind
        finally:
            _close_chooser(chooser.widget, qapp)

    def test_tabbing_through_the_coordinates_leaves_the_candidate_where_it_was(
        self, qapp, tmp_path: Path
    ) -> None:
        """Focus passing through a coordinate field without typing is no edit: the candidate
        stays where it was found, its catalogue note stays and so does the reclassify button."""

        from PySide6.QtCore import Qt

        from tests.support.qt import focus_widget, open_and_take_focus, press_key

        chooser = _chooser_with_catalogued_stopping_site(qapp, tmp_path)
        explorer = chooser.explorer
        dialog = chooser.widget.choose_dialog
        try:
            explorer._candidates_table.selectRow(_matched_row(explorer))
            qapp.processEvents()
            note = explorer._verdict_card.sentence_label.text()
            assert "Catalogued stopping site 'Site X' is here." in note
            assert explorer._reclassify_site_button.isEnabled()
            position = explorer._active_state.unwrapped_fractional_position
            open_and_take_focus(dialog)
            assert focus_widget(explorer._frac_edits[0])
            visited = []
            for _ in range(40):
                focused = qapp.focusWidget()
                if focused is explorer._reclassify_site_button:
                    break
                visited.append(focused)
                press_key(Qt.Key.Key_Tab)
            assert all(edit in visited for edit in explorer._frac_edits)

            assert explorer._active_state.unwrapped_fractional_position == position
            assert explorer._verdict_card.sentence_label.text() == note
            assert explorer._reclassify_site_button.isEnabled()

            # A position the five-decimal fields cannot show exactly stays where it is too.
            rows = [
                row
                for row in range(explorer._candidates_table.rowCount())
                if any(
                    round(value, 5) != value
                    for value in explorer._candidates[row].unwrapped_fractional_position
                )
            ]
            assert rows
            explorer._candidates_table.selectRow(rows[0])
            qapp.processEvents()
            state = explorer._active_state
            for edit in explorer._frac_edits:
                assert focus_widget(edit)
                press_key(Qt.Key.Key_Tab)
            assert explorer._active_state.unwrapped_fractional_position == (
                state.unwrapped_fractional_position
            )
            assert not any(explorer._active_coords_ang)
        finally:
            _close_chooser(chooser.widget, qapp)
