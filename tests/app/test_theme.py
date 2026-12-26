"""Tests for centralized app theming helpers."""

from __future__ import annotations

from collections import Counter
import dataclasses
import itertools
import json
import math
import os
import re
import subprocess
import sys
import warnings

from matplotlib.figure import Figure
import pytest

from PySide6.QtCore import (
    QCoreApplication,
    QEvent,
    QItemSelectionModel,
    QPoint,
    QRect,
    QSettings,
    QSize,
    Qt,
)
from PySide6.QtGui import QAction, QBrush, QColor, QFont, QFontDatabase, QImage, QKeyEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QAbstractItemView,
    QAbstractScrollArea,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFrame,
    QGroupBox,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QPlainTextEdit,
    QProxyStyle,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QStyle,
    QStyleOptionSlider,
    QStyleOptionTabWidgetFrame,
    QTabBar,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from mufinder.app import theme as theme_module
from mufinder.app import workflow_table_utils


def test_theme_mode_roundtrip() -> None:
    settings = QSettings(
        QSettings.Format.IniFormat, QSettings.Scope.UserScope, "MuFinder", "ThemeRoundtrip"
    )
    settings.clear()

    theme_module.save_theme_mode(settings, theme_module.THEME_DARK)
    assert theme_module.load_theme_mode(settings) == theme_module.THEME_DARK

    theme_module.save_theme_mode(settings, "invalid")
    assert theme_module.load_theme_mode(settings) == theme_module.THEME_SYSTEM


def test_apply_theme_sets_active_palette(qapp) -> None:
    resolved = theme_module.apply_theme(qapp, theme_module.THEME_LIGHT)

    assert resolved == theme_module.THEME_LIGHT
    palette = theme_module.current_palette()
    assert palette.mode == theme_module.THEME_LIGHT
    assert palette.accent == "#C21B1B"
    assert palette.seal_gold == "#A37604"

    stylesheet = qapp.styleSheet()
    assert theme_module.heading_font_family() in stylesheet
    assert "QFrame#projectTreePanel" in stylesheet
    assert "QLabel#projectTreePanelTitle" in stylesheet
    assert "QFrame#projectTreePanelBody" in stylesheet
    assert "QFrame#jobDashboardHeader" in stylesheet
    assert "QMainWindow::separator {" in stylesheet
    assert "QMainWindow::separator:hover" in stylesheet
    assert 'QToolButton#jobSummaryCount[jobState="running"]' in stylesheet
    assert "QToolButton#jobSummaryCount:checked" in stylesheet
    assert "QToolButton#jobSummaryShowAll" in stylesheet
    assert 'QTableWidget[squareTopCorners="true"]' in stylesheet
    assert "QListView#projectNavigatorList" in stylesheet
    # The navigator paints its own rows: the tree's rules and arrow images are gone.
    assert "workflowTree" not in stylesheet
    assert "projectHomeButton" not in stylesheet
    assert "QToolButton#sectionToggleButton" in stylesheet
    assert "QToolButton#mufinderHelpButton" in stylesheet
    assert "QToolButton#mufinderCheckedToolButton" in stylesheet
    assert "QFrame#mufinderOptionCard" in stylesheet
    assert "QWidget#mufinderInlineGroup" in stylesheet
    assert 'QTreeWidget[squareTopCorners="true"]' in stylesheet
    assert "QComboBox::drop-down" in stylesheet
    assert "QComboBox::down-arrow" in stylesheet
    assert "QSpinBox::up-button" in stylesheet
    assert "QSpinBox::up-arrow" in stylesheet
    assert "QDoubleSpinBox::up-button" in stylesheet
    assert "QDoubleSpinBox::up-arrow" in stylesheet
    assert "QGroupBox#muonGenerationSetupCard" in stylesheet
    assert 'QWidget#randomSeparationChoice[active="true"]' in stylesheet
    assert "QDialog#clusterPositionsDialog" in stylesheet
    assert "QWidget#clusterPositionsCard" in stylesheet
    assert "QFrame#connectedToleranceScanPanel" in stylesheet
    assert "QTabWidget#jobTableTabs" in stylesheet
    assert "QTabWidget#jobTableTabs QTabBar" in stylesheet
    assert "QTabWidget#analysisWorkspaceTabs" in stylesheet
    assert "QTabWidget#analysisWorkspaceTabs QTabBar" in stylesheet
    assert "QDialog#muonChargeStateDialog" in stylesheet
    assert "QWidget#muonChargeStateCard" in stylesheet
    assert "QProgressBar#muonGenerationProgress" in stylesheet
    assert 'QProgressBar#muonGenerationProgress[generationState="complete"]::chunk' in stylesheet
    assert qapp.font().family() == theme_module.body_font_family()
    # The default font must be sized in pixels, not points: stylesheet sizes
    # are all px, and pt-to-px conversion differs between macOS (72 dpi) and
    # Windows (96 dpi), which previously inflated Windows body text by ~33%.
    assert qapp.font().pixelSize() == 11
    assert qapp.font().pointSize() == -1


def test_adjust_font_size_handles_pixel_point_and_unsized_fonts(qapp) -> None:
    from PySide6.QtGui import QFont

    pixel_font = QFont()
    pixel_font.setPixelSize(11)
    theme_module.adjust_font_size(pixel_font, 2)
    assert pixel_font.pixelSize() == 13

    point_font = QFont()
    point_font.setPointSize(10)
    theme_module.adjust_font_size(point_font, -1)
    assert point_font.pointSize() == 9

    clamped = QFont()
    clamped.setPixelSize(10)
    theme_module.adjust_font_size(clamped, -5, minimum=9)
    assert clamped.pixelSize() == 9


def test_bundled_font_assets_exist() -> None:
    font_dir = theme_module._bundled_font_dir()

    assert font_dir.is_dir()
    expected = {
        "Inter-Regular.ttf",
        "Inter-Medium.ttf",
        "Inter-SemiBold.ttf",
        "Inter-Bold.ttf",
        "Fraunces-Regular.ttf",
        "Fraunces-SemiBold.ttf",
        "Fraunces-Bold.ttf",
    }
    present = {path.name for path in font_dir.glob("*.ttf")}
    assert expected <= present
    # OFL license text must ship alongside the fonts for redistribution.
    licenses = {path.name for path in font_dir.glob("*.txt")}
    assert {"Inter-OFL.txt", "Fraunces-OFL.txt"} <= licenses


def test_ensure_fonts_loaded_registers_bundled_families(qapp) -> None:
    theme_module.ensure_fonts_loaded()

    families = set(QFontDatabase.families())
    assert theme_module._BUNDLED_BODY_FAMILY in families
    assert theme_module._BUNDLED_HEADING_FAMILY in families
    # Idempotent: calling again is a no-op and keeps the families present.
    theme_module.ensure_fonts_loaded()
    assert theme_module._BUNDLED_HEADING_FAMILY in set(QFontDatabase.families())


def test_ensure_fonts_loaded_registers_bundled_files_even_when_family_present(
    qapp, monkeypatch
) -> None:
    # A host machine may already expose families named "Inter"/"Fraunces". The
    # loader must still register the pinned bundled files (so the shipped weights
    # drive the look) instead of deferring to whatever the host has installed.
    theme_module.ensure_fonts_loaded()
    assert theme_module._BUNDLED_BODY_FAMILY in set(QFontDatabase.families())

    theme_module._FONTS_LOADED = False
    registered: list[str] = []
    real_add = QFontDatabase.addApplicationFont

    def _spy(path: str) -> int:
        registered.append(path)
        return real_add(path)

    monkeypatch.setattr(QFontDatabase, "addApplicationFont", _spy)
    # If the loader ever enumerates the font DB on the hot path, fail loudly.
    monkeypatch.setattr(
        QFontDatabase,
        "families",
        staticmethod(
            lambda *a, **k: pytest.fail("ensure_fonts_loaded must not enumerate families")
        ),
    )

    theme_module.ensure_fonts_loaded()

    assert registered, "bundled font files must be registered regardless of host fonts"
    assert all(path.endswith(".ttf") for path in registered)
    assert theme_module._FONTS_LOADED is True

    # Subsequent calls short-circuit without touching the font database again.
    registered.clear()
    theme_module.ensure_fonts_loaded()
    assert registered == []


def test_apply_theme_uses_bundled_typography(qapp) -> None:
    theme_module.apply_theme(qapp, theme_module.THEME_LIGHT)

    assert theme_module.body_font_family() == theme_module._BUNDLED_BODY_FAMILY
    assert theme_module.heading_font_family() == theme_module._BUNDLED_HEADING_FAMILY
    assert qapp.font().family() == theme_module._BUNDLED_BODY_FAMILY


def test_apply_base_style_forces_fusion(qapp) -> None:
    previous_sheet = qapp.styleSheet()
    try:
        qapp.setStyleSheet("")  # drop the wrapper so the base style is observable
        theme_module._BASE_STYLE_APP = None
        theme_module.apply_base_style(qapp)

        assert qapp.style().baseStyle().metaObject().className() == "QFusionStyle"
        # Marked applied so a redundant second call is skipped (avoids re-polish).
        assert theme_module._BASE_STYLE_APP is qapp
        assert theme_module._BASE_STYLE_INSTANCE is not None
        theme_module.apply_base_style(qapp)
        assert theme_module._BASE_STYLE_APP is qapp
    finally:
        qapp.setStyleSheet(previous_sheet)


def test_apply_base_style_heals_after_external_style_replacement_with_stylesheet(
    restore_app_theme,
) -> None:
    from PySide6.QtWidgets import QStyleFactory
    import shiboken6

    qapp = restore_app_theme
    theme_module.apply_theme(qapp, theme_module.THEME_LIGHT)
    assert qapp.styleSheet()
    original_instance = theme_module._BASE_STYLE_INSTANCE
    assert original_instance is not None
    assert shiboken6.isValid(original_instance)

    # Replacing the style while keeping the stylesheet destroys the underlying _MuFinderStyle.
    qapp.setStyle(QStyleFactory.create("Fusion"))
    assert qapp.styleSheet()
    assert not shiboken6.isValid(original_instance)

    # apply_base_style detects the invalid instance and reinstalls _MuFinderStyle.
    theme_module.apply_base_style(qapp)
    reinstalled = theme_module._BASE_STYLE_INSTANCE
    assert theme_module._BASE_STYLE_APP is qapp
    assert reinstalled is not None
    assert shiboken6.isValid(reinstalled)
    assert isinstance(reinstalled, theme_module._MuFinderStyle)

    # A second call is a no-op keeping the same live instance.
    theme_module.apply_base_style(qapp)
    assert theme_module._BASE_STYLE_INSTANCE is reinstalled


def test_apply_theme_styles_checkbox_and_radio_indicators(qapp) -> None:
    theme_module.apply_theme(qapp, theme_module.THEME_LIGHT)
    stylesheet = qapp.styleSheet()
    accent = theme_module.current_palette().accent

    # Indicators are explicitly styled (so they render identically on every OS
    # via Fusion) and tinted with the brand accent rather than left Fusion-gray.
    assert "QCheckBox::indicator" in stylesheet
    assert "QRadioButton::indicator" in stylesheet
    assert "QCheckBox::indicator:checked" in stylesheet
    assert "QRadioButton::indicator:checked" in stylesheet
    assert "QCheckBox::indicator:indeterminate" in stylesheet
    assert accent in stylesheet  # accent fill/border on the checked indicators
    # Checkable item-view rows get the same branded indicators as form widgets.
    assert "QTreeView::indicator:checked" in stylesheet
    assert "QTableView::indicator:checked" in stylesheet
    # Disabled+checked uses a muted tick instead of the low-contrast white one.
    assert "QCheckBox::indicator:checked:disabled" in stylesheet


@pytest.mark.parametrize("palette_factory", ["light_palette", "dark_palette"])
@pytest.mark.parametrize("state, kind", [("checked", "check"), ("indeterminate", "dash")])
def test_a_disabled_ticked_box_draws_its_mark_in_the_disabled_colour(
    qapp, palette_factory: str, state: str, kind: str
) -> None:
    palette = getattr(theme_module, palette_factory)()
    stylesheet = theme_module._build_stylesheet(palette)

    rule = stylesheet[stylesheet.index(f"QCheckBox::indicator:{state}:disabled") :]
    glyph = theme_module._indicator_glyph_path(kind, palette.text_disabled)
    assert f'image: url("{glyph}");' in rule[: rule.index("}")]


def test_indicator_glyph_assets_are_generated(qapp) -> None:
    from pathlib import Path

    for kind, colour in (("check", "#FFFFFF"), ("dash", "#FFFFFF"), ("dot", "#E02020")):
        path = Path(theme_module._indicator_glyph_path(kind, colour))
        assert path.exists()
        svg = path.read_text(encoding="utf-8")
        assert svg.startswith("<svg")
        assert colour.lower() in svg.lower()


def test_stylesheet_asset_urls_never_contain_backslashes(qapp, tmp_path, monkeypatch) -> None:
    # Qt's CSS parser treats a backslash inside url("…") as an escape
    # character: on Windows a native path both breaks the image reference and
    # corrupts parsing of every rule after it (dropping e.g. the heading font
    # rules). Asset paths must therefore always be emitted with forward slashes.
    from pathlib import Path

    # Exercise creation even when an earlier run populated the system temp directory.
    monkeypatch.setattr(theme_module.tempfile, "tempdir", str(tmp_path))
    for direction in ("up", "down", "left", "right"):
        path = theme_module._arrow_asset_path(direction, "#2C2418")
        assert "\\" not in path
        assert Path(path).is_relative_to(tmp_path)
        assert Path(path).exists()

    for kind in ("check", "dash", "dot"):
        path = theme_module._indicator_glyph_path(kind, "#FFFFFF")
        assert "\\" not in path
        assert Path(path).is_relative_to(tmp_path)
        assert Path(path).exists()

    for palette in (theme_module.light_palette(), theme_module.dark_palette()):
        assert "\\" not in theme_module._build_stylesheet(palette)


def test_arrow_asset_supports_left_direction(qapp) -> None:
    from pathlib import Path

    path = Path(theme_module._arrow_asset_path("left", "#E02020"))
    assert path.exists()
    svg = path.read_text(encoding="utf-8")
    assert svg.startswith("<svg")
    assert "#e02020" in svg.lower()


def test_status_brush_uses_palette_tokens(qapp) -> None:
    theme_module.apply_theme(qapp, theme_module.THEME_DARK)

    brush = theme_module.status_brush("failed")
    colour = brush.color().name().lower()

    assert colour == theme_module.current_palette().status_failed.lower()


def test_lifecycle_status_colours_distinguish_ready_queued_and_running(qapp) -> None:
    theme_module.apply_theme(qapp, theme_module.THEME_LIGHT)

    light_palette = theme_module.current_palette()
    assert light_palette.status_ready == "#0268A0"
    assert light_palette.status_queued == "#8F5604"
    assert light_palette.status_running == "#1B58DF"
    assert theme_module.status_brush("ready").color().name().lower() == "#0268a0"
    assert theme_module.status_brush("queued").color().name().lower() == "#8f5604"
    assert theme_module.status_brush("running").color().name().lower() == "#1b58df"

    theme_module.apply_theme(qapp, theme_module.THEME_DARK)

    dark_palette = theme_module.current_palette()
    assert dark_palette.status_ready == "#7DD3FC"
    assert dark_palette.status_queued == "#FBBF24"
    assert dark_palette.status_running == "#60A5FA"
    assert theme_module.status_brush("ready").color().name().lower() == "#7dd3fc"
    assert theme_module.status_brush("queued").color().name().lower() == "#fbbf24"
    assert theme_module.status_brush("running").color().name().lower() == "#60a5fa"


def test_feature_dialog_style_helpers_tag_reusable_widgets(qapp) -> None:
    theme_module.apply_theme(qapp, theme_module.THEME_LIGHT)

    inline = QWidget()
    card = QFrame()
    help_button = QToolButton()
    checked_button = QToolButton()

    theme_module.style_inline_group(inline)
    theme_module.style_option_card(card)
    theme_module.style_help_button(help_button)
    theme_module.style_small_checked_tool_button(checked_button)
    theme_module.set_option_card_state(card, selected=True, unavailable=True)

    assert inline.objectName() == "mufinderInlineGroup"
    assert card.objectName() == "mufinderOptionCard"
    assert card.property("selected") is True
    assert card.property("unavailable") is True
    assert help_button.objectName() == "mufinderHelpButton"
    assert checked_button.objectName() == "mufinderCheckedToolButton"


def test_dark_palette_uses_night_expedition_accent(qapp) -> None:
    theme_module.apply_theme(qapp, theme_module.THEME_DARK)

    palette = theme_module.current_palette()

    assert palette.accent == "#E8A838"
    assert palette.seal_gold == "#D4A853"


def _filled_table(*, row_header: bool = False) -> QTableWidget:
    table = QTableWidget(0, 0)
    table.verticalHeader().setVisible(row_header)
    return table


def _tabs_with(style, page: QWidget) -> QTabWidget:
    tabs = QTabWidget()
    style(tabs)
    tabs.addTab(page, "One")
    return tabs


def _job_table_tabs() -> QTabWidget:
    from mufinder.app.workflow_table_utils import JobTableTabs, create_workflow_table

    tabs = JobTableTabs()
    tabs.add_table(create_workflow_table(("A", "B")), "One")
    return tabs


def _navigator_panel() -> QWidget:
    from mufinder.app.project_navigator import ProjectNavigator

    return ProjectNavigator()


#: Every kind of rounded frame that holds something square, and the frame's corner radius.
_ROUNDED_FRAMES = {
    "table": (_filled_table, theme_module.RADIUS.control),
    "table with row header": (
        lambda: _filled_table(row_header=True),
        theme_module.RADIUS.control,
    ),
    "tree": (QTreeWidget, theme_module.RADIUS.control),
    "list": (QListWidget, theme_module.RADIUS.control),
    "job table tabs": (_job_table_tabs, theme_module.RADIUS.control),
    "shared tabs": (
        lambda: _tabs_with(theme_module.style_tab_widget, QWidget()),
        theme_module.RADIUS.control,
    ),
    "analysis tabs": (
        lambda: _tabs_with(lambda tabs: tabs.setObjectName("analysisWorkspaceTabs"), QWidget()),
        theme_module.RADIUS.control,
    ),
    "quantum tabs": (
        lambda: _tabs_with(lambda tabs: tabs.setObjectName("quantumAnalysisTabs"), QWidget()),
        theme_module.RADIUS.control,
    ),
    "project navigator": (_navigator_panel, theme_module.RADIUS.card),
}


def _fill_item_view(view: QWidget, *, rows: bool, columns: bool) -> None:
    """Give ``view`` more rows and columns than fit, or a few that do."""

    row_count = 60 if rows else 2
    column_count = 30 if columns else 2
    text = "x" * (400 if columns else 1)
    if isinstance(view, QTableWidget):
        view.setRowCount(row_count)
        view.setColumnCount(column_count)
        view.horizontalHeader().setDefaultSectionSize(60)
    elif isinstance(view, QTreeWidget):
        view.setColumnCount(1)
        view.header().setStretchLastSection(False)
        view.setColumnWidth(0, 2000 if columns else 60)
        view.addTopLevelItems([QTreeWidgetItem([text]) for _ in range(row_count)])
    elif isinstance(view, QListWidget):
        view.addItems([text] * row_count)


def _rounded_frame_and_content(widget: QWidget) -> tuple[QWidget, QRect, list[QWidget]]:
    """Return the widget that paints the frame, the frame in it and what it must not cover.

    The focus ring, the tab bar and its corner button lie over a frame on purpose.
    """

    from mufinder.app.workflow_table_utils import JobTableTabs

    if isinstance(widget, JobTableTabs):
        widget = widget.currentWidget()
    if isinstance(widget, QTabWidget):
        option = QStyleOptionTabWidgetFrame()
        widget.initStyleOption(option)
        pane = widget.style().subElementRect(QStyle.SubElement.SE_TabWidgetTabPane, option, widget)
        return widget, pane, [widget.currentWidget()]
    if not isinstance(widget, QAbstractScrollArea):
        body = widget.findChild(QWidget, "projectTreePanelBody")
        return body, body.rect(), [body.findChild(QWidget, "projectNavigatorList")]
    content = [widget.viewport(), widget.verticalScrollBar(), widget.horizontalScrollBar()]
    content += widget.findChildren(QHeaderView)
    return widget, widget.rect(), [part for part in content if part.isVisible()]


def _corners_crossed(frame: QRect, part: QRect, radius: int, *, square_top: bool) -> list[str]:
    """Name the corners of ``frame`` whose 1 px border arc ``part`` paints over."""

    left, right = part.left() - frame.left(), frame.right() - part.right()
    top, bottom = part.top() - frame.top(), frame.bottom() - part.bottom()
    corners = {"bottom left": (left, bottom), "bottom right": (right, bottom)}
    if not square_top:
        corners |= {"top left": (left, top), "top right": (right, top)}
    return [
        name
        for name, (x, y) in corners.items()
        if x < radius and y < radius and math.hypot(radius - x, radius - y) > radius - 1
    ]


@pytest.mark.parametrize("mode", [theme_module.THEME_LIGHT, theme_module.THEME_DARK])
@pytest.mark.parametrize(
    ("kind", "rows", "columns"),
    [
        (kind, rows, columns)
        for kind in _ROUNDED_FRAMES
        # Only a view of rows gets scroll bars here.
        for rows, columns in (
            itertools.product((False, True), repeat=2)
            if kind in {"table", "table with row header", "tree", "list", "job table tabs"}
            else [(False, False)]
        )
    ],
)
def test_content_stays_inside_the_corners_of_its_rounded_frame(
    restore_app_theme, kind: str, rows: bool, columns: bool, mode: str
) -> None:
    """A stylesheet rounds a frame but never clips its children, so they start inside its arc."""

    qapp = restore_app_theme
    theme_module.apply_theme(qapp, mode)
    build, radius = _ROUNDED_FRAMES[kind]
    widget = build()
    view = widget.currentWidget() if kind == "job table tabs" else widget
    _fill_item_view(view, rows=rows, columns=columns)
    widget.resize(360, 240)
    widget.show()
    qapp.processEvents()

    owner, frame, content = _rounded_frame_and_content(widget)
    if isinstance(view, QAbstractItemView):
        assert view.verticalScrollBar().isVisible() is rows
        assert view.horizontalScrollBar().isVisible() is columns

    assert content
    crossed = {
        f"{type(part).__name__} {part.objectName()}": corners
        for part in content
        if (
            corners := _corners_crossed(
                frame,
                QRect(part.mapTo(owner, QPoint(0, 0)), part.size()),
                radius,
                # The navigator's body continues a title strip, which has the top corners.
                square_top=kind == "project navigator",
            )
        )
    }
    assert crossed == {}


@pytest.mark.parametrize("mode", [theme_module.THEME_LIGHT, theme_module.THEME_DARK])
def test_a_full_job_table_leaves_its_frame_corners_as_an_empty_one_does(
    restore_app_theme, mode: str
) -> None:
    qapp = restore_app_theme
    theme_module.apply_theme(qapp, mode)
    ratio = 2
    images = []
    for full in (False, True):
        tabs = _job_table_tabs()
        table = tabs.currentWidget()
        table.horizontalHeader().setVisible(full)
        if full:
            _fill_item_view(table, rows=True, columns=True)
            table.selectRow(0)
        tabs.resize(360, 240)
        tabs.show()
        qapp.processEvents()
        image = QImage(table.size() * ratio, QImage.Format.Format_ARGB32)
        image.setDevicePixelRatio(ratio)
        image.fill(Qt.GlobalColor.transparent)
        table.render(image)
        images.append(image)

    empty, full_image = images
    assert empty.size() == full_image.size()
    radius = theme_module.RADIUS.control * ratio
    # The border's arc and everything outside it, in the square each corner takes up.
    arc = [
        (x, y)
        for x in range(radius)
        for y in range(radius)
        if math.hypot(radius - x - 0.5, radius - y - 0.5) >= radius - ratio
    ]
    right, bottom = empty.width() - 1, empty.height() - 1
    changed = [
        (px, py)
        for x, y in arc
        for px, py in ((x, y), (right - x, y), (x, bottom - y), (right - x, bottom - y))
        if empty.pixel(px, py) != full_image.pixel(px, py)
    ]
    assert changed == []


@pytest.mark.parametrize("mode", [theme_module.THEME_LIGHT, theme_module.THEME_DARK])
@pytest.mark.parametrize("kind", [kind for kind in _ROUNDED_FRAMES if kind.endswith("tabs")])
def test_the_first_tab_runs_straight_into_the_frame_below_it(
    restore_app_theme, kind: str, mode: str
) -> None:
    qapp = restore_app_theme
    theme_module.apply_theme(qapp, mode)
    palette = theme_module.current_palette()
    build, radius = _ROUNDED_FRAMES[kind]
    tabs = build()
    tabs.resize(360, 240)
    tabs.show()
    qapp.processEvents()

    owner, frame, _content = _rounded_frame_and_content(tabs)
    frame = QRect(owner.mapTo(tabs, frame.topLeft()), frame.size())
    image = QImage(tabs.size(), QImage.Format.Format_ARGB32)
    image.fill(Qt.GlobalColor.transparent)
    tabs.render(image)

    line = {QColor(palette.border).rgba(), QColor(palette.accent).rgba()}
    breaks = [
        y
        for y in range(frame.top() - radius, frame.top() + 2 * radius)
        if image.pixel(frame.left(), y) not in line
    ]
    assert breaks == []
    # The corners with no tab on them stay round.
    for corner in (frame.topRight(), frame.bottomLeft(), frame.bottomRight()):
        assert image.pixel(corner) not in line


def test_use_square_top_table_corners_squares_only_the_top(qapp) -> None:
    table = QTableWidget(0, 1)
    tree = QTreeWidget()
    for view in (table, tree):
        theme_module.use_square_top_table_corners(view)
        assert view.property("squareTopCorners") == "true"


def test_style_tab_widget_uses_the_shared_tab_rules(qapp) -> None:
    from PySide6.QtWidgets import QTabWidget

    tabs = QTabWidget()
    tabs.addTab(QWidget(), "A long tab title")
    theme_module.style_tab_widget(tabs)

    assert tabs.objectName() == "mufinderTabs"
    assert tabs.tabBar().expanding() is False
    assert tabs.elideMode() == Qt.TextElideMode.ElideRight
    stylesheet = theme_module._build_stylesheet(theme_module.light_palette())
    assert "QTabWidget#mufinderTabs QTabBar::tab:selected" in stylesheet
    assert "QTabWidget#mufinderTabs > QStackedWidget > QWidget" in stylesheet


@pytest.mark.parametrize("mode", ["light", "dark"])
def test_a_disabled_tab_does_not_look_like_an_unselected_one(restore_app_theme, mode: str) -> None:
    from PySide6.QtWidgets import QTabWidget

    qapp = restore_app_theme
    theme_module.apply_theme(qapp, mode)
    tabs = QTabWidget()
    for _ in range(4):
        tabs.addTab(QWidget(), "Same text")
    theme_module.style_tab_widget(tabs)
    tabs.setCurrentIndex(0)
    tabs.setTabEnabled(2, False)
    tabs.resize(480, 120)
    tabs.show()
    qapp.processEvents()
    bar = tabs.tabBar()
    # The widget behind the bar is painted too, so the text is drawn on an opaque fill.
    image = tabs.grab().toImage()
    ratio = image.devicePixelRatio()
    origin = bar.mapTo(tabs, bar.rect().topLeft())

    def distance(first: QColor, second: QColor) -> int:
        return max(
            abs(first.red() - second.red()),
            abs(first.green() - second.green()),
            abs(first.blue() - second.blue()),
        )

    def ink(index: int) -> QColor:
        """The tab's text colour: the pixel inside its padding furthest from its fill."""

        rect = bar.tabRect(index).translated(origin)
        rect = rect.adjusted(
            theme_module.SPACING.lg, theme_module.SPACING.sm, -theme_module.SPACING.lg, -1
        )
        pixels = [
            image.pixelColor(int(x * ratio), int(y * ratio))
            for x in range(rect.left(), rect.right())
            for y in range(rect.top(), rect.bottom())
        ]
        fill = QColor.fromRgb(Counter(pixel.rgb() for pixel in pixels).most_common(1)[0][0])
        return max(pixels, key=lambda pixel: abs(pixel.lightness() - fill.lightness()))

    palette = theme_module.current_palette()
    # The unselected tab's text is muted; the disabled tab's is the disabled colour.
    assert distance(ink(1), QColor(palette.text_muted)) <= 12
    assert distance(ink(2), QColor(palette.text_disabled)) <= 12
    tabs.close()


def test_checkboxes_and_radio_buttons_take_their_parent_background(qapp) -> None:
    stylesheet = theme_module._build_stylesheet(theme_module.light_palette())

    assert "QLabel, QCheckBox, QRadioButton {\n        background: transparent;" in stylesheet


@pytest.mark.parametrize("palette_factory", ["light_palette", "dark_palette"])
def test_disabled_menu_items_take_the_disabled_colour_and_are_never_highlighted(
    qapp, palette_factory: str
) -> None:
    palette = getattr(theme_module, palette_factory)()
    stylesheet = theme_module._build_stylesheet(palette)

    rule = stylesheet[stylesheet.index("QMenu::item:disabled, QMenu::item:disabled:selected") :]
    block = rule[: rule.index("}")]
    assert f"color: {palette.text_disabled};" in block
    assert "background: transparent;" in block
    # Declared after the hover highlight, so it wins for a hovered disabled item.
    assert stylesheet.index("QMenu::item:selected {") < stylesheet.index("QMenu::item:disabled")


@pytest.mark.parametrize("palette_factory", ["light_palette", "dark_palette"])
def test_a_disabled_link_button_loses_its_heavier_text(qapp, palette_factory: str) -> None:
    palette = getattr(theme_module, palette_factory)()
    stylesheet = theme_module._build_stylesheet(palette)

    rule = stylesheet[stylesheet.index("QPushButton#linkButton:disabled {") :]
    block = rule[: rule.index("}")]
    assert "font-weight: normal;" in block
    # Declared after the enabled rule, so it wins for a disabled link.
    assert stylesheet.index("QPushButton#linkButton {") < stylesheet.index(
        "QPushButton#linkButton:disabled {"
    )


@pytest.mark.parametrize("mode", [theme_module.THEME_LIGHT, theme_module.THEME_DARK])
def test_disabled_inputs_and_labels_take_the_disabled_text_colour(qapp, mode: str) -> None:
    from PySide6.QtGui import QPalette
    from PySide6.QtWidgets import QLabel, QLineEdit, QWidget

    theme_module.apply_theme(qapp, mode)
    try:
        disabled_text = QColor(theme_module.current_palette().text_disabled)
        surface_alt = QColor(theme_module.current_palette().bg_surface_alt)
        container = QWidget()
        label = QLabel("Normal (h k l)", container)
        edit = QLineEdit("1", container)
        container.setEnabled(False)
        for widget in (label, edit):
            widget.ensurePolished()

        disabled = QPalette.ColorGroup.Disabled
        assert label.palette().color(disabled, QPalette.ColorRole.WindowText) == disabled_text
        assert edit.palette().color(disabled, QPalette.ColorRole.Text) == disabled_text
        assert edit.palette().color(disabled, QPalette.ColorRole.Base) == surface_alt
        container.deleteLater()
    finally:
        theme_module.apply_theme(qapp, theme_module.THEME_LIGHT)


@pytest.mark.parametrize("mode", [theme_module.THEME_LIGHT, theme_module.THEME_DARK])
def test_selected_rows_and_tooltips_follow_the_theme(restore_app_theme, mode: str) -> None:
    from PySide6.QtGui import QPalette
    from PySide6.QtWidgets import QToolTip

    qapp = restore_app_theme
    theme_module.apply_theme(qapp, mode)
    palette = theme_module.current_palette()
    on_accent = QColor(theme_module.text_on_accent(palette))
    assert qapp.palette().color(QPalette.ColorRole.Highlight) == QColor(palette.accent)
    for group in (QPalette.ColorGroup.Active, QPalette.ColorGroup.Inactive):
        assert qapp.palette().color(group, QPalette.ColorRole.HighlightedText) == on_accent
    # A tooltip's own palette comes from the desktop, so the theme sets it too.
    tooltip = QToolTip.palette()
    assert tooltip.color(QPalette.ColorRole.ToolTipBase) == QColor(palette.bg_surface)
    assert tooltip.color(QPalette.ColorRole.ToolTipText) == QColor(palette.text_primary)
    rule = qapp.styleSheet()[qapp.styleSheet().index("QToolTip {") :]
    assert f"background: {palette.bg_surface};" in rule[: rule.index("}")]


@pytest.mark.parametrize("mode", [theme_module.THEME_LIGHT, theme_module.THEME_DARK])
def test_style_plot_axes_paints_axis_in_the_active_palette(qapp, mode: str) -> None:
    from matplotlib.colors import to_rgba
    from matplotlib.figure import Figure

    theme_module.apply_theme(qapp, mode)
    palette = theme_module.current_palette()
    axis = Figure().add_subplot(111)
    axis.set_xlabel("x")

    theme_module.style_plot_axes(axis)
    axis.set_ylabel("y")
    axis.set_title("title")

    assert axis.get_facecolor() == to_rgba(palette.bg_surface_alt)
    assert axis.xaxis.label.get_color() == palette.text_primary
    assert axis.yaxis.label.get_color() == palette.text_primary
    assert axis.title.get_color() == palette.text_primary
    assert all(spine.get_edgecolor() == to_rgba(palette.border) for spine in axis.spines.values())
    tick = axis.xaxis.get_major_ticks()[0]
    assert tick.label1.get_color() == palette.text_primary
    gridline = tick.gridline
    assert gridline.get_visible()
    assert gridline.get_color() == palette.border
    assert gridline.get_alpha() == pytest.approx(0.35)


def test_style_plot_axes_accepts_per_plot_overrides(qapp) -> None:
    from matplotlib.colors import to_rgba
    from matplotlib.figure import Figure

    theme_module.apply_theme(qapp, theme_module.THEME_LIGHT)
    palette = theme_module.current_palette()
    axis = Figure().add_subplot(111)

    theme_module.style_plot_axes(
        axis,
        facecolor=palette.bg_primary,
        tick_color=palette.text_muted,
        tick_labelsize=9,
        grid_alpha=0.45,
        grid_linewidth=0.7,
    )

    assert axis.get_facecolor() == to_rgba(palette.bg_primary)
    tick = axis.yaxis.get_major_ticks()[0]
    assert tick.label1.get_color() == palette.text_muted
    assert tick.label1.get_fontsize() == 9
    assert tick.gridline.get_alpha() == pytest.approx(0.45)
    assert tick.gridline.get_linewidth() == pytest.approx(0.7)


def test_style_plot_legend_paints_frame_and_text(qapp) -> None:
    from matplotlib.colors import to_rgba
    from matplotlib.figure import Figure

    theme_module.apply_theme(qapp, theme_module.THEME_DARK)
    palette = theme_module.current_palette()
    axis = Figure().add_subplot(111)
    axis.plot([0, 1], [0, 1], label="line")
    legend = axis.legend(frameon=True)

    theme_module.style_plot_legend(legend, frame_alpha=0.95)

    frame = legend.get_frame()
    assert frame.get_facecolor()[:3] == to_rgba(palette.bg_surface)[:3]
    assert frame.get_edgecolor()[:3] == to_rgba(palette.border)[:3]
    assert frame.get_alpha() == pytest.approx(0.95)
    assert [text.get_color() for text in legend.get_texts()] == [palette.text_primary]
    theme_module.style_plot_legend(None)


class _DesktopIconsStyle(QProxyStyle):
    """Fusion as a Linux desktop's platform theme sets it: standard buttons get icons."""

    def __init__(self) -> None:
        super().__init__("Fusion")

    def styleHint(self, hint, option=None, widget=None, returnData=None) -> int:  # noqa: N802
        if hint == QStyle.StyleHint.SH_DialogButtonBox_ButtonsHaveIcons:
            return 1
        return super().styleHint(hint, option, widget, returnData)


@pytest.mark.parametrize("mode", [theme_module.THEME_LIGHT, theme_module.THEME_DARK])
def test_apply_theme_keeps_dialog_standard_buttons_plain(qapp, mode) -> None:
    previous_sheet = qapp.styleSheet()
    previous_mode = theme_module.current_palette().mode
    theme_module.apply_theme(qapp, mode)
    # Swap in a desktop-like base style; Qt keeps the app stylesheet on top of it.
    qapp.setStyle(_DesktopIconsStyle())
    widgets = []
    try:
        dialog = QDialog()
        widgets.append(dialog)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            parent=dialog,
        )
        box = QMessageBox(QMessageBox.Icon.Question, "Remove", "Remove it?")
        widgets.append(box)
        box.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)

        standard_buttons = [*buttons.buttons(), *box.buttons()]
        assert len(standard_buttons) == 4
        assert all(button.icon().isNull() for button in standard_buttons)
    finally:
        for widget in widgets:
            widget.deleteLater()
        QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        theme_module._BASE_STYLE_APP = None  # so apply_theme installs its base style again
        theme_module.apply_theme(qapp, previous_mode)
        qapp.setStyleSheet(previous_sheet)


def _icon_colour_count(pixmap, colour: str) -> int:
    """Count the opaque pixels of ``pixmap`` within a small tolerance of ``colour``."""

    target = QColor(colour)
    image = pixmap.toImage()
    return sum(
        1
        for x in range(image.width())
        for y in range(image.height())
        if (pixel := image.pixelColor(x, y)).alpha() > 230
        and max(
            abs(pixel.red() - target.red()),
            abs(pixel.green() - target.green()),
            abs(pixel.blue() - target.blue()),
        )
        <= 12
    )


@pytest.mark.parametrize(
    ("kind", "role", "colour"),
    [
        (QMessageBox.Icon.Information, "info", "text_primary"),
        (QMessageBox.Icon.Warning, "warning", "warning"),
        (QMessageBox.Icon.Critical, "error", "danger"),
        (QMessageBox.Icon.Question, "question", "text_primary"),
    ],
    ids=["information", "warning", "error", "question"],
)
@pytest.mark.parametrize("first", [theme_module.THEME_LIGHT, theme_module.THEME_DARK])
def test_a_message_box_shows_the_familys_icon_and_follows_a_theme_change(
    restore_app_theme, kind, role, colour, first
) -> None:
    from mufinder.app.icons import icon

    second = (
        theme_module.THEME_DARK if first == theme_module.THEME_LIGHT else theme_module.THEME_LIGHT
    )
    theme_module.apply_theme(restore_app_theme, first)
    box = QMessageBox(kind, "Title", "Text")
    try:
        box.show()
        QApplication.processEvents()
        shown = box.findChild(QLabel, "qt_msgboxex_icon_label").pixmap()
        family = icon(role).pixmap(shown.deviceIndependentSize().toSize(), shown.devicePixelRatio())
        assert shown.toImage() == family.toImage()
        before = getattr(theme_module.current_palette(), colour)
        assert _icon_colour_count(shown, before) > 0

        # The box is open while the theme changes: its icon takes the new colour.
        theme_module.apply_theme(restore_app_theme, second)
        QApplication.processEvents()
        after = getattr(theme_module.current_palette(), colour)
        repainted = box.findChild(QLabel, "qt_msgboxex_icon_label").pixmap()
        assert _icon_colour_count(repainted, after) > 0
        assert _icon_colour_count(repainted, before) == 0
    finally:
        box.close()
        box.deleteLater()
        QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def test_a_line_edits_clear_button_is_the_familys_cross(restore_app_theme) -> None:
    from mufinder.app.icons import icon

    theme_module.apply_theme(restore_app_theme, theme_module.THEME_LIGHT)
    edit = QLineEdit()
    edit.setClearButtonEnabled(True)
    (clear,) = [action for action in edit.findChildren(QAction) if not action.icon().isNull()]
    size = QSize(16, 16)

    assert clear.icon().pixmap(size, 1.0).toImage() == icon("remove").pixmap(size, 1.0).toImage()


def test_nuclear_direction_inputs_follow_the_theme(qapp) -> None:
    previous_sheet = qapp.styleSheet()
    try:
        for mode, palette in (
            (theme_module.THEME_LIGHT, theme_module.light_palette()),
            (theme_module.THEME_DARK, theme_module.dark_palette()),
        ):
            theme_module.apply_theme(qapp, mode)
            rule = qapp.styleSheet().split("QLineEdit#nuclearDirectionInput {")[1].split("}")[0]
            assert f"background: {palette.bg_surface};" in rule
            assert f"color: {palette.text_primary};" in rule
    finally:
        theme_module.apply_theme(qapp, theme_module.THEME_LIGHT)
        qapp.setStyleSheet(previous_sheet)


def test_texture_preview_canvas_colours_follow_the_canvas_not_the_theme(qapp) -> None:
    light, dark = theme_module.light_palette(), theme_module.dark_palette()
    previous_sheet = qapp.styleSheet()
    try:
        for mode, palette in (
            (theme_module.THEME_LIGHT, light),
            (theme_module.THEME_DARK, dark),
        ):
            theme_module.apply_theme(qapp, mode)
            light_canvas = theme_module.texture_preview_colors("light")
            dark_canvas = theme_module.texture_preview_colors("dark")

            assert light_canvas.surround == dark_canvas.surround == palette.bg_surface
            assert light_canvas.plot_background == "#FFFDF8"
            assert (light_canvas.frame, light_canvas.placeholder_text) == (
                light.border,
                light.text_muted,
            )
            assert light_canvas.zoom_box == light_canvas.magnitude_high == light.accent
            assert light_canvas.positive == light.seal_gold
            assert dark_canvas.plot_background == "#111827"
            assert (dark_canvas.frame, dark_canvas.placeholder_text) == (
                dark.border,
                dark.text_muted,
            )
    finally:
        theme_module.apply_theme(qapp, theme_module.THEME_LIGHT)
        qapp.setStyleSheet(previous_sheet)


@pytest.mark.parametrize("palette", [theme_module.light_palette(), theme_module.dark_palette()])
def test_themed_progress_bar_text_reads_in_every_state(palette) -> None:
    colours = theme_module.progress_bar_colours(palette)

    # A running bar's text lies over the filled part and the empty track.
    assert _contrast_ratio(colours["active"].text, colours["active"].chunk) >= 4.5
    assert _contrast_ratio(colours["active"].text, palette.bg_surface_alt) >= 4.5
    for state in ("complete", "warning"):
        assert _contrast_ratio(colours[state].text, colours[state].chunk) >= 4.5
    assert colours["complete"].chunk == palette.success
    assert colours["warning"].chunk == palette.warning


@pytest.mark.parametrize("palette", [theme_module.light_palette(), theme_module.dark_palette()])
def test_the_themed_progress_bar_rules_use_those_colours(qapp, palette) -> None:
    del qapp
    sheet = theme_module._build_stylesheet(palette)
    colours = theme_module.progress_bar_colours(palette)

    for state, pair in colours.items():
        assert f'QProgressBar#uepBatchProgress[generationState="{state}"]' in sheet
        assert pair.chunk in sheet
        assert pair.text in sheet


def _contrast_ratio(foreground: str, background: str) -> float:
    def luminance(colour: str) -> float:
        channels = [int(colour.lstrip("#")[index : index + 2], 16) / 255 for index in (0, 2, 4)]
        linear = [
            value / 12.92 if value <= 0.03928 else ((value + 0.055) / 1.055) ** 2.4
            for value in channels
        ]
        return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]

    lighter, darker = sorted((luminance(foreground), luminance(background)), reverse=True)
    return (lighter + 0.05) / (darker + 0.05)


# Every colour of the palette, the backgrounds it is drawn on and the contrast it
# must reach on each. A colour added to ``MuFinderPalette`` has to be added here.
# Text needs 4.5:1; borders, the stage seal and a pressed control's edge are
# graphics and need 3:1; disabled text is exempt from 4.5:1 and kept at 3:1.
# ``text_on_accent`` is the text of a highlighted menu item. Any text colour can be
# drawn in a table cell, so each one is also held on the tint of a selected row.
_PAGE_BACKGROUNDS = ("bg_primary", "bg_surface", "bg_surface_alt")
_TEXT, _GRAPHIC = 4.5, 3.0
_CELL_BACKGROUNDS = (*_PAGE_BACKGROUNDS, "selected_row_fill")
CONTRAST_PAIRS: dict[str, tuple[tuple[str, ...], float]] = {
    "text_primary": (_CELL_BACKGROUNDS, _TEXT),
    "text_muted": (_CELL_BACKGROUNDS, _TEXT),
    "text_disabled": (_CELL_BACKGROUNDS, _GRAPHIC),
    "accent": (_CELL_BACKGROUNDS, _TEXT),
    "accent_hover": (_PAGE_BACKGROUNDS, _TEXT),
    "accent_pressed": (_PAGE_BACKGROUNDS, _GRAPHIC),
    "border": (_PAGE_BACKGROUNDS, _GRAPHIC),
    "seal_gold": ((*_PAGE_BACKGROUNDS, "navigator_selected_fill"), _GRAPHIC),
    "success": (_CELL_BACKGROUNDS, _TEXT),
    "warning": (_CELL_BACKGROUNDS, _TEXT),
    "danger": (_CELL_BACKGROUNDS, _TEXT),
    "status_ready": (_CELL_BACKGROUNDS, _TEXT),
    "status_defined": (_CELL_BACKGROUNDS, _TEXT),
    "status_submitting": (_CELL_BACKGROUNDS, _TEXT),
    "status_queued": (_CELL_BACKGROUNDS, _TEXT),
    "status_running": (_CELL_BACKGROUNDS, _TEXT),
    "status_retrieving": (_CELL_BACKGROUNDS, _TEXT),
    "status_stopped": (_CELL_BACKGROUNDS, _TEXT),
    "status_completed": (_CELL_BACKGROUNDS, _TEXT),
    "status_failed": (_CELL_BACKGROUNDS, _TEXT),
    "status_cancelled": (_CELL_BACKGROUNDS, _TEXT),
    "text_on_accent": (("accent", "accent_hover", "accent_pressed"), _TEXT),
    # A dialog's default button: its fill against the page and the focus ring's
    # surface keyline, and its text on every fill it takes.
    "default_button_fill": (_PAGE_BACKGROUNDS, _GRAPHIC),
    "default_button_text": (
        ("default_button_fill", "default_button_hover_fill", "default_button_pressed_fill"),
        _TEXT,
    ),
}
_DERIVED_COLOURS = {"text_on_accent", "default_button_fill", "default_button_text"}


def _palette_colour(palette: theme_module.MuFinderPalette, name: str) -> str:
    if name == "text_on_accent":
        return theme_module.text_on_accent(palette)
    if name.startswith("default_button_"):
        return getattr(
            theme_module.default_button_colours(palette), name.removeprefix("default_button_")
        )
    if name == "navigator_selected_fill":
        return theme_module.navigator_colours(palette).selected_fill
    if name == "selected_row_fill":
        return theme_module.selected_row_fill(palette)
    return getattr(palette, name)


def test_every_palette_colour_has_a_contrast_floor() -> None:
    names = {field.name for field in dataclasses.fields(theme_module.MuFinderPalette)}
    assert names - {"mode", *_PAGE_BACKGROUNDS} == CONTRAST_PAIRS.keys() - _DERIVED_COLOURS


@pytest.mark.parametrize("role", CONTRAST_PAIRS)
@pytest.mark.parametrize("palette_factory", ["light_palette", "dark_palette"])
def test_palette_colour_reads_on_every_background_it_is_drawn_on(
    palette_factory: str, role: str
) -> None:
    palette = getattr(theme_module, palette_factory)()
    backgrounds, floor = CONTRAST_PAIRS[role]
    colour = _palette_colour(palette, role)
    for background in backgrounds:
        ratio = _contrast_ratio(colour, _palette_colour(palette, background))
        assert ratio >= floor, f"{palette.mode} {role} on {background}: {ratio:.2f} < {floor}"


@pytest.mark.parametrize("palette_factory", ["light_palette", "dark_palette"])
def test_disabled_text_reads_apart_from_muted_text(palette_factory: str) -> None:
    palette = getattr(theme_module, palette_factory)()
    # Fainter than muted text on every background, and a step apart from it.
    for name in _PAGE_BACKGROUNDS:
        background = getattr(palette, name)
        assert _contrast_ratio(palette.text_disabled, background) < _contrast_ratio(
            palette.text_muted, background
        )
    assert _contrast_ratio(palette.text_disabled, palette.text_muted) >= 1.4


def _plot_series_roles(colours) -> dict[str, str]:
    return {
        role: getattr(colours, role)
        for role in (
            "energy",
            "force",
            "stress",
            "displacement",
            "threshold",
            "reference",
            "total",
            "fit",
            "converged",
            "stress_converged",
        )
    } | {f"categorical[{index}]": colour for index, colour in enumerate(colours.categorical)}


@pytest.mark.parametrize("mode", [theme_module.THEME_LIGHT, theme_module.THEME_DARK])
def test_plot_series_colours_contrast_with_the_plot_backgrounds(qapp, mode) -> None:
    theme_module.apply_theme(qapp, mode)
    try:
        palette = theme_module.current_palette()
        roles = _plot_series_roles(theme_module.plot_series_colours())
        for role, colour in roles.items():
            # A y axis's label and ticks take its series colour, so those roles are text.
            floor = 4.5 if role in ("energy", "force", "stress") else 3.0
            for background in (palette.bg_primary, palette.bg_surface, palette.bg_surface_alt):
                ratio = _contrast_ratio(colour, background)
                assert ratio >= floor, f"{mode} {role} on {background}: {ratio:.2f}"
    finally:
        theme_module.apply_theme(qapp, theme_module.THEME_LIGHT)


def test_plot_series_colours_change_with_the_theme(qapp) -> None:
    theme_module.apply_theme(qapp, theme_module.THEME_LIGHT)
    light = theme_module.plot_series_colours()
    theme_module.apply_theme(qapp, theme_module.THEME_DARK)
    try:
        dark = theme_module.plot_series_colours()
        assert dark.reference == theme_module.current_palette().text_muted
        assert dark.total == theme_module.current_palette().text_primary
    finally:
        theme_module.apply_theme(qapp, theme_module.THEME_LIGHT)

    assert light.energy != dark.energy
    assert set(light.categorical).isdisjoint(dark.categorical)
    assert light.label_on_tint == dark.label_on_tint
    for colours in (light, dark):
        assert len(set(colours.categorical)) == len(colours.categorical)


def test_categorical_colour_repeats_past_the_end_of_the_list(qapp) -> None:
    theme_module.apply_theme(qapp, theme_module.THEME_LIGHT)
    colours = theme_module.plot_series_colours().categorical

    assert theme_module.categorical_colour(0) == colours[0]
    assert theme_module.categorical_colour(len(colours) + 1) == colours[1]


def test_cluster_color_map_follows_label_order_whatever_the_input_order(qapp) -> None:
    theme_module.apply_theme(qapp, theme_module.THEME_LIGHT)
    colours = theme_module.plot_series_colours().categorical

    assert theme_module.cluster_color_map([7, 2, 7, 4]) == {
        2: colours[0],
        4: colours[1],
        7: colours[2],
    }
    assert theme_module.cluster_color_map([]) == {}


@pytest.mark.parametrize("mode", [theme_module.THEME_LIGHT, theme_module.THEME_DARK])
def test_labels_and_checkboxes_in_cards_show_the_card_behind_them(qapp, mode) -> None:
    previous_sheet = qapp.styleSheet()
    theme_module.apply_theme(qapp, mode)
    try:
        dialog = QDialog()
        layout = QVBoxLayout(dialog)
        group = QGroupBox("Options", dialog)
        group_layout = QVBoxLayout(group)
        card = QFrame(group)
        theme_module.style_option_card(card)
        card_layout = QVBoxLayout(card)
        widgets = [QLabel("Label", group), QCheckBox("Check", group)]
        card_widgets = [QLabel("Card label", card), QCheckBox("Card check", card)]
        for widget in widgets:
            group_layout.addWidget(widget)
        for widget in card_widgets:
            card_layout.addWidget(widget)
        group_layout.addWidget(card)
        layout.addWidget(group)
        dialog.resize(420, 320)
        dialog.show()
        qapp.processEvents()

        palette = theme_module.current_palette()
        image = dialog.grab().toImage()
        for widget, expected in [(w, palette.bg_surface) for w in widgets] + [
            (w, palette.bg_surface_alt) for w in card_widgets
        ]:
            # The far end of the widget holds no text or indicator.
            spot = widget.mapTo(dialog, QPoint(widget.width() - 2, widget.height() // 2))
            colour = image.pixelColor(spot)
            assert colour.name().upper() == expected, f"{widget.text()} in {mode}"
        dialog.close()
    finally:
        theme_module.apply_theme(qapp, theme_module.THEME_LIGHT)
        qapp.setStyleSheet(previous_sheet)


def test_style_transparent_surface_lets_the_parent_show_through(qapp) -> None:
    previous_sheet = qapp.styleSheet()
    theme_module.apply_theme(qapp, theme_module.THEME_LIGHT)
    try:
        parent = QFrame()
        parent.setStyleSheet("QFrame { background: #123456; }")
        parent.resize(120, 80)
        surface = QWidget(parent)
        surface.setGeometry(0, 0, 120, 80)
        theme_module.style_transparent_surface(surface)
        parent.show()
        qapp.processEvents()

        assert parent.grab().toImage().pixelColor(60, 40).name() == "#123456"
        parent.close()
    finally:
        qapp.setStyleSheet(previous_sheet)


def _colour_distance(first: str, second: str) -> float:
    """Return the CIE76 distance between two colours; below about 25 they read as one hue."""

    def lab(colour: str) -> tuple[float, float, float]:
        channels = [int(colour.lstrip("#")[index : index + 2], 16) / 255 for index in (0, 2, 4)]
        red, green, blue = (
            value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4
            for value in channels
        )
        scaled = (
            (0.4124 * red + 0.3576 * green + 0.1805 * blue) / 0.95047,
            0.2126 * red + 0.7152 * green + 0.0722 * blue,
            (0.0193 * red + 0.1192 * green + 0.9505 * blue) / 1.08883,
        )
        x, y, z = (
            value ** (1 / 3) if value > 0.008856 else 7.787 * value + 16 / 116 for value in scaled
        )
        return 116 * y - 16, 500 * (x - y), 200 * (y - z)

    return math.dist(lab(first), lab(second))


#: The roles drawn together on one plot: the two convergence panels, and a
#: geometry-progress criterion or scan against its tolerance line.
_ROLES_SHARING_A_PLOT = (
    ("energy", "fit", "converged", "reference"),
    ("force", "stress", "threshold", "converged", "stress_converged", "reference"),
    ("displacement", "reference"),
)


@pytest.mark.parametrize("mode", [theme_module.THEME_LIGHT, theme_module.THEME_DARK])
def test_plot_series_roles_sharing_a_plot_read_as_different_colours(qapp, mode) -> None:
    theme_module.apply_theme(qapp, mode)
    try:
        colours = theme_module.plot_series_colours()
        for roles in _ROLES_SHARING_A_PLOT:
            for first, second in itertools.combinations(roles, 2):
                distance = _colour_distance(getattr(colours, first), getattr(colours, second))
                assert distance >= 30.0, f"{mode} {first} and {second}: {distance:.1f}"
    finally:
        theme_module.apply_theme(qapp, theme_module.THEME_LIGHT)


def test_style_plot_axes_styles_minor_tick_labels_on_a_log_axis(qapp) -> None:
    theme_module.apply_theme(qapp, theme_module.THEME_DARK)
    try:
        figure = Figure()
        axis = figure.add_subplot(111)
        theme_module.style_plot_axes(axis, tick_labelsize=8)
        axis.set_yscale("log")
        axis.plot([1, 2], [5e-4, 9e-4])
        figure.canvas.draw()

        minor_labels = [tick.label1 for tick in axis.yaxis.get_minor_ticks()]
        assert minor_labels
        for label in minor_labels:
            assert label.get_color() == theme_module.current_palette().text_primary
            assert label.get_fontsize() == 8
    finally:
        theme_module.apply_theme(qapp, theme_module.THEME_LIGHT)


def test_style_plot_axes_can_leave_the_grid_off(qapp) -> None:
    theme_module.apply_theme(qapp, theme_module.THEME_LIGHT)
    figure = Figure()
    axis = figure.add_subplot(111)

    theme_module.style_plot_axes(axis, facecolor="#123456", grid=False)
    figure.canvas.draw()

    assert not any(line.get_visible() for line in axis.get_xgridlines())
    assert axis.xaxis.label.get_color() == theme_module.current_palette().text_primary


def _stylesheet_rules(stylesheet: str) -> list[tuple[str, str]]:
    """Split a stylesheet into (selector, declarations) pairs, comments removed."""

    without_comments = re.sub(r"/\*.*?\*/", "", stylesheet, flags=re.DOTALL)
    return [
        (selector.strip(), body)
        for selector, body in re.findall(r"([^{}]+)\{([^{}]*)\}", without_comments)
    ]


def _declared_pixels(property_pattern: str) -> list[tuple[str, int]]:
    """Return (selector, pixels) for each value of the matching properties in the stylesheet."""

    found = []
    for selector, body in _stylesheet_rules(
        theme_module._build_stylesheet(theme_module.light_palette())
    ):
        for values in re.findall(rf"(?:^|[;\s])(?:{property_pattern})\s*:\s*([^;]+);", body):
            found.extend((selector, int(value)) for value in re.findall(r"(\d+)(?:px)?\b", values))
    return found


def test_scales_hold_the_agreed_steps() -> None:
    assert dataclasses.astuple(theme_module.TYPE_SCALE) == (11, 13, 15, 18, 28)
    assert dataclasses.astuple(theme_module.SPACING) == (4, 8, 12, 16, 24)
    assert dataclasses.astuple(theme_module.RADIUS) == (6, 10)


def test_stylesheet_font_sizes_are_type_scale_steps(qapp, desktop_font) -> None:
    desktop_font(_system_font(pixels=12))
    theme_module.apply_theme(qapp, theme_module.THEME_LIGHT)

    sizes = {pixels for _selector, pixels in _declared_pixels("font-size")}

    assert sizes == set(dataclasses.astuple(theme_module.TYPE_SCALE))


def test_stylesheet_radii_are_scale_steps_or_round_shapes(qapp) -> None:
    allowed = (
        {0}
        | set(dataclasses.astuple(theme_module.RADIUS))
        | set(dataclasses.astuple(theme_module.ROUND_RADIUS))
    )
    radii = {pixels for _selector, pixels in _declared_pixels(r"border(?:-\w+-\w+)?-radius")}

    assert radii <= allowed, sorted(radii - allowed)


#: The rounded frames that hold square content, whose padding is not a step on a scale.
_INSET_FRAMES = {
    "QTreeWidget, QTableWidget, QListWidget",
    "QTabWidget#mufinderTabs::pane, QTabWidget#analysisWorkspaceTabs::pane, "
    "QTabWidget#quantumAnalysisTabs::pane",
}


def test_stylesheet_padding_is_on_the_spacing_scale(qapp) -> None:
    steps = {0} | set(dataclasses.astuple(theme_module.SPACING))
    gutters = {theme_module._COMBO_ARROW_GUTTER, theme_module._SPIN_ARROW_GUTTER}
    offenders = set()
    for selector, pixels in _declared_pixels(r"padding(?:-\w+)?"):
        # A multi-row marker's or main action's thicker border is given back by the
        # padding, so the control keeps its size.
        thicker = "multiRowTarget" in selector or theme_module.MAIN_ACTION_PROPERTY in selector
        compensated = {step - 1 for step in steps | gutters} if thicker else set()
        # Only as much as a square child needs to clear the frame's corners.
        framed = (
            {theme_module._ROUNDED_FRAME_INSET}
            if " ".join(selector.split()) in _INSET_FRAMES
            else set()
        )
        if pixels not in steps | gutters | compensated | framed:
            offenders.add((selector, pixels))

    assert not offenders


def test_stylesheet_round_radii_are_half_the_shape(qapp) -> None:
    round_radius = theme_module.ROUND_RADIUS
    stylesheet = theme_module._build_stylesheet(theme_module.light_palette())
    rules = dict(_stylesheet_rules(stylesheet))

    # 16 px and a 1 px border each side.
    assert f"border-radius: {round_radius.radio_indicator}px" in rules["QRadioButton::indicator"]
    assert round_radius.radio_indicator == (16 + 2) // 2
    handle = rules["QSlider#mufinderSlider::handle:horizontal"]
    assert "width: 26px" in handle
    assert f"border-radius: {round_radius.slider_handle}px" in handle
    assert round_radius.slider_handle == 26 // 2
    stamp = rules["QLabel#journalStamp"]
    assert "min-width: 10px" in stamp
    assert f"border-radius: {round_radius.journal_stamp}px" in stamp
    assert round_radius.journal_stamp == 10 // 2
    help_button = rules["QToolButton#quantumAnalysisHelpButton"]
    assert "min-width: 24px" in help_button
    assert f"border-radius: {round_radius.help_button}px" in help_button
    assert round_radius.help_button == 24 // 2
    groove = rules["QSlider#mufinderSlider::groove:horizontal"]
    assert "height: 14px" in groove
    assert f"border-radius: {round_radius.slider_groove}px" in groove
    assert round_radius.slider_groove == 14 // 2


@pytest.mark.parametrize("mode", [theme_module.THEME_LIGHT, theme_module.THEME_DARK])
def test_style_slider_opts_into_the_shared_themed_slider_rules(qapp, mode: str) -> None:
    palette = (
        theme_module.light_palette()
        if mode == theme_module.THEME_LIGHT
        else theme_module.dark_palette()
    )
    rules = dict(_stylesheet_rules(theme_module._build_stylesheet(palette)))
    slider = QSlider(Qt.Orientation.Horizontal)

    theme_module.style_slider(slider)

    assert slider.objectName() == "mufinderSlider"
    for part in ("groove", "sub-page", "add-page", "handle"):
        assert f"QSlider#mufinderSlider::{part}:horizontal" in rules
        # Qt reads a state only after the sub-control; written before it, the
        # disabled look applies to the whole slider whatever its state.
        assert f"QSlider#mufinderSlider:disabled::{part}:horizontal" not in rules
    assert palette.seal_gold in rules["QSlider#mufinderSlider::handle:horizontal"]
    assert palette.accent in rules["QSlider#mufinderSlider::handle:horizontal:hover"]
    assert palette.border in rules["QSlider#mufinderSlider::handle:horizontal:disabled"]
    assert "background: transparent" in rules["QSlider#mufinderSlider"]


@pytest.mark.parametrize("mode", [theme_module.THEME_LIGHT, theme_module.THEME_DARK])
def test_themed_slider_shows_its_parent_and_a_distinct_disabled_handle(
    restore_app_theme, mode: str
) -> None:
    qapp = restore_app_theme
    theme_module.apply_theme(qapp, mode)
    palette = theme_module.current_palette()
    window = QWidget()
    layout = QVBoxLayout(window)
    # A card and the window behind it differ in colour, so an opaque slider
    # cannot match both.
    card = QFrame(window)
    card.setObjectName("analysisSliderPanel")
    card_layout = QVBoxLayout(card)
    on_card, on_window, disabled = _themed_slider(), _themed_slider(), _themed_slider()
    disabled.setEnabled(False)
    card_layout.addWidget(on_card)
    layout.addWidget(card)
    layout.addWidget(on_window)
    layout.addWidget(disabled)
    window.resize(320, 200)
    window.show()
    QApplication.processEvents()
    try:
        image = window.grab().toImage()
        ratio = window.devicePixelRatioF()

        def pixel(slider: QSlider, point: QPoint) -> QColor:
            at = slider.mapTo(window, point)
            return image.pixelColor(int(at.x() * ratio), int(at.y() * ratio))

        # The top row beside the handle is whatever lies behind the slider.
        assert pixel(on_card, QPoint(4, 0)).name() == QColor(palette.bg_surface).name()
        assert pixel(on_window, QPoint(4, 0)).name() == QColor(palette.bg_primary).name()
        handle = on_window.style().subControlRect(
            QStyle.ComplexControl.CC_Slider,
            _slider_option(on_window),
            QStyle.SubControl.SC_SliderHandle,
            on_window,
        )
        assert pixel(on_window, handle.center()) != pixel(disabled, handle.center())
    finally:
        window.close()
        window.deleteLater()


def _slider_option(slider: QSlider) -> QStyleOptionSlider:
    option = QStyleOptionSlider()
    slider.initStyleOption(option)
    return option


def test_layout_helpers_take_their_values_from_the_spacing_scale(qapp) -> None:
    steps = set(dataclasses.astuple(theme_module.SPACING))
    layout = QVBoxLayout()

    layout.setContentsMargins(theme_module.page_margins())
    margins = layout.contentsMargins()
    assert {margins.left(), margins.top(), margins.right(), margins.bottom()} <= steps

    layout.setContentsMargins(theme_module.card_margins())
    margins = layout.contentsMargins()
    assert {margins.left(), margins.top(), margins.right(), margins.bottom()} <= steps

    layout.setSpacing(theme_module.form_spacing())
    assert layout.spacing() in steps


def _system_font(*, points: float | None = None, pixels: int | None = None) -> QFont:
    font = QFont("Sans")
    if points is not None:
        font.setPointSizeF(points)
    if pixels is not None:
        font.setPixelSize(pixels)
    return font


@pytest.fixture
def desktop_font(qapp, monkeypatch):
    """Pretend the desktop's general font is the given one, on a platform with a known default."""

    monkeypatch.setattr(theme_module.sys, "platform", "linux")

    def set_font(font: QFont) -> None:
        monkeypatch.setattr(theme_module.QFontDatabase, "systemFont", lambda _kind: font)

    yield set_font
    monkeypatch.undo()
    theme_module.apply_theme(qapp, theme_module.THEME_LIGHT)


def test_default_or_smaller_desktop_text_keeps_the_designed_sizes(qapp, desktop_font) -> None:
    # 11 pt at 96 dpi is the default; 9 pt must not push the smallest step below 11 px.
    desktop_font(_system_font(pixels=12))

    theme_module.apply_theme(qapp, theme_module.THEME_LIGHT)

    assert theme_module.text_scale() == 1.0
    assert theme_module.type_scale() == theme_module.TYPE_SCALE
    assert theme_module.type_scale().caption >= 11


def test_larger_desktop_text_scales_the_stylesheet_and_application_font(qapp, desktop_font) -> None:
    default_size = theme_module._DEFAULT_SYSTEM_TEXT_PX_ELSEWHERE
    desktop_font(_system_font(pixels=round(default_size * 1.5)))
    factor = round(default_size * 1.5) / default_size

    theme_module.apply_theme(qapp, theme_module.THEME_LIGHT)

    assert theme_module.text_scale() == pytest.approx(factor)
    assert qapp.font().pixelSize() == round(11 * factor)
    rules = dict(_stylesheet_rules(qapp.styleSheet()))
    assert f"font-size: {round(28 * factor)}px" in rules["QLabel#homeHeroTitle"]
    assert f"font-size: {round(11 * factor)}px" in rules["QLabel#hintText"]


def test_desktop_text_size_is_read_in_points_as_well_as_pixels(qapp, desktop_font) -> None:
    screen = qapp.primaryScreen()
    default_points = (
        theme_module._DEFAULT_SYSTEM_TEXT_PX_ELSEWHERE * 72.0 / screen.logicalDotsPerInch()
    )
    desktop_font(_system_font(points=default_points * 1.25))

    assert theme_module.text_scale() == pytest.approx(1.25, abs=0.01)


def test_text_scale_is_capped_so_a_huge_desktop_font_stays_usable(qapp, desktop_font) -> None:
    desktop_font(_system_font(pixels=200))

    theme_module.apply_theme(qapp, theme_module.THEME_LIGHT)

    assert theme_module.text_scale() == 2.0
    assert theme_module.type_scale().page == 56


def test_desktop_font_change_applies_with_the_next_theme_only(qapp, desktop_font) -> None:
    desktop_font(_system_font(pixels=12))
    theme_module.apply_theme(qapp, theme_module.THEME_LIGHT)

    desktop_font(_system_font(pixels=22))

    assert theme_module.type_scale() == theme_module.TYPE_SCALE
    theme_module.apply_theme(qapp, theme_module.THEME_LIGHT)
    assert theme_module.type_scale().caption > theme_module.TYPE_SCALE.caption


def test_text_scale_is_one_without_a_gui_application(monkeypatch) -> None:
    monkeypatch.setattr(
        theme_module.QGuiApplication, "instance", lambda: QCoreApplication.instance()
    )
    monkeypatch.setattr(QCoreApplication, "instance", lambda: object())

    assert theme_module.text_scale() == 1.0


def test_scaled_to_text_follows_the_type_scale(qapp, desktop_font) -> None:
    desktop_font(_system_font(pixels=12))
    theme_module.apply_theme(qapp, theme_module.THEME_LIGHT)
    assert theme_module.scaled_to_text(58) == 58

    desktop_font(_system_font(pixels=200))
    theme_module.apply_theme(qapp, theme_module.THEME_LIGHT)
    assert theme_module.scaled_to_text(58) == 116


@pytest.mark.parametrize("mode", [theme_module.THEME_LIGHT, theme_module.THEME_DARK])
def test_standard_button_is_28_px_high_under_both_themes(qapp, desktop_font, mode) -> None:
    desktop_font(_system_font(pixels=12))
    theme_module.apply_theme(qapp, mode)

    button = QPushButton("Configure…")
    marked = QPushButton("Configure…")
    marked.setProperty("multiRowTarget", True)

    assert button.sizeHint().height() == 28
    # The marker's thicker border must not change the height.
    assert marked.sizeHint().height() == 28


def test_standard_button_grows_with_larger_desktop_text(qapp, desktop_font) -> None:
    desktop_font(_system_font(pixels=29))
    theme_module.apply_theme(qapp, theme_module.THEME_LIGHT)

    assert QPushButton("Configure…").sizeHint().height() > 28


def test_a_row_button_fits_a_table_row_with_a_pixel_to_spare(qapp, desktop_font) -> None:
    desktop_font(_system_font(pixels=12))
    theme_module.apply_theme(qapp, theme_module.THEME_LIGHT)
    table = workflow_table_utils.create_workflow_table(("Action",))
    table.setRowCount(1)
    table.setCellWidget(0, 0, QPushButton("Dismiss"))
    table.show()
    qapp.processEvents()

    assert table.rowHeight(0) >= 29
    assert table.cellWidget(0, 0).height() == table.rowHeight(0) - 1
    table.close()


def _focusable_tool_button() -> QToolButton:
    button = QToolButton()
    button.setText("Home")
    button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
    return button


def _combo_box() -> QComboBox:
    combo = QComboBox()
    # macOS defaults to TabFocus. This fixture also exercises mouse focus.
    combo.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
    combo.addItems(["One", "Two"])
    return combo


def _checked(button):
    button.setChecked(True)
    return button


def _tab_bar() -> QTabBar:
    bar = QTabBar()
    bar.addTab("First")
    bar.addTab("Second")
    return bar


def _table() -> QTableWidget:
    table = QTableWidget(2, 2)
    table.setTabKeyNavigation(False)
    table.setMinimumHeight(120)
    return table


def _tree() -> QTreeWidget:
    tree = QTreeWidget()
    tree.setTabKeyNavigation(False)
    QTreeWidgetItem(tree, ["row"])
    return tree


def _scroll_area() -> QScrollArea:
    area = theme_module.reading_scroll_area(framed=True, always_tab_stop=True)
    area.setWidget(QLabel("contents"))
    return area


def _list_widget() -> QListWidget:
    widget = QListWidget()
    widget.addItem("row")
    return widget


def _themed_slider() -> QSlider:
    slider = QSlider(Qt.Orientation.Horizontal)
    theme_module.style_slider(slider)
    slider.setRange(0, 100)
    slider.setValue(60)
    return slider


_FOCUS_RING_KINDS = {
    "push button": lambda: QPushButton("Run"),
    "tool button": _focusable_tool_button,
    "combo box": _combo_box,
    "line edit": lambda: QLineEdit("3.5"),
    "spin box": QSpinBox,
    "double spin box": QDoubleSpinBox,
    "checkbox": lambda: QCheckBox("Cell"),
    "checked checkbox": lambda: _checked(QCheckBox("Cell")),
    "radio button": lambda: QRadioButton("Cell"),
    "checked radio button": lambda: _checked(QRadioButton("Cell")),
    "tab bar": _tab_bar,
    "table": _table,
    "tree": _tree,
    "list": _list_widget,
    "text edit": lambda: QPlainTextEdit("notes"),
    "scroll area": lambda: _scroll_area(),
    "themed slider": lambda: _themed_slider(),
}


class _FocusScene:
    """A shown window with a leading button, the control under test and a neighbour."""

    def __init__(self, control: QWidget) -> None:
        self.window = QWidget()
        layout = QVBoxLayout(self.window)
        self.leading = QPushButton("Before")
        self.control = control
        self.trailing = QPushButton("After")
        for widget in (self.leading, control, self.trailing):
            layout.addWidget(widget)
        self.window.resize(360, 320)
        self.window.show()
        self.window.activateWindow()
        assert QTest.qWaitForWindowActive(self.window)
        self.leading.setFocus()
        QApplication.processEvents()

    def close_combo_popup(self) -> None:
        self.control.hidePopup()
        # Offscreen Qt on macOS leaves no window active when the popup closes.
        self.window.activateWindow()
        assert QTest.qWaitForWindowActive(self.window)
        QApplication.processEvents()

    def tab_to_control(self) -> None:
        QTest.keyClick(self.leading, Qt.Key.Key_Tab)
        QApplication.processEvents()
        assert self.control.hasFocus()

    def ring(self) -> QWidget | None:
        rings = [
            ring
            for ring in self.window.findChildren(QWidget, "mufinderFocusRing")
            if ring.isVisible()
        ]
        assert len(rings) <= 1
        return rings[0] if rings else None

    def close(self) -> None:
        self.window.close()
        self.window.deleteLater()
        QApplication.processEvents()


@pytest.fixture
def focus_scene(qapp):
    scenes: list[_FocusScene] = []

    def build(control: QWidget, mode: str = theme_module.THEME_LIGHT) -> _FocusScene:
        # A fresh tracker, so an earlier test's keyboard use does not carry over.
        theme_module.cleanup_theme_runtime(qapp)
        theme_module.apply_theme(qapp, mode)
        scenes.append(_FocusScene(control))
        return scenes[-1]

    yield build
    for scene in scenes:
        scene.close()
    theme_module.apply_theme(qapp, theme_module.THEME_LIGHT)


@pytest.mark.parametrize("mode", [theme_module.THEME_LIGHT, theme_module.THEME_DARK])
@pytest.mark.parametrize("kind", _FOCUS_RING_KINDS)
def test_keyboard_focus_draws_an_accent_ring_without_moving_anything(
    focus_scene, kind: str, mode: str
) -> None:
    scene = focus_scene(_FOCUS_RING_KINDS[kind](), mode)
    control = scene.control
    before = control.grab().toImage()
    geometry = [w.geometry() for w in (scene.leading, control, scene.trailing)]
    size_hint = control.sizeHint()

    scene.tab_to_control()

    image = control.grab().toImage()
    assert image != before
    ring = scene.ring()
    assert ring is not None
    assert control.rect().contains(ring.geometry())
    # The ring stays clear of the layout: no control moved or changed its size.
    assert [w.geometry() for w in (scene.leading, control, scene.trailing)] == geometry
    assert control.sizeHint() == size_hint
    # Two pixels of solid accent on the ring's left edge, at half height.
    ratio = control.devicePixelRatioF()
    box = ring.geometry()
    y = int((box.top() + box.height() // 2) * ratio)
    accent = QColor(theme_module.current_palette().accent)
    for x in (box.left(), box.left() + 1):
        colour = image.pixelColor(int(x * ratio), y)
        # A round indicator's edge is antialiased, so allow a small blend.
        assert abs(colour.redF() - accent.redF()) < 0.05
        assert abs(colour.greenF() - accent.greenF()) < 0.05
        assert abs(colour.blueF() - accent.blueF()) < 0.05


@pytest.mark.parametrize("kind", ["push button", "tool button", "combo box", "line edit"])
def test_mouse_focus_leaves_no_ring(focus_scene, kind: str) -> None:
    scene = focus_scene(_FOCUS_RING_KINDS[kind]())

    QTest.mouseClick(scene.control, Qt.MouseButton.LeftButton)
    QApplication.processEvents()
    if isinstance(scene.control, QComboBox):
        scene.close_combo_popup()

    assert scene.control.hasFocus()
    assert scene.ring() is None


@pytest.mark.parametrize("kind", ["push button", "combo box", "checkbox", "radio button"])
def test_ring_replaces_the_base_style_focus_tint(focus_scene, kind: str) -> None:
    scene = focus_scene(_FOCUS_RING_KINDS[kind]())
    before = scene.control.grab().toImage()

    scene.tab_to_control()
    ring = scene.ring()
    ring.hide()
    QApplication.processEvents()

    assert scene.control.grab().toImage() == before


@pytest.mark.parametrize(
    ("kind", "click_target"),
    [
        ("push button", lambda control: control),
        ("line edit", lambda control: control),
        ("table", lambda control: control.viewport()),
        ("tree", lambda control: control.viewport()),
        ("text edit", lambda control: control.viewport()),
        ("spin box", lambda control: control.lineEdit()),
    ],
)
def test_clicking_the_control_that_has_the_ring_removes_it(
    focus_scene, kind: str, click_target
) -> None:
    scene = focus_scene(_FOCUS_RING_KINDS[kind]())
    scene.tab_to_control()
    assert scene.ring() is not None

    QTest.mouseClick(click_target(scene.control), Qt.MouseButton.LeftButton)
    QApplication.processEvents()

    assert scene.control.hasFocus()
    assert scene.ring() is None


def test_clicking_a_scroll_bar_of_the_ringed_control_removes_the_ring(focus_scene) -> None:
    table = QTableWidget(40, 2)
    scene = focus_scene(table)
    scene.tab_to_control()
    assert scene.ring() is not None

    QTest.mouseClick(table.verticalScrollBar(), Qt.MouseButton.LeftButton)
    QApplication.processEvents()

    assert table.hasFocus()
    assert scene.ring() is None


def test_focus_returning_from_a_dialog_keeps_the_ring(focus_scene) -> None:
    scene = focus_scene(QPushButton("Remove"))
    scene.tab_to_control()

    dialog = QDialog(scene.window)
    QVBoxLayout(dialog).addWidget(QPushButton("OK", dialog))
    dialog.show()
    dialog.activateWindow()
    assert QTest.qWaitForWindowActive(dialog)
    dialog.close()
    scene.window.activateWindow()
    assert QTest.qWaitForWindowActive(scene.window)
    QApplication.processEvents()

    assert scene.control.hasFocus()
    assert scene.ring() is not None


def test_a_mouse_click_ends_keyboard_use_across_later_focus_changes(focus_scene) -> None:
    scene = focus_scene(QPushButton("Run"))
    scene.tab_to_control()

    QTest.mouseClick(scene.trailing, Qt.MouseButton.LeftButton)
    scene.control.setFocus()
    QApplication.processEvents()

    assert scene.control.hasFocus()
    assert scene.ring() is None


def test_open_combo_list_gets_no_ring(focus_scene) -> None:
    scene = focus_scene(_combo_box())
    scene.tab_to_control()

    scene.control.showPopup()
    QApplication.processEvents()
    popup_rings = [
        ring
        for ring in scene.control.view().findChildren(QWidget, "mufinderFocusRing")
        if ring.isVisible()
    ]
    scene.close_combo_popup()

    assert popup_rings == []
    assert scene.ring() is not None


def test_ring_follows_tabs_that_move_without_a_new_current_tab(focus_scene) -> None:
    scene = focus_scene(_tab_bar())
    scene.tab_to_control()
    bar = scene.control

    bar.insertTab(0, "A new first tab with a long title")
    QApplication.processEvents()
    scene.window.repaint()
    QApplication.processEvents()

    assert scene.ring().geometry() == bar.tabRect(bar.currentIndex())


def test_ring_moves_with_focus_and_leaves_the_previous_control_unmarked(focus_scene) -> None:
    scene = focus_scene(QPushButton("Run"))
    unfocused = scene.trailing.grab().toImage()

    scene.tab_to_control()
    QTest.keyClick(scene.control, Qt.Key.Key_Tab)
    QApplication.processEvents()

    assert scene.trailing.hasFocus()
    assert scene.ring().parentWidget() is scene.trailing
    assert scene.trailing.grab().toImage() != unfocused

    QTest.keyClick(scene.trailing, Qt.Key.Key_Backtab)
    QApplication.processEvents()
    assert scene.ring().parentWidget() is scene.control
    assert scene.trailing.grab().toImage() == unfocused


def test_ring_follows_the_current_tab(focus_scene) -> None:
    scene = focus_scene(_tab_bar())
    scene.tab_to_control()
    assert scene.ring().geometry() == scene.control.tabRect(0)

    QTest.keyClick(scene.control, Qt.Key.Key_Right)
    QApplication.processEvents()

    assert scene.control.currentIndex() == 1
    assert scene.ring().geometry() == scene.control.tabRect(1)


def test_ring_follows_a_resized_control(focus_scene) -> None:
    scene = focus_scene(QPushButton("Run"))
    scene.tab_to_control()

    scene.window.resize(520, 360)
    QApplication.processEvents()

    assert scene.ring().geometry() == scene.control.rect()


def test_indicator_ring_surrounds_the_indicator_not_the_label(focus_scene) -> None:
    scene = focus_scene(QCheckBox("A long label beside the indicator"))
    scene.tab_to_control()

    ring = scene.ring()

    assert ring.width() == ring.height()
    assert ring.width() < scene.control.width() / 2


def test_radio_ring_is_a_whole_circle(focus_scene) -> None:
    scene = focus_scene(QRadioButton("Cell"))
    scene.tab_to_control()

    box = scene.ring().geometry()
    radius = (box.width() - theme_module._FOCUS_RING_WIDTH) / 2
    image = scene.control.grab().toImage()
    ratio = scene.control.devicePixelRatioF()
    accent = QColor(theme_module.current_palette().accent)
    offset = radius * math.cos(math.pi / 4)
    for sign_x, sign_y in itertools.product((-1, 1), repeat=2):
        colour = image.pixelColor(
            int((box.center().x() + 0.5 + sign_x * offset) * ratio),
            int((box.center().y() + 0.5 + sign_y * offset) * ratio),
        )
        assert abs(colour.redF() - accent.redF()) < 0.2
        assert abs(colour.greenF() - accent.greenF()) < 0.2


def _wcag_ratio(first: QColor, second: QColor) -> float:
    return _contrast_ratio(first.name(), second.name())


@pytest.mark.parametrize("mode", [theme_module.THEME_LIGHT, theme_module.THEME_DARK])
def test_ring_stands_out_on_a_row_button_in_a_selected_row(focus_scene, mode: str) -> None:
    table = QTableWidget(3, 1)
    table.setTabKeyNavigation(False)
    table.horizontalHeader().setStretchLastSection(True)
    row_button = QPushButton("Configured...")
    table.setCellWidget(0, 0, row_button)
    scene = focus_scene(table, mode)
    table.setRowHeight(0, row_button.sizeHint().height() + 1)
    table.selectRow(0)
    table.setFocus()
    QTest.keyClick(table, Qt.Key.Key_Tab)
    QApplication.processEvents()
    assert scene.ring().parentWidget() is row_button

    image = row_button.grab().toImage()
    ratio = row_button.devicePixelRatioF()
    y = int(row_button.height() / 2 * ratio)
    keyline, accent = (image.pixelColor(int(x * ratio), y) for x in (0, 1))

    palette = theme_module.current_palette()
    assert accent == QColor(palette.accent)
    assert keyline == QColor(palette.bg_surface)
    # The keyline separates the ring from the selected row's accent bar.
    assert _wcag_ratio(keyline, QColor(palette.accent)) >= 3


@pytest.mark.parametrize("mode", [theme_module.THEME_LIGHT, theme_module.THEME_DARK])
def test_a_default_close_button_stays_plain_and_a_default_answer_is_filled(
    restore_app_theme, mode: str
) -> None:
    theme_module.apply_theme(restore_app_theme, mode)
    palette = theme_module.current_palette()
    fills = {
        QDialogButtonBox.StandardButton.Close: palette.bg_surface,
        QDialogButtonBox.StandardButton.Ok: theme_module.default_button_colours(palette).fill,
    }
    for standard, fill in fills.items():
        dialog = QDialog()
        box = QDialogButtonBox(standard, dialog)
        QVBoxLayout(dialog).addWidget(box)
        button = box.button(standard)
        button.setDefault(True)
        dialog.show()
        QApplication.processEvents()

        assert button.isDefault()
        image = button.grab().toImage()
        assert image.pixelColor(image.width() // 2, 5) == QColor(fill), standard
        dialog.close()


@pytest.mark.parametrize("mode", [theme_module.THEME_LIGHT, theme_module.THEME_DARK])
def test_ring_runs_inside_a_main_actions_outline(focus_scene, mode: str) -> None:
    button = QPushButton("Run all on cluster")
    theme_module.mark_main_action(button)
    scene = focus_scene(button, mode)
    scene.tab_to_control()

    image = button.grab().toImage()
    ratio = button.devicePixelRatioF()
    y = int(button.height() / 2 * ratio)
    # Sample each stroke at its middle, so a fractional scale's blended edges are missed.
    outline, keyline, ring = (image.pixelColor(int(x * ratio), y) for x in (1, 2.5, 4))

    accent = QColor(theme_module.current_palette().accent)
    assert outline == accent
    assert ring == accent
    # A keyline between the outline and the ring makes a double line, which shows.
    assert _wcag_ratio(keyline, accent) >= 3


def _shown_dialog(*buttons: tuple[str, QDialogButtonBox.ButtonRole | None]) -> QDialog:
    """A dialog with each named button in its box under a role, or outside it for None."""

    dialog = QDialog()
    layout = QVBoxLayout(dialog)
    box = QDialogButtonBox(dialog)
    for text, role in buttons:
        if role is None:
            layout.addWidget(QPushButton(text, dialog))
        else:
            box.addButton(text, role)
    layout.addWidget(box)
    dialog.show()
    QApplication.processEvents()
    return dialog


_ROLE = QDialogButtonBox.ButtonRole


@pytest.mark.parametrize(
    ("buttons", "auto_default"),
    [
        # Answers stay auto-default; helpers and destructive answers do not.
        (
            [
                ("Browse…", None),
                ("OK", _ROLE.AcceptRole),
                ("Cancel", _ROLE.RejectRole),
                ("Open", _ROLE.ActionRole),
                ("Remove", _ROLE.DestructiveRole),
                ("Reset", _ROLE.ResetRole),
                ("Help", _ROLE.HelpRole),
            ],
            {"OK", "Cancel", "Open"},
        ),
        # With only Close in the box, an action outside it is what Enter presses.
        ([("Calculate", None), ("Close", _ROLE.RejectRole)], {"Calculate", "Close"}),
        # A dialog with no button box keeps Qt's behaviour.
        ([("Analyse", None)], {"Analyse"}),
    ],
)
def test_in_a_dialog_only_answers_are_auto_default(
    restore_app_theme, buttons, auto_default
) -> None:
    theme_module.apply_theme(restore_app_theme, theme_module.THEME_LIGHT)
    dialog = _shown_dialog(*buttons)
    try:
        found = {b.text(): b.autoDefault() for b in dialog.findChildren(QPushButton)}
        assert {text for text, auto in found.items() if auto} == auto_default
        assert len(found) == len(buttons)
    finally:
        dialog.close()
        dialog.deleteLater()


def test_focus_on_a_helper_leaves_the_default_and_pages_are_untouched(restore_app_theme) -> None:
    theme_module.apply_theme(restore_app_theme, theme_module.THEME_LIGHT)
    dialog = _shown_dialog(("Browse…", None), ("OK", _ROLE.AcceptRole))
    try:
        buttons = {b.text(): b for b in dialog.findChildren(QPushButton)}
        buttons["OK"].setDefault(True)
        buttons["Browse…"].setFocus()
        QApplication.processEvents()
        # Focus on a helper leaves the default, and its fill, where it was.
        assert buttons["OK"].isDefault()
        assert not buttons["Browse…"].isDefault()
    finally:
        dialog.close()
        dialog.deleteLater()
    # Outside a dialog a push button is left as it is: only code makes one auto-default.
    page_button = QPushButton("Open")
    page_button.setAutoDefault(True)
    page_button.ensurePolished()
    assert page_button.autoDefault()


@pytest.mark.parametrize("mode", [theme_module.THEME_LIGHT, theme_module.THEME_DARK])
def test_ring_stands_out_on_a_selected_row_at_the_view_edge(focus_scene, mode: str) -> None:
    table = QTableWidget(3, 1)
    table.setTabKeyNavigation(False)
    table.verticalHeader().setVisible(False)
    table.horizontalHeader().setStretchLastSection(True)
    table.setMinimumHeight(120)
    scene = focus_scene(table, mode)
    table.selectRow(1)
    QApplication.processEvents()
    scene.tab_to_control()

    image = table.grab().toImage()
    ratio = table.devicePixelRatioF()
    y = int(table.rowViewportPosition(1) + table.viewport().y() + table.rowHeight(1) / 2)
    ring, keyline, fill = (image.pixelColor(int(x * ratio), int(y * ratio)) for x in (1, 2, 5))

    # The keyline keeps the ring apart from the row's accent bar.
    assert ring == QColor(theme_module.current_palette().accent)
    assert fill == QColor(theme_module.selected_row_fill())
    assert _wcag_ratio(ring, fill) >= 3
    assert _wcag_ratio(ring, keyline) >= 3


@pytest.mark.parametrize("mode", [theme_module.THEME_LIGHT, theme_module.THEME_DARK])
def test_ring_leaves_a_selected_job_row_its_accent_bar(restore_app_theme, mode: str) -> None:
    qapp = restore_app_theme
    theme_module.apply_theme(qapp, mode)
    tabs = _job_table_tabs()
    table = tabs.currentWidget()
    _fill_item_view(table, rows=True, columns=False)
    table.selectRow(1)
    tabs.resize(360, 240)
    tabs.show()
    ring = theme_module._FocusRing(table, theme_module._FOCUS_RING_TRACKER)
    qapp.processEvents()

    image = table.grab().toImage()
    ratio = table.devicePixelRatioF()
    y = table.viewport().y() + table.rowViewportPosition(1) + table.rowHeight(1) // 2
    accent = QColor(theme_module.current_palette().accent)
    marked = [x for x in range(8) if image.pixelColor(int(x * ratio), int(y * ratio)) == accent]
    bar = table.viewport().x()

    assert ring.isVisible()
    assert marked == [0, 1, bar, bar + 1]


@pytest.mark.parametrize("mode", [theme_module.THEME_LIGHT, theme_module.THEME_DARK])
def test_scroll_bars_do_not_cover_the_ring(focus_scene, mode: str) -> None:
    table = QTableWidget(40, 12)
    table.setTabKeyNavigation(False)
    table.setFixedSize(240, 160)
    scene = focus_scene(table, mode)
    assert table.verticalScrollBar().isVisible()
    assert table.horizontalScrollBar().isVisible()
    scene.tab_to_control()

    accent = QColor(theme_module.current_palette().accent)
    image = table.grab().toImage()
    ratio = table.devicePixelRatioF()
    width, height = image.width(), image.height()
    middle_x, middle_y = width // 2, height // 2
    bar_x = int((table.verticalScrollBar().parentWidget().x() + 4) * ratio)
    bar_y = int((table.horizontalScrollBar().parentWidget().y() + 4) * ratio)
    for pixels in (
        [(width - 1, middle_y), (width - 2, middle_y)],
        [(middle_x, height - 1), (middle_x, height - 2)],
        [(bar_x, 0), (bar_x, 1)],
        [(0, bar_y), (1, bar_y)],
    ):
        for x, y in pixels:
            assert image.pixelColor(x, y) == accent

    # And when a bar appears after the ring: the bars are raised as they are laid out.
    table.setRowCount(1)
    QApplication.processEvents()
    table.setRowCount(40)
    QApplication.processEvents()
    image = table.grab().toImage()
    assert image.pixelColor(width - 1, middle_y) == accent
    assert image.pixelColor(width - 2, middle_y) == accent


def test_ring_fits_the_drawn_tab_not_its_margin(focus_scene) -> None:
    tabs = QTabWidget()
    tabs.addTab(QWidget(), "First")
    tabs.addTab(QWidget(), "Second")
    theme_module.style_tab_widget(tabs)
    scene = focus_scene(tabs)
    scene.leading.setFocus()
    QTest.keyClick(scene.leading, Qt.Key.Key_Tab)
    QApplication.processEvents()
    bar = tabs.tabBar()
    assert bar.hasFocus()

    assert scene.ring().geometry() == bar.tabRect(0).adjusted(0, 0, -theme_module._TAB_GAP, 0)


def test_item_view_contents_do_not_shift_on_keyboard_focus(focus_scene) -> None:
    table = _table()
    table.horizontalHeader().setStretchLastSection(True)
    scene = focus_scene(table)
    viewport = table.viewport().geometry()
    columns = [table.columnWidth(column) for column in range(table.columnCount())]

    scene.tab_to_control()

    assert table.viewport().geometry() == viewport
    assert [table.columnWidth(column) for column in range(table.columnCount())] == columns


@pytest.mark.parametrize("mode", [theme_module.THEME_LIGHT, theme_module.THEME_DARK])
def test_ring_on_a_row_button_is_whole_inside_its_table_row(focus_scene, mode: str) -> None:
    table = QTableWidget(3, 1)
    table.setTabKeyNavigation(False)
    table.horizontalHeader().setStretchLastSection(True)
    row_button = QPushButton("Configured...")
    table.setCellWidget(1, 0, row_button)
    scene = focus_scene(table, mode)
    table.setRowHeight(1, row_button.sizeHint().height() + 1)
    QApplication.processEvents()
    geometry = row_button.geometry()

    table.setFocus()
    QTest.keyClick(table, Qt.Key.Key_Tab)
    QApplication.processEvents()
    assert row_button.hasFocus()

    assert row_button.geometry() == geometry
    assert table.rowHeight(1) == row_button.sizeHint().height() + 1
    ring = scene.ring()
    assert ring.parentWidget() is row_button
    assert ring.geometry() == row_button.rect()
    # The ring's top and bottom edges reach the screen: nothing in the row clips them.
    image = table.viewport().grab().toImage()
    ratio = table.viewport().devicePixelRatioF()
    accent = QColor(theme_module.current_palette().accent)
    x = int(geometry.center().x() * ratio)
    # A keyline at each edge, then two pixels of accent.
    for y in (geometry.top() + 1, geometry.top() + 2, geometry.bottom() - 2, geometry.bottom() - 1):
        assert image.pixelColor(x, int(y * ratio)) == accent


def test_ring_takes_the_new_accent_after_a_theme_change(qapp, focus_scene) -> None:
    scene = focus_scene(QPushButton("Run"))
    scene.tab_to_control()

    theme_module.apply_theme(qapp, theme_module.THEME_DARK)
    QApplication.processEvents()

    image = scene.control.grab().toImage()
    ratio = scene.control.devicePixelRatioF()
    y = int(scene.control.height() / 2 * ratio)
    assert image.pixelColor(0, y) == QColor(theme_module.dark_palette().accent)


def test_cleanup_stops_the_focus_ring_and_apply_theme_restores_it(qapp, focus_scene) -> None:
    scene = focus_scene(QPushButton("Run"))

    theme_module.cleanup_theme_runtime(qapp)
    scene.tab_to_control()
    assert scene.ring() is None

    theme_module.apply_theme(qapp, theme_module.THEME_LIGHT)
    scene.leading.setFocus()
    QApplication.processEvents()
    scene.tab_to_control()
    assert scene.ring() is not None


def test_cleanup_removes_a_ring_that_is_showing(qapp, focus_scene) -> None:
    scene = focus_scene(QPushButton("Run"))
    scene.tab_to_control()
    assert scene.ring() is not None

    theme_module.cleanup_theme_runtime(qapp)

    assert scene.ring() is None


def _scroll_dialog(area: QScrollArea, *, rows: int = 30) -> tuple[QDialog, list[QLineEdit]]:
    """A dialog too short for its scroll area's rows, with a button either side of the area."""

    dialog = QDialog()
    layout = QVBoxLayout(dialog)
    dialog.before = QPushButton("Before")
    dialog.after = QPushButton("After")
    content = QWidget()
    grid = QVBoxLayout(content)
    edits = []
    for row in range(rows):
        edits.append(QLineEdit(str(row)))
        grid.addWidget(edits[-1])
    area.setWidget(content)
    for widget in (dialog.before, area, dialog.after):
        layout.addWidget(widget)
    dialog.resize(320, 240)
    dialog.show()
    dialog.activateWindow()
    assert QTest.qWaitForWindowActive(dialog)
    QApplication.processEvents()
    assert area.verticalScrollBar().maximum() > 0
    return dialog, edits


def _press_tab(dialog: QDialog, *, backwards: bool = False) -> None:
    if backwards:
        QTest.keyClick(dialog.windowHandle(), Qt.Key.Key_Backtab, Qt.KeyboardModifier.ShiftModifier)
    else:
        QTest.keyClick(dialog.windowHandle(), Qt.Key.Key_Tab)
    QApplication.processEvents()


def _shown_rings(window: QWidget) -> list[QWidget]:
    return [ring for ring in window.findChildren(QWidget, "mufinderFocusRing") if ring.isVisible()]


def _is_fully_in_view(area: QScrollArea, widget: QWidget) -> bool:
    viewport = area.viewport()
    return viewport.rect().contains(widget.rect().translated(widget.mapTo(viewport, QPoint(0, 0))))


def test_controls_scroll_area_is_not_a_tab_stop_and_shows_no_ring(fresh_focus_tracker) -> None:
    area = theme_module.controls_scroll_area()
    dialog, edits = _scroll_dialog(area)
    dialog.before.setFocus()

    _press_tab(dialog)

    assert edits[0].hasFocus()
    assert [ring.parentWidget() for ring in _shown_rings(dialog)] == [edits[0]]
    dialog.close()


def test_tabbing_through_a_controls_scroll_area_keeps_each_control_in_view(
    fresh_focus_tracker,
) -> None:
    area = theme_module.controls_scroll_area()
    dialog, edits = _scroll_dialog(area)
    dialog.before.setFocus()

    for edit in edits:
        _press_tab(dialog)
        assert edit.hasFocus()
        assert _is_fully_in_view(area, edit), edit.text()

    _press_tab(dialog)
    assert dialog.after.hasFocus()
    dialog.close()


def test_tab_from_outside_scrolls_the_first_control_back_into_view(fresh_focus_tracker) -> None:
    area = theme_module.controls_scroll_area()
    dialog, edits = _scroll_dialog(area)
    dialog.before.setFocus()
    area.verticalScrollBar().setValue(area.verticalScrollBar().maximum())

    _press_tab(dialog)

    assert edits[0].hasFocus()
    assert _is_fully_in_view(area, edits[0])
    dialog.close()


def test_shift_tab_from_outside_scrolls_the_last_control_into_view(fresh_focus_tracker) -> None:
    area = theme_module.controls_scroll_area()
    dialog, edits = _scroll_dialog(area)
    dialog.after.setFocus()

    _press_tab(dialog, backwards=True)

    assert edits[-1].hasFocus()
    assert _is_fully_in_view(area, edits[-1])
    dialog.close()


def test_a_click_does_not_scroll_a_scroll_area(fresh_focus_tracker) -> None:
    area = theme_module.controls_scroll_area()
    dialog, edits = _scroll_dialog(area)
    dialog.before.setFocus()
    _press_tab(dialog)
    partly_shown = next(edit for edit in edits if not _is_fully_in_view(area, edit))

    QTest.mouseClick(partly_shown, Qt.MouseButton.LeftButton, pos=QPoint(4, 1))
    QApplication.processEvents()

    assert partly_shown.hasFocus()
    assert area.verticalScrollBar().value() == 0
    dialog.close()


def test_clicking_the_empty_part_of_a_controls_scroll_area_commits_a_line_edit(
    fresh_focus_tracker,
) -> None:
    window = QWidget()
    area = theme_module.controls_scroll_area(window)
    content = QWidget()
    edit = QLineEdit("3.5", content)
    QVBoxLayout(content).addWidget(edit, 0, Qt.AlignmentFlag.AlignTop)
    area.setWidget(content)
    QVBoxLayout(window).addWidget(area)
    window.resize(320, 240)
    window.show()
    window.activateWindow()
    assert QTest.qWaitForWindowActive(window)
    edit.setFocus()
    QTest.keyClicks(edit, "1")
    committed: list[bool] = []
    edit.editingFinished.connect(lambda: committed.append(True))

    QTest.mouseClick(content, Qt.MouseButton.LeftButton, pos=QPoint(100, 200))
    QApplication.processEvents()

    assert area.hasFocus()
    assert committed == [True]
    assert not _shown_rings(window)
    window.close()


def test_focus_returning_to_a_clicked_controls_scroll_area_shows_no_ring(
    fresh_focus_tracker,
) -> None:
    area = theme_module.controls_scroll_area()
    dialog, edits = _scroll_dialog(area)
    dialog.before.setFocus()
    _press_tab(dialog)
    area.setFocus()
    QApplication.processEvents()

    assert area.hasFocus()
    assert not _shown_rings(dialog)
    dialog.close()


def test_focus_moved_during_keyboard_use_scrolls_every_area_around_it(
    fresh_focus_tracker,
) -> None:
    inner = theme_module.controls_scroll_area()
    inner.setMinimumHeight(120)
    content = QWidget()
    grid = QVBoxLayout(content)
    edits = [QLineEdit(str(row)) for row in range(30)]
    for edit in edits:
        grid.addWidget(edit)
    inner.setWidget(content)
    host = QWidget()
    host_layout = QVBoxLayout(host)
    host_layout.addSpacing(600)
    host_layout.addWidget(inner)
    host_layout.addSpacing(600)
    outer = theme_module.controls_scroll_area()
    outer.setWidget(host)
    dialog = QDialog()
    dialog.before = QPushButton("Before")
    layout = QVBoxLayout(dialog)
    layout.addWidget(dialog.before)
    layout.addWidget(outer)
    dialog.resize(320, 240)
    dialog.show()
    dialog.activateWindow()
    assert QTest.qWaitForWindowActive(dialog)
    dialog.before.setFocus()
    _press_tab(dialog)

    edits[-1].setFocus(Qt.FocusReason.ShortcutFocusReason)
    QApplication.processEvents()

    assert _is_fully_in_view(inner, edits[-1])
    assert _is_fully_in_view(outer, edits[-1])
    dialog.close()


@pytest.mark.parametrize("mode", [theme_module.THEME_LIGHT, theme_module.THEME_DARK])
@pytest.mark.parametrize("framed", [False, True])
def test_reading_scroll_area_keeps_its_stop_and_its_ring_covers_no_content(
    qapp, mode: str, framed: bool
) -> None:
    theme_module.cleanup_theme_runtime(qapp)
    theme_module.apply_theme(qapp, mode)
    area = theme_module.reading_scroll_area(framed=framed)
    dialog, _edits = _scroll_dialog(area)
    dialog.before.setFocus()
    viewport_before = area.viewport().geometry()
    pixels_before = area.viewport().grab().toImage()

    _press_tab(dialog)

    rings = _shown_rings(dialog)
    assert area.hasFocus()
    assert [ring.parentWidget() for ring in rings] == [area]
    assert area.viewport().geometry() == viewport_before
    assert not rings[0].mask().intersects(viewport_before)
    assert area.viewport().grab().toImage() == pixels_before
    accent = QColor(theme_module.current_palette().accent)
    assert area.grab().toImage().pixelColor(0, area.height() // 2) == accent
    dialog.close()
    theme_module.apply_theme(qapp, theme_module.THEME_LIGHT)


def _reading_window(area: QScrollArea, content: QWidget) -> QWidget:
    """A window with a button either side of ``area``, 320 x 400 and active."""

    window = QWidget()
    window.before = QPushButton("Before")
    window.after = QPushButton("After")
    area.setWidget(content)
    layout = QVBoxLayout(window)
    for widget in (window.before, area, window.after):
        layout.addWidget(widget)
    window.resize(320, 400)
    window.show()
    window.activateWindow()
    assert QTest.qWaitForWindowActive(window)
    QApplication.processEvents()
    window.before.setFocus()
    return window


def _tab_from_before(window: QWidget) -> QWidget:
    window.before.setFocus()
    QApplication.processEvents()
    QTest.keyClick(window.windowHandle(), Qt.Key.Key_Tab)
    QApplication.processEvents()
    return QApplication.focusWidget()


def test_reading_scroll_area_is_a_tab_stop_only_while_its_content_overflows(
    fresh_focus_tracker,
) -> None:
    area = theme_module.reading_scroll_area()
    label = QLabel("A read-only page.")
    label.setMinimumHeight(150)
    window = _reading_window(area, label)

    assert _tab_from_before(window) is window.after
    assert [ring.parentWidget() for ring in _shown_rings(window)] == [window.after]

    window.resize(320, 120)
    QApplication.processEvents()
    assert _tab_from_before(window) is area
    assert [ring.parentWidget() for ring in _shown_rings(window)] == [area]

    window.resize(320, 400)
    QApplication.processEvents()
    assert _tab_from_before(window) is window.after
    window.close()


def test_reading_scroll_area_follows_its_content_changing(fresh_focus_tracker) -> None:
    area = theme_module.reading_scroll_area()
    label = QLabel("A read-only page.")
    window = _reading_window(area, label)
    assert _tab_from_before(window) is window.after

    label.setMinimumHeight(1000)
    QApplication.processEvents()
    assert _tab_from_before(window) is area

    label.setMinimumHeight(0)
    QApplication.processEvents()
    assert _tab_from_before(window) is window.after
    window.close()


def test_reading_scroll_area_drops_its_ring_when_a_resize_leaves_nothing_to_scroll(
    fresh_focus_tracker,
) -> None:
    area = theme_module.reading_scroll_area()
    label = QLabel("A read-only page.")
    label.setMinimumHeight(150)
    window = _reading_window(area, label)
    window.resize(320, 120)
    QApplication.processEvents()
    assert _tab_from_before(window) is area

    window.resize(320, 400)
    QApplication.processEvents()

    assert not _shown_rings(window)
    window.close()


def test_always_tab_stop_reading_area_is_a_stop_when_its_content_fits(
    fresh_focus_tracker,
) -> None:
    area = theme_module.reading_scroll_area(always_tab_stop=True)
    window = _reading_window(area, QLabel("A short page."))

    assert _tab_from_before(window) is area
    assert [ring.parentWidget() for ring in _shown_rings(window)] == [area]
    window.close()


def test_reading_scroll_area_scrolls_from_the_keyboard(fresh_focus_tracker) -> None:
    area = theme_module.reading_scroll_area()
    window = QWidget()
    QVBoxLayout(window).addWidget(area)
    label = QLabel("A long read-only page.")
    label.setMinimumHeight(1000)
    area.setWidget(label)
    window.resize(320, 240)
    window.show()
    window.activateWindow()
    assert QTest.qWaitForWindowActive(window)
    area.setFocus()

    QTest.keyClick(area, Qt.Key.Key_PageDown)

    assert area.verticalScrollBar().value() > 0
    window.close()


# Runs in its own interpreter, because the failure takes the interpreter down.
_FOCUS_CHAIN_WALK_SCRIPT = """
import gc

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QApplication, QLabel, QPushButton, QTableWidget, QTabWidget, QVBoxLayout, QWidget,
)

from mufinder.app import theme

app = QApplication([])
theme.apply_theme(app, theme.THEME_LIGHT)
window = QWidget()
layout = QVBoxLayout(window)
lead = QPushButton("Before")
tabs = QTabWidget()
tabs.addTab(QLabel("first"), "First")
tabs.addTab(QLabel("second"), "Second")
table = QTableWidget(2, 2)
for widget in (lead, tabs, table):
    layout.addWidget(widget)
window.resize(400, 300)
window.show()
window.activateWindow()
assert QTest.qWaitForWindowActive(window)
lead.setFocus()


def walk_to_the_tab_bar_and_tab_past_it():
    previous = table.previousInFocusChain()
    while not (previous.isVisible() and previous.focusPolicy() & Qt.FocusPolicy.TabFocus):
        previous = previous.previousInFocusChain()
    previous.setFocus(Qt.FocusReason.OtherFocusReason)
    QTest.qWait(10)
    QTest.keyClick(window.windowHandle(), Qt.Key.Key_Tab)
    QTest.qWait(10)


for _ in range(2):
    walk_to_the_tab_bar_and_tab_past_it()
QApplication.sendPostedEvents(None, 52)
gc.collect()

bar = tabs.tabBar()
assert sum(c.metaObject().className() == "QToolButton" for c in bar.children()) == 2
# The bar lays out its scroll buttons here, so a deleted button crashes it.
tabs.addTab(QLabel("third"), "Third")
tabs.resize(80, 200)
app.setStyleSheet("QTabBar::tab { padding: 9px; }")
app.processEvents()
"""


def test_ring_leaves_qt_owned_children_to_qt_through_a_garbage_collection() -> None:
    finished = subprocess.run(
        [sys.executable, "-c", _FOCUS_CHAIN_WALK_SCRIPT],
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert finished.returncode == 0, finished.stderr[-2000:]


@pytest.mark.parametrize("palette", [theme_module.light_palette(), theme_module.dark_palette()])
def test_navigator_rows_stay_readable_when_selected_or_hovered(palette) -> None:
    colours = theme_module.navigator_colours(palette)
    contrast = theme_module._contrast_ratio

    assert len({colours.selected_fill, colours.hover_fill, palette.bg_surface}) == 3
    assert colours.selection_bar == palette.accent
    for fill in (colours.selected_fill, colours.hover_fill, palette.bg_surface):
        assert contrast(colours.text, fill) >= 4.5, fill
    # A quiet label is drawn on the plain or hovered surface, never on the selected one.
    for fill in (colours.hover_fill, palette.bg_surface):
        assert contrast(colours.quiet_text, fill) >= 4.5, fill


def _selection_view(kind: str, status_colour: str) -> QWidget:
    """Return a two-row, three-column view whose second row is selected."""

    brush = QBrush(QColor(status_colour))
    if kind == "list":
        view = QListWidget()
        view.addItems(["first", "second"])
        view.item(1).setForeground(brush)
    elif kind == "tree":
        view = QTreeWidget()
        view.setColumnCount(3)
        parent = QTreeWidgetItem(["first", "", ""])
        view.addTopLevelItem(parent)
        child = QTreeWidgetItem(["", "failed", ""])
        child.setForeground(1, brush)
        parent.addChild(child)
        view.expandAll()
    else:
        view = QTableWidget(2, 3)
        view.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        view.setItem(1, 1, QTableWidgetItem("failed"))
        view.item(1, 1).setForeground(brush)
        view.setItem(1, 2, QTableWidgetItem(""))
        view.setColumnHidden(0, kind == "table with its first column hidden")
        view.setItem(1, 0, QTableWidgetItem(""))
    return view


@pytest.mark.parametrize("mode", [theme_module.THEME_LIGHT, theme_module.THEME_DARK])
@pytest.mark.parametrize("kind", ["table", "table with its first column hidden", "tree", "list"])
def test_a_selected_row_is_tinted_with_an_accent_bar_and_keeps_its_text_colours(
    restore_app_theme, mode: str, kind: str
) -> None:
    theme_module.apply_theme(restore_app_theme, mode)
    palette = theme_module.current_palette()
    fill = theme_module.selected_row_fill()
    view = _selection_view(kind, palette.status_failed)
    view.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    view.resize(420, 200)
    view.show()
    restore_app_theme.processEvents()
    model = view.model()
    row = model.index(0, 0, model.index(0, 0)) if kind == "tree" else model.index(1, 0)
    view.selectionModel().select(
        row,
        QItemSelectionModel.SelectionFlag.ClearAndSelect | QItemSelectionModel.SelectionFlag.Rows,
    )

    image = view.viewport().grab().toImage()
    status_rect = view.visualRect(row if kind == "list" else row.siblingAtColumn(1))
    y = status_rect.bottom() - 2
    status = QColor(palette.status_failed)
    # The text's edges are blended with the tint, so take the pixel nearest its colour.
    nearest = min(
        max(
            abs(pixel.red() - status.red()),
            abs(pixel.green() - status.green()),
            abs(pixel.blue() - status.blue()),
        )
        for x in range(status_rect.left() + 3, status_rect.right())
        for line in range(status_rect.top(), status_rect.bottom())
        for pixel in (image.pixelColor(x, line),)
    )

    assert [image.pixelColor(x, y).name() for x in range(3)] == [
        palette.accent.lower(),
        palette.accent.lower(),
        fill.lower(),
    ]
    assert image.pixelColor(status_rect.right() - 4, y).name() == fill.lower()
    assert nearest <= 40
    # Only the row's left edge carries the bar.
    if kind in ("table", "tree"):
        assert image.pixelColor(status_rect.left(), y).name() == fill.lower()
    view.close()


@pytest.mark.parametrize("palette", [theme_module.light_palette(), theme_module.dark_palette()])
def test_a_selected_rows_underline_stands_out_from_plain_and_striped_rows(palette) -> None:
    underline = theme_module.selected_row_underline(palette)
    for background in (palette.bg_surface, palette.bg_surface_alt):
        assert _contrast_ratio(underline, background) >= 3


@pytest.mark.parametrize("mode", [theme_module.THEME_LIGHT, theme_module.THEME_DARK])
def test_every_kind_of_selection_is_marked_with_more_than_the_tint(
    restore_app_theme, mode: str
) -> None:
    theme_module.apply_theme(restore_app_theme, mode)
    accent = QColor(theme_module.current_palette().accent)
    table = workflow_table_utils.create_workflow_table(
        ("A", "B"),
        selection_behavior=QAbstractItemView.SelectionBehavior.SelectItems,
        show_vertical_header=True,
    )
    table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    table.setRowCount(3)
    for row in range(3):
        for column in range(2):
            table.setItem(row, column, QTableWidgetItem(""))
    table.resize(420, 200)
    table.show()
    table.item(1, 1).setSelected(True)
    restore_app_theme.processEvents()

    # A cell selected on its own carries the bar, and a striped table the underline.
    image = table.viewport().grab().toImage()
    cell = table.visualItemRect(table.item(1, 1))
    assert image.pixelColor(cell.left(), cell.center().y()) == accent
    assert image.pixelColor(cell.center().x(), cell.bottom()) == QColor(
        theme_module.selected_row_underline()
    )

    # A row's number is marked too, for a table whose controls cover its cells.
    table.selectRow(1)
    restore_app_theme.processEvents()
    header = table.verticalHeader()
    image = header.viewport().grab().toImage()
    middle = header.sectionViewportPosition(1) + header.sectionSize(1) // 2
    assert image.pixelColor(0, middle) == accent
    assert image.pixelColor(header.width() - 3, middle) == QColor(theme_module.selected_row_fill())
    table.close()


def test_is_theme_change_event_matches_palette_and_style_events() -> None:
    from PySide6.QtCore import QEvent

    for event_type in (
        QEvent.Type.PaletteChange,
        QEvent.Type.ApplicationPaletteChange,
        QEvent.Type.StyleChange,
    ):
        assert theme_module.is_theme_change_event(QEvent(event_type)) is True
    assert theme_module.is_theme_change_event(QEvent(QEvent.Type.Resize)) is False
    assert theme_module.is_theme_change_event(None) is False


def test_uep_isosurface_colours_and_swatch_contrast() -> None:
    assert theme_module.DEFAULT_UEP_ISOSURFACE_COLOR == "#dc2626"
    assert theme_module.contrasting_swatch_text_color(QColor("#dc2626")) == QColor("#ffffff")
    assert theme_module.contrasting_swatch_text_color(QColor("#f5e6a3")) == QColor("#1f1a17")
    assert "#12ab34" in theme_module.uep_color_swatch_stylesheet("#12ab34")
    assert "#12ab34" in theme_module.uep_color_button_stylesheet("#12ab34")


@pytest.mark.parametrize("palette", [theme_module.light_palette(), theme_module.dark_palette()])
def test_phonon_animation_toggle_colours_stay_readable_in_both_themes(palette) -> None:
    colours = theme_module.active_toggle_colours(palette)
    contrast = theme_module._contrast_ratio

    assert colours.fill == palette.success
    assert colours.hover_fill != colours.fill
    assert contrast(colours.text, colours.fill) >= 4.5
    assert contrast(colours.text, colours.hover_fill) >= 4.5
    assert contrast(palette.success, palette.bg_primary) >= 4.5


def test_phonon_animation_controls_use_theme_stylesheet_and_dynamic_property(
    restore_app_theme,
) -> None:
    qapp = restore_app_theme
    button = QPushButton("Play animation")
    label = QLabel("Animation paused")

    theme_module.style_phonon_animation_controls(button, label)
    assert button.objectName() == "phononAnimationButton"
    assert label.objectName() == "phononAnimationStatusLabel"
    assert button.property("animationRunning") == "false"
    assert label.property("animationRunning") == "false"
    assert button.styleSheet() == ""
    assert label.styleSheet() == ""

    theme_module.set_phonon_animation_running(button, label, True)
    assert button.property("animationRunning") == "true"
    assert label.property("animationRunning") == "true"
    assert button.styleSheet() == ""
    assert label.styleSheet() == ""

    for mode in (theme_module.THEME_LIGHT, theme_module.THEME_DARK):
        theme_module.apply_theme(qapp, mode)
        palette = theme_module.current_palette()
        colours = theme_module.active_toggle_colours(palette)
        sheet = qapp.styleSheet()
        assert 'QPushButton#phononAnimationButton[animationRunning="true"]' in sheet
        assert 'QLabel#phononAnimationStatusLabel[animationRunning="true"]' in sheet
        assert colours.fill in sheet
        assert colours.text in sheet


def test_structure_overlay_colours_expose_symmetry_and_transition_state_tokens_with_contrast() -> (
    None
):
    colours = theme_module.STRUCTURE_OVERLAY_COLOURS
    tokens = (
        colours.symmetry_plane,
        colours.symmetry_axis,
        colours.transition_state_marker,
    )
    assert all(re.fullmatch(r"#[0-9A-Fa-f]{6}", colour) for colour in tokens)
    assert len(set(tokens)) == 3
    assert colours.transition_state_marker not in {
        colours.muon,
        colours.path_start,
        colours.path_end,
    }

    def _shaded_blended(foreground: str, background: str, shade: float, alpha: float = 0.92) -> str:
        fg = [int(foreground.lstrip("#")[index : index + 2], 16) for index in (0, 2, 4)]
        bg = [int(background.lstrip("#")[index : index + 2], 16) for index in (0, 2, 4)]
        channels = [
            min(255, max(0, round(alpha * shade * f_val + (1.0 - alpha) * b_val)))
            for f_val, b_val in zip(fg, bg)
        ]
        return "#" + "".join(f"{channel:02X}" for channel in channels)

    light_palette = theme_module.light_palette()
    dark_palette = theme_module.dark_palette()
    for role in ("symmetry_plane", "symmetry_axis", "transition_state_marker"):
        colour = getattr(colours, role)
        # Raw tokens stay readable against card/legend surfaces in both themes.
        assert _contrast_ratio(colour, light_palette.bg_surface) >= 3.0
        assert _contrast_ratio(colour, dark_palette.bg_surface) >= 3.0
        # Under the viewer's VTK lighting (ambient 0.72 + diffuse 0.2 * intensity 0.62,
        # alpha 0.92), even a dimly lit isometric facet on the dark viewer background
        # (shade 0.76) and a fully lit facet on the light background (shade 0.844)
        # maintain >= 3:1 contrast.
        dark_dim = _shaded_blended(colour, dark_palette.bg_primary, shade=0.76, alpha=0.92)
        dark_dim_ratio = _contrast_ratio(dark_dim, dark_palette.bg_primary)
        assert dark_dim_ratio >= 3.0, (
            f"dim-facet shared {role} ({colour} -> {dark_dim}) on dark: {dark_dim_ratio:.2f}"
        )
        light_lit = _shaded_blended(colour, light_palette.bg_primary, shade=0.844, alpha=0.92)
        light_lit_ratio = _contrast_ratio(light_lit, light_palette.bg_primary)
        assert light_lit_ratio >= 3.0, (
            f"lit-facet shared {role} ({colour} -> {light_lit}) on light: {light_lit_ratio:.2f}"
        )


def test_structure_overlay_colours_helper_adapts_to_light_and_dark_themes(
    restore_app_theme,
) -> None:
    qapp = restore_app_theme
    theme_module.apply_theme(qapp, theme_module.THEME_LIGHT)
    light_colours = theme_module.structure_overlay_colours()
    assert light_colours == theme_module.structure_overlay_colours(theme_module.light_palette())

    theme_module.apply_theme(qapp, theme_module.THEME_DARK)
    dark_colours = theme_module.structure_overlay_colours()
    assert dark_colours == theme_module.structure_overlay_colours(theme_module.dark_palette())

    tuned = ("path_arrow", "symmetry_plane", "symmetry_axis", "transition_state_marker")
    for role in tuned:
        assert getattr(light_colours, role) != getattr(dark_colours, role)
    for fixed_role in (
        "muon",
        "path_start",
        "path_end",
        "spin_up",
        "spin_down",
        "line",
        "highlight",
    ):
        assert getattr(light_colours, fixed_role) == getattr(
            theme_module.STRUCTURE_OVERLAY_COLOURS, fixed_role
        )
        assert getattr(dark_colours, fixed_role) == getattr(
            theme_module.STRUCTURE_OVERLAY_COLOURS, fixed_role
        )

    for palette, colours in (
        (theme_module.light_palette(), light_colours),
        (theme_module.dark_palette(), dark_colours),
    ):
        for role in tuned:
            colour = getattr(colours, role)
            assert re.fullmatch(r"#[0-9A-Fa-f]{6}", colour)
            for background in (palette.bg_primary, palette.bg_surface):
                ratio = _contrast_ratio(colour, background)
                assert ratio >= 4.5, (
                    f"{palette.mode} {role} ({colour}) on {background}: {ratio:.2f}"
                )


# Runs in its own interpreter under the GTK platform theme. Like Qt on a GNOME desktop,
# that theme lists Return and Enter among the keys that press a focused button, whatever
# its auto-default; Qt's default theme, as offscreen, does not.
_GNOME_ENTER_SCRIPT = """
import json
import sys
from pathlib import Path

from PySide6.QtCore import QTimer, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QApplication, QDialog, QDialogButtonBox, QPushButton, QVBoxLayout, QWidget,
)

from mufinder.settings import use_temporary_settings

use_temporary_settings(Path(sys.argv[1]))
app = QApplication([])
from mufinder.app import theme
from mufinder.app import workflow_table_utils as wtu

results = {}

# The platform condition: Enter presses a focused, non-auto-default button on a page.
page = QWidget()
page_button = QPushButton("Run", page)
page_button.setAutoDefault(False)
pressed = []
page_button.clicked.connect(lambda: pressed.append(True))
page.show()
page_button.setFocus()
QTest.keyClick(page_button, Qt.Key.Key_Return)
results["platform_presses_focused"] = bool(pressed)
theme.apply_theme(app, theme.THEME_LIGHT)


def on_modal(focus_text):
    def step():
        box = app.activeModalWidget()
        if box is None:
            QTimer.singleShot(10, step)
            return
        button = next(b for b in box.findChildren(QPushButton) if b.text().startswith(focus_text))
        button.setFocus()
        app.processEvents()
        QTest.keyClick(button, Qt.Key.Key_Return)
        if box.isVisible():
            results.setdefault("left_open", []).append(focus_text)
            box.reject()

    QTimer.singleShot(0, step)


on_modal("Remove row")
results["remove_row_removed"] = wtu.confirm_destructive(
    None, "Remove row", "Remove 1 row?", accept_label="Remove row"
)
on_modal("Show details")
results["details_removed"] = wtu.confirm_destructive(
    None, "Remove", "Remove 2 rows?", accept_label="Remove 2 rows", detailed_text="a\\nb"
)


def dialog_with(*names, default=True):
    dialog = QDialog()
    layout = QVBoxLayout(dialog)
    clicked = []
    buttons = {}
    for name in names:
        button = QPushButton(name, dialog)
        button.setAutoDefault(False)
        button.clicked.connect(lambda _c=False, n=name: clicked.append(n))
        layout.addWidget(button)
        buttons[name] = button
    if default:
        box = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel, dialog)
        ok = box.addButton("OK", QDialogButtonBox.ButtonRole.AcceptRole)
        ok.clicked.connect(lambda: clicked.append("OK"))
        buttons["OK"] = ok
        layout.addWidget(box)
    dialog.show()
    app.processEvents()
    return dialog, buttons, clicked


dialog, buttons, clicked = dialog_with("Browse…")
buttons["Browse…"].setFocus()
QTest.keyClick(buttons["Browse…"], Qt.Key.Key_Return)
results["browse"] = clicked
dialog.close()

# FailedJobDialog's Details toggle is a QToolButton: Enter presses Close, not the toggle.
from uuid import uuid4
from mufinder.app.failed_job_dialog import FailedJobDialog
from mufinder.services.failure_diagnosis import FailedJobReport

failed = FailedJobDialog(
    [
        FailedJobReport(
            job_id=uuid4(),
            label="mu_site_1",
            status="failed",
            headline="SCF did not converge",
            facts=(),
            next_steps_lead="",
            next_steps=(),
            details=(("Log", "line 1\\nline 2"),),
            output_directory=None,
        )
    ],
    can_resubmit=True,
    can_continue=False,
    open_folder=lambda _p: None,
)
failed.show()
app.processEvents()
failed.details_toggle.setFocus()
QTest.keyClick(failed.details_toggle, Qt.Key.Key_Return)
app.processEvents()
results["failed_job_details_open"] = failed.details_toggle.isChecked()
results["failed_job_visible"] = failed.isVisible()
results["failed_job_closed"] = failed.result() == QDialog.DialogCode.Rejected
failed.close()

# No button box and no auto-default button: no default, so Enter is left alone.
dialog, buttons, clicked = dialog_with("First", "Second", default=False)
results["no_default_has_default"] = any(b.isDefault() for b in dialog.findChildren(QPushButton))
buttons["First"].setFocus()
QTest.keyClick(buttons["First"], Qt.Key.Key_Return)
results["no_default"] = clicked
dialog.close()
print(json.dumps(results))
"""


def test_enter_on_a_focused_button_presses_the_default_under_the_gtk_theme(tmp_path) -> None:
    env = {**os.environ, "QT_QPA_PLATFORM": "offscreen", "QT_QPA_PLATFORMTHEME": "gtk3"}
    env["XDG_CONFIG_HOME"] = str(tmp_path / "config")
    finished = subprocess.run(
        [sys.executable, "-c", _GNOME_ENTER_SCRIPT, str(tmp_path / "settings")],
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
    )
    if finished.returncode != 0 and "cannot open display" in finished.stderr:
        pytest.skip("the GTK platform theme needs a display, and there is none here")
    assert finished.returncode == 0, finished.stderr[-2000:]
    results = json.loads(finished.stdout.strip().splitlines()[-1])
    if not results["platform_presses_focused"]:
        pytest.skip("the GTK platform theme is not available here")

    # Tab to the destructive answer, then Enter: the filled Cancel is pressed.
    assert results["remove_row_removed"] is False
    # Enter on Show details… presses the default too, and closes the box.
    assert results["details_removed"] is False
    assert "left_open" not in results
    # Enter on a helper beside OK presses OK.
    assert results["browse"] == ["OK"]
    # Enter on FailedJobDialog's Details QToolButton presses Close, not the toggle.
    assert results["failed_job_details_open"] is False
    assert results["failed_job_visible"] is False
    assert results["failed_job_closed"] is True
    # A dialog with no default keeps the platform's behaviour.
    assert results["no_default_has_default"] is False
    assert results["no_default"] == ["First"]


class _GnomeButton(QPushButton):
    """A push button that, as on a GNOME desktop, presses itself on Return and Enter."""

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.click()
            return
        super().keyPressEvent(event)


class _GnomeToolButton(QToolButton):
    """A tool button that, as on a GNOME desktop, presses itself on Return and Enter."""

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.click()
            return
        super().keyPressEvent(event)


def _enter_dialog(
    *, tool_button: bool = False
) -> tuple[QDialog, dict[str, QPushButton | QToolButton], list[str]]:
    dialog = QDialog()
    layout = QVBoxLayout(dialog)
    clicked: list[str] = []
    if tool_button:
        helper: QPushButton | QToolButton = _GnomeToolButton(dialog)
        helper.setText("Details")
        helper.setCheckable(True)
    else:
        helper = _GnomeButton("Browse…", dialog)
    layout.addWidget(helper)
    box = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel, dialog)
    ok = box.addButton("OK", QDialogButtonBox.ButtonRole.AcceptRole)
    layout.addWidget(box)
    buttons: dict[str, QPushButton | QToolButton] = {"helper": helper, "OK": ok}
    for name, button in buttons.items():
        button.clicked.connect(lambda _c=False, n=name: clicked.append(n))
    ok.setDefault(True)
    dialog.show()
    QApplication.processEvents()
    helper.setFocus()
    return dialog, buttons, clicked


def _key(widget: QWidget, key: Qt.Key, *, modifiers=Qt.KeyboardModifier.NoModifier, repeat=False):
    for kind in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease):
        QApplication.sendEvent(widget, QKeyEvent(kind, key, modifiers, "", repeat))


@pytest.mark.parametrize("tool_button", [False, True], ids=["push-button", "tool-button"])
@pytest.mark.parametrize(
    ("case", "expected"),
    [
        ("return", ["OK"]),
        ("keypad enter", ["OK"]),
        ("space", ["helper"]),
        ("disabled default", []),
        ("repeat", []),
        ("with shift", ["helper"]),
    ],
)
def test_enter_on_a_focused_dialog_button_presses_the_default(
    restore_app_theme, tool_button: bool, case: str, expected: list[str]
) -> None:
    theme_module.apply_theme(restore_app_theme, theme_module.THEME_LIGHT)
    dialog, buttons, clicked = _enter_dialog(tool_button=tool_button)
    helper = buttons["helper"]
    try:
        if case == "return":
            _key(helper, Qt.Key.Key_Return)
        elif case == "keypad enter":
            _key(helper, Qt.Key.Key_Enter, modifiers=Qt.KeyboardModifier.KeypadModifier)
        elif case == "space":
            QTest.keyClick(helper, Qt.Key.Key_Space)
        elif case == "disabled default":
            buttons["OK"].setEnabled(False)
            _key(helper, Qt.Key.Key_Return)
        elif case == "repeat":
            _key(helper, Qt.Key.Key_Return, repeat=True)
        elif case == "with shift":
            _key(helper, Qt.Key.Key_Return, modifiers=Qt.KeyboardModifier.ShiftModifier)
        assert clicked == expected
    finally:
        dialog.close()
        dialog.deleteLater()


@pytest.mark.parametrize("window_kind", ["page", "dialog without a button box"])
def test_enter_outside_a_button_box_dialog_is_left_to_the_button(
    restore_app_theme, window_kind: str
) -> None:
    theme_module.apply_theme(restore_app_theme, theme_module.THEME_LIGHT)
    window = QWidget() if window_kind == "page" else QDialog()
    button = _GnomeButton("Save as", window)
    other = QPushButton("Save", window)
    layout = QVBoxLayout(window)
    layout.addWidget(button)
    layout.addWidget(other)
    other.setDefault(True)
    clicked: list[str] = []
    button.clicked.connect(lambda: clicked.append("Save as"))
    other.clicked.connect(lambda: clicked.append("Save"))
    window.show()
    QApplication.processEvents()
    _key(button, Qt.Key.Key_Return)
    # The asset editors, which have no button box, press the focused button on Enter.
    assert clicked == ["Save as"]
    window.close()
    window.deleteLater()


def test_apply_theme_skips_reapplying_when_mode_scale_and_stylesheet_match(
    restore_app_theme, monkeypatch
) -> None:
    qapp = restore_app_theme
    theme_module.apply_theme(qapp, theme_module.THEME_LIGHT)

    builds = 0
    real_build = theme_module._build_stylesheet

    def _counting_build(palette):
        nonlocal builds
        builds += 1
        return real_build(palette)

    monkeypatch.setattr(theme_module, "_build_stylesheet", _counting_build)

    # Identical mode, text scale, and installed stylesheet short-circuit.
    assert theme_module.apply_theme(qapp, theme_module.THEME_LIGHT) == theme_module.THEME_LIGHT
    assert builds == 0

    # Changing mode re-applies.
    assert theme_module.apply_theme(qapp, theme_module.THEME_DARK) == theme_module.THEME_DARK
    assert builds == 1
    assert theme_module.apply_theme(qapp, theme_module.THEME_DARK) == theme_module.THEME_DARK
    assert builds == 1

    # Changing desktop text scale re-applies.
    monkeypatch.setattr(theme_module, "text_scale", lambda: 1.5)
    assert theme_module.apply_theme(qapp, theme_module.THEME_DARK) == theme_module.THEME_DARK
    assert builds == 2
    assert theme_module.apply_theme(qapp, theme_module.THEME_DARK) == theme_module.THEME_DARK
    assert builds == 2

    # Replacing the application stylesheet outside apply_theme forces re-application.
    qapp.setStyleSheet("")
    assert theme_module.apply_theme(qapp, theme_module.THEME_DARK) == theme_module.THEME_DARK
    assert builds == 3


def test_apply_theme_restores_drifted_font_and_palettes_without_rebuilding_stylesheet(
    restore_app_theme, monkeypatch
) -> None:
    from PySide6.QtGui import QFont, QPalette
    from PySide6.QtWidgets import QToolTip

    qapp = restore_app_theme
    theme_module.apply_theme(qapp, theme_module.THEME_LIGHT)

    expected_palette = QPalette(qapp.palette())
    expected_tooltip_palette = QPalette(QToolTip.palette())
    expected_font = QFont(qapp.font())

    builds = 0
    stylesheet_sets = 0
    real_build = theme_module._build_stylesheet
    real_set_stylesheet = QApplication.setStyleSheet

    def _counting_build(palette):
        nonlocal builds
        builds += 1
        return real_build(palette)

    def _counting_set_stylesheet(app_instance, sheet):
        nonlocal stylesheet_sets
        stylesheet_sets += 1
        return real_set_stylesheet(app_instance, sheet)

    monkeypatch.setattr(theme_module, "_build_stylesheet", _counting_build)
    monkeypatch.setattr(QApplication, "setStyleSheet", _counting_set_stylesheet)

    # No-op reapply skips both stylesheet building and setStyleSheet.
    assert theme_module.apply_theme(qapp, theme_module.THEME_LIGHT) == theme_module.THEME_LIGHT
    assert builds == 0
    assert stylesheet_sets == 0

    # Mutate application font, application palette, and tooltip palette directly.
    drifted_font = QFont(expected_font)
    drifted_font.setPixelSize(expected_font.pixelSize() + 8)
    qapp.setFont(drifted_font)

    drifted_palette = QPalette(expected_palette)
    drifted_palette.setColor(QPalette.ColorRole.Window, QColor("#123456"))
    qapp.setPalette(drifted_palette)

    drifted_tooltip = QPalette(expected_tooltip_palette)
    drifted_tooltip.setColor(QPalette.ColorRole.ToolTipBase, QColor("#654321"))
    QToolTip.setPalette(drifted_tooltip)

    assert qapp.font() != expected_font
    assert qapp.palette() != expected_palette
    assert QToolTip.palette() != expected_tooltip_palette

    # Re-applying the same theme restores all three while avoiding stylesheet churn.
    assert theme_module.apply_theme(qapp, theme_module.THEME_LIGHT) == theme_module.THEME_LIGHT
    assert qapp.font() == expected_font
    assert qapp.palette() == expected_palette
    assert QToolTip.palette() == expected_tooltip_palette
    assert builds == 0
    assert stylesheet_sets == 0


def test_cleanup_theme_runtime_emits_no_disconnect_warnings(restore_app_theme) -> None:
    qapp = restore_app_theme
    theme_module.apply_theme(qapp, theme_module.THEME_LIGHT)

    table = QTableWidget(5, 2)
    scroll = QScrollArea()
    scroll.setWidget(QWidget())
    for widget in (table, scroll):
        widget.show()
    qapp.processEvents()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        theme_module.cleanup_theme_runtime(qapp)

    runtime_warnings = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert runtime_warnings == []

    for widget in (table, scroll):
        widget.close()
        widget.deleteLater()


def test_detach_theme_trackers_preserves_base_style_and_loaded_fonts(restore_app_theme) -> None:
    import shiboken6

    qapp = restore_app_theme
    theme_module.apply_theme(qapp, theme_module.THEME_LIGHT)
    original_style = theme_module._BASE_STYLE_INSTANCE
    assert theme_module._FOCUS_RING_TRACKER is not None
    assert theme_module._BASE_STYLE_APP is qapp
    assert original_style is not None
    assert shiboken6.isValid(original_style)
    assert theme_module._FONTS_LOADED is True

    theme_module.detach_theme_trackers(qapp)
    assert theme_module._FOCUS_RING_TRACKER is None
    assert theme_module._BASE_STYLE_APP is qapp
    assert theme_module._BASE_STYLE_INSTANCE is original_style
    assert shiboken6.isValid(original_style)
    assert theme_module._FONTS_LOADED is True

    theme_module.cleanup_theme_runtime(qapp)
    assert theme_module._BASE_STYLE_APP is None
    assert theme_module._BASE_STYLE_INSTANCE is None
    assert theme_module._FONTS_LOADED is False
