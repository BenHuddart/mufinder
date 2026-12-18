"""Tests for MuFinder's icon family: roles, bundled files, rendering and theme following."""

from __future__ import annotations

import gc
from pathlib import Path
import re
import shutil
import tomllib

import pytest
from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QColor, QIcon, QImage, QPixmap

import mufinder.app.icons as icons_module
from mufinder.app import theme as theme_module
from mufinder.app.icons import (
    ICON_FILES,
    ROLE_NAMES,
    disclosure_icon,
    icon,
    icon_file,
    job_state_icon,
    role_file,
    workflow_stage_icon,
)
from tests.support.qt import shown_text

STAGE_STATES = ("completed", "complete", "in_progress", "incomplete", "not_started", "unknown")
JOB_STATES = ("running", "queued", "submitting", "retrieving", "failed", "stopped", "cancelled")
SRC_APP = Path(__file__).resolve().parents[2] / "src" / "mufinder" / "app"


def _opaque_pixels_near(
    icon_to_render: QIcon,
    colour: str,
    *,
    size: int = 16,
    mode: QIcon.Mode = QIcon.Mode.Normal,
) -> int:
    """Count the clearly opaque pixels within a small tolerance of ``colour``."""

    target = QColor(colour)
    image = icon_to_render.pixmap(QSize(size, size), 2.0, mode).toImage()
    image = image.convertToFormat(QImage.Format.Format_ARGB32)
    count = 0
    for x in range(image.width()):
        for y in range(image.height()):
            pixel = image.pixelColor(x, y)
            if pixel.alpha() < 230:
                continue
            if (
                abs(pixel.red() - target.red()) <= 12
                and abs(pixel.green() - target.green()) <= 12
                and abs(pixel.blue() - target.blue()) <= 12
            ):
                count += 1
    return count


@pytest.fixture
def light_theme(restore_app_theme):
    theme_module.apply_theme(restore_app_theme, theme_module.THEME_LIGHT)
    yield restore_app_theme


def test_every_role_resolves_to_a_bundled_lucide_file(qapp) -> None:
    bundled = {path.name.removesuffix(".svg") for path in icon_file("x").parent.iterdir()}

    for role in ROLE_NAMES:
        assert icon_file(role_file(role)).is_file(), role
        assert not icon(role).pixmap(QSize(16, 16), 1.0).isNull(), role
    # Only the files the app uses are bundled, beside Lucide's licence.
    assert bundled == ICON_FILES | {"LICENSE.txt"}
    assert "ISC License" in icon_file("x").parent.joinpath("LICENSE.txt").read_text()


def test_icons_load_from_the_files_a_wheel_carries(qapp, monkeypatch, tmp_path) -> None:
    # Lay out mufinder/assets as an installed wheel would: only the files the
    # pyproject package-data globs select. Every icon must load from there.
    repo = SRC_APP.parents[2]
    pyproject = tomllib.loads((repo / "pyproject.toml").read_text(encoding="utf-8"))
    globs = pyproject["tool"]["setuptools"]["package-data"]["mufinder.assets"]
    source = repo / "src" / "mufinder" / "assets"
    installed = tmp_path / "mufinder" / "assets"
    for pattern in globs:
        if not pattern.startswith("icons/"):
            continue
        for path in source.glob(pattern):
            target = installed / path.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
    monkeypatch.setattr(icons_module, "files", lambda _package: installed)
    icons_module._svg_text.cache_clear()
    monkeypatch.setattr(icons_module, "_SHARED_ICONS", {})
    try:
        assert (installed / "icons" / "LICENSE.txt").is_file()
        for file_name in ICON_FILES:
            assert icon_file(file_name).is_file(), file_name
        for role in ROLE_NAMES:
            assert not icon(role).pixmap(QSize(16, 16), 1.0).isNull(), role
    finally:
        icons_module._svg_text.cache_clear()


def test_unknown_role_is_an_error(qapp) -> None:
    with pytest.raises(KeyError):
        icon("no_such_icon")


def test_row_removal_uses_the_dashboard_dismiss_cross(qapp) -> None:
    assert role_file("remove") == role_file("dismiss") == "x"


def test_no_page_takes_an_icon_from_the_desktop_or_a_text_glyph() -> None:
    # Pages ask mufinder.app.icons for a role: no desktop-theme or QStyle icons,
    # no Qt arrow glyphs, and no letter or symbol standing in for an icon. Only
    # theme.py's style answers QStyle's icon requests, with the family's icons.
    forbidden = re.compile(
        r"QIcon\.fromTheme|standardIcon\(|standardPixmap\(|setArrowType\("
        r"|setText\(\"(x|✕|\?|−|\+)\"\)|QPushButton\(\"(−|\+)\""
        r"|[▸▾ⓘ]|\\u24d8|\"⚠ |f\"⚠ "
    )
    offenders = [
        f"{path.name}:{number}"
        for path in sorted(SRC_APP.rglob("*.py"))
        if path.name != "theme.py"
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if forbidden.search(line)
    ]

    assert offenders == []


@pytest.mark.parametrize("dpr", [1.0, 2.0])
def test_icons_are_painted_at_the_requested_physical_size(qapp, dpr) -> None:
    rendered = [icon(role) for role in ROLE_NAMES]
    rendered += [job_state_icon(word) for word in (*JOB_STATES, "other")]
    rendered += [workflow_stage_icon(state) for state in STAGE_STATES]
    for each in rendered:
        for logical in (16, 22):
            pixmap = each.pixmap(QSize(logical, logical), dpr)

            expected = int(logical * dpr)
            assert (pixmap.width(), pixmap.height()) == (expected, expected)
            assert pixmap.devicePixelRatio() == dpr


def _rgba_image(pixmap) -> QImage:
    return pixmap.toImage().convertToFormat(QImage.Format.Format_ARGB32)


def test_icon_is_painted_for_the_device_pixel_ratio_not_resampled(qapp) -> None:
    # The 2x pixmap of a 16 px icon is the SVG painted straight onto 32
    # physical pixels: identical to a 32 px icon at 1x, and not the 16 px
    # rendering scaled up.
    rendered = icon("settings")
    at_2x = _rgba_image(rendered.pixmap(QSize(16, 16), 2.0))
    painted_at_32 = _rgba_image(rendered.pixmap(QSize(32, 32), 1.0))
    upscaled = _rgba_image(rendered.pixmap(QSize(16, 16), 1.0)).scaled(
        32, 32, mode=Qt.TransformationMode.SmoothTransformation
    )

    assert at_2x == painted_at_32
    assert at_2x != upscaled


def test_scaled_pixmap_reads_a_physical_size_before_qt_6_8(monkeypatch, qapp) -> None:
    # Before Qt 6.8, QIcon passes scaledPixmap the size already multiplied by
    # the scale; from 6.8 on it passes the logical size.
    engine = icons_module._TintedIconEngine(
        icons_module._draw_stage_pending, 16.0, icons_module._stage_colours
    )
    monkeypatch.setattr(icons_module, "_SCALED_PIXMAP_TAKES_LOGICAL_SIZE", False)
    old_style = engine.scaledPixmap(QSize(32, 32), QIcon.Mode.Normal, QIcon.State.Off, 2.0)
    monkeypatch.setattr(icons_module, "_SCALED_PIXMAP_TAKES_LOGICAL_SIZE", True)
    new_style = engine.scaledPixmap(QSize(16, 16), QIcon.Mode.Normal, QIcon.State.Off, 2.0)

    for pixmap in (old_style, new_style):
        assert (pixmap.width(), pixmap.height()) == (32, 32)
        assert pixmap.devicePixelRatio() == 2.0


def test_render_cache_keeps_scales_apart(qapp) -> None:
    rendered = icon("remove")

    at_1x = rendered.pixmap(QSize(32, 32), 1.0)
    at_2x = rendered.pixmap(QSize(16, 16), 2.0)

    assert at_1x.devicePixelRatio() == 1.0
    assert at_2x.devicePixelRatio() == 2.0


def test_copied_icon_can_be_changed_without_touching_the_original(qapp) -> None:
    # Changing a copy makes Qt clone the engine; the clone must outlive the
    # call that created it.
    original = icon("settings")
    copy = QIcon(original)
    extra = QPixmap(8, 8)
    extra.fill(QColor("#123456"))

    copy.addPixmap(extra)
    gc.collect()

    assert not copy.pixmap(QSize(16, 16), 1.0).isNull()
    assert not original.pixmap(QSize(16, 16), 1.0).isNull()
    assert icon("settings").availableSizes() == []
    del copy
    gc.collect()
    assert not icon("settings").pixmap(QSize(16, 16), 2.0).isNull()


@pytest.mark.parametrize(
    ("make", "colour_of"),
    [
        (lambda: icon("remove"), lambda palette: palette.text_primary),
        (lambda: icon("help_quiet"), lambda palette: palette.text_muted),
        (lambda: disclosure_icon(False, quiet=True), lambda palette: palette.text_muted),
        (lambda: icon("warning"), lambda palette: palette.warning),
        (lambda: icon("error"), lambda palette: palette.danger),
        (lambda: job_state_icon("failed"), lambda palette: palette.status_failed),
        (lambda: workflow_stage_icon("completed"), lambda palette: palette.seal_gold),
    ],
    ids=["ink", "muted", "muted-chevron", "warning", "error", "job-state", "stage-seal"],
)
def test_existing_icon_retints_on_a_theme_change(light_theme, make, colour_of) -> None:
    light = colour_of(theme_module.light_palette())
    dark = colour_of(theme_module.dark_palette())
    created_in_light = make()
    assert _opaque_pixels_near(created_in_light, light) > 0

    theme_module.apply_theme(light_theme, theme_module.THEME_DARK)

    assert _opaque_pixels_near(created_in_light, dark) > 0
    assert _opaque_pixels_near(created_in_light, light) == 0


@pytest.mark.parametrize("mode", [theme_module.THEME_LIGHT, theme_module.THEME_DARK])
def test_disabled_icon_is_drawn_in_the_disabled_text_colour(light_theme, mode) -> None:
    theme_module.apply_theme(light_theme, mode)
    palette = theme_module.current_palette()
    rendered = icon("remove")

    disabled = QIcon.Mode.Disabled
    assert _opaque_pixels_near(rendered, palette.text_disabled, mode=disabled) > 0
    assert _opaque_pixels_near(rendered, palette.text_primary, mode=disabled) == 0


def test_disclosure_icon_points_down_when_open(qapp) -> None:
    def image(each: QIcon) -> QImage:
        return each.pixmap(QSize(16, 16), 1.0).toImage()

    assert image(disclosure_icon(True)) == image(icon("chevron_down"))
    assert image(disclosure_icon(False)) == image(icon("chevron_right"))


def test_each_stage_state_has_its_own_seal(qapp) -> None:
    gold = theme_module.current_palette().seal_gold

    def image(state: str) -> QImage:
        return workflow_stage_icon(state).pixmap(QSize(16, 16), 1.0).toImage()

    assert image("complete") == image("completed")
    assert image("not_started") == image("incomplete")
    assert image("in_progress") != image("completed")
    assert image("in_progress") != image("incomplete")
    # Started and complete stages are gold; one not started has no gold in it.
    assert _opaque_pixels_near(workflow_stage_icon("in_progress"), gold) > 0
    assert _opaque_pixels_near(workflow_stage_icon("incomplete"), gold) == 0


def test_each_job_state_has_its_own_shape(qapp) -> None:
    files = {icons_module._JOB_STATE_FILES.get(word, "dot") for word in (*JOB_STATES, "other")}

    assert len(files) == len(JOB_STATES) + 1


def test_home_icon_and_file_menu_follow_appearance_switch(main_window, light_theme) -> None:
    # The window applies the saved or system theme when it is built, so the
    # light theme is applied after it.
    theme_module.apply_theme(light_theme, theme_module.THEME_LIGHT)
    light = theme_module.light_palette()
    dark = theme_module.dark_palette()

    def submenu_actions(actions, title: str) -> dict:
        menu = next(action.menu() for action in actions if shown_text(action.text()) == title)
        return {shown_text(action.text()): action for action in menu.actions()}

    menu_bar_actions = main_window.menuBar().actions()
    new_project = submenu_actions(menu_bar_actions, "File")["New project…"]
    view_actions = submenu_actions(menu_bar_actions, "View")
    appearance = submenu_actions(list(view_actions.values()), "Appearance")
    home_icon = icon("project_home")
    assert _opaque_pixels_near(home_icon, light.text_primary, size=22) > 0
    assert _opaque_pixels_near(new_project.icon(), light.text_primary) > 0

    appearance["Dark"].trigger()

    for rendered, size in ((home_icon, 22), (new_project.icon(), 16)):
        assert _opaque_pixels_near(rendered, dark.text_primary, size=size) > 0
        assert _opaque_pixels_near(rendered, light.text_primary, size=size) == 0
