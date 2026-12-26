"""The winter decorations: the snow bank, the flurry and the menu that chooses them."""

from __future__ import annotations

from collections.abc import Iterator

from PySide6.QtCore import QEvent, QPoint, QRect, Qt
from PySide6.QtGui import QRegion
from PySide6.QtWidgets import QApplication, QDockWidget, QMainWindow, QMenu, QWidget
import pytest

from mufinder.app import atomic_structure_viewer as viewer_module, seasonal_decorations as mod
from mufinder.app.seasonal_decorations import SeasonalDecorations, SnowBank, SnowFlurry
from mufinder.app.theme import THEME_DARK, THEME_LIGHT, apply_theme
from mufinder.settings import application_settings
from tests.support.qt import pump_until, shown_text


@pytest.fixture
def window(restore_app_theme: QApplication) -> Iterator[QMainWindow]:
    apply_theme(restore_app_theme, THEME_LIGHT)
    window = QMainWindow()
    window.setCentralWidget(QWidget())
    dock = QDockWidget("Jobs", window)
    dock.setWidget(QWidget())
    window.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, dock)
    window.resize(600, 400)
    window.show()
    QApplication.processEvents()
    yield window
    window.close()


def _decorations(window: QMainWindow, season: str = "winter") -> SeasonalDecorations:
    dock = window.findChild(QDockWidget)
    return SeasonalDecorations(window, dock, application_settings(), season=season)


class _ScreenPainted(QWidget):
    """Stands in for the QWidget-based interactor of pyvistaqt 0.11."""

    def paintEngine(self) -> None:  # noqa: N802 - Qt API naming.
        # Without this override, as VTK's widget has, Windows refuses WA_PaintOnScreen.
        return None


def _settle(decorations: SeasonalDecorations) -> None:
    assert pump_until(lambda: not decorations._settling.isActive())


def _play(decorations: SeasonalDecorations) -> None:
    decorations.play_flurry()
    _settle(decorations)


def _shown(window: QMainWindow, kind: type[QWidget]) -> list[QWidget]:
    QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)
    return [widget for widget in window.findChildren(kind) if widget.isVisible()]


def _menu_texts(decorations: SeasonalDecorations) -> dict[str, bool]:
    view = QMenu()
    decorations.add_menu(view)
    menus = view.findChildren(QMenu)
    return {shown_text(a.text()): a.isChecked() for menu in menus for a in menu.actions()}


def test_bank_stays_on_the_dock_edge_and_lets_the_mouse_through(window: QMainWindow) -> None:
    _decorations(window)
    dock = window.findChild(QDockWidget)
    (bank,) = _shown(window, SnowBank)

    for height in (120, 200):
        window.resizeDocks([dock], [height], Qt.Orientation.Vertical)
        window.resize(window.width() + 50, window.height())
        QApplication.processEvents()
        assert bank.geometry().top() < dock.geometry().top() < bank.geometry().bottom()
        assert bank.width() == dock.width()
    on_edge = QPoint(dock.width() // 2, dock.geometry().top() + 2)
    assert window.childAt(on_edge) is not bank

    dock.hide()
    assert not bank.isVisible()
    dock.show()
    assert bank.isVisible()


def test_bank_is_drawn_again_only_when_its_look_changes(
    window: QMainWindow, monkeypatch: pytest.MonkeyPatch
) -> None:
    drawn: list[int] = []
    draw = mod._bank_pixmap
    monkeypatch.setattr(
        mod, "_bank_pixmap", lambda width, scale: drawn.append(width) or draw(width, scale)
    )
    _decorations(window)
    (bank,) = _shown(window, SnowBank)
    light = bank.grab().toImage()
    bank.grab()
    assert len(drawn) == 1

    apply_theme(QApplication.instance(), THEME_DARK)
    assert bank.grab().toImage() != light
    assert len(drawn) == 2


@pytest.mark.parametrize(
    ("saved", "bank", "flurry", "ticked"),
    [
        (None, 1, 1, "Decorations and animation"),
        ("nonsense", 1, 1, "Decorations and animation"),
        (mod.DECORATIONS_OFF, 0, 0, "Off"),
        (mod.DECORATIONS_STILL, 1, 0, "Decorations only"),
        (mod.DECORATIONS_ANIMATED, 1, 1, "Decorations and animation"),
    ],
)
def test_saved_choice_decides_what_shows(
    window: QMainWindow, saved: str | None, bank: int, flurry: int, ticked: str
) -> None:
    if saved is not None:
        application_settings().setValue(mod.SEASONAL_DECORATIONS_KEY, saved)
    decorations = _decorations(window)
    _play(decorations)

    assert len(_shown(window, SnowBank)) == bank
    assert len(_shown(window, SnowFlurry)) == flurry
    assert [text for text, checked in _menu_texts(decorations).items() if checked] == [ticked]


def test_choosing_shows_at_once_and_is_saved(window: QMainWindow) -> None:
    decorations = _decorations(window)

    for choice, bank, flurry in (
        (mod.DECORATIONS_ANIMATED, 1, 1),
        (mod.DECORATIONS_OFF, 0, 0),
        (mod.DECORATIONS_STILL, 1, 0),
    ):
        decorations.choose(choice)
        _settle(decorations)
        assert len(_shown(window, SnowBank)) == bank
        assert len(_shown(window, SnowFlurry)) == flurry
        assert mod.load_decorations(application_settings()) == choice


def test_flurry_ends_by_itself_and_can_play_again(
    window: QMainWindow, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(mod, "FLURRY_SECONDS", 0.1)
    application_settings().setValue(mod.SEASONAL_DECORATIONS_KEY, mod.DECORATIONS_ANIMATED)
    decorations = _decorations(window)

    for _ in range(2):
        decorations.play_flurry()
        _play(decorations)
        (flurry,) = _shown(window, SnowFlurry)
        assert flurry.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        assert pump_until(lambda: not _shown(window, SnowFlurry))
        assert not window.findChildren(SnowFlurry)


def test_decorations_let_the_mouse_through_as_native_views(window: QMainWindow) -> None:
    # A 3D viewer makes its siblings native, and the system then chooses which view a click
    # reaches: macOS gave every click to the snow until it ended.
    _play(_decorations(window))
    window.centralWidget().winId()

    for kind in (SnowBank, SnowFlurry):
        (decoration,) = _shown(window, kind)
        assert not decoration.isWindow()
        decoration.winId()
        flags = decoration.windowHandle().flags()
        assert flags & Qt.WindowType.WindowTransparentForInput
    assert not window.windowHandle().flags() & Qt.WindowType.WindowTransparentForInput


def test_flurry_does_not_play_in_a_hidden_window(window: QMainWindow) -> None:
    application_settings().setValue(mod.SEASONAL_DECORATIONS_KEY, mod.DECORATIONS_ANIMATED)
    decorations = _decorations(window)
    window.hide()
    _play(decorations)

    assert not window.findChildren(SnowFlurry)


def test_a_stall_neither_starts_the_flurry_nor_uses_it_up(
    window: QMainWindow, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The first project's 3D viewer loads after the page's first paint, for seconds.
    clock = [0.0]
    monkeypatch.setattr(mod, "monotonic", lambda: clock[0])
    decorations = _decorations(window)
    decorations.play_flurry()
    decorations._settling.stop()

    for _ in range(mod._SETTLED_FRAMES - 1):
        decorations._check_settled()
    clock[0] += 10
    for _ in range(mod._SETTLED_FRAMES):
        assert not _shown(window, SnowFlurry)
        decorations._check_settled()
    assert not _shown(window, SnowFlurry)
    decorations._check_settled()
    (flurry,) = _shown(window, SnowFlurry)

    clock[0] += 10
    flurry._advance()
    assert flurry.isVisible()
    assert flurry._elapsed == 0

    # Slow drawing is no stall: the flurry still ends on time.
    frames = 0
    while flurry._timer.isActive():
        clock[0] += 0.5
        flurry._advance()
        frames += 1
    assert frames == mod.FLURRY_SECONDS / 0.5


def test_flurry_waits_for_the_background_pyvista_import(
    window: QMainWindow, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The project's 3D viewer is built when the import ends, which would stall the snow.
    importing = [True]
    monkeypatch.setattr(mod, "pyvista_import_running", lambda: importing[0])
    monkeypatch.setattr(mod, "monotonic", lambda: 0.0)
    decorations = _decorations(window)
    decorations.play_flurry()
    decorations._settling.stop()

    for _ in range(3 * mod._SETTLED_FRAMES):
        decorations._check_settled()
    assert not _shown(window, SnowFlurry)

    importing[0] = False
    for _ in range(mod._SETTLED_FRAMES):
        assert not _shown(window, SnowFlurry)
        decorations._check_settled()
    assert len(_shown(window, SnowFlurry)) == 1


def test_flurry_leaves_a_view_painted_on_the_screen_uncovered(
    window: QMainWindow, monkeypatch: pytest.MonkeyPatch
) -> None:
    view = _ScreenPainted(window.centralWidget())
    view.setGeometry(40, 30, 200, 100)
    monkeypatch.setattr(viewer_module, "_interactors", {view})
    decorations = _decorations(window)
    application_settings().setValue(mod.SEASONAL_DECORATIONS_KEY, mod.DECORATIONS_ANIMATED)
    _play(decorations)
    (flurry,) = _shown(window, SnowFlurry)
    view.show()
    flurry._advance()
    assert flurry.mask().isEmpty()

    view.setAttribute(Qt.WidgetAttribute.WA_PaintOnScreen)
    flurry._advance()
    covered = QRect(view.mapTo(window, QPoint(0, 0)), view.size())
    assert flurry.mask() == QRegion(window.rect()) - QRegion(covered)

    view.hide()
    flurry._advance()
    assert flurry.mask().isEmpty()


def test_bank_covers_only_what_it_draws(window: QMainWindow) -> None:
    _decorations(window)
    (bank,) = _shown(window, SnowBank)
    drawn = mod._bank_pixmap(bank.width(), 1.0).toImage()

    for x in range(bank.width()):
        for y in range(bank.height()):
            if drawn.pixelColor(x, y).alpha() > 128:
                assert bank.mask().contains(QPoint(x, y))
    assert not bank.mask().contains(QPoint(bank.width() // 2, 0))


@pytest.mark.parametrize("season", ["spring", "summer", "autumn", "none"])
def test_other_seasons_have_no_decorations_and_no_menu(window: QMainWindow, season: str) -> None:
    application_settings().setValue(mod.SEASONAL_DECORATIONS_KEY, mod.DECORATIONS_ANIMATED)
    decorations = _decorations(window, season)
    _play(decorations)

    assert not _shown(window, SnowBank)
    assert not _shown(window, SnowFlurry)
    assert not _menu_texts(decorations)
