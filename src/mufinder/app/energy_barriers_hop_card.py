"""The Energy Barriers step card: what one hop's two routes have done, one line per step.

The card shows the page's current hop as two titled sections, ``Direct saddle
route`` and ``NEB route``. Each line names a step (``Candidate``,
``Relaxation``, ``Saddle Hessian``, ``Result``; ``Seed``, ``Band``) with its own
status, the details behind it, and the actions that apply to it now; the
direct route's ``Initial Hessian`` and ``Final Hessian`` lines (one
``Endpoint Hessian`` line for a hop between two images of one site) show the
endpoints' muon Hessians beside the saddle's. There is no overall status.

The card only shows a :class:`HopCardModel`; the Energy Barriers controller
builds the model from the hop's projection
(:func:`~mufinder.services.energy_barrier_hops.energy_barrier_hop_projection`)
and carries out the actions the card asks for through
:attr:`HopStepCard.action_requested`. Every button exists from the start and
is shown or hidden by the model, so the keyboard order and the focus hold while
the card refreshes.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from PySide6.QtCore import QEvent, QObject, Qt, Signal
from PySide6.QtGui import QColor, QResizeEvent
from PySide6.QtWidgets import (
    QApplication,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from mufinder.app.action_errors import run_guarded_action
from mufinder.app.eliding_label import ElidingLabel
from mufinder.app.theme import (
    SPACING,
    controls_scroll_area,
    current_palette,
    form_spacing,
    is_theme_change_event,
    make_empty_state_label,
    set_label_text_colour,
    status_brush,
    style_hint_text,
    style_inline_group,
    style_link_button,
    style_subsection_title,
    style_warning_text,
)
from mufinder.app.wrapping_layout import WrappingRowLayout

#: The card's lines, by section, in the order they show.
DIRECT_SECTION_TITLE = "Direct saddle route"
NEB_SECTION_TITLE = "NEB route"
DIRECT_LINES: tuple[tuple[str, str], ...] = (
    ("candidate", "Candidate"),
    ("relaxation", "Relaxation"),
    ("hessian", "Saddle Hessian"),
    ("initial_hessian", "Initial Hessian"),
    ("final_hessian", "Final Hessian"),
    # ``Run missing Hessians…`` on a row of its own under the Hessian lines: what a
    # submission puts on those lines (``Cancel``) never takes its place.
    ("hessian_batch", ""),
    ("result", "Result"),
)
NEB_LINES: tuple[tuple[str, str], ...] = (
    ("seed", "Seed"),
    ("band", "Band"),
)

#: What each Hessian line calls its site in the ids and accessible names of its actions.
HESSIAN_LINE_ROLES: dict[str, str] = {
    "hessian": "saddle",
    "initial_hessian": "initial",
    "final_hessian": "final",
}


def hessian_action_id(verb: str, role: str) -> str:
    """The id of a Hessian line's action: ``configure``, ``run_local``, ``run_cluster``,
    ``cancel``, ``inspect`` or ``show`` for the ``saddle``, ``initial`` or ``final`` line."""

    if verb in ("run_local", "run_cluster"):
        return f"run_{role}_hessian_{verb.removeprefix('run_')}"
    return f"{verb}_{role}_hessian"


_HESSIAN_ACTION_NAMES = {
    "configure": "Configure {} Hessian",
    "run_local": "Run {} Hessian locally",
    "run_cluster": "Run {} Hessian on cluster",
    "cancel": "Cancel {} Hessian",
    "inspect": "Inspect {} Hessian failure",
    "show": "Show {} Hessian in Quantum Corrections",
}


def hessian_action_name(verb: str, site: str) -> str:
    """The accessible name of a Hessian line's action for its ``site`` (``saddle``, ``endpoint``…)."""

    return _HESSIAN_ACTION_NAMES[verb].format(site)


def _hessian_link(role: str) -> tuple[str, str, str]:
    """A Hessian line's ``Quantum Corrections →`` link."""

    return (
        hessian_action_id("show", role),
        "Quantum Corrections →",
        hessian_action_name("show", role),
    )


def _hessian_row_actions(role: str) -> tuple[tuple[str, str, str], ...]:
    """A Hessian line's actions on its Quantum Corrections row, in the order they show."""

    texts = {
        "configure": "Configure…",
        "run_local": "Run local",
        "run_cluster": "Run on cluster",
        "cancel": "Cancel",
        "inspect": "Inspect failure",
    }
    return tuple(
        (hessian_action_id(verb, role), text, hessian_action_name(verb, role))
        for verb, text in texts.items()
    )


#: Each line's actions: id, button text and accessible name, in the order they show.
LINE_ACTIONS: dict[str, tuple[tuple[str, str, str], ...]] = {
    "candidate": (
        ("choose_ts", "Choose…", "Choose transition state for the direct saddle route"),
        ("unlink", "Unlink", "Unlink transition state"),
    ),
    "relaxation": (
        ("stage_relaxation", "Stage relaxation", "Stage transition-state relaxation"),
        ("configure_relaxation", "Configure…", "Configure transition-state relaxation"),
        ("run_relaxation_local", "Run local", "Run transition-state relaxation locally"),
        ("run_relaxation_cluster", "Run on cluster", "Run transition-state relaxation on cluster"),
        ("remove_relaxation", "Remove row", "Remove transition-state relaxation row"),
        ("cancel_relaxation", "Cancel", "Cancel transition-state relaxation"),
        ("inspect_relaxation", "Inspect failure", "Inspect transition-state relaxation failure"),
    ),
    "hessian": (
        *_hessian_row_actions("saddle"),
        ("run_hessian", "Run muon Hessian…", "Run muon Hessian"),
        ("open_modes", "Open modes", "Open Hessian modes"),
    ),
    "initial_hessian": (
        *_hessian_row_actions("initial"),
        ("open_initial_modes", "Open modes", "Open initial Hessian modes"),
    ),
    "final_hessian": (
        *_hessian_row_actions("final"),
        ("open_final_modes", "Open modes", "Open final Hessian modes"),
    ),
    "hessian_batch": (
        ("run_missing_hessians", "Run missing Hessians…", "Run missing muon Hessians"),
    ),
    "result": (
        ("nudge", "Nudge off ridge…", "Nudge transition state off ridge"),
        ("mark_stopping", "Mark as stopping site", "Mark transition state as stopping site"),
    ),
    "seed": (
        ("choose_seed", "Choose saddle / seed…", "Choose saddle or NEB seed"),
        ("reset_auto", "Reset to 'Auto'", "Reset NEB seed to Auto (IDPP)"),
    ),
    "band": (
        ("configure", "Configure…", "Configure NEB for this hop"),
        ("run_local", "Run local", "Run NEB locally for this hop"),
        ("run_cluster", "Run on cluster", "Run NEB on cluster for this hop"),
        ("cancel", "Cancel", "Cancel NEB job for this hop"),
        ("inspect", "Inspect failure", "Inspect NEB failure for this hop"),
        ("save_peak", "Save peak as transition state", "Save NEB peak as transition state"),
    ),
}

#: Each line's link: id, text and accessible name. It sits at the right end of the
#: status's row where it fits there, else on its own row under the status. It says
#: in words where the step's job lives and opens it there; it is not one of the
#: line's buttons, so it never moves them.
LINE_LINKS: dict[str, tuple[str, str, str]] = {
    "relaxation": (
        "show_relaxation",
        "Muon Sites →",
        "Show transition-state relaxation in Muon Sites",
    ),
    **{line_id: _hessian_link(role) for line_id, role in HESSIAN_LINE_ROLES.items()},
}

#: What the card says while the page has no hops.
NO_HOPS_TEXT = "No hops yet. Choose Add hops… to generate hops between two relaxed stopping sites."
#: The tooltip of both routes' sections: they are alternatives, not steps.
ROUTES_TOOLTIP = (
    "The direct saddle route and the NEB route are two ways to the same barrier. "
    "Either can be run on its own, or both, to compare them."
)
#: Pairs of a line's actions that sit on one row: beside the status or below, together.
_KEPT_TOGETHER = (
    ("run_local", "run_cluster"),
    ("run_relaxation_local", "run_relaxation_cluster"),
    *(
        (hessian_action_id("run_local", role), hessian_action_id("run_cluster", role))
        for role in HESSIAN_LINE_ROLES.values()
    ),
)
#: Lines whose buttons stay together: all beside the status where they fit, else all below.
_BUTTONS_AS_ONE = frozenset({"relaxation"})
#: The one line under the heading that says so where it is always seen.
ROUTES_CAPTION = "Two routes to one barrier: run either, or both to compare."


@dataclass(frozen=True, slots=True)
class HopCardLine:
    """One step of a route: its status, the details behind it, and its colour.

    ``tone`` colours the status: ``""`` (plain, as for a name), ``"warning"``,
    ``"muted"``, or ``"job:<status word>"`` for a job status coloured as the
    tables colour it. ``caption`` replaces the line's own caption (the
    caption column widens to fit it). ``tooltip`` is the status's tooltip, for a
    line that keeps to one row and gives the rest there. ``warnings`` follow the
    details in the warning tone: what the step's result cannot be used for.
    ``link_under_status`` keeps the line's link on its own row under the status
    even where it would fit beside it.
    """

    status: str = ""
    details: tuple[str, ...] = ()
    tone: str = ""
    warnings: tuple[str, ...] = ()
    visible: bool = True
    caption: str = ""
    tooltip: str = ""
    link_under_status: bool = False


@dataclass(frozen=True, slots=True)
class HopCardAction:
    """Whether one of the card's buttons shows, and how.

    ``text`` and ``accessible_name`` override its label and its accessible name.
    """

    visible: bool = False
    enabled: bool = True
    tooltip: str = ""
    text: str = ""
    accessible_name: str = ""


@dataclass(frozen=True)
class HopCardModel:
    """Everything the card shows for one hop, or its empty state.

    ``lines`` and ``actions`` are keyed by the ids in :data:`DIRECT_LINES`,
    :data:`NEB_LINES` and :data:`LINE_ACTIONS`; a missing line is hidden and a
    missing action is hidden. ``empty_message`` replaces both sections.
    ``warning`` is said once under the heading, in the warning colour: what holds
    for the whole hop, such as why it is not a hop under the symmetry.
    """

    key: str = ""
    heading: str = ""
    subheading: str = ""
    warning: str = ""
    lines: Mapping[str, HopCardLine] = field(default_factory=dict)
    actions: Mapping[str, HopCardAction] = field(default_factory=dict)
    empty_message: str = ""

    @classmethod
    def empty(cls, message: str) -> HopCardModel:
        return cls(empty_message=message)


class _CardLine:
    """The widgets of one line: caption, status, details and its buttons.

    The caption, the status and as many of the buttons as fit share one row; the
    rest go on a row of their own under the details.
    """

    def __init__(self, parent: QWidget, line_id: str, caption: str) -> None:
        self.container = _LineWidget(parent, self)
        style_inline_group(self.container)
        # A box layout leaves no gap for what is hidden (no details, no buttons below).
        layout = QVBoxLayout(self.container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(SPACING.xs)
        self.layout = layout
        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.setSpacing(form_spacing())
        self.default_caption = caption
        self.buttons_as_one = line_id in _BUTTONS_AS_ONE
        self.caption = QLabel(caption, self.container)
        top.addWidget(self.caption, 0, Qt.AlignmentFlag.AlignVCenter)
        self.status = QLabel("", self.container)
        self.status.setWordWrap(True)
        self.status.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.status.setAccessibleName(f"{caption} status")
        top.addWidget(self.status, 1, Qt.AlignmentFlag.AlignVCenter)
        # A line with no caption is a row of buttons alone, from the line's start.
        self.caption.setVisible(bool(caption))
        self.status.setVisible(bool(caption))
        # The buttons beside the status, and those that do not fit there, under the details.
        self.inline_row = QWidget(self.container)
        style_inline_group(self.inline_row)
        self._inline_layout = WrappingRowLayout(self.inline_row, spacing=form_spacing())
        self._inline_layout.setContentsMargins(0, 0, 0, 0)
        top.addWidget(self.inline_row, 0, Qt.AlignmentFlag.AlignVCenter)
        self._top = top
        layout.addLayout(top)
        # The line's link: at the right end of the status's row where it fits, else on
        # this row of its own, in the status's column (place_buttons decides). It is
        # styled as the Site catalogue's ``Used in`` links, which also open a row on
        # its page.
        self.link: QPushButton | None = None
        self.link_row: QWidget | None = None
        self.link_indent: QWidget | None = None
        if line_id in LINE_LINKS:
            _link_id, text, accessible_name = LINE_LINKS[line_id]
            self.link_row = QWidget(self.container)
            style_inline_group(self.link_row)
            link_layout = QHBoxLayout(self.link_row)
            link_layout.setContentsMargins(0, 0, 0, 0)
            link_layout.setSpacing(form_spacing())
            self.link_indent = QWidget(self.link_row)
            style_inline_group(self.link_indent)
            link_layout.addWidget(self.link_indent)
            self.link = QPushButton(text, self.link_row)
            style_link_button(self.link)
            self.link.setAccessibleName(accessible_name)
            link_layout.addWidget(self.link)
            link_layout.addStretch(1)
            self._link_layout = link_layout
            self.link_row.setVisible(False)
            layout.addWidget(self.link_row)
        self._link_inline = False
        self.details = QLabel("", self.container)
        self.details.setWordWrap(True)
        self.details.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.details.setAccessibleName(f"{caption} details")
        style_hint_text(self.details)
        layout.addWidget(self.details)
        self.warnings = QLabel("", self.container)
        self.warnings.setWordWrap(True)
        self.warnings.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.warnings.setAccessibleName(f"{caption} warnings")
        style_warning_text(self.warnings)
        self.warnings.setVisible(False)
        layout.addWidget(self.warnings)
        self.buttons_row = QWidget(self.container)
        style_inline_group(self.buttons_row)
        self._below_layout = WrappingRowLayout(self.buttons_row, spacing=form_spacing())
        self._below_layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.buttons_row)
        self.buttons: dict[str, QPushButton] = {}
        for action_id, text, accessible_name in LINE_ACTIONS.get(line_id, ()):
            button = QPushButton(text, self.buttons_row)
            button.setAccessibleName(accessible_name)
            button.setVisible(False)
            self.buttons[action_id] = button
        # What moves between the rows: a button, or a pair kept together in one holder
        # (Run local and Run on cluster), which also wraps as one.
        self._units: list[QWidget] = []
        paired = {first: second for first, second in _KEPT_TOGETHER}
        skip: set[str] = set()
        for action_id, button in self.buttons.items():
            if action_id in skip:
                continue
            second = paired.get(action_id)
            if second in self.buttons:
                holder = QWidget(self.buttons_row)
                style_inline_group(holder)
                pair = QHBoxLayout(holder)
                pair.setContentsMargins(0, 0, 0, 0)
                pair.setSpacing(form_spacing())
                for member in (button, self.buttons[second]):
                    member.setParent(holder)
                    pair.addWidget(member)
                skip.add(second)
                self._units.append(holder)
            else:
                self._units.append(button)
        for unit in self._units:
            self._below_layout.addWidget(unit)
        self._inline_count = 0
        self.tone = ""
        self.link_under_status = False

    def place_buttons(self, width: int) -> bool:
        """Put the first buttons beside the status while they fit ``width``; the rest below.

        The line's link then goes at the right end of the status's row if it fits
        there too, else on its own row under the status. Return whether any button
        or the link moved between rows.
        """

        for unit in self._units:
            if not isinstance(unit, QPushButton):
                members = unit.findChildren(QPushButton)
                unit.setVisible(any(not member.isHidden() for member in members))
        shown = [unit for unit in self._units if not unit.isHidden()]
        status = self.status.fontMetrics().horizontalAdvance(self.status.text())
        caption = (
            (self.caption.minimumWidth() or self.caption.sizeHint().width())
            if not self.caption.isHidden()
            else -form_spacing()
        )
        used = caption + form_spacing() + status
        count = 0
        for unit in shown:
            used += form_spacing() + unit.sizeHint().width()
            if used > width:
                break
            count += 1
        if self.buttons_as_one and count < len(shown):
            count = 0
        inline_used = (
            caption
            + form_spacing()
            + status
            + sum(form_spacing() + unit.sizeHint().width() for unit in shown[:count])
        )
        link_moved = self._place_link(width, inline_used)
        # Beside buttons or the link, the status keeps its one line; alone, it wraps.
        self.status.setMinimumWidth(status if count or self._link_inline else 0)
        moved = count != self._inline_count or self._misplaced(shown, count)
        if moved:
            self._inline_count = count
            for unit in self._units:
                self._inline_layout.removeWidget(unit)
                self._below_layout.removeWidget(unit)
            inline = set(map(id, shown[:count]))
            for unit in self._units:
                hidden = unit.isHidden()
                if id(unit) in inline:
                    unit.setParent(self.inline_row)
                    self._inline_layout.addWidget(unit)
                else:
                    unit.setParent(self.buttons_row)
                    self._below_layout.addWidget(unit)
                unit.setVisible(not hidden)
        self.inline_row.setVisible(count > 0)
        self.buttons_row.setVisible(len(shown) > count)
        return moved or link_moved

    def _place_link(self, width: int, inline_used: int) -> bool:
        """Put the link at the right end of the status's row where it fits, else under it.

        A line whose model keeps its link under the status puts it there at any width.

        Return whether it moved between the two.
        """

        if self.link is None or self.link_row is None:
            return False
        shown = not self.link.isHidden()
        inline = (
            shown
            and not self.link_under_status
            and inline_used + form_spacing() + self.link.sizeHint().width() <= width
        )
        moved = inline != self._link_inline
        if moved:
            self._link_inline = inline
            if inline:
                self._link_layout.removeWidget(self.link)
                self.link.setParent(self.container)
                self._top.addWidget(self.link, 0, Qt.AlignmentFlag.AlignVCenter)
            else:
                self._top.removeWidget(self.link)
                self.link.setParent(self.link_row)
                self._link_layout.insertWidget(1, self.link)
            self.link.setVisible(shown)
        self.link_row.setVisible(shown and not inline)
        return moved

    def _misplaced(self, shown: list[QWidget], count: int) -> bool:
        inline = {id(unit) for unit in shown[:count]}
        return any(
            (unit.parentWidget() is self.inline_row) != (id(unit) in inline) for unit in shown
        )


class _LineWidget(QWidget):
    """A card line's container; the card places its buttons as the card's width changes."""

    def __init__(self, parent: QWidget, line: _CardLine) -> None:
        super().__init__(parent)
        self.line = line

    def event(self, event: QEvent) -> bool:
        # A status or caption with no tooltip of its own shows none, rather than the
        # tooltip of the route around it, which belongs to the route's heading.
        if event.type() == QEvent.Type.ToolTip:
            QToolTip.hideText()
            return True
        return super().event(event)


class HopStepCard(QWidget):
    """The step card of the Energy Barriers page; see the module docstring."""

    #: An action of the current hop: the action id and the hop's key.
    action_requested = Signal(str, str)
    #: Buttons moved between a line's rows, so the screen's Tab order changed.
    buttons_moved = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAccessibleName("Hop steps")
        self._model = HopCardModel.empty(NO_HOPS_TEXT)
        self._lines: dict[str, _CardLine] = {}
        self._buttons: dict[str, QPushButton] = {}

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(SPACING.xs)

        # The hop's name stays in view above the steps, which scroll. Its length and
        # charge state follow on the same row where they fit, and under it otherwise.
        self._heading_row = QWidget(self)
        style_inline_group(self._heading_row)
        self._heading_grid = QGridLayout(self._heading_row)
        self._heading_grid.setContentsMargins(0, 0, 0, 0)
        self._heading_grid.setHorizontalSpacing(form_spacing())
        self._heading_grid.setVerticalSpacing(SPACING.xs)
        self._heading = QLabel("", self._heading_row)
        self._heading.setWordWrap(True)
        self._heading.setAccessibleName("Hop")
        style_subsection_title(self._heading)
        self._heading_grid.addWidget(self._heading, 0, 0)
        self._subheading = QLabel("", self._heading_row)
        self._subheading.setWordWrap(True)
        self._subheading.setAccessibleName("Hop length and charge state")
        style_hint_text(self._subheading)
        self._subheading_inline: bool | None = None
        self._place_subheading()
        outer.addWidget(self._heading_row)
        self._warning = QLabel("", self)
        self._warning.setWordWrap(True)
        self._warning.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self._warning.setAccessibleName("Hop warning")
        style_warning_text(self._warning)
        self._warning.setVisible(False)
        outer.addWidget(self._warning)
        self._routes_caption = ElidingLabel(ROUTES_CAPTION, self)
        self._routes_caption.setAccessibleName("Routes")
        self._routes_caption.setToolTip(ROUTES_TOOLTIP)
        style_hint_text(self._routes_caption)
        outer.addWidget(self._routes_caption)

        self._scroll = controls_scroll_area(self)
        self._scroll.setAccessibleName("Hop route steps")
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._scroll.setWidgetResizable(True)
        body = QWidget(self._scroll)
        style_inline_group(body)
        layout = QVBoxLayout(body)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(form_spacing())

        self._empty_label = make_empty_state_label(NO_HOPS_TEXT, parent=body)
        layout.addWidget(self._empty_label)

        self._direct_group = self._build_section(body, DIRECT_SECTION_TITLE, DIRECT_LINES)
        layout.addWidget(self._direct_group)
        self._neb_group = self._build_section(body, NEB_SECTION_TITLE, NEB_LINES)
        # The finished band's reaction profile, which the page hands over (set_band_profile).
        self._band_profile: QWidget | None = None
        layout.addWidget(self._neb_group)
        layout.addStretch(1)
        self._scroll.setWidget(body)
        self._body = body
        outer.addWidget(self._scroll, 1)
        self._scroll.viewport().installEventFilter(self)
        body.installEventFilter(self)
        self._apply_model()

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802 - Qt API naming.
        if watched in (self._scroll.viewport(), self._body) and event.type() == QEvent.Type.Resize:
            self._place_line_buttons()
        elif watched is self._band_profile and event.type() in (
            QEvent.Type.ShowToParent,
            QEvent.Type.HideToParent,
        ):
            self._sync_profile_stretch()
        return super().eventFilter(watched, event)

    def _sync_profile_stretch(self) -> None:
        """Let a shown profile take the room the steps leave; otherwise the steps sit at the top."""

        shown = self._band_profile is not None and not self._band_profile.isHidden()
        body_layout = self._body.layout()
        assert isinstance(body_layout, QVBoxLayout)
        body_layout.setStretchFactor(self._neb_group, 1 if shown else 0)
        body_layout.setStretch(body_layout.count() - 1, 0 if shown else 1)
        band = self._lines["band"]
        neb_layout = self._neb_group.layout()
        assert isinstance(neb_layout, QVBoxLayout)
        neb_layout.setStretchFactor(band.container, 1 if shown else 0)

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802 - Qt API naming.
        super().resizeEvent(event)
        self._place_subheading()
        self._place_line_buttons()

    def _place_subheading(self) -> None:
        """Put the subheading beside the heading where both fit the card's width."""

        self._heading.ensurePolished()
        self._subheading.ensurePolished()
        needed = (
            self._heading.fontMetrics().horizontalAdvance(self._heading.text())
            + form_spacing()
            + self._subheading.fontMetrics().horizontalAdvance(self._subheading.text())
        )
        inline = needed <= self.width()
        if inline == self._subheading_inline:
            return
        self._subheading_inline = inline
        self._heading_grid.removeWidget(self._subheading)
        if inline:
            self._heading_grid.addWidget(
                self._subheading, 0, 1, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignBaseline
            )
            self._heading_grid.setColumnStretch(1, 1)
        else:
            self._heading_grid.addWidget(self._subheading, 1, 0, 1, 2)
            self._heading_grid.setColumnStretch(1, 0)

    def _place_line_buttons(self) -> None:
        """Put each line's buttons beside its status where they fit the card's width."""

        # What the body is wider than the scroll area shows (an inline status that no
        # longer fits holds it wider) comes off every line's width.
        overflow = max(0, self._body.width() - self._scroll.viewport().width())
        # Reparenting a focused button hides it briefly and can hand Delete to Hops.
        focused = QApplication.focusWidget()
        moved = False
        for line in self._lines.values():
            moved = line.place_buttons(line.container.width() - overflow) or moved
        if moved:
            if focused in self._buttons.values() and focused.isVisible() and focused.isEnabled():
                focused.setFocus(Qt.FocusReason.OtherFocusReason)
            self.buttons_moved.emit()

    def _build_section(
        self, parent: QWidget, title: str, lines: tuple[tuple[str, str], ...]
    ) -> QGroupBox:
        group = QGroupBox(title, parent)
        group.setToolTip(ROUTES_TOOLTIP)
        group_layout = QVBoxLayout(group)
        group_layout.setContentsMargins(0, 0, 0, 0)
        group_layout.setSpacing(form_spacing())
        for line_id, caption in lines:
            line = _CardLine(group, line_id, caption)
            group_layout.addWidget(line.container)
            self._lines[line_id] = line
            links = {LINE_LINKS[line_id][0]: line.link} if line.link is not None else {}
            for action_id, button in {**line.buttons, **links}.items():
                self._buttons[action_id] = button
                button.clicked.connect(
                    lambda _checked=False, action=action_id: self._emit_action(action)
                )
        return group

    # -- public ----------------------------------------------------------------

    def scroll_area(self) -> QScrollArea:
        """The scroll area of the card's steps; the heading stays above it."""

        return self._scroll

    def model(self) -> HopCardModel:
        """The model the card shows."""

        return self._model

    def set_band_profile(self, widget: QWidget) -> None:
        """Put ``widget`` (the band's reaction profile) under the Band line's status.

        The profile comes before the band's numbers and buttons, so the plot is in view
        before them on a short card; shown, it takes the height the steps leave.
        """

        self._band_profile = widget
        band = self._lines["band"]
        widget.setParent(band.container)
        band.layout.insertWidget(1, widget, 1)
        widget.installEventFilter(self)
        self._sync_profile_stretch()

    def set_model(self, model: HopCardModel) -> None:
        """Show ``model``; the same model again changes nothing."""

        if model == self._model:
            return
        self._model = model
        self._apply_model()

    def button(self, action_id: str) -> QPushButton:
        """The button of action ``action_id``, shown or not."""

        return self._buttons[action_id]

    def focus_line_action(self, line_id: str, preferred: tuple[str, ...] = ()) -> bool:
        """Give the keyboard focus to the first of ``preferred`` the line shows, else its first button.

        Returns whether a button took it; a line with no button shown leaves the focus.
        """

        line = self._lines.get(line_id)
        if line is None or line.container.isHidden():
            return False
        # The line's buttons, then its link: the link is the last of the line's controls.
        controls = dict(line.buttons)
        if line.link is not None:
            controls[LINE_LINKS[line_id][0]] = line.link
        shown = [action_id for action_id, button in controls.items() if not button.isHidden()]
        target = next((action for action in preferred if action in shown), None)
        target = target or (shown[0] if shown else None)
        if target is None:
            return False
        button = controls[target]
        button.setFocus(Qt.FocusReason.OtherFocusReason)
        self._scroll.ensureWidgetVisible(button)
        return True

    def visible_action_ids(self) -> list[str]:
        """The ids of the actions the card shows now, in card order."""

        return [
            action_id
            for action_id, button in self._buttons.items()
            if not button.isHidden() and not self._button_section_hidden(action_id)
        ]

    def line_text(self, line_id: str) -> tuple[str, str]:
        """The status and details a line shows, for tests and screen readers."""

        line = self._lines[line_id]
        return line.status.text(), line.details.text()

    def line_warnings(self, line_id: str) -> str:
        """The warnings a line shows under its details, ``""`` for none."""

        line = self._lines[line_id]
        return line.warnings.text() if not line.warnings.isHidden() else ""

    def line_shown(self, line_id: str) -> bool:
        line = self._lines[line_id]
        return not line.container.isHidden()

    def heading_text(self) -> str:
        return self._heading.text()

    def subheading_text(self) -> str:
        return self._subheading.text()

    def warning_text(self) -> str:
        """What the card says once for the whole hop in the warning colour, ``""`` for none."""

        return self._warning.text() if not self._warning.isHidden() else ""

    def empty_message(self) -> str:
        """The empty state's text, ``""`` while a hop is shown."""

        return self._empty_label.text() if not self._empty_label.isHidden() else ""

    # -- internals -------------------------------------------------------------

    def _button_section_hidden(self, action_id: str) -> bool:
        for line_id, line in self._lines.items():
            if action_id in line.buttons or LINE_LINKS.get(line_id, ("",))[0] == action_id:
                return line.container.isHidden() or bool(self._model.empty_message)
        return True

    def _emit_action(self, action_id: str) -> None:
        key = self._model.key
        if not key:
            return
        run_guarded_action(
            "acting on the hop", lambda: self.action_requested.emit(action_id, key), parent=self
        )

    def _apply_model(self) -> None:
        model = self._model
        empty = bool(model.empty_message)
        self._empty_label.setText(model.empty_message)
        self._empty_label.setVisible(empty)
        self._heading.setText(model.heading)
        self._heading.setVisible(not empty and bool(model.heading))
        self._subheading.setText(model.subheading)
        self._subheading.setVisible(not empty and bool(model.subheading))
        self._heading_row.setVisible(
            not self._heading.isHidden() or not self._subheading.isHidden()
        )
        self._warning.setText(model.warning)
        self._warning.setVisible(not empty and bool(model.warning))
        self._place_subheading()
        for line_id, line in self._lines.items():
            spec = model.lines.get(line_id)
            shown = spec is not None and spec.visible and not empty
            line.container.setVisible(shown)
            if spec is None:
                continue
            caption = spec.caption or line.default_caption
            if line.caption.text() != caption:
                line.caption.setText(caption)
                line.status.setAccessibleName(f"{caption} status")
                line.details.setAccessibleName(f"{caption} details")
                line.warnings.setAccessibleName(f"{caption} warnings")
            line.status.setText(spec.status)
            line.status.setToolTip(spec.tooltip)
            line.details.setText("\n".join(spec.details))
            line.details.setVisible(bool(spec.details))
            line.warnings.setText("\n".join(spec.warnings))
            line.warnings.setVisible(bool(spec.warnings))
            line.tone = spec.tone
            line.link_under_status = spec.link_under_status
        self._size_caption_column()
        for action_id, button in self._buttons.items():
            action = model.actions.get(action_id, HopCardAction())
            default_text, default_name = next(
                (text, name)
                for actions in (*LINE_ACTIONS.values(), tuple(LINE_LINKS.values()))
                for candidate_id, text, name in actions
                if candidate_id == action_id
            )
            button.setText(action.text or default_text)
            button.setAccessibleName(action.accessible_name or default_name)
            button.setToolTip(action.tooltip)
            button.setEnabled(action.enabled)
            button.setVisible(action.visible and not empty)
        # A route with no line to show (a result-only band's direct route) is not shown.
        for group, section in ((self._direct_group, DIRECT_LINES), (self._neb_group, NEB_LINES)):
            group.setVisible(
                not empty
                and any(not self._lines[line_id].container.isHidden() for line_id, _ in section)
            )
        # Only a hop with both routes to run has the choice the caption speaks of.
        self._routes_caption.setVisible(
            not self._direct_group.isHidden() and not self._neb_group.isHidden()
        )
        self._place_line_buttons()
        self._apply_tones()

    def _size_caption_column(self) -> None:
        """Start both sections' statuses in one column, as wide as the captions shown need.

        A column sized for captions the hop does not show would leave its statuses less room.
        """

        # Measured from the text, which a label's cached size hint may not follow.
        shown = [line.caption for line in self._lines.values() if not line.container.isHidden()]
        for label in shown:
            label.ensurePolished()
        width = max(
            (
                label.fontMetrics().size(0, label.text()).width()
                + label.contentsMargins().left()
                + label.contentsMargins().right()
                for label in shown
            ),
            default=0,
        )
        # Fixed, not a minimum: a label's cached size hint can hold an earlier, wider minimum.
        for line in self._lines.values():
            line.caption.setFixedWidth(width)
            if line.link_indent is not None:
                line.link_indent.setFixedWidth(width)

    def _apply_tones(self) -> None:
        palette = current_palette()
        for line in self._lines.values():
            tone = line.tone
            colour: QColor | None
            if tone.startswith("job:"):
                colour = status_brush(tone[4:]).color()
            elif tone == "warning":
                colour = QColor(palette.warning)
            elif tone == "muted":
                colour = QColor(palette.text_muted)
            else:
                colour = None
            set_label_text_colour(line.status, colour)

    def changeEvent(self, event: QEvent) -> None:  # noqa: N802 - Qt API naming.
        super().changeEvent(event)
        if is_theme_change_event(event) and self._lines:
            self._apply_tones()
