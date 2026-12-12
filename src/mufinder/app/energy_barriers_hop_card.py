"""The Energy Barriers step card: what one hop's two routes have done, one line per step.

The card shows the page's current hop as two titled sections, ``Direct saddle
route`` and ``NEB route``. Each line names a step (``Candidate``,
``Relaxation``, ``Saddle Hessian``, ``Result``; ``Seed``, ``Band``) with its own
status, the details behind it, and the actions that apply to it now. There is
no overall status.

The card only shows a :class:`HopCardModel`; the Energy Barriers controller
builds the model from the hop's projection
(:func:`~mufinder.services.energy_barrier_hops.energy_barrier_hop_projection`)
and the page's rows, and carries out the actions the card asks for through
:attr:`HopStepCard.action_requested`. Every button exists from the start and
is shown or hidden by the model, so the keyboard order and the focus hold while
the card refreshes.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from mufinder.app.action_errors import run_guarded_action
from mufinder.app.theme import (
    SPACING,
    card_margins,
    current_palette,
    form_spacing,
    is_theme_change_event,
    make_empty_state_label,
    set_label_text_colour,
    status_brush,
    style_hint_text,
    style_subsection_title,
)
from mufinder.app.wrapping_layout import WrappingRowLayout

#: The card's lines, by section, in the order they show.
DIRECT_SECTION_TITLE = "Direct saddle route"
NEB_SECTION_TITLE = "NEB route"
DIRECT_LINES: tuple[tuple[str, str], ...] = (
    ("candidate", "Candidate"),
    ("relaxation", "Relaxation"),
    ("hessian", "Saddle Hessian"),
    ("result", "Result"),
)
NEB_LINES: tuple[tuple[str, str], ...] = (
    ("seed", "Seed"),
    ("band", "Band"),
)

#: Each line's actions: id, button text and accessible name, in the order they show.
LINE_ACTIONS: dict[str, tuple[tuple[str, str, str], ...]] = {
    "candidate": (
        ("choose_ts", "Choose…", "Choose transition state for the direct saddle route"),
        ("unlink", "Unlink", "Unlink transition state"),
    ),
    "relaxation": (("stage_relaxation", "Stage relaxation…", "Stage transition-state relaxation"),),
    "hessian": (
        ("run_hessian", "Run muon Hessian…", "Run muon Hessian"),
        ("open_modes", "Open modes", "Open Hessian modes"),
    ),
    "result": (
        ("nudge", "Nudge off ridge…", "Nudge transition state off ridge"),
        ("mark_stopping", "Mark as stopping site", "Mark transition state as stopping site"),
    ),
    "seed": (
        ("choose_seed", "Choose saddle / seed…", "Choose saddle or NEB seed"),
        ("reset_auto", "Reset to Auto", "Reset NEB seed to Auto (IDPP)"),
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

#: What the card says while the page has hops but none is current.
NO_HOP_SELECTED_TEXT = "Select a hop to see what each route has done."
#: What the card says while the page has no hops.
NO_HOPS_TEXT = "No hops yet. Choose Add hops… to generate hops between two relaxed stopping sites."
ADD_HOPS_TEXT = "Add hops…"


@dataclass(frozen=True, slots=True)
class HopCardLine:
    """One step of a route: its status, the details behind it, and its colour.

    ``tone`` colours the status: ``""`` (plain), ``"warning"``, ``"muted"``,
    ``"accent"``, or ``"job:<status word>"`` for a job status coloured as the
    tables colour it.
    """

    status: str = ""
    details: tuple[str, ...] = ()
    tone: str = ""
    visible: bool = True


@dataclass(frozen=True, slots=True)
class HopCardAction:
    """Whether one of the card's buttons shows, and how; ``text`` overrides its label."""

    visible: bool = False
    enabled: bool = True
    tooltip: str = ""
    text: str = ""


@dataclass(frozen=True)
class HopCardModel:
    """Everything the card shows for one hop, or its empty state.

    ``lines`` and ``actions`` are keyed by the ids in :data:`DIRECT_LINES`,
    :data:`NEB_LINES` and :data:`LINE_ACTIONS`; a missing line is hidden and a
    missing action is hidden. ``empty_message`` replaces both sections; with
    ``show_add_hops`` the empty state offers ``Add hops…``.
    """

    key: str = ""
    heading: str = ""
    subheading: str = ""
    lines: Mapping[str, HopCardLine] = field(default_factory=dict)
    actions: Mapping[str, HopCardAction] = field(default_factory=dict)
    empty_message: str = ""
    show_add_hops: bool = False

    @classmethod
    def empty(cls, message: str, *, show_add_hops: bool = False) -> HopCardModel:
        return cls(empty_message=message, show_add_hops=show_add_hops)


class _CardLine:
    """The widgets of one line: caption, status, details and its buttons."""

    def __init__(self, parent: QWidget, line_id: str, caption: str) -> None:
        self.container = QWidget(parent)
        layout = QVBoxLayout(self.container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(SPACING.xs)
        heading = QHBoxLayout()
        heading.setContentsMargins(0, 0, 0, 0)
        heading.setSpacing(form_spacing())
        self.caption = QLabel(caption, self.container)
        self.caption.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        heading.addWidget(self.caption, 0, Qt.AlignmentFlag.AlignTop)
        self.status = QLabel("", self.container)
        self.status.setWordWrap(True)
        self.status.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.status.setAccessibleName(f"{caption} status")
        heading.addWidget(self.status, 1)
        layout.addLayout(heading)
        self.details = QLabel("", self.container)
        self.details.setWordWrap(True)
        self.details.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.details.setAccessibleName(f"{caption} details")
        style_hint_text(self.details)
        layout.addWidget(self.details)
        self.buttons_row = QWidget(self.container)
        buttons_layout = WrappingRowLayout(self.buttons_row, spacing=form_spacing())
        self.buttons: dict[str, QPushButton] = {}
        for action_id, text, accessible_name in LINE_ACTIONS.get(line_id, ()):
            button = QPushButton(text, self.buttons_row)
            button.setAccessibleName(accessible_name)
            button.setVisible(False)
            buttons_layout.addWidget(button)
            self.buttons[action_id] = button
        layout.addWidget(self.buttons_row)
        self.tone = ""


class HopStepCard(QWidget):
    """The step card of the Energy Barriers page; see the module docstring."""

    #: An action of the current hop: the action id and the hop's key.
    action_requested = Signal(str, str)
    add_hops_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAccessibleName("Hop steps")
        self._model = HopCardModel.empty(NO_HOPS_TEXT, show_add_hops=True)
        self._lines: dict[str, _CardLine] = {}
        self._buttons: dict[str, QPushButton] = {}

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(form_spacing())

        self._heading = QLabel("", self)
        self._heading.setWordWrap(True)
        self._heading.setAccessibleName("Hop")
        style_subsection_title(self._heading)
        layout.addWidget(self._heading)
        self._subheading = QLabel("", self)
        self._subheading.setWordWrap(True)
        self._subheading.setAccessibleName("Hop length and charge state")
        style_hint_text(self._subheading)
        layout.addWidget(self._subheading)

        self._empty_label = make_empty_state_label(NO_HOPS_TEXT, parent=self)
        layout.addWidget(self._empty_label)
        self._add_hops_button = QPushButton(ADD_HOPS_TEXT, self)
        self._add_hops_button.setAccessibleName("Add hops from the step card")
        self._add_hops_button.setToolTip(
            "Choose two relaxed stopping sites and generate the hops between them."
        )
        self._add_hops_button.clicked.connect(
            lambda: run_guarded_action("adding hops", self.add_hops_requested.emit, parent=self)
        )
        layout.addWidget(self._add_hops_button, 0, Qt.AlignmentFlag.AlignHCenter)

        self._direct_group = self._build_section(DIRECT_SECTION_TITLE, DIRECT_LINES)
        layout.addWidget(self._direct_group)
        self._neb_group = self._build_section(NEB_SECTION_TITLE, NEB_LINES)
        # The finished band's reaction profile, which the page hands over (set_band_profile).
        self._band_profile: QWidget | None = None
        layout.addWidget(self._neb_group)
        layout.addStretch(1)
        self._apply_model()

    def _build_section(self, title: str, lines: tuple[tuple[str, str], ...]) -> QGroupBox:
        group = QGroupBox(title, self)
        group_layout = QVBoxLayout(group)
        group_layout.setContentsMargins(card_margins())
        group_layout.setSpacing(form_spacing())
        for line_id, caption in lines:
            line = _CardLine(group, line_id, caption)
            group_layout.addWidget(line.container)
            self._lines[line_id] = line
            for action_id, button in line.buttons.items():
                self._buttons[action_id] = button
                button.clicked.connect(
                    lambda _checked=False, action=action_id: self._emit_action(action)
                )
        return group

    # -- public ----------------------------------------------------------------

    def model(self) -> HopCardModel:
        """The model the card shows."""

        return self._model

    def set_band_profile(self, widget: QWidget) -> None:
        """Put ``widget`` (the band's reaction profile) at the end of the NEB route section."""

        self._band_profile = widget
        widget.setParent(self._neb_group)
        layout = self._neb_group.layout()
        assert isinstance(layout, QVBoxLayout)
        layout.addWidget(widget)

    def set_model(self, model: HopCardModel) -> None:
        """Show ``model``; the same model again changes nothing."""

        if model == self._model:
            return
        self._model = model
        self._apply_model()

    def button(self, action_id: str) -> QPushButton:
        """The button of action ``action_id``, shown or not."""

        return self._buttons[action_id]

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

    def line_shown(self, line_id: str) -> bool:
        line = self._lines[line_id]
        return not line.container.isHidden()

    def heading_text(self) -> str:
        return self._heading.text()

    def subheading_text(self) -> str:
        return self._subheading.text()

    def empty_message(self) -> str:
        """The empty state's text, ``""`` while a hop is shown."""

        return self._empty_label.text() if not self._empty_label.isHidden() else ""

    # -- internals -------------------------------------------------------------

    def _button_section_hidden(self, action_id: str) -> bool:
        for line in self._lines.values():
            if action_id in line.buttons:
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
        self._add_hops_button.setVisible(empty and model.show_add_hops)
        self._heading.setText(model.heading)
        self._heading.setVisible(not empty and bool(model.heading))
        self._subheading.setText(model.subheading)
        self._subheading.setVisible(not empty and bool(model.subheading))
        self._direct_group.setVisible(not empty)
        self._neb_group.setVisible(not empty)
        for line_id, line in self._lines.items():
            spec = model.lines.get(line_id)
            shown = spec is not None and spec.visible and not empty
            line.container.setVisible(shown)
            if spec is None:
                continue
            line.status.setText(spec.status)
            line.details.setText("\n".join(spec.details))
            line.details.setVisible(bool(spec.details))
            line.tone = spec.tone
        for action_id, button in self._buttons.items():
            action = model.actions.get(action_id, HopCardAction())
            default_text = next(
                text
                for actions in LINE_ACTIONS.values()
                for candidate_id, text, _name in actions
                if candidate_id == action_id
            )
            button.setText(action.text or default_text)
            button.setToolTip(action.tooltip)
            button.setEnabled(action.enabled)
            button.setVisible(action.visible and not empty)
        for line in self._lines.values():
            line.buttons_row.setVisible(
                any(not button.isHidden() for button in line.buttons.values())
            )
        self._apply_tones()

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
            elif tone == "accent":
                colour = QColor(palette.accent)
            else:
                colour = None
            set_label_text_colour(line.status, colour)

    def changeEvent(self, event: QEvent) -> None:  # noqa: N802 - Qt API naming.
        super().changeEvent(event)
        if is_theme_change_event(event) and self._lines:
            self._apply_tones()
