"""The Energy Barriers page's dialogs: ``Add hops`` and ``Choose transition state``.

``Add hops`` picks the two equilibrium stopping sites and the maximum hop
length, then generates the symmetry-distinct hops between them. Each endpoint
is chosen in the Site catalogue as soon as the user picks it, so a cancelled
dialog keeps the sites chosen; only ``Add hops`` changes the page's hops.

``Choose transition state`` hosts the
:class:`~mufinder.app.transition_state_explorer_widget.TransitionStateExplorerWidget`
in a resizable window beside the page. Saving a transition state there does not
link it to a hop; ``Link to this hop`` links the selected saved transition state
to the hop the explorer shows.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from mufinder.app.action_errors import run_guarded_action
from mufinder.app.eliding_label import ElidingLabel
from mufinder.app.screen_utils import clamped_size
from mufinder.app.table_keyboard import set_screen_tab_order
from mufinder.app.text_editing import refresh_line_edit
from mufinder.app.theme import (
    controls_scroll_area,
    form_spacing,
    page_margins,
    style_hint_text,
)
from mufinder.app.transition_state_explorer_widget import TransitionStateExplorerWidget

ADD_HOPS_TITLE = "Add hops"
CHOOSE_TRANSITION_STATE_TITLE = "Choose transition state"
LINK_TO_HOP_TEXT = "Link to this hop"
NO_ENDPOINT_SELECTED_TEXT = "None selected"
NO_ENDPOINTS_AVAILABLE_TEXT = "No relaxed stopping sites yet"

#: What the Add hops dialog adds, in a sentence.
ADD_HOPS_HINT = (
    "Adds every symmetry-distinct hop from the initial to the final site that is no "
    "longer than the maximum length."
)
#: Says that saving a transition state is not linking it.
LINK_HINT = (
    "Saving a transition state does not link it. Select a saved transition state, "
    "then choose Link to this hop."
)


#: Which endpoint site a :class:`CounterpartNote` is about.
COUNTERPART_INITIAL = "initial"
COUNTERPART_FINAL = "final"


@dataclass(frozen=True, slots=True)
class CounterpartNote:
    """One line of the Add hops dialog about an endpoint site's magnetic counterparts."""

    text: str
    tooltip: str
    #: ``COUNTERPART_INITIAL`` or ``COUNTERPART_FINAL``: the line's place and name.
    endpoint: str = COUNTERPART_INITIAL
    #: The line's accessible description: the whole note, every position included.
    description: str = ""


@dataclass(frozen=True, slots=True)
class AddHopsEndpoints:
    """The endpoints the Add hops dialog shows, as the page last heard them."""

    reactant_key: str = ""
    reactant_label: str = ""
    product_key: str = ""
    product_label: str = ""
    has_project: bool = False
    has_eligible_endpoints: bool = False
    max_path_length_text: str = ""
    symmetry_note: str = ""
    #: One line per endpoint site with a magnetic counterpart not in the catalogue.
    counterpart_notes: tuple[CounterpartNote, ...] = ()


#: Adds the hops between two endpoint keys, up to a length; returns whether it did.
AddHopsHandler = Callable[[str, str, str], bool]


class AddHopsDialog(QDialog):
    """Choose two stopping sites and a maximum length, then add the hops between them."""

    change_reactant_requested = Signal()
    change_product_requested = Signal()

    def __init__(
        self,
        endpoints: AddHopsEndpoints,
        add_hops: AddHopsHandler,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(ADD_HOPS_TITLE)
        self._add_hops = add_hops
        self._endpoints = AddHopsEndpoints()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(page_margins())
        layout.setSpacing(form_spacing())

        form = QFormLayout()
        form.setSpacing(form_spacing())
        self._reactant_label, self._change_reactant_button = self._endpoint_row(
            form,
            "Initial",
            "Initial endpoint",
            "Change initial endpoint",
            "Choose the initial equilibrium stopping site from the Site catalogue.",
            "choosing the initial endpoint",
            self.change_reactant_requested,
        )
        self._product_label, self._change_product_button = self._endpoint_row(
            form,
            "Final",
            "Final endpoint",
            "Change final endpoint",
            "Choose the final equilibrium stopping site from the Site catalogue.",
            "choosing the final endpoint",
            self.change_product_requested,
        )

        length_row = QHBoxLayout()
        length_row.setSpacing(form_spacing())
        self._max_length_input = QLineEdit(self)
        self._max_length_input.setPlaceholderText("Auto")
        self._max_length_input.setClearButtonEnabled(True)
        for clear_button in self._max_length_input.findChildren(QToolButton):
            clear_button.setAccessibleName("Clear maximum hop length")
        self._max_length_input.setMaximumWidth(self.fontMetrics().horizontalAdvance("0" * 10))
        self._max_length_input.setAccessibleName("Maximum hop length in Å")
        self._max_length_input.setToolTip(
            "Optional maximum hop length in Å. Leave blank to use MuFinder's automatic cutoff."
        )
        length_row.addWidget(self._max_length_input)
        length_row.addWidget(QLabel("Å", self))
        length_row.addStretch(1)
        max_length_label = QLabel("Max length", self)
        max_length_label.setBuddy(self._max_length_input)
        form.addRow(max_length_label, length_row)
        layout.addLayout(form)

        self._symmetry_note = QLabel("", self)
        self._symmetry_note.setWordWrap(True)
        self._symmetry_note.setAccessibleName("Hop symmetry")
        style_hint_text(self._symmetry_note)
        layout.addWidget(self._symmetry_note)
        self._counterpart_notes: dict[str, QLabel] = {}
        for endpoint, name in (
            (COUNTERPART_INITIAL, "Initial site magnetic counterparts"),
            (COUNTERPART_FINAL, "Final site magnetic counterparts"),
        ):
            label = QLabel("", self)
            label.setWordWrap(True)
            label.setAccessibleName(name)
            style_hint_text(label)
            layout.addWidget(label)
            self._counterpart_notes[endpoint] = label
        hint = QLabel(ADD_HOPS_HINT, self)
        hint.setWordWrap(True)
        style_hint_text(hint)
        layout.addWidget(hint)

        buttons = QDialogButtonBox(self)
        self._add_button = buttons.addButton(ADD_HOPS_TITLE, QDialogButtonBox.ButtonRole.AcceptRole)
        self._add_button.setDefault(True)
        cancel = buttons.addButton(QDialogButtonBox.StandardButton.Cancel)
        cancel.setAutoDefault(False)
        buttons.accepted.connect(self._on_add_clicked)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self.set_endpoints(endpoints, preserve_edits=False)
        self.resize(clamped_size(self, 560, self.sizeHint().height()))

    def _endpoint_row(
        self,
        form: QFormLayout,
        caption: str,
        label_name: str,
        button_name: str,
        tooltip: str,
        action: str,
        signal: Signal,
    ) -> tuple[ElidingLabel, QPushButton]:
        row = QHBoxLayout()
        row.setSpacing(form_spacing())
        label = ElidingLabel(NO_ENDPOINTS_AVAILABLE_TEXT, self)
        label.setAccessibleName(label_name)
        label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        row.addWidget(label, 1)
        button = QPushButton("Change…", self)
        button.setAccessibleName(button_name)
        button.setToolTip(tooltip)
        button.setAutoDefault(False)
        button.clicked.connect(lambda: run_guarded_action(action, signal.emit, parent=self))
        row.addWidget(button)
        caption_label = QLabel(caption, self)
        caption_label.setBuddy(button)
        form.addRow(caption_label, row)
        return label, button

    def set_endpoints(self, endpoints: AddHopsEndpoints, *, preserve_edits: bool = True) -> None:
        """Show ``endpoints``; with ``preserve_edits`` a length being typed is kept."""

        self._endpoints = endpoints
        empty = (
            NO_ENDPOINT_SELECTED_TEXT
            if endpoints.has_eligible_endpoints
            else NO_ENDPOINTS_AVAILABLE_TEXT
        )
        for label, text in (
            (self._reactant_label, endpoints.reactant_label if endpoints.reactant_key else empty),
            (self._product_label, endpoints.product_label if endpoints.product_key else empty),
        ):
            label.setText(text)
            label.setToolTip(text)
        refresh_line_edit(
            self._max_length_input,
            endpoints.max_path_length_text.strip(),
            force=not preserve_edits,
            commit_on_finish=False,
        )
        self._symmetry_note.setText(endpoints.symmetry_note)
        self._symmetry_note.setVisible(bool(endpoints.symmetry_note))
        notes = {note.endpoint: note for note in endpoints.counterpart_notes}
        for endpoint, label in self._counterpart_notes.items():
            note = notes.get(endpoint, CounterpartNote("", ""))
            label.setText(note.text)
            label.setToolTip(note.tooltip)
            label.setAccessibleDescription(note.description or note.text)
            label.setVisible(bool(note.text))
        self._change_reactant_button.setEnabled(endpoints.has_project)
        self._change_product_button.setEnabled(endpoints.has_project)
        can_add = bool(endpoints.reactant_key and endpoints.product_key)
        self._add_button.setEnabled(can_add)
        self._add_button.setToolTip(
            "Add the hops between the initial and final sites."
            if can_add
            else "Choose an initial and a final stopping site first."
        )

    def max_length_text(self) -> str:
        return self._max_length_input.text().strip()

    def _on_add_clicked(self) -> None:
        endpoints = self._endpoints
        added = run_guarded_action(
            "adding hops",
            lambda: self._add_hops(
                endpoints.reactant_key, endpoints.product_key, self.max_length_text()
            ),
            parent=self,
        )
        if added:
            self.accept()


class ChooseTransitionStateDialog(QDialog):
    """A resizable window beside the page holding the transition-state explorer."""

    #: The dialog was shown; the explorer's hop may now discover its loci.
    opened = Signal()
    #: Link a saved transition state to a hop: the hop's key, the site id.
    link_requested = Signal(str, str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(CHOOSE_TRANSITION_STATE_TITLE)
        self.setModal(False)
        self.setSizeGripEnabled(True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(page_margins())
        layout.setSpacing(form_spacing())

        # The explorer keeps its minimum width; a narrower window scrolls it sideways.
        scroll = controls_scroll_area(self)
        self._scroll = scroll
        self._explorer = TransitionStateExplorerWidget(scroll)
        scroll.setWidget(self._explorer)
        scroll.setWidgetResizable(True)
        layout.addWidget(scroll, 1)

        actions = QHBoxLayout()
        actions.setSpacing(form_spacing())
        hint = QLabel(LINK_HINT, self)
        hint.setWordWrap(True)
        style_hint_text(hint)
        actions.addWidget(hint, 1)
        self._link_button = QPushButton(LINK_TO_HOP_TEXT, self)
        self._link_button.setAccessibleName("Link selected transition state to this hop")
        self._link_button.setAutoDefault(False)
        self._link_button.clicked.connect(self._on_link_clicked)
        actions.addWidget(self._link_button)
        close_button = QPushButton("Close", self)
        close_button.setAutoDefault(False)
        close_button.clicked.connect(self.close)
        actions.addWidget(close_button)
        layout.addLayout(actions)

        self._explorer.hop_changed.connect(self._refresh_link_button)
        self._explorer.saved_selection_changed.connect(self._refresh_link_button)
        self._explorer.hop_availability_changed.connect(self._refresh_link_button)
        self._refresh_link_button()
        self.resize(clamped_size(self, 1180, 820))

    @property
    def explorer(self) -> TransitionStateExplorerWidget:
        return self._explorer

    def show_for_hop(self, hop_key: str) -> None:
        """Show the dialog with ``hop_key`` selected, or raise it when already open."""

        if hop_key:
            self._explorer.select_hop(hop_key)
        self._refresh_link_button()
        if self.isVisible():
            self.raise_()
            self.activateWindow()
            return
        self.show()
        self.raise_()
        self.activateWindow()

    def showEvent(self, event) -> None:  # noqa: N802 - Qt API naming.
        super().showEvent(event)
        set_screen_tab_order(self)
        self.opened.emit()

    def _refresh_link_button(self, *_args: object) -> None:
        hop_key = self._explorer.selected_hop_key()
        site_id = self._explorer.selected_saved_site_id()
        # A hop that is not valid (stale or flagged) takes no link.
        not_valid = bool(self._explorer.unavailable_reason_for(hop_key))
        can_link = bool(hop_key and site_id) and not not_valid
        self._link_button.setEnabled(can_link)
        if can_link:
            tooltip = (
                "Link the selected saved transition state to the hop shown above, for its "
                "direct barrier and its NEB seed."
            )
        elif not_valid:
            tooltip = "This hop is not valid, so no transition state can be linked to it."
        else:
            tooltip = "Select a hop and a saved transition state to link them."
        self._link_button.setToolTip(tooltip)

    def _on_link_clicked(self) -> None:
        hop_key = self._explorer.selected_hop_key()
        site_id = self._explorer.selected_saved_site_id()
        if hop_key and site_id:
            run_guarded_action(
                "linking a transition state",
                lambda: self.link_requested.emit(hop_key, site_id),
                parent=self,
            )
