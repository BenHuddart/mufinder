"""Reading the line a parameter dialog opens with, as shown and as a screen reader hears it.

Every parameter dialog opened from a job table names the rows it applies to in
its intro line (``included_rows_text`` in ``mufinder.app.workflow_dialogs``).
:func:`record_parameter_dialog_intros` cancels each dialog as it opens and
records that line, so a test can open the dialog through the page's own
buttons and check what it said.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QAccessible, QTextDocumentFragment
from PySide6.QtWidgets import (
    QAbstractButton,
    QApplication,
    QDialog,
    QLabel,
    QPushButton,
    QScrollArea,
    QTableWidget,
)

from mufinder.app import param_dialog as param_dialog_module
from mufinder.app.eliding_label import ZERO_WIDTH_SPACE
from mufinder.app.param_dialog import ParameterDialog
from mufinder.app.workflow_parameters import (
    STRUCTURE_CONTROLLED_CELL_KEYWORDS,
    clone_spec_for_workflow,
    geometry_relaxation_parameter_specs,
    reorder_workflow_parameter_specs,
)
from mufinder.castep_io.gui_metadata import (
    get_gui_keyword_specs_for_files,
    keyword_locked_in_workflow,
)
from mufinder.castep_io.schema import KeywordSpec
from tests.support.job_tables import answer_parameter_dialogs
from tests.support.qt import click_button, pump_until, select_table_rows


def _settle_geometry(dialog: QDialog) -> None:
    """Process pending layout and resize events for ``dialog`` without sleeping."""

    layout = dialog.layout()
    if layout is not None:
        layout.activate()
    QApplication.processEvents()
    QApplication.processEvents()


def workflow_parameter_specs(stage: str) -> tuple[list[KeywordSpec], dict[str, str]]:
    """Return ``(specs, locked_values)`` for ``stage``'s parameter dialog without a ``MainWindow``."""

    if stage in {"convergence_cutoff", "convergence_kpoint"}:
        from mufinder.app.convergence_widget import CutoffConvergenceWidget
        from mufinder.app.kpoint_convergence_widget import KPointConvergenceWidget

        sweep_param = (
            CutoffConvergenceWidget._SWEEP_PARAMETER
            if stage == "convergence_cutoff"
            else KPointConvergenceWidget._SWEEP_PARAMETER
        )
        specs = reorder_workflow_parameter_specs(
            [
                spec
                for spec in get_gui_keyword_specs_for_files(
                    files=("param", "cell"),
                    workflow_stage=stage,
                    include_advanced=True,
                )
                if spec.name not in {"task", "spin_polarised"}
            ]
        )
        locked = {
            spec.name: "Variable (set by workflow)"
            for spec in specs
            if keyword_locked_in_workflow(spec, workflow_stage=stage)
        }
        if sweep_param in {spec.name for spec in specs}:
            locked[sweep_param] = "Variable (set by sweep)"
        return specs, locked

    if stage == "pristine_relaxation":
        from mufinder.app.relaxation_widget import PristineRelaxationWidget

        specs = geometry_relaxation_parameter_specs(
            workflow_stage=stage,
            excluded_names=PristineRelaxationWidget._EXCLUDED_PARAMETER_NAMES,
            default_overrides=PristineRelaxationWidget._PARAMETER_DEFAULT_OVERRIDES,
        )
        return specs, dict(PristineRelaxationWidget._LOCKED_DIALOG_VALUES)

    if stage == "uep":
        from mufinder.app.uep_widget import UEPWidget

        adjusted: list[KeywordSpec] = []
        for spec in get_gui_keyword_specs_for_files(
            files=("param", "cell"),
            workflow_stage="uep",
            include_advanced=True,
        ):
            if spec.file == "cell" and spec.name in STRUCTURE_CONTROLLED_CELL_KEYWORDS:
                continue
            if spec.name in ("write_formatted_density", "kpoint_mp_grid", "kpoint_mp_spacing"):
                adjusted.append(
                    clone_spec_for_workflow(spec, workflow_stage="uep", basic=True, advanced=True)
                )
                continue
            adjusted.append(spec)
        return reorder_workflow_parameter_specs(adjusted), dict(UEPWidget._LOCKED_DIALOG_VALUES)

    if stage == "muon_relaxation":
        from mufinder.app.muon_relaxation_widget import MuonRelaxationWidget

        specs = geometry_relaxation_parameter_specs(
            workflow_stage=stage,
            excluded_names=MuonRelaxationWidget._EXCLUDED_PARAMETER_NAMES,
            default_overrides=MuonRelaxationWidget._PARAMETER_DEFAULT_OVERRIDES,
        )
        locked = {
            **MuonRelaxationWidget._LOCKED_DIALOG_VALUES,
            "charge": "Variable (selected charge-state tabs)",
        }
        return specs, locked

    if stage == "hyperfine_coupling":
        from mufinder.app.workflow_controllers.hyperfine_coupling import HyperfineCouplingController

        return HyperfineCouplingController.parameter_specs(), {}

    if stage == "quantum_corrections":
        from mufinder.app.workflow_controllers.quantum_corrections import (
            QuantumCorrectionsController,
        )

        return QuantumCorrectionsController.parameter_specs(), {}

    if stage == "energy_barriers":
        from mufinder.app.workflow_controllers.energy_barriers import EnergyBarriersController

        return EnergyBarriersController.parameter_specs(), {}

    raise ValueError(f"Unknown workflow parameter stage: {stage!r}")


@dataclass(frozen=True)
class DialogIntro:
    """A parameter dialog's intro line: its text, accessible name and tooltip.

    The tooltip is empty unless the line is cut short.
    """

    text: str
    accessible_name: str
    tooltip: str = ""


def dialog_intro(dialog: ParameterDialog) -> DialogIntro:
    """Return ``dialog``'s intro line as it reads; it must have one.

    The text and the tooltip drop the zero-width spaces that let a long name wrap.
    """

    label = dialog.findChild(QLabel, "parameterDialogIntro")
    assert label is not None, "the parameter dialog has no intro line"
    interface = QAccessible.queryAccessibleInterface(label)
    assert interface is not None
    tooltip = QTextDocumentFragment.fromHtml(label.toolTip()).toPlainText()
    return DialogIntro(
        label.text().replace(ZERO_WIDTH_SPACE, ""),
        interface.text(QAccessible.Text.Name),
        tooltip.strip("\n").replace(ZERO_WIDTH_SPACE, ""),
    )


def record_parameter_dialog_intros(monkeypatch: pytest.MonkeyPatch) -> list[DialogIntro]:
    """Cancel every parameter dialog as it opens, recording its intro line."""

    opened: list[DialogIntro] = []
    answer_parameter_dialogs(
        monkeypatch, on_open=lambda dialog: opened.append(dialog_intro(dialog)), accept=False
    )
    return opened


def check_dialog_names_rows(
    monkeypatch: pytest.MonkeyPatch,
    table: QTableWidget,
    *,
    configure_column: int,
    batch_button: QAbstractButton,
    one: str,
    several: str,
    rows: Sequence[int] = (0, 1, 2),
) -> None:
    """Check a job table's parameter dialog names the rows it opens for.

    A row's own Configure button opens the dialog for that row (the first of
    ``rows``), whose first line must be ``one``; ``Configure Selected
    Parameters…`` with ``rows`` selected must open with ``several``. The
    accessible name carries the same line. ``table`` must be shown.
    """

    opened = record_parameter_dialog_intros(monkeypatch)

    click_button(table.cellWidget(rows[0], configure_column))
    select_table_rows(table, rows)
    click_button(batch_button)

    assert len(opened) == 2
    for intro, expected in zip(opened, (one, several), strict=True):
        assert intro.text.split("\n")[0] == expected, intro.text
        assert intro.accessible_name.split("\n")[0] == expected, intro.accessible_name


#: Dialog widths, from the narrowest a dialog allows, at which a test makes it as short as it can be.
SHORTEST_WIDTHS = (1, 480, 600, 720, 900)


def overlaps_at_the_shortest(dialog: ParameterDialog) -> list[str]:
    """Return what the intro line overlaps at each of :data:`SHORTEST_WIDTHS`, made as short as it goes.

    The dialog is shown and resized to each width with a height of 1, which the
    window raises to the least it allows; at each, every visible item of the
    dialog's own layout is compared with the intro line. An empty list means
    the line never overlaps another widget.
    """

    dialog.show()
    _settle_geometry(dialog)
    found: list[str] = []
    for width in SHORTEST_WIDTHS:
        for _ in range(2):
            dialog.resize(width, 1)
            _settle_geometry(dialog)
        found.extend(
            f"at {dialog.width()}x{dialog.height()}: {clash}" for clash in _intro_overlaps(dialog)
        )
    return found


def wrapped_lines(dialog: ParameterDialog) -> list[QLabel]:
    """Return the visible word-wrapped labels placed directly in ``dialog``'s own layout.

    These are the lines above and below the parameter rows: the catalog notice,
    the intro line with a workflow's note, the mixed-values note and the lines
    a workflow inserts there. Lines inside the parameter rows scroll with them,
    and a label inside a nested layout is not found.
    """

    layout = dialog.layout()
    labels = (layout.itemAt(index).widget() for index in range(layout.count()))
    return [
        label
        for label in labels
        if isinstance(label, QLabel) and label.wordWrap() and label.isVisible()
    ]


def cut_lines_at_the_shortest(dialog: ParameterDialog) -> list[str]:
    """Return each wrapped line cut or overlapped at :data:`SHORTEST_WIDTHS`, made as short as it goes.

    As :func:`overlaps_at_the_shortest`, for every line :func:`wrapped_lines`
    finds when the dialog is shown: a line is cut when it is hidden or shorter
    than its text needs at its width, and overlapped when another visible item
    of the dialog's layout meets it.
    An empty list means every line is shown in full at every width.
    """

    dialog.show()
    _settle_geometry(dialog)
    # The lines shown on opening, so one that goes at a narrower width is caught too.
    lines = wrapped_lines(dialog)
    found: list[str] = []
    for width in SHORTEST_WIDTHS:
        for _ in range(2):
            dialog.resize(width, 1)
            _settle_geometry(dialog)
        size = f"{dialog.width()}x{dialog.height()}"
        for label in lines:
            name = label.objectName() or label.text()[:30]
            if not label.isVisible():
                found.append(f"at {size}: {name} is hidden")
                continue
            needed = label.heightForWidth(label.width())
            if label.height() < needed:
                found.append(f"at {size}: {name} is {label.height()} px of {needed}")
            found.extend(f"at {size}: {clash}" for clash in _overlaps(dialog, label))
    return found


def _intro_overlaps(dialog: ParameterDialog) -> list[str]:
    label = dialog.findChild(QLabel, "parameterDialogIntro")
    assert label is not None, "the parameter dialog has no intro line"
    return _overlaps(dialog, label)


def _overlaps(dialog: ParameterDialog, label: QLabel) -> list[str]:
    layout = dialog.layout()
    clashes = []
    for index in range(layout.count()):
        item = layout.itemAt(index)
        widget = item.widget()
        if widget is label or (widget is not None and not widget.isVisible()):
            continue
        area = item.geometry()
        if area.height() > 0 and area.intersects(label.geometry()):
            name = widget.objectName() or type(widget).__name__ if widget is not None else "row"
            clashes.append(f"{name} {area.getRect()} under the line {label.geometry().getRect()}")
    return clashes


def hidden_row_controls_at_least_width(dialog: ParameterDialog) -> list[str]:
    """Return every row control hidden or scrolled off at ``dialog``'s least width.

    Checks the dialog shrunk to its least width at its opening height and at its
    least height (where the vertical scroll bar can appear): the parameter table
    must need no sideways scroll, and every visible row button (ⓘ, a Reset
    shown on a changed row, Remove; found through its accessible name in the
    scroll area's widget tree) must lie inside the scroll-area viewport. An empty list means every control
    stays on show.
    """

    dialog.show()
    _settle_geometry(dialog)
    opening_height = dialog.height()
    scroll_area = dialog.findChild(QScrollArea)
    assert scroll_area is not None, "the parameter dialog has no scroll area"
    viewport = scroll_area.viewport()
    table_widget = scroll_area.widget()
    assert table_widget is not None, "the parameter dialog scroll area has no content widget"
    problems: list[str] = []
    for target_height in (opening_height, 1):
        for _ in range(2):
            dialog.resize(1, target_height)
            QApplication.processEvents()
            pump_until(
                lambda h=target_height: (
                    dialog.minimumWidth() > 0
                    and dialog.width() == dialog.minimumWidth()
                    and dialog.height() == max(h, dialog.minimumHeight())
                ),
                timeout=0.5,
            )
        size = f"{dialog.width()}x{dialog.height()}"
        if dialog.width() != dialog.minimumWidth():
            problems.append(
                f"at {size}: dialog did not reach its minimum width {dialog.minimumWidth()} px"
            )
        hbar_max = scroll_area.horizontalScrollBar().maximum()
        if hbar_max > 0:
            problems.append(
                f"at {size}: horizontal scroll bar maximum is {hbar_max} "
                f"(viewport {viewport.width()} px, table {table_widget.width()} px)"
            )
        checked_names: list[str] = []
        for button in table_widget.findChildren(QAbstractButton):
            name = button.accessibleName()
            if not name.startswith(("Reset ", "Info on ", "Remove ")):
                continue
            if not button.isVisible():
                continue
            checked_names.append(name)
            left = button.mapTo(viewport, button.rect().topLeft()).x()
            right = button.mapTo(viewport, button.rect().topRight()).x()
            if left < 0 or right >= viewport.width():
                problems.append(
                    f"at {size}: {name!r} spans {left}..{right} outside viewport width "
                    f"{viewport.width()}"
                )
        if not any(name.startswith("Info on ") for name in checked_names):
            problems.append(f"at {size}: no Info control was found ({checked_names!r})")
    return problems


def add_parameter_offers(dialog: ParameterDialog, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Click ``+ Add Parameter`` on ``dialog``, cancel the picker, and return offered keywords.

    Returns an empty list when ``+ Add Parameter`` is disabled.
    """

    buttons = [b for b in dialog.findChildren(QPushButton) if b.text() == "+ Add parameter"]
    assert len(buttons) == 1, f"expected one + Add Parameter button, found {len(buttons)}"
    button = buttons[0]

    offered: list[str] = []
    opened = {"count": 0}

    def _exec(picker: param_dialog_module._AdvancedSelectionDialog) -> int:
        opened["count"] += 1
        for item in picker._parameter_items():
            name = item.data(0, Qt.ItemDataRole.UserRole)
            if isinstance(name, str):
                offered.append(name)
        return QDialog.DialogCode.Rejected

    with monkeypatch.context() as patched:
        patched.setattr(param_dialog_module._AdvancedSelectionDialog, "exec", _exec)
        button.click()
    if button.isEnabled():
        assert opened["count"] == 1, "clicking + Add Parameter did not open the picker"
    else:
        assert opened["count"] == 0, "disabled + Add Parameter should not open the picker"
    return offered


def exclusive_names(dialog: ParameterDialog) -> list[str]:
    """The keywords of the either-or pairs ``dialog`` shows, in row order."""

    return [name for name, row in dialog._rows.items() if row.radio is not None]


def choose_exclusive(dialog: ParameterDialog, name: str) -> None:
    """Make ``name`` the chosen one of its either-or pair, as a click on the choice does."""

    radio = dialog._rows[name].radio
    assert radio is not None, f"{name} is not one of an either-or pair"
    radio.click()


def spin_polarized_spec(workflow: str = "convergence_kpoint") -> KeywordSpec:
    """Return an advanced ``spin_polarized`` spec for ``workflow``."""

    return KeywordSpec(
        name="spin_polarized",
        file="param",
        kind="scalar",
        value_type="bool",
        widget_hint="optional_bool",
        label="Spin Polarized",
        category="electronic",
        advanced_workflows=(workflow,),
        default_value=None,
    )
