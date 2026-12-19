"""Dialog for continuing a terminal relaxation job with an in-place parameter edit.

``ContinueRelaxationDialog`` is a :class:`~mufinder.app.param_dialog.ParameterDialog`
subclass (the same base every row parameter dialog uses -- see
``mufinder.app.workflow_dialogs.run_row_parameter_dialog``) that adds a live
keyword-level comparison of the job's ``.cell`` and ``.param`` as they are on
disk against what continuing will write, an informational checkpoint-probe
line, and a submit summary. It performs no I/O and knows nothing about
``Job``/``WorkflowDefinition``/SSH: everything it needs (the row's current
parameter values, a probe result, the current input texts and a rendering
callable) is injected by the caller, which owns every side effect. The
comparison itself is :func:`mufinder.castep_io.input_diff.diff_job_inputs`.

Continuing keeps the run's inputs: an unedited dialog writes ``kept_inputs``
(the row's inputs with the project defaults it inherits kept as the run used
them), and an edit takes only the edited keywords from a fresh rendering
(:func:`mufinder.castep_io.input_diff.overlay_job_inputs`).

Only the settings a continuation applies can be edited
(:func:`mufinder.castep_io.continuation.continuation_settings`); the rest are
locked. ``Continue`` is disabled while the files it would write differ from the
run's in a setting the continuation would not apply
(:func:`mufinder.castep_io.continuation.settings_kept_from_checkpoint`), such as
a cutoff changed on the row since the run, and a line names those settings.
With no checkpoint the run starts afresh, so nothing is locked or compared.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Mapping, Sequence

from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialogButtonBox,
    QGroupBox,
    QLabel,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from mufinder.app.table_keyboard import TabStopTable
from mufinder.app.param_dialog import ParameterDialog
from mufinder.app.theme import style_hint_text, style_warning_text, track_item_view_corners
from mufinder.app.workflow_parameters import kpoint_exclusive_hint, reorder_workflow_parameter_specs
from mufinder.castep_io.continuation import continuation_settings, settings_kept_from_checkpoint
from mufinder.castep_io.gui_metadata import normalize_gui_value
from mufinder.castep_io.input_diff import (
    InputKeywordChange,
    JobInputTexts,
    diff_job_inputs,
    overlay_job_inputs,
    split_input_sections,
    with_exclusive_partners,
)
from mufinder.castep_io.param_parser import parse_param_value
from mufinder.castep_io.schema import KeywordSpec
from mufinder.domain.text import listed, plural
from mufinder.persistence.codec import to_jsonable
from mufinder.services.cluster_runner import CheckpointProbeResult, CheckpointProbeStatus

#: Renders the ``.cell`` and ``.param`` one row would write from its structured
#: parameter values and the set of advanced keyword names currently added to the
#: row -- the same shape ``ParameterDialog.collect_values()``/``advanced_names()``
#: produce -- or ``None`` when the row cannot be rendered. The dialog calls it
#: for the live ("new") side on every edit, with its own fully resolved value set.
RenderJobInputs = Callable[[Mapping[str, object], tuple[str, ...]], JobInputTexts | None]

_CHECKPOINT_MESSAGES: dict[CheckpointProbeStatus, str] = {
    CheckpointProbeStatus.FOUND: "Checkpoint found — the relaxation will resume from it.",
    CheckpointProbeStatus.ABSENT: "No checkpoint found — the run will start from the initial positions.",
}

_NO_CHANGES_TEXT = "No parameter changes."
_NOT_COMPARED_TEXT = "Could not compare the input files."
_LOCKED_TEXT = (
    "Locked settings keep the previous run's values: CASTEP takes them from the checkpoint. "
    "Changing one needs 'Start again'."
)

#: A block of one line up to this long is shown in full; longer or multi-line
#: blocks are summarised by their line count.
_INLINE_BLOCK_LENGTH = 40

_FILE_LABELS = {"cell": ".cell", "param": ".param"}
_MISSING = object()
#: Locked keywords always supplied by the workflow expander (never kept in row values).
_WORKFLOW_INJECTED_LOCKED_KEYS = frozenset(
    {
        "task",
        "charge",
        "fix_all_cell",
        "write_cell_structure",
        "fix_com",
        "ionic_constraints",
    }
)


def _run_values(
    inputs: JobInputTexts,
    specs: Sequence[KeywordSpec],
    values: Mapping[str, object],
    names: Collection[str],
) -> dict[str, object]:
    """Return ``values`` with ``names`` shown as ``inputs`` hold them.

    ``names`` are the project defaults the row inherits, which continuing keeps
    from the run. Each one ``inputs`` hold replaces the row's current value (a
    default adopted or changed since the run). One they do not hold, which the
    run left to CASTEP or to an either-or partner, is dropped, so its editor
    opens on its starting value rather than on a project default the run never
    used. A value that does not parse is left as it is.
    """

    sections = {
        "cell": split_input_sections(inputs.cell, "cell").scalars,
        "param": split_input_sections(inputs.param, "param").scalars,
    }
    specs_by_name = {spec.name: spec for spec in specs}
    result = dict(values)
    held: set[str] = set()
    for name in names:
        spec = specs_by_name.get(name)
        if spec is None or spec.kind == "block":
            continue
        text = sections.get(spec.file, {}).get(name)
        if text is None:
            continue
        try:
            parsed = parse_param_value(text, spec)
            if parsed is not None:
                result[name] = normalize_gui_value(spec, parsed)
                held.add(name)
        except (TypeError, ValueError):
            continue
    for name in set(names) - held:
        result.pop(name, None)
    return result


def _checkpoint_status_text(probe: CheckpointProbeResult) -> str:
    if probe.status == CheckpointProbeStatus.UNAVAILABLE:
        return f"Could not verify checkpoint: {probe.reason}."
    return _CHECKPOINT_MESSAGES[probe.status]


def _block_summary(lines: tuple[str, ...]) -> str:
    if len(lines) == 1 and len(lines[0]) <= _INLINE_BLOCK_LENGTH:
        return lines[0]
    return plural(len(lines), "line")


def _value_text(change: InputKeywordChange) -> str:
    """Return the table's ``Value`` cell for one change."""

    if change.is_block:
        old = _block_summary(change.old_lines)
        new = _block_summary(change.new_lines)
    else:
        old = change.old_lines[0] if change.old_lines else ""
        new = change.new_lines[0] if change.new_lines else ""
    if change.change == "Added":
        return new
    if change.change == "Removed":
        return old
    if old == new:
        return "Contents changed"
    return f"{old} → {new}"


class ContinueRelaxationDialog(ParameterDialog):
    """Edit a terminal relaxation row's parameters and preview what continuing changes.

    In addition to the inherited parameter table (search, advanced-parameter
    add/remove, exclusive kpoint grid/spacing choice, locked task, etc.), this
    dialog adds:

    * a fixed informational line stating the ``.cell`` is regenerated from the
      definition's structure (positions are not edited here);
    * a checkpoint-probe status line;
    * a submit summary (execution target + reused directory);
    * an optional warning notice when continuing a muon relaxation clears a
      grouped analysis workspace (and any Muon Sites summary pin);
    * a live ``Parameter changes`` table listing every keyword and block, in
      the ``.cell`` and the ``.param``, that continuing would add, change or
      remove, refreshed on every parameter edit. The ``.cell`` structure
      blocks are not listed.

    ``old_inputs`` is the job's current ``.cell`` and ``.param`` (the files on
    disk, or ``None`` when they cannot be read); ``render_inputs`` renders the
    row's inputs for the dialog's values, exactly as the accept path renders
    them. ``kept_inputs`` is what continuing writes when nothing is edited: the
    row's inputs with ``kept_names``, the project defaults the row inherits,
    kept as the run used them.

    :meth:`continuation_inputs` is ``kept_inputs`` with only the
    :meth:`edited_names` taken from ``render_inputs``, so on a row unchanged
    since its run an unedited dialog reads "No parameter changes" and writes
    the files the run used. The ``kept_names`` editors open on the run's values
    (see :func:`_run_values`), and resetting an editor returns it to the value
    it opened with.

    The dialog performs no I/O. Use :meth:`edited_parameters` to read back the
    result; it is a pure accessor, safe to call regardless of how the dialog
    was closed -- gate on ``dialog.exec() == QDialog.DialogCode.Accepted``
    first, exactly as every other ``ParameterDialog``-based workflow surface
    in this app does.
    """

    def __init__(
        self,
        *,
        specs: list[KeywordSpec],
        workflow_stage: str,
        parameter_values: Mapping[str, object],
        added_advanced: Iterable[str] = (),
        locked_values: dict[str, str] | None = None,
        species_options: Sequence[str] = (),
        old_inputs: JobInputTexts | None,
        render_inputs: RenderJobInputs,
        kept_inputs: JobInputTexts | None = None,
        kept_names: Iterable[str] = (),
        checkpoint_probe: CheckpointProbeResult,
        execution_target: str,
        reused_directory: str,
        analysis_note: str = "",
        constraint_note: str = "",
        can_start_again: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        # Workflow-injected locked keywords (always ``task``, plus workflow-owned
        # keys like ``charge``, ``fix_all_cell``, ``fix_com``, ``ionic_constraints``)
        # are excluded from seeded values because the expander supplies them.
        # Non-injected locked keywords (such as ``spin_polarized`` when locked by
        # a symmetry constraint on a magnetic host) keep their seeded value so
        # rendering and ``edited_parameters()`` preserve the run's exact setting.
        locked_set = frozenset(str(name) for name in (locked_values or ()))
        dropped_locked_keys = (locked_set & _WORKFLOW_INJECTED_LOCKED_KEYS) | {"task"}
        preserved_locked_values: dict[str, object] = {
            str(name): value
            for name, value in parameter_values.items()
            if str(name) in (locked_set - dropped_locked_keys)
        }
        row_values: dict[str, object] = {
            str(name): value
            for name, value in parameter_values.items()
            if str(name) not in dropped_locked_keys
        }
        kept_inputs = kept_inputs if kept_inputs is not None else old_inputs
        self._kept_names = frozenset(map(str, kept_names))
        initial_values = (
            _run_values(kept_inputs, specs, row_values, self._kept_names)
            if kept_inputs is not None
            else dict(row_values)
        )
        initial_advanced = tuple(str(name) for name in added_advanced)
        checkpoint_absent = checkpoint_probe.status == CheckpointProbeStatus.ABSENT

        super().__init__(
            specs=reorder_workflow_parameter_specs(list(specs)),
            workflow_stage=workflow_stage,
            locked_values=locked_values,
            intro_text=(
                "The .cell file will be regenerated from the definition's structure "
                "on acceptance; atomic positions are not changed by this dialog."
            ),
            species_options=species_options,
            # Seeded through the constructor, as every row parameter dialog is
            # (see workflow_dialogs.run_row_parameter_dialog), so the rows are
            # built once and show exactly what the row was continuing from.
            values=dict(initial_values),
            preferred_exclusive=kpoint_exclusive_hint([initial_values]),
            advanced_names=initial_advanced,
            # With no checkpoint the run starts afresh and applies every setting.
            editable_names=(
                None
                if checkpoint_absent
                else continuation_settings(old_inputs)
                if old_inputs is not None
                else ()
            ),
            parent=parent,
        )
        self.setWindowTitle("Continue relaxation")
        self._checkpoint_absent = checkpoint_absent
        self._can_start_again = can_start_again
        # The settings that stopped a continuation when the dialog opened, so
        # changed on the row since the run rather than in this dialog.
        self._opening_kept: frozenset[str] | None = None

        self._render_inputs = render_inputs
        self._old_inputs = old_inputs
        self._kept_inputs = kept_inputs
        self._dropped_locked_keys = dropped_locked_keys
        self._preserved_locked_values = preserved_locked_values
        self._row_values = row_values
        # What the dialog opened with: an edit is a difference from these, and
        # resetting an editor returns it to its opening value, the run's.
        self._opening_values = self._current_values()
        self._opening_advanced = frozenset(self.advanced_names())
        self._opening_editor_values = {
            name: row.editor.value() for name, row in self._rows.items() if row.editor is not None
        }
        self._row_default_values.update(self._opening_editor_values)
        self._opening_render = render_inputs(dict(self._opening_values), self.advanced_names())

        cleaned_constraint_note = str(constraint_note).strip()
        self._constraint_note_label: QLabel | None = None
        if cleaned_constraint_note:
            self._constraint_note_label = self._make_wrapped_label(cleaned_constraint_note)
            self._constraint_note_label.setAccessibleName("Muon constraint")
            style_hint_text(self._constraint_note_label)

        self._locked_label = self._make_wrapped_label(_LOCKED_TEXT)
        self._locked_label.setAccessibleName("Locked settings")
        style_hint_text(self._locked_label)

        self._blocked_label = self._make_wrapped_label("")
        self._blocked_label.setAccessibleName("Cannot continue")
        style_warning_text(self._blocked_label)
        self._blocked_label.hide()

        self._checkpoint_label = self._make_wrapped_label(_checkpoint_status_text(checkpoint_probe))
        if checkpoint_probe.status == CheckpointProbeStatus.UNAVAILABLE:
            style_warning_text(self._checkpoint_label)
        else:
            style_hint_text(self._checkpoint_label)

        self._summary_label = self._make_wrapped_label(
            f"Will resubmit to {execution_target}, reusing the existing job directory: {reused_directory}"
        )
        self._summary_label.set_tooltip_text(reused_directory)
        style_hint_text(self._summary_label)

        cleaned_analysis_note = str(analysis_note).strip()
        self._analysis_note_label: QLabel | None = None
        if cleaned_analysis_note:
            self._analysis_note_label = self._make_wrapped_label(cleaned_analysis_note)
            self._analysis_note_label.setAccessibleName("Affected analysis warning")
            style_warning_text(self._analysis_note_label)

        self._diff_group = QGroupBox("Parameter changes", self)
        diff_layout = QVBoxLayout(self._diff_group)
        self._diff_table = TabStopTable(0, 4, self._diff_group)
        self._diff_table.setAccessibleName("Parameter changes")
        track_item_view_corners(self._diff_table)
        self._diff_table.setHorizontalHeaderLabels(["File", "Keyword", "Change", "Value"])
        self._diff_table.verticalHeader().setVisible(False)
        self._diff_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._diff_table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self._diff_table.horizontalHeader().setStretchLastSection(True)
        self._diff_no_changes_label = QLabel(_NO_CHANGES_TEXT, self._diff_group)
        style_hint_text(self._diff_no_changes_label)
        diff_layout.addWidget(self._diff_table)
        diff_layout.addWidget(self._diff_no_changes_label)

        root = self.layout()
        assert root is not None
        # The button box is always the last item ParameterDialog.__init__
        # adds; grab it before inserting anything so "Continue" replaces "OK"
        # regardless of how many rows we insert above it.
        button_box = root.itemAt(root.count() - 1).widget()
        self._continue_button = None
        if isinstance(button_box, QDialogButtonBox):
            ok_button = button_box.button(QDialogButtonBox.StandardButton.Ok)
            self._continue_button = ok_button
            if ok_button is not None:
                ok_button.setText("Continue")
            if self._analysis_note_label is not None:
                cancel_button = button_box.button(QDialogButtonBox.StandardButton.Cancel)
                if ok_button is not None:
                    ok_button.setDefault(False)
                    ok_button.setAutoDefault(False)
                if cancel_button is not None:
                    cancel_button.setDefault(True)
                    cancel_button.setAutoDefault(True)

        insert_index = root.count() - 1
        if checkpoint_absent:
            self._locked_label.hide()
        else:
            root.insertWidget(insert_index, self._locked_label)
            insert_index += 1
        if self._constraint_note_label is not None:
            root.insertWidget(insert_index, self._constraint_note_label)
            insert_index += 1
        root.insertWidget(insert_index, self._checkpoint_label)
        insert_index += 1
        root.insertWidget(insert_index, self._summary_label)
        insert_index += 1
        if self._analysis_note_label is not None:
            root.insertWidget(insert_index, self._analysis_note_label)
            insert_index += 1
        root.insertWidget(insert_index, self._diff_group)
        insert_index += 1
        root.insertWidget(insert_index, self._blocked_label)

        self._refresh_diff()

    # -- live diff panel --------------------------------------------------
    #
    # ParameterDialog mutates parameter/advanced state from several private
    # entry points. All of them funnel through one of the three methods
    # overridden below, so overriding those three is enough to keep the diff
    # panel live without duplicating ParameterDialog's internals:
    #   * direct edits and _reset_parameter -> _on_editor_changed
    #   * exclusive-group radio toggles      -> _on_exclusive_toggled
    #   * task change / add-advanced / remove-advanced / set_values /
    #     set_advanced_names                 -> _rebuild_rows

    def _rebuild_rows(self, *, preserve_current: bool = True) -> None:
        super()._rebuild_rows(preserve_current=preserve_current)
        opening = getattr(self, "_opening_editor_values", None)
        if opening is not None:
            self._row_default_values.update(
                {name: value for name, value in opening.items() if name in self._rows}
            )
        self._maybe_refresh_diff()

    def _on_editor_changed(self) -> None:
        super()._on_editor_changed()
        self._maybe_refresh_diff()

    def _on_exclusive_toggled(self, group_key: tuple[str, ...], name: str, checked: bool) -> None:
        super()._on_exclusive_toggled(group_key, name, checked)
        self._maybe_refresh_diff()

    def _maybe_refresh_diff(self) -> None:
        # The overrides above fire during ParameterDialog.__init__, before the
        # diff widgets exist yet -- skip until they've been built.
        if getattr(self, "_diff_table", None) is None:
            return
        self._refresh_diff()

    def _current_values(self) -> dict[str, object]:
        values = dict(self.collect_values())
        for name in self._dropped_locked_keys:
            values.pop(name, None)
        for name, preserved in self._preserved_locked_values.items():
            values[name] = preserved
        return values

    def edited_names(self) -> frozenset[str]:
        """Return the parameters edited in the dialog: changed, chosen, added or removed.

        A value set back to the one the dialog opened with, by hand or with its
        reset button, is not an edit. Choosing the other member of an either-or
        pair edits both.
        """

        current = self._current_values()
        opening = self._opening_values
        names = {
            name
            for name in set(current) | set(opening)
            if current.get(name, _MISSING) != opening.get(name, _MISSING)
        }
        names |= set(self.advanced_names()) ^ self._opening_advanced
        return frozenset(names)

    def continuation_inputs(self) -> JobInputTexts | None:
        """Return the ``.cell`` and ``.param`` continuing writes, or ``None`` if not rendered.

        ``kept_inputs`` with the dialog's edits taken from the row's fresh
        rendering: each edited parameter, and any other keyword or block the
        edits change in that rendering.
        """

        if self._kept_inputs is None:
            return None
        edited = self.edited_names()
        if not edited:
            return self._kept_inputs if self._opening_render is not None else None
        if self._opening_render is None:
            # An invalid saved row has no rendering to diff against. Rebuild
            # the corrected row, keeping only unedited inherited run defaults.
            rendered = self._render_inputs(self._edited_values(), self.advanced_names())
            if rendered is None:
                return None
            inherited = self._kept_names - with_exclusive_partners(edited)
            return overlay_job_inputs(rendered, self._kept_inputs, inherited)
        rendered = self._render_inputs(self._current_values(), self.advanced_names())
        if rendered is None:
            return None
        changed = {change.keyword for change in diff_job_inputs(self._opening_render, rendered)}
        return overlay_job_inputs(self._kept_inputs, rendered, edited | changed)

    def _refresh_diff(self) -> None:
        old_inputs = self._old_inputs
        new_inputs = self.continuation_inputs()
        compared = old_inputs is not None and new_inputs is not None
        changes = diff_job_inputs(old_inputs, new_inputs) if compared else ()

        self._diff_table.setRowCount(len(changes))
        for row_index, change in enumerate(changes):
            cells = (_FILE_LABELS[change.file], change.keyword, change.change, _value_text(change))
            for column, text in enumerate(cells):
                self._diff_table.setItem(row_index, column, QTableWidgetItem(text))
        self._diff_table.resizeColumnsToContents()

        has_changes = bool(changes)
        self._diff_table.setVisible(has_changes)
        self._diff_no_changes_label.setText(_NO_CHANGES_TEXT if compared else _NOT_COMPARED_TEXT)
        self._diff_no_changes_label.setVisible(not has_changes)

        kept = (
            settings_kept_from_checkpoint(old_inputs, new_inputs)
            if compared and not self._checkpoint_absent
            else ()
        )
        if self._opening_kept is None:
            self._opening_kept = frozenset(kept)
        self._blocked_label.setText(self._blocked_text(kept))
        self._blocked_label.setVisible(bool(kept))
        if self._continue_button is not None:
            self._continue_button.setEnabled(not kept)

    def _blocked_text(self, names: Sequence[str]) -> str:
        if not names:
            return ""
        values = "value" if len(names) == 1 else "values"
        text = (
            f"Cannot continue: CASTEP would keep the checkpoint's {listed(list(names))} "
            f"instead of the new {values}."
        )
        if not self._can_start_again:
            return text
        if self._opening_kept is not None and set(names) <= self._opening_kept:
            return f"{text} To use the new {values}, run the row and choose 'Start again'."
        return (
            f"{text} To make this change, cancel, make it on the row, then run the row and "
            "choose 'Start again'."
        )

    # -- result -------------------------------------------------------------

    def edited_parameters(self) -> tuple[dict[str, object], tuple[str, ...]]:
        """Return what the row stores: ``(parameter_values, added_advanced)``.

        The row's values as the dialog received them, with only the
        :meth:`edited_names` changed, so an unedited dialog leaves the row as it
        was. Pure accessor with no side effects, safe to call regardless of how
        the dialog was closed. Callers gate on ``dialog.exec() ==
        QDialog.DialogCode.Accepted`` (or ``dialog.result()``) before applying
        the result -- this dialog never mutates caller state itself.

        ``task`` is never included in the returned ``parameter_values``: both
        relaxation workflows lock it via ``locked_values``, so the caller
        already knows it and re-supplies it when re-materializing the row.
        """

        normalized = to_jsonable(self._edited_values())
        parameter_values = normalized if isinstance(normalized, dict) else {}
        return parameter_values, self.advanced_names()

    def _edited_values(self) -> dict[str, object]:
        current = self._current_values()
        values = dict(self._row_values)
        for name in self.edited_names():
            if name in current:
                values[name] = current[name]
            else:
                values.pop(name, None)
        return values
