"""Tests for standalone CASTEP parameter dialog behavior."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
import unicodedata

import pytest
from PySide6.QtCore import QPoint, Qt, qInstallMessageHandler
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QAbstractButton,
    QApplication,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QLabel,
    QPushButton,
    QRadioButton,
    QStyle,
    QToolButton,
    QWidget,
)

import mufinder.app.param_dialog as param_dialog_module
from mufinder.app.param_widgets import HubbardUParamEditor
from mufinder.app.eliding_label import ZERO_WIDTH_SPACE
from mufinder.app.param_dialog import INFO_BUTTON_NAME, REMOVE_BUTTON_NAME, ParameterDialog
from mufinder.castep_io.schema import KeywordSpec
from mufinder.castep_io.types import BlockSection, ValueWithUnit
from tests.support.keyword_catalogs import catalog_entry, refresh_from_catalog
from tests.support.parameter_dialogs import (
    DialogIntro,
    add_parameter_offers,
    dialog_intro,
    hidden_row_controls_at_least_width,
    spin_polarized_spec,
)
from tests.support.qt import (
    buttons_left_to_right,
    open_and_take_focus,
    press_key,
    selected_text,
)


def _dialog_specs() -> list[KeywordSpec]:
    return [
        KeywordSpec(
            name="task",
            file="param",
            kind="scalar",
            value_type="enum",
            allowed_values=("SINGLEPOINT", "GEOMETRYOPTIMIZATION"),
            widget_hint="dropdown",
            category="workflow",
            basic_workflows=("convergence_cutoff", "convergence_kpoint"),
            default_value="SINGLEPOINT",
        ),
        KeywordSpec(
            name="xc_functional",
            file="param",
            kind="scalar",
            value_type="enum",
            allowed_values=("PBE", "LDA"),
            widget_hint="dropdown",
            category="electronic",
            basic_workflows=("convergence_cutoff", "convergence_kpoint"),
            default_value="PBE",
        ),
        KeywordSpec(
            name="basis_precision",
            file="param",
            kind="scalar",
            value_type="enum",
            allowed_values=("FINE", "PRECISE"),
            widget_hint="dropdown",
            category="electronic",
            advanced_workflows=("convergence_cutoff", "convergence_kpoint"),
            mutually_exclusive_with=("cut_off_energy",),
            default_value="FINE",
        ),
        KeywordSpec(
            name="cut_off_energy",
            file="param",
            kind="scalar",
            value_type="positive_float_with_optional_unit",
            unit="eV",
            widget_hint="unit_float",
            basic_workflows=("convergence_cutoff",),
            advanced_workflows=("convergence_kpoint",),
            locked_in_workflows=("convergence_cutoff",),
            mutually_exclusive_with=("basis_precision",),
            default_value=340.0,
        ),
        KeywordSpec(
            name="geom_method",
            file="param",
            kind="scalar",
            value_type="enum",
            allowed_values=("BFGS", "LBFGS"),
            widget_hint="dropdown",
            category="geometry",
            basic_workflows=("convergence_cutoff", "convergence_kpoint"),
            allowed_tasks=("GEOMETRYOPTIMIZATION",),
            description="Geometry optimizer used for structure relaxation.",
            default_value="BFGS",
        ),
    ]


def _invalid_when_incomplete_specs() -> list[KeywordSpec]:
    """Specs where ``xc_functional`` is active but requires a missing keyword.

    The ``requires`` constraint yields a validation error that survives
    ``collect_values`` (unlike, e.g., a negative spinbox value that the editor
    would clamp), giving a deterministic way to drive the accept-blocking path.
    ``max_scf_cycles`` is a real CASTEP keyword so that, once added, the values
    also pass the per-keyword validators (a fictional companion would trip an
    "unsupported keyword" error and never validate clean).
    """

    return [
        KeywordSpec(
            name="task",
            file="param",
            kind="scalar",
            value_type="enum",
            allowed_values=("SINGLEPOINT",),
            widget_hint="dropdown",
            category="workflow",
            basic_workflows=("convergence_kpoint",),
            default_value="SINGLEPOINT",
        ),
        KeywordSpec(
            name="xc_functional",
            file="param",
            kind="scalar",
            value_type="enum",
            allowed_values=("PBE", "LDA"),
            widget_hint="dropdown",
            category="electronic",
            basic_workflows=("convergence_kpoint",),
            default_value="PBE",
            requires=("max_scf_cycles",),
        ),
        KeywordSpec(
            name="max_scf_cycles",
            file="param",
            kind="scalar",
            value_type="positive_int",
            widget_hint="int",
            category="electronic",
            advanced_workflows=("convergence_kpoint",),
            default_value=30,
        ),
    ]


def _spy_on_accept(dialog: ParameterDialog) -> dict[str, bool]:
    """Replace ``dialog.accept`` with a recorder that never closes the dialog.

    ``dialog.result()`` reads 0 both before and after a *blocked* accept, so it
    is a weak "stayed open" signal. Spying on ``accept`` gives an unambiguous
    assertion: it fires only when validation passes.
    """

    calls = {"accepted": False}

    def _record() -> None:
        calls["accepted"] = True

    dialog.accept = _record  # type: ignore[method-assign]
    return calls


def _neb_dialog_specs() -> list[KeywordSpec]:
    return [
        KeywordSpec(
            name="task",
            file="param",
            kind="scalar",
            value_type="enum",
            allowed_values=("TRANSITIONSTATESEARCH",),
            widget_hint="dropdown",
            category="workflow",
            basic_workflows=("energy_barriers",),
            default_value="TRANSITIONSTATESEARCH",
        ),
        KeywordSpec(
            name="tssearch_max_path_points",
            file="param",
            kind="scalar",
            value_type="positive_int",
            widget_hint="int",
            category="workflow",
            basic_workflows=("energy_barriers",),
            default_value=11,
        ),
    ]


# ---------------------------------------------------------------------------
# Mixed values: one dialog editing several rows
# ---------------------------------------------------------------------------


def _mixed_dialog(*mixed: str) -> ParameterDialog:
    dialog = ParameterDialog(specs=_dialog_specs(), workflow_stage="convergence_kpoint")
    dialog.set_advanced_names({"basis_precision", "cut_off_energy"})
    dialog.set_values({"cut_off_energy": ValueWithUnit(420.0, "eV")})
    dialog.set_mixed_names(mixed)
    return dialog


class TestParameterDialogCoreValidationAndMixedValues:
    def test_parameter_dialog_infers_task_and_hides_locked_value(self, qapp) -> None:
        dialog = ParameterDialog(
            specs=_dialog_specs(),
            workflow_stage="convergence_cutoff",
            locked_values={"cut_off_energy": "Variable (set by sweep)"},
        )

        values = dialog.collect_values()

        if dialog._task_editor is not None:
            assert dialog._task_editor.value() == "SINGLEPOINT"
        else:
            assert dialog._task_display.text() == "Single-point energy"
        assert values["task"] == "SINGLEPOINT"
        assert "cut_off_energy" not in values

    def test_parameter_dialog_uses_locked_task_value_when_overridden(self, qapp) -> None:
        dialog = ParameterDialog(
            specs=_dialog_specs(),
            workflow_stage="convergence_cutoff",
            locked_values={"task": "PHONON"},
        )

        if dialog._task_editor is not None:
            assert dialog._task_editor.value() == "PHONON"
        else:
            assert dialog._task_display.text() == "Phonons"
        assert dialog.collect_values()["task"] == "PHONON"

    def test_parameter_dialog_blocks_conflict_with_locked_keyword(self, qapp) -> None:
        dialog = ParameterDialog(
            specs=_dialog_specs(),
            workflow_stage="convergence_cutoff",
            locked_values={"cut_off_energy": "Variable (set by sweep)"},
        )

        dialog.set_advanced_names({"basis_precision"})

        assert "basis_precision" not in dialog._rows

    def test_parameter_dialog_exclusive_choice_collects_one_value(self, qapp) -> None:
        dialog = ParameterDialog(
            specs=_dialog_specs(),
            workflow_stage="convergence_kpoint",
        )
        dialog.set_advanced_names({"basis_precision", "cut_off_energy"})
        dialog.set_values(
            {
                "basis_precision": "PRECISE",
                "cut_off_energy": ValueWithUnit(420.0, "eV"),
            }
        )

        values = dialog.collect_values()
        assert "basis_precision" not in values
        assert values["cut_off_energy"].value == 420.0

        dialog._rows["basis_precision"].radio.setChecked(True)  # type: ignore[union-attr]
        switched = dialog.collect_values()
        assert switched["basis_precision"] == "PRECISE"
        assert "cut_off_energy" not in switched

    def test_parameter_dialog_exclusive_radios_are_mutually_exclusive(self, qapp) -> None:
        # Regression: each row's radio is parented to its own label container,
        # so Qt's per-parent auto-exclusivity does not span rows. The dialog
        # registers every radio in a shared QButtonGroup so checking one
        # always unchecks the others in the same exclusive_group.
        dialog = ParameterDialog(
            specs=_dialog_specs(),
            workflow_stage="convergence_kpoint",
        )
        dialog.set_advanced_names({"basis_precision", "cut_off_energy"})
        dialog.set_values(
            {
                "basis_precision": "PRECISE",
                "cut_off_energy": ValueWithUnit(420.0, "eV"),
            }
        )

        bp_radio = dialog._rows["basis_precision"].radio
        ce_radio = dialog._rows["cut_off_energy"].radio
        assert bp_radio is not None and ce_radio is not None

        # Whichever was selected at construction stays selected; the other is off.
        assert bp_radio.isChecked() ^ ce_radio.isChecked()

        # Checking the inactive one must auto-uncheck the active one.
        bp_radio.setChecked(True)
        assert bp_radio.isChecked() is True
        assert ce_radio.isChecked() is False

        ce_radio.setChecked(True)
        assert ce_radio.isChecked() is True
        assert bp_radio.isChecked() is False

    def test_parameter_dialog_preferred_exclusive_overrides_default_preference(self, qapp) -> None:
        # Regression: when both halves of a mutually exclusive pair are pre-filled
        # (for UX toggle convenience), preferred_exclusive must select the named
        # member even when _PREFERRED_EXCLUSIVE_NAMES would otherwise pick the other.
        # Here basis_precision is NOT in _PREFERRED_EXCLUSIVE_NAMES but cut_off_energy
        # IS. With preferred_exclusive="basis_precision", basis_precision should win.
        dialog = ParameterDialog(
            specs=_dialog_specs(),
            workflow_stage="convergence_kpoint",
        )
        dialog.set_advanced_names({"basis_precision", "cut_off_energy"})
        dialog.set_values(
            {
                "basis_precision": "PRECISE",
                "cut_off_energy": ValueWithUnit(420.0, "eV"),
            },
            preferred_exclusive="basis_precision",
        )

        assert dialog._rows["basis_precision"].radio.isChecked()  # type: ignore[union-attr]
        assert not dialog._rows["cut_off_energy"].radio.isChecked()  # type: ignore[union-attr]
        values = dialog.collect_values()
        assert values["basis_precision"] == "PRECISE"
        assert "cut_off_energy" not in values

    def test_parameter_dialog_set_advanced_names_keeps_active_advanced_values_visible(
        self, qapp
    ) -> None:
        dialog = ParameterDialog(
            specs=_dialog_specs(),
            workflow_stage="convergence_kpoint",
        )
        dialog.set_values(
            {
                "basis_precision": "FINE",
                "cut_off_energy": ValueWithUnit(450.0, "eV"),
            }
        )

        dialog.set_advanced_names(())

        assert "cut_off_energy" in dialog._rows
        assert dialog._rows["cut_off_energy"].radio.isChecked()  # type: ignore[union-attr]
        values = dialog.collect_values()
        assert "basis_precision" not in values
        assert values["cut_off_energy"].value == 450.0

    def test_parameter_dialog_always_shows_spin_polarized_unspecified_by_default(
        self, qapp
    ) -> None:
        from mufinder.app.param_widgets import OptionalBoolParamEditor

        specs = [*_dialog_specs(), spin_polarized_spec()]
        dialog = ParameterDialog(
            specs=specs,
            workflow_stage="convergence_kpoint",
        )

        assert "spin_polarized" in dialog._rows
        editor = dialog._rows["spin_polarized"].editor
        assert isinstance(editor, OptionalBoolParamEditor)
        assert editor._combo.currentIndex() == 0
        assert editor._combo.currentText() == "Unspecified"
        assert editor.value() is None
        assert "spin_polarized" not in dialog.collect_values()
        assert "spin_polarized" not in dialog.advanced_names()
        remove_buttons = [
            button
            for button in dialog.findChildren(QAbstractButton)
            if button.accessibleName() == "Remove Spin polarised"
        ]
        assert all(not button.isEnabled() and button.isHidden() for button in remove_buttons)

        editor.set_value(True)
        assert dialog.collect_values()["spin_polarized"] is True

        editor.set_value(False)
        assert dialog.collect_values()["spin_polarized"] is False

        # Resetting returns Spin polarized to Unspecified and omits it from collected values.
        dialog._reset_parameter("spin_polarized")
        assert editor.value() is None
        assert "spin_polarized" not in dialog.collect_values()

    def test_parameter_dialog_spin_polarized_reset_uses_workflow_default_when_true(
        self, qapp
    ) -> None:
        spec = replace(spin_polarized_spec("muon_relaxation"), default_value=True)
        dialog = ParameterDialog(
            specs=[*_dialog_specs(), spec],
            workflow_stage="muon_relaxation",
            values={"spin_polarized": False},
            defaults={},
        )

        editor = dialog._rows["spin_polarized"].editor
        assert editor is not None
        assert editor.value() is False
        assert "spin_polarized" not in dialog.advanced_names()

        dialog._reset_parameter("spin_polarized")

        assert editor.value() is True
        assert dialog.collect_values()["spin_polarized"] is True

    def test_parameter_dialog_enter_on_reset_presses_ok_and_reset_never_takes_the_fill(
        self,
        restore_app_theme,
    ) -> None:
        from mufinder.app import theme as theme_module

        theme_module.apply_theme(restore_app_theme, theme_module.THEME_LIGHT)
        spec = replace(spin_polarized_spec("muon_relaxation"), default_value=True)
        dialog = ParameterDialog(
            specs=[*_dialog_specs(), spec],
            workflow_stage="muon_relaxation",
            values={"spin_polarized": False},
            defaults={},
        )
        dialog.show()
        QApplication.processEvents()
        try:
            reset = dialog._reset_buttons["spin_polarized"]
            ok = dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Ok)
            assert reset.isVisible()
            # Reset is a helper, and the information buttons are tool buttons: neither can
            # become the default, so the fill stays on OK.
            answers = set(dialog.findChild(QDialogButtonBox).buttons())
            helpers = [b for b in dialog.findChildren(QPushButton) if b not in answers]
            assert reset in helpers
            assert not any(button.autoDefault() for button in helpers)
            assert ok.isDefault()
            reset.setFocus()
            QApplication.processEvents()
            assert ok.isDefault()
            assert not reset.isDefault()
            QTest.keyClick(reset, Qt.Key.Key_Return)
            assert dialog.result() == QDialog.DialogCode.Accepted
            assert dialog._rows["spin_polarized"].editor.value() is False
        finally:
            dialog.close()
            dialog.deleteLater()

    def test_parameter_dialog_spin_polarized_mixed_mode_supports_selecting_unspecified(
        self, qapp
    ) -> None:
        from mufinder.app.param_widgets import OptionalBoolParamEditor

        specs = [*_dialog_specs(), spin_polarized_spec()]
        dialog = ParameterDialog(
            specs=specs,
            workflow_stage="convergence_kpoint",
            mixed_names={"spin_polarized"},
        )

        editor = dialog._rows["spin_polarized"].editor
        assert isinstance(editor, OptionalBoolParamEditor)
        assert editor._combo.currentIndex() == -1
        assert editor._combo.placeholderText() == "Mixed"
        assert dialog.untouched_mixed_names() == {"spin_polarized"}
        assert "spin_polarized" not in dialog.collect_values()

        # Rebuilding rows (e.g. adding an advanced parameter) keeps the Mixed state.
        dialog.set_advanced_names({"basis_precision"})
        editor = dialog._rows["spin_polarized"].editor
        assert isinstance(editor, OptionalBoolParamEditor)
        assert editor._combo.currentIndex() == -1
        assert dialog.untouched_mixed_names() == {"spin_polarized"}

        # Actively selecting Unspecified clears Mixed so callers remove spin_polarized from every row.
        editor._combo.setCurrentIndex(0)
        assert dialog.untouched_mixed_names() == set()
        assert dialog._mixed_markers["spin_polarized"].isHidden()
        assert editor.value() is None
        assert "spin_polarized" not in dialog.collect_values()

    def test_parameter_dialog_spin_polarized_preserves_mixed_and_unspecified_across_search(
        self,
        qapp,
    ) -> None:
        from PySide6.QtWidgets import QLineEdit

        from mufinder.app.param_widgets import OptionalBoolParamEditor
        from tests.support.qt import find_control

        specs = [*_dialog_specs(), spin_polarized_spec()]
        dialog = ParameterDialog(
            specs=specs,
            workflow_stage="convergence_kpoint",
            mixed_names={"spin_polarized"},
        )
        try:
            search = find_control(dialog, "Search", QLineEdit)
            search.setText("basis precision")
            assert "spin_polarized" not in dialog._displayed_names()
            assert dialog.untouched_mixed_names() == {"spin_polarized"}
            # Even a row rebuild while filtered preserves Mixed.
            dialog.set_advanced_names({"basis_precision"})
            assert dialog.untouched_mixed_names() == {"spin_polarized"}

            search.clear()
            assert "spin_polarized" in dialog._displayed_names()
            editor = dialog._rows["spin_polarized"].editor
            assert isinstance(editor, OptionalBoolParamEditor)
            assert editor._combo.currentIndex() == -1
            assert editor._combo.placeholderText() == "Mixed"
            assert dialog.untouched_mixed_names() == {"spin_polarized"}

            editor._combo.setCurrentIndex(0)
            assert dialog.untouched_mixed_names() == set()
            assert "spin_polarized" not in dialog.collect_values()

            search.setText("basis precision")
            assert "spin_polarized" not in dialog._displayed_names()
            dialog.set_advanced_names({"basis_precision", "cut_off_energy"})
            assert dialog.untouched_mixed_names() == set()
            assert "spin_polarized" not in dialog.collect_values()

            search.clear()
            assert "spin_polarized" in dialog._displayed_names()
            editor = dialog._rows["spin_polarized"].editor
            assert isinstance(editor, OptionalBoolParamEditor)
            assert editor._combo.currentIndex() == 0
            assert editor._combo.placeholderText() == ""
            assert dialog.untouched_mixed_names() == set()
            assert "spin_polarized" not in dialog.collect_values()
        finally:
            dialog.close()

    def test_parameter_dialog_spin_polarized_read_only_and_locked_modes(self, qapp) -> None:
        from mufinder.app.param_widgets import OptionalBoolParamEditor

        specs = [*_dialog_specs(), spin_polarized_spec()]
        read_only_dialog = ParameterDialog(
            specs=specs,
            workflow_stage="convergence_kpoint",
            values={"spin_polarized": False},
            read_only=True,
        )
        editor = read_only_dialog._rows["spin_polarized"].editor
        assert isinstance(editor, OptionalBoolParamEditor)
        assert editor.value() is False
        assert not editor.isEnabled()

        locked_dialog = ParameterDialog(
            specs=specs,
            workflow_stage="convergence_kpoint",
            locked_values={"spin_polarized": True},
        )
        assert locked_dialog._rows["spin_polarized"].locked is True
        assert locked_dialog._rows["spin_polarized"].editor is None

    def test_parameter_dialog_roundtrip_values_and_advanced_rows(self, qapp) -> None:
        dialog = ParameterDialog(
            specs=_dialog_specs(),
            workflow_stage="convergence_kpoint",
        )
        dialog.set_advanced_names({"basis_precision"})
        dialog.set_values({"xc_functional": "LDA", "basis_precision": "PRECISE"})

        collected = dialog.collect_values()

        assert collected["xc_functional"] == "LDA"
        assert collected["basis_precision"] == "PRECISE"
        assert set(dialog.advanced_names()) == {"basis_precision"}

    @pytest.mark.parametrize("preferred", ["basis_precision", "cut_off_energy"])
    def test_parameter_dialog_constructor_seed_matches_the_setters(self, qapp, preferred) -> None:
        seed = {
            "xc_functional": "LDA",
            "basis_precision": "PRECISE",
            "cut_off_energy": ValueWithUnit(420.0, "eV"),
        }
        seeded = ParameterDialog(
            specs=_dialog_specs(),
            workflow_stage="convergence_kpoint",
            values=dict(seed),
            preferred_exclusive=preferred,
            advanced_names={"basis_precision", "cut_off_energy"},
            mixed_names={"xc_functional"},
        )
        stepwise = ParameterDialog(specs=_dialog_specs(), workflow_stage="convergence_kpoint")
        stepwise.set_values(dict(seed), preferred_exclusive=preferred)
        stepwise.set_advanced_names({"basis_precision", "cut_off_energy"})
        stepwise.set_mixed_names({"xc_functional"})

        assert seeded.collect_values() == stepwise.collect_values()
        assert seeded.advanced_names() == stepwise.advanced_names()
        assert (
            seeded.untouched_mixed_names() == stepwise.untouched_mixed_names() == {"xc_functional"}
        )
        assert list(seeded._rows) == list(stepwise._rows)
        assert seeded._rows[preferred].radio.isChecked()  # type: ignore[union-attr]
        assert seeded._mixed_markers["xc_functional"].isVisibleTo(seeded)

    def test_parameter_dialog_uses_rich_hubbard_u_editor_when_advanced(self, qapp) -> None:
        specs = [
            *_dialog_specs(),
            KeywordSpec(
                name="hubbard_u",
                file="cell",
                kind="block",
                value_type="hubbard_u_block",
                widget_hint="hubbard_u",
                advanced_workflows=("convergence_kpoint",),
            ),
        ]
        dialog = ParameterDialog(
            specs=specs,
            workflow_stage="convergence_kpoint",
            species_options=("La", "Mn", "O"),
        )
        value = BlockSection(name="hubbard_u", rows=(("Ni", "d:", 2.4),), unit="eV")

        dialog.set_advanced_names({"hubbard_u"})
        dialog.set_values({"hubbard_u": value})

        assert isinstance(dialog._rows["hubbard_u"].editor, HubbardUParamEditor)
        assert dialog._rows["hubbard_u"].editor._species_options == ("La", "Mn", "O")
        assert dialog.collect_values()["hubbard_u"] == value
        assert set(dialog.advanced_names()) == {"hubbard_u"}

    def test_parameter_dialog_rebuild_does_not_duplicate_headers(self, qapp) -> None:
        dialog = ParameterDialog(
            specs=_dialog_specs(),
            workflow_stage="convergence_cutoff",
            locked_values={"cut_off_energy": "Variable (set by sweep)"},
        )

        dialog.set_values({"xc_functional": "LDA"})
        dialog.set_advanced_names({"basis_precision"})
        dialog.set_values({"xc_functional": "PBE", "max_scf_cycles": 80})

        assert len(dialog._table_widget.findChildren(QLabel, "parameterHeader")) == 1
        assert len(dialog._table_widget.findChildren(QLabel, "valueHeader")) == 1

    def test_parameter_dialog_includes_reset_button_per_visible_parameter(self, qapp) -> None:
        dialog = ParameterDialog(
            specs=_dialog_specs(),
            workflow_stage="convergence_kpoint",
        )

        reset_buttons = [
            button
            for button in dialog._table_widget.findChildren(QPushButton)
            if button.text() == "Reset"
        ]

        assert len(reset_buttons) == len(dialog._rows)

    def test_the_info_button_opens_the_keyword_help_from_the_keyboard(
        self, qapp, monkeypatch
    ) -> None:
        from mufinder.app import help_dialog

        shown: list[str] = []
        monkeypatch.setattr(
            help_dialog.ParameterHelpDialog, "exec", lambda self: shown.append(self.windowTitle())
        )
        dialog = ParameterDialog(specs=_dialog_specs(), workflow_stage="convergence_kpoint")
        open_and_take_focus(dialog)
        first = dialog._displayed_names()[0]
        dialog._search_input.setFocus()

        # Tab reaches the ⓘ beside the first name; Space opens what it explains.
        info = press_key(Qt.Key.Key_Tab)
        assert info is _info_button(dialog, first)
        assert info.accessibleName() == f"Info on {dialog._rows[first].spec.label or first.upper()}"
        press_key(Qt.Key.Key_Space)

        assert len(shown) == 1
        dialog.close()

    def test_reset_shows_only_on_a_changed_row_and_keeps_its_column(self, qapp) -> None:
        dialog = ParameterDialog(
            specs=_dialog_specs(), workflow_stage="convergence_kpoint", defaults={}
        )
        dialog.show()
        QApplication.processEvents()
        reset = dialog._reset_buttons["xc_functional"]
        editor = dialog._rows["xc_functional"].editor
        value_width = editor.width()
        assert reset.isHidden()

        editor.set_value("LDA")
        QApplication.processEvents()
        assert not reset.isHidden()
        # Showing Reset does not move or squeeze the values beside it.
        assert editor.width() == value_width

        reset.click()
        QApplication.processEvents()
        assert reset.isHidden() and editor.value() == "PBE"
        assert editor.width() == value_width
        dialog.close()

    def test_reset_of_rows_with_different_defaults_returns_each_to_its_own(self, qapp) -> None:
        # Rows edited together whose defaults differ go back to their own, shown as mixed.
        dialog = ParameterDialog(
            specs=_dialog_specs(),
            workflow_stage="convergence_kpoint",
            values={"xc_functional": "LDA"},
            defaults={},
            mixed_defaults=("xc_functional",),
        )
        assert not dialog._reset_buttons["xc_functional"].isHidden()

        dialog._reset_parameter("xc_functional")

        assert "xc_functional" in dialog.reset_names()
        assert "xc_functional" in dialog._mixed_names
        assert not dialog._mixed_markers["xc_functional"].isHidden()
        assert "xc_functional" not in dialog.collect_values()
        # The editor shows what an untouched mixed parameter shows.
        assert dialog._rows["xc_functional"].editor.value() == "PBE"
        # One value set for every row changes the rows whose default differs from it.
        dialog._rows["xc_functional"].editor.set_value("LDA")
        assert not dialog._reset_buttons["xc_functional"].isHidden()
        dialog.close()

    @pytest.mark.parametrize(
        ("defaults", "after_reset"),
        [({}, "PBE"), ({"xc_functional": "LDA"}, "LDA"), (None, "LDA")],
        ids=["keyword_default", "row_default", "as_opened"],
    )
    def test_parameter_dialog_reset_restores_parameter_default(
        self, qapp, defaults, after_reset
    ) -> None:
        # Reset gives the row's default, else the keyword's; with no defaults, what it opened with.
        dialog = ParameterDialog(
            specs=_dialog_specs(), workflow_stage="convergence_kpoint", defaults=defaults
        )

        dialog.set_values({"xc_functional": "LDA"})
        dialog._rows["xc_functional"].editor.set_value("PBE" if after_reset == "LDA" else "LDA")

        dialog._reset_parameter("xc_functional")

        assert dialog.collect_values()["xc_functional"] == after_reset
        assert dialog._reset_buttons["xc_functional"].isHidden()

    def test_read_only_missing_functional_is_unknown(self, qapp) -> None:
        dialog = ParameterDialog(
            specs=_dialog_specs(), workflow_stage="convergence_kpoint", read_only=True, values={}
        )
        shown = dialog._rows["xc_functional"].member.findChild(QLabel)
        assert shown.text() == "Unknown"
        assert "xc_functional" not in dialog.collect_values()

    def test_parameter_dialog_read_only_disables_editing_controls(self, qapp) -> None:
        dialog = ParameterDialog(
            specs=_dialog_specs(),
            workflow_stage="convergence_kpoint",
            read_only=True,
        )
        dialog.set_advanced_names({"basis_precision", "cut_off_energy"})
        dialog.set_values({"xc_functional": "LDA", "cut_off_energy": ValueWithUnit(420.0, "eV")})

        assert dialog._read_only is True
        assert dialog._rows["xc_functional"].editor is not None
        assert not dialog._rows["xc_functional"].editor.isEnabled()
        assert dialog._rows["cut_off_energy"].radio is not None
        assert not dialog._rows["cut_off_energy"].radio.isEnabled()
        assert not dialog._add_advanced_button.isEnabled()
        # Nothing can be reset, so no row offers it.
        assert not [
            button
            for button in dialog._table_widget.findChildren(QPushButton)
            if button.text() == "Reset"
        ]
        assert dialog.collect_values()["xc_functional"] == "LDA"

    def test_parameter_dialog_search_filters_by_description_and_aliases(self, qapp) -> None:
        dialog = ParameterDialog(
            specs=_dialog_specs(),
            workflow_stage="convergence_kpoint",
        )
        dialog.set_advanced_names({"basis_precision"})
        assert dialog._task_editor is not None
        dialog._task_editor.set_value("GEOMETRYOPTIMIZATION")
        dialog._on_task_changed()
        dialog._search_input.setText("geometry optimizer")

        assert dialog._displayed_names() == ["geom_method"]
        # Filtered rows are hidden, not dropped from the dialog.
        assert {"geom_method", "xc_functional", "basis_precision"} <= set(dialog._rows)
        assert not dialog._rows["xc_functional"].editor.isVisibleTo(dialog)  # type: ignore[union-attr]
        assert dialog._rows["geom_method"].editor.isVisibleTo(dialog)  # type: ignore[union-attr]

        dialog._search_input.setText("")

        assert dialog._displayed_names() == list(dialog._rows)
        assert dialog._rows["xc_functional"].editor.isVisibleTo(dialog)  # type: ignore[union-attr]

    def test_parameter_dialog_search_keeps_hidden_values_and_validation(
        self, qapp, monkeypatch
    ) -> None:
        # Regression: pressing OK with a search active used to collect only the
        # rows on screen, so the caller stored a configuration missing every
        # hidden parameter.
        seen: list[dict] = []
        monkeypatch.setattr(
            param_dialog_module,
            "validate_gui_values",
            lambda values, _specs, task, mixed_names: seen.append(dict(values)) or ["checked"],
        )
        dialog = ParameterDialog(specs=_dialog_specs(), workflow_stage="convergence_kpoint")
        dialog.set_values({"xc_functional": "LDA"})
        collected = dialog.collect_values()
        errors = dialog.validate()

        dialog._search_input.setText("zzzz-no-match")

        assert dialog._displayed_names() == []
        assert dialog.collect_values() == collected
        assert collected["xc_functional"] == "LDA"
        assert dialog.validate() == errors
        assert seen[-1] == seen[0] == collected

    def test_parameter_dialog_search_matching_one_exclusive_member_keeps_the_group(
        self, qapp
    ) -> None:
        dialog = ParameterDialog(specs=_dialog_specs(), workflow_stage="convergence_kpoint")
        dialog.set_advanced_names({"basis_precision", "cut_off_energy"})
        dialog.set_values({"cut_off_energy": ValueWithUnit(420.0, "eV")})
        dialog._rows["basis_precision"].radio.setChecked(True)  # type: ignore[union-attr]
        groups = dict(dialog._exclusive_groups)
        collected = dialog.collect_values()
        assert collected["basis_precision"] == "FINE"
        assert "cut_off_energy" not in collected

        dialog._search_input.setText("cut_off")

        # The pair shares one row, which shows while either keyword matches.
        assert dialog._displayed_names() == ["basis_precision", "cut_off_energy"]
        assert dialog._exclusive_groups == groups
        assert dialog._in_inactive_exclusive_choice("cut_off_energy")
        assert not dialog._rows["cut_off_energy"].radio.isChecked()  # type: ignore[union-attr]
        assert dialog.collect_values() == collected

        dialog._search_input.setText("")

        assert dialog._rows["basis_precision"].radio.isChecked()  # type: ignore[union-attr]
        assert dialog.collect_values() == collected

    def test_parameter_dialog_updates_task_visibility_and_prunes_incompatible_values(
        self, qapp
    ) -> None:
        dialog = ParameterDialog(
            specs=_dialog_specs(),
            workflow_stage="convergence_kpoint",
        )
        dialog.set_values({"geom_method": "LBFGS"})
        assert "geom_method" not in dialog._rows

        assert dialog._task_editor is not None
        dialog._task_editor.set_value("GEOMETRYOPTIMIZATION")
        dialog._on_task_changed()
        assert "geom_method" in dialog._rows

        dialog.set_values({"geom_method": "LBFGS"})
        dialog._task_editor.set_value("SINGLEPOINT")
        dialog._on_task_changed()
        assert "geom_method" not in dialog.collect_values()

    def test_parameter_dialog_notice_only_appears_on_the_limited_keyword_set(
        self,
        qapp,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        def _status(*, is_starter: bool):
            return SimpleNamespace(is_starter=is_starter)

        monkeypatch.setattr(
            param_dialog_module, "keyword_catalog_status", lambda: _status(is_starter=True)
        )
        dialog = ParameterDialog(specs=_dialog_specs(), workflow_stage="convergence_kpoint")
        notice = dialog.findChild(QLabel, "catalogFallbackNotice")
        assert notice is not None
        assert "some CASTEP parameters are not offered here" in notice.text()
        assert "Setup > CASTEP" in notice.text()

        # A full catalog, however it was found, needs no notice.
        monkeypatch.setattr(
            param_dialog_module, "keyword_catalog_status", lambda: _status(is_starter=False)
        )
        dialog = ParameterDialog(specs=_dialog_specs(), workflow_stage="convergence_kpoint")
        assert dialog.findChild(QLabel, "catalogFallbackNotice") is None

    def test_parameter_dialog_ignores_malformed_real_vector_values_in_set_values(
        self, qapp
    ) -> None:
        specs = [
            KeywordSpec(
                name="task",
                file="param",
                kind="scalar",
                value_type="enum",
                allowed_values=("GEOMETRYOPTIMIZATION",),
                widget_hint="dropdown",
                basic_workflows=("pristine_relaxation",),
                default_value="GEOMETRYOPTIMIZATION",
            ),
            KeywordSpec(
                name="quantization_axis",
                file="cell",
                kind="scalar",
                value_type="real_vector",
                widget_hint="real_vector",
                basic_workflows=("pristine_relaxation",),
            ),
        ]
        dialog = ParameterDialog(
            specs=specs,
            workflow_stage="pristine_relaxation",
        )

        dialog.set_values({"quantization_axis": "D"})

        assert dialog.collect_values()["quantization_axis"] == (0.0, 0.0, 0.0)

    def test_geometry_editor_preserves_short_limits_and_checks_the_selected_window(
        self, qapp, tmp_path, monkeypatch
    ) -> None:
        from mufinder.app.workflow_parameters import geometry_relaxation_parameter_specs

        refresh_from_catalog(
            tmp_path,
            monkeypatch,
            cell={},
            param={
                "geom_max_iter": catalog_entry("Integer"),
                "geom_convergence_win": catalog_entry("Integer", "Default value: 2"),
            },
        )
        specs = geometry_relaxation_parameter_specs(
            workflow_stage="pristine_relaxation", excluded_names={"task"}, default_overrides={}
        )
        dialog = ParameterDialog(
            specs=specs, workflow_stage="pristine_relaxation", values={"geom_max_iter": 1}
        )
        assert dialog.collect_values()["geom_max_iter"] == 1
        assert any(
            "GEOM_MAX_ITER" in error and "at least 2" in error for error in dialog.validate()
        )
        dialog.set_advanced_names({"geom_convergence_win"})
        dialog._rows["geom_convergence_win"].editor.set_value(-1)
        errors = dialog.validate()
        assert len(errors) == 1 and "GEOM_CONVERGENCE_WIN" in errors[0]
        dialog._rows["geom_convergence_win"].editor.set_value(1)
        assert dialog.validate() == []
        dialog._rows["geom_convergence_win"].editor.set_value(3)
        assert any("at least 3" in error for error in dialog.validate())
        for mixed in ("geom_convergence_win", "geom_max_iter"):
            dialog.set_mixed_names({mixed})
            assert mixed not in dialog.collect_values()
            assert dialog.validate() == []
        dialog.close()

    def test_parameter_dialog_ok_blocks_accept_when_invalid(self, qapp, monkeypatch) -> None:
        warnings: list[tuple[str, str]] = []
        monkeypatch.setattr(
            param_dialog_module.QMessageBox,
            "warning",
            lambda _parent, title, text, *args, **kwargs: warnings.append((title, text)),
        )

        dialog = ParameterDialog(
            specs=_invalid_when_incomplete_specs(),
            workflow_stage="convergence_kpoint",
        )
        # xc_functional is active by default and requires max_scf_cycles, which is
        # an advanced row not currently added -> validation must report an error.
        assert dialog.validate()
        accepted = _spy_on_accept(dialog)

        dialog._accept_if_valid()

        assert accepted["accepted"] is False, "invalid parameters must not accept the dialog"
        assert warnings, "a warning must surface the validation errors"
        assert warnings[0][0] == "Invalid parameters"
        assert "max_scf_cycles" in warnings[0][1]
        # Values are preserved so the user can correct them in place.
        assert dialog.collect_values()["xc_functional"] == "PBE"

    def test_parameter_dialog_ok_accepts_when_valid(self, qapp, monkeypatch) -> None:
        warnings: list[tuple[str, str]] = []
        monkeypatch.setattr(
            param_dialog_module.QMessageBox,
            "warning",
            lambda *args, **kwargs: warnings.append(args),
        )

        dialog = ParameterDialog(
            specs=_invalid_when_incomplete_specs(),
            workflow_stage="convergence_kpoint",
        )
        # Adding the required companion keyword makes it active -> no errors.
        dialog.set_advanced_names({"max_scf_cycles"})
        assert dialog.validate() == []
        accepted = _spy_on_accept(dialog)

        dialog._accept_if_valid()

        assert accepted["accepted"] is True
        assert warnings == []

    def test_parameter_dialog_read_only_closes_without_validation(self, qapp, monkeypatch) -> None:
        called: list[str] = []
        monkeypatch.setattr(
            ParameterDialog,
            "validate",
            lambda self: called.append("validated") or [],
        )

        dialog = ParameterDialog(
            specs=_invalid_when_incomplete_specs(),
            workflow_stage="convergence_kpoint",
            read_only=True,
        )

        button_box = dialog.findChild(QDialogButtonBox)
        assert button_box is not None
        assert button_box.button(QDialogButtonBox.StandardButton.Close) is not None
        assert button_box.button(QDialogButtonBox.StandardButton.Ok) is None
        # Read-only has no OK button and no accept path, so nothing validates.
        assert called == []

    def test_quantum_corrections_dialog_inherits_accept_blocking(self, qapp, monkeypatch) -> None:
        from mufinder.app.workflow_dialogs import QuantumCorrectionsConfigDialog

        warnings: list[tuple[str, str]] = []
        monkeypatch.setattr(
            param_dialog_module.QMessageBox,
            "warning",
            lambda _parent, title, text, *args, **kwargs: warnings.append((title, text)),
        )

        specs = [
            KeywordSpec(
                name="task",
                file="param",
                kind="scalar",
                value_type="enum",
                allowed_values=("SINGLEPOINT", "PHONON"),
                widget_hint="dropdown",
                category="workflow",
                basic_workflows=("quantum_corrections",),
                default_value="SINGLEPOINT",
            ),
            KeywordSpec(
                name="xc_functional",
                file="param",
                kind="scalar",
                value_type="enum",
                allowed_values=("PBE", "LDA"),
                widget_hint="dropdown",
                category="electronic",
                basic_workflows=("quantum_corrections",),
                default_value="PBE",
                requires=("max_scf_cycles",),
            ),
            KeywordSpec(
                name="max_scf_cycles",
                file="param",
                kind="scalar",
                value_type="positive_int",
                widget_hint="int",
                category="electronic",
                advanced_workflows=("quantum_corrections",),
                default_value=30,
            ),
        ]

        dialog = QuantumCorrectionsConfigDialog(specs=specs, num_farms=4)
        assert dialog.validate()

        accepted = {"accepted": False}
        dialog.accept = lambda: accepted.__setitem__("accepted", True)  # type: ignore[method-assign]

        dialog._accept_if_valid()

        assert accepted["accepted"] is False
        assert warnings and warnings[0][0] == "Invalid parameters"
        # The farm count does not flow through validate_gui_values and remains
        # untouched by the blocked accept.
        assert dialog.num_farms() == 4

    def test_nudged_elastic_band_dialog_reports_farm_split(self, qapp) -> None:
        from mufinder.app.workflow_dialogs import NudgedElasticBandConfigDialog

        dialog = NudgedElasticBandConfigDialog(specs=_neb_dialog_specs(), num_farms=3)

        assert dialog.num_farms() == 3
        # The estimated split assigns the two extra images to the first two farms.
        assert "4/4/3" in dialog._farm_hint.text()
        assert "multiple of 3" in dialog._farm_hint.text()
        dialog.close()

    def test_nudged_elastic_band_dialog_hint_tracks_image_count(self, qapp) -> None:
        from mufinder.app.workflow_dialogs import NudgedElasticBandConfigDialog

        dialog = NudgedElasticBandConfigDialog(specs=_neb_dialog_specs(), num_farms=4)
        dialog.set_values({"tssearch_max_path_points": 8})

        # The hint is derived from the dialog's current image count, not the default.
        assert "2/2/2/2" in dialog._farm_hint.text()
        assert "100% balance" in dialog._farm_hint.text()
        dialog.close()

    def test_nudged_elastic_band_dialog_farming_off_by_default(self, qapp) -> None:
        from mufinder.app.workflow_dialogs import NudgedElasticBandConfigDialog

        dialog = NudgedElasticBandConfigDialog(specs=_neb_dialog_specs())

        assert dialog.num_farms() == 1
        assert "disabled" in dialog._farm_hint.text().lower()
        dialog.close()

    def test_nudged_elastic_band_dialog_read_only_disables_farm_spin(self, qapp) -> None:
        from mufinder.app.workflow_dialogs import NudgedElasticBandConfigDialog

        dialog = NudgedElasticBandConfigDialog(
            specs=_neb_dialog_specs(),
            num_farms=2,
            read_only=True,
        )

        assert dialog._num_farms_spin.isEnabled() is False
        dialog.close()

    def test_nudged_elastic_band_dialog_blocks_num_farms_keyword_row(self, qapp) -> None:
        """NUM_FARMS is not offered as a parameter row: it has a dedicated control.

        The same value is read back from the row's extras to pick the expected
        output filenames and to validate MPI ranks at submission, so a second
        keyword-row copy could win in the rendered .param while those checks used
        the spin box -- CASTEP farming one way, MuFinder assuming another."""

        from mufinder.app.workflow_dialogs import NudgedElasticBandConfigDialog

        specs = [
            *_neb_dialog_specs(),
            KeywordSpec(
                name="num_farms",
                file="param",
                kind="scalar",
                value_type="positive_int",
                widget_hint="int",
                category="parallelism",
                advanced_workflows=("energy_barriers",),
                default_value=1,
            ),
        ]
        dialog = NudgedElasticBandConfigDialog(specs=specs, num_farms=2)

        assert "num_farms" not in dialog.collect_values()
        assert "num_farms" not in {spec.name for spec in dialog._available_advanced_specs()}
        # The dedicated control still carries the value.
        assert dialog.num_farms() == 2
        dialog.close()

    def test_parameter_dialog_without_mixed_names_shows_no_markers(self, qapp) -> None:
        dialog = ParameterDialog(specs=_dialog_specs(), workflow_stage="convergence_kpoint")
        dialog.set_values({"xc_functional": "LDA"})

        assert dialog.untouched_mixed_names() == set()
        assert dialog._mixed_markers == {}
        assert dialog._mixed_notice.isHidden()
        assert dialog.collect_values()["xc_functional"] == "LDA"

    def test_parameter_dialog_mixed_parameter_is_marked_and_left_out_until_edited(
        self, qapp
    ) -> None:
        dialog = _mixed_dialog("xc_functional")

        assert dialog.untouched_mixed_names() == {"xc_functional"}
        assert not dialog._mixed_notice.isHidden()
        assert not dialog._mixed_markers["xc_functional"].isHidden()
        # Every other row carries a marker label too, but hidden.
        assert dialog._mixed_markers["cut_off_energy"].isHidden()
        collected = dialog.collect_values()
        assert "xc_functional" not in collected
        assert collected["cut_off_energy"].value == 420.0

        dialog._rows["xc_functional"].editor.set_value("LDA")  # type: ignore[union-attr]

        assert dialog.untouched_mixed_names() == set()
        assert dialog._mixed_markers["xc_functional"].isHidden()
        assert dialog.collect_values()["xc_functional"] == "LDA"

    def test_parameter_dialog_reset_on_a_mixed_parameter_applies_the_default_to_every_row(
        self, qapp
    ) -> None:
        dialog = _mixed_dialog("xc_functional")

        # The editor already shows the default, so resetting emits no change; it
        # must still count as the user choosing that value.
        dialog._reset_parameter("xc_functional")

        assert dialog.untouched_mixed_names() == set()
        assert dialog.collect_values()["xc_functional"] == "PBE"

    def test_parameter_dialog_mixed_marker_survives_a_row_rebuild(self, qapp) -> None:
        dialog = _mixed_dialog("xc_functional")

        dialog._search_input.setText("xc")
        dialog._search_input.setText("")

        assert dialog.untouched_mixed_names() == {"xc_functional"}
        assert not dialog._mixed_markers["xc_functional"].isHidden()

    def test_parameter_dialog_mixed_member_keeps_its_whole_exclusive_group_untouched(
        self, qapp
    ) -> None:
        # The rows may differ in which member of the pair they use, so neither
        # member is collected and both are reported, to be restored per row.
        dialog = _mixed_dialog("basis_precision")

        assert dialog.untouched_mixed_names() == {"basis_precision", "cut_off_energy"}
        assert not dialog._mixed_markers["cut_off_energy"].isHidden()
        collected = dialog.collect_values()
        assert "basis_precision" not in collected
        assert "cut_off_energy" not in collected

    def test_parameter_dialog_choosing_an_exclusive_member_applies_the_group_to_every_row(
        self, qapp
    ) -> None:
        dialog = _mixed_dialog("basis_precision")

        dialog._rows["basis_precision"].radio.setChecked(True)  # type: ignore[union-attr]

        assert dialog.untouched_mixed_names() == set()
        collected = dialog.collect_values()
        assert collected["basis_precision"] == "FINE"
        assert "cut_off_energy" not in collected

    def test_parameter_dialog_editing_one_exclusive_member_clears_the_group(self, qapp) -> None:
        dialog = _mixed_dialog("basis_precision")

        dialog._rows["cut_off_energy"].editor.set_value(ValueWithUnit(500.0, "eV"))  # type: ignore[union-attr]

        assert dialog.untouched_mixed_names() == set()
        assert dialog.collect_values()["cut_off_energy"].value == 500.0

    def test_parameter_dialog_removing_a_mixed_advanced_row_removes_it_from_every_row(
        self, qapp
    ) -> None:
        dialog = _mixed_dialog("basis_precision")

        dialog._remove_advanced("basis_precision")

        assert dialog.untouched_mixed_names() == set()
        assert "basis_precision" not in dialog.advanced_names()

    def test_parameter_dialog_validation_ignores_untouched_mixed_parameters(
        self, qapp, monkeypatch
    ) -> None:
        seen: list[dict] = []
        monkeypatch.setattr(
            param_dialog_module,
            "validate_gui_values",
            lambda values, _specs, task, mixed_names: seen.append(dict(values)) or [],
        )
        dialog = _mixed_dialog("xc_functional")

        assert dialog.validate() == []
        assert "xc_functional" not in seen[0]

    def test_parameter_dialog_resetting_the_active_member_of_a_mixed_pair_applies_it(
        self, qapp
    ) -> None:
        dialog = _mixed_dialog("basis_precision")
        active = next(
            name
            for name in ("basis_precision", "cut_off_energy")
            if not dialog._in_inactive_exclusive_choice(name)
        )

        dialog._reset_parameter(active)

        assert dialog.untouched_mixed_names() == set()
        assert active in dialog.collect_values()


# --- Add Parameter picker ------------------------------------------------------


def _picker_spec(name: str, label: str, category: str, **extra) -> KeywordSpec:
    return KeywordSpec(
        name=name,
        file="param",
        kind="scalar",
        value_type="int",
        widget_hint="spinbox_int",
        label=label,
        description=f"{label} description.",
        category=category,
        advanced_workflows=("convergence_kpoint",),
        default_value=1,
        **extra,
    )


def _picker_rows(picker) -> list[tuple[str, list[str]]]:
    tree = picker._tree
    rows: list[tuple[str, list[str]]] = []
    for group_index in range(tree.topLevelItemCount()):
        group = tree.topLevelItem(group_index)
        rows.append((group.text(0), [group.child(i).text(0) for i in range(group.childCount())]))
    return rows


def _picker_dialog() -> ParameterDialog:
    specs = [
        *_dialog_specs(),
        _picker_spec("zeta_count", "Zeta Count", "electronic"),
        _picker_spec("alpha_count", "Alpha Count", "electronic"),
        _picker_spec("output_level", "Output Level", "io"),
        _picker_spec("kpoint_extra", "Extra Grid", "kpoints"),
        _picker_spec("farm_count", "Farm Count", "general", user_visible=False),
    ]
    return ParameterDialog(specs=specs, workflow_stage="convergence_kpoint")


def _retired_keyword_dialog(tmp_path, monkeypatch) -> ParameterDialog:
    from mufinder.castep_io.gui_metadata import get_gui_keyword_specs_for_files

    refresh_from_catalog(
        tmp_path,
        monkeypatch,
        cell={"atomic_init": catalog_entry("Block", level="Dummy")},
        param={
            "task": catalog_entry("String"),
            "ppd_size_x": catalog_entry(
                "Integer",
                "This is an OBSOLETE form; NLXC_PPD_SIZE_X replaces it.",
                level="Intermediate",
            ),
            "nlxc_ppd_size_x": catalog_entry("Integer", level="Intermediate"),
            "nlxc_exchange_fraction": catalog_entry(
                "Real", "The keyword has been removed.", level="Expert"
            ),
        },
    )
    specs = get_gui_keyword_specs_for_files(
        files=("param", "cell"), workflow_stage="muon_relaxation", include_advanced=True
    )
    return ParameterDialog(specs=specs, workflow_stage="muon_relaxation")


# CASTEP's catalog types each vector-valued cell keyword in one of three ways:
# as an integer vector, as a real vector, or as a string (the Monkhorst-Pack
# offsets, which also take fractions or a keyword). The docstrings are stand-ins.
_VECTOR_KEYWORD_CATALOG = {
    "kpoint_mp_grid": catalog_entry("Integer Vector"),
    "kpoint_mp_offset": catalog_entry("String", "Default value: Determined from another keyword"),
    "supercell_kpoint_mp_grid": catalog_entry("Integer Vector"),
    "supercell_kpoints_mp_offset": catalog_entry(
        "String", "Offset of the supercell grid.  Default value: (0, 0, 0)."
    ),
    "quantization_axis": catalog_entry("Real Vector", "Default value: along c vector"),
}


def _vector_keyword_dialog(tmp_path, monkeypatch) -> ParameterDialog:
    from mufinder.castep_io.gui_metadata import get_gui_keyword_specs_for_files

    refresh_from_catalog(
        tmp_path,
        monkeypatch,
        cell=_VECTOR_KEYWORD_CATALOG,
        param={"task": catalog_entry("String")},
    )
    specs = get_gui_keyword_specs_for_files(
        files=("param", "cell"), workflow_stage="muon_relaxation", include_advanced=True
    )
    return ParameterDialog(specs=specs, workflow_stage="muon_relaxation")


def _add_through_add_parameter(dialog: ParameterDialog, monkeypatch, names) -> None:
    """Press Add Parameter and tick ``names`` in the picker."""

    picker = param_dialog_module._AdvancedSelectionDialog
    monkeypatch.setattr(picker, "exec", lambda self: QDialog.DialogCode.Accepted)
    monkeypatch.setattr(picker, "selected_names", lambda self: tuple(names))
    dialog._add_advanced_button.click()


def _press_ok(dialog: ParameterDialog, monkeypatch) -> tuple[bool, list[str]]:
    warnings: list[str] = []
    monkeypatch.setattr(
        param_dialog_module.QMessageBox,
        "warning",
        lambda _parent, _title, text: warnings.append(text),
    )
    accepted = _spy_on_accept(dialog)
    buttons = dialog.findChild(QDialogButtonBox)
    buttons.button(QDialogButtonBox.StandardButton.Ok).click()
    return accepted["accepted"], warnings


def _symmetry_flag_spec() -> KeywordSpec:
    return KeywordSpec(
        name="symmetry_generate",
        file="cell",
        kind="flag",
        value_type="bool",
        widget_hint="flag",
        advanced_workflows=("pristine_relaxation",),
        default_value=True,
    )


class TestParameterDialogAddParameterAndCatalogRules:
    def test_add_parameter_groups_by_category_and_sorts_by_name(self, qapp) -> None:
        dialog = _picker_dialog()
        picker = param_dialog_module._AdvancedSelectionDialog(
            dialog._available_advanced_specs(), dialog
        )

        # A keyword without a label is listed by its name, and one without a
        # category under General.
        assert _picker_rows(picker) == [
            ("Electronic", ["Alpha Count", "BASIS_PRECISION", "Zeta Count"]),
            ("General", ["CUT_OFF_ENERGY"]),
            ("Input and output", ["Output Level"]),
            ("K-points", ["Extra Grid"]),
        ]
        assert picker._tree.columnCount() == 2
        assert picker._tree.headerItem().text(0) == "Parameter"
        assert picker._tree.headerItem().text(1) == "Description"
        first = picker._tree.topLevelItem(0).child(0)
        assert first.text(1) == "Alpha Count description."
        assert picker._tree.horizontalScrollBarPolicy() == Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        assert picker._tree.wordWrap()

    def test_add_parameter_never_offers_hidden_keywords(self, qapp) -> None:
        dialog = _picker_dialog()

        names = {spec.name for spec in dialog._available_advanced_specs()}

        assert "farm_count" not in names
        assert {"zeta_count", "alpha_count", "output_level", "kpoint_extra"} <= names

    def test_add_parameter_never_offers_always_visible_advanced_row(
        self, qapp, monkeypatch
    ) -> None:
        specs = [*_dialog_specs(), spin_polarized_spec()]
        dialog = ParameterDialog(specs=specs, workflow_stage="convergence_kpoint")

        assert "spin_polarized" in dialog._rows
        offered = add_parameter_offers(dialog, monkeypatch)

        assert "spin_polarized" not in offered
        assert "basis_precision" in offered

    def test_add_parameter_is_disabled_when_only_always_visible_advanced_rows_exist(
        self, qapp, monkeypatch
    ) -> None:
        specs = [
            spec
            for spec in _dialog_specs()
            if spec.name not in {"basis_precision", "cut_off_energy"}
        ]
        specs.append(spin_polarized_spec())
        dialog = ParameterDialog(specs=specs, workflow_stage="convergence_kpoint")

        assert "spin_polarized" in dialog._rows
        assert not dialog._add_advanced_button.isEnabled()
        assert add_parameter_offers(dialog, monkeypatch) == []

    def test_add_parameter_never_offers_locked_advanced_row(self, qapp, monkeypatch) -> None:
        specs = [
            *_dialog_specs(),
            _picker_spec("locked_opt", "Locked Option", "electronic"),
        ]
        dialog = ParameterDialog(
            specs=specs,
            workflow_stage="convergence_kpoint",
            locked_values={"locked_opt": "FIXED"},
        )

        assert "locked_opt" in dialog._rows
        offered = add_parameter_offers(dialog, monkeypatch)

        assert "locked_opt" not in offered
        assert "basis_precision" in offered

    def test_removing_added_parameter_returns_it_to_add_parameter_only(
        self, qapp, monkeypatch
    ) -> None:
        specs = [
            spec
            for spec in _dialog_specs()
            if spec.name not in {"basis_precision", "cut_off_energy"}
        ]
        specs.extend(
            [spin_polarized_spec(), _picker_spec("alpha_count", "Alpha Count", "electronic")]
        )
        dialog = ParameterDialog(specs=specs, workflow_stage="convergence_kpoint")

        assert add_parameter_offers(dialog, monkeypatch) == ["alpha_count"]
        _add_through_add_parameter(dialog, monkeypatch, ["alpha_count"])
        assert "alpha_count" in dialog._displayed_names()
        assert not dialog._add_advanced_button.isEnabled()
        assert add_parameter_offers(dialog, monkeypatch) == []

        (remove_button,) = [
            button
            for button in dialog.findChildren(QAbstractButton)
            if button.accessibleName() == "Remove Alpha Count"
        ]
        remove_button.click()

        assert "alpha_count" not in dialog._displayed_names()
        assert "spin_polarized" in dialog._displayed_names()
        assert dialog._add_advanced_button.isEnabled()
        assert add_parameter_offers(dialog, monkeypatch) == ["alpha_count"]

    def test_search_filter_hiding_rows_does_not_reoffer_them_in_add_parameter(
        self, qapp, monkeypatch
    ) -> None:
        specs = [*_dialog_specs(), spin_polarized_spec()]
        dialog = ParameterDialog(specs=specs, workflow_stage="convergence_kpoint")
        _add_through_add_parameter(dialog, monkeypatch, ["basis_precision"])

        dialog._search_input.setText("xc_functional")
        assert dialog._displayed_names() == ["xc_functional"]

        offered = add_parameter_offers(dialog, monkeypatch)

        assert "spin_polarized" not in offered
        assert "basis_precision" not in offered
        assert "cut_off_energy" in offered

    def test_hidden_keyword_with_a_stored_value_still_shows_as_a_row(self, qapp) -> None:
        dialog = _picker_dialog()
        dialog.set_values({"farm_count": 4})
        dialog.set_advanced_names(())

        assert "farm_count" in dialog._rows
        assert dialog.collect_values()["farm_count"] == 4

    def test_add_parameter_search_hides_empty_groups_and_returns_checked_names(self, qapp) -> None:
        dialog = _picker_dialog()
        picker = param_dialog_module._AdvancedSelectionDialog(
            dialog._available_advanced_specs(), dialog
        )

        picker._search.setText("output")

        tree = picker._tree
        visible_groups = [
            tree.topLevelItem(i).text(0)
            for i in range(tree.topLevelItemCount())
            if not tree.topLevelItem(i).isHidden()
        ]
        assert visible_groups == ["Input and output"]

        picker._search.setText("")
        picker.show()
        qapp.processEvents()
        buttons = picker.findChild(QDialogButtonBox)
        assert buttons is not None
        ok_button = buttons.button(QDialogButtonBox.StandardButton.Ok)
        cancel_button = buttons.button(QDialogButtonBox.StandardButton.Cancel)
        assert ok_button is not None and cancel_button is not None
        cancel_x_initial = cancel_button.geometry().x()
        assert ok_button.text() == "Add parameters"
        assert ok_button.isDefault() is True
        assert ok_button.isEnabled() is True

        tree.topLevelItem(0).child(2).setCheckState(0, Qt.CheckState.Checked)
        qapp.processEvents()
        assert ok_button.text() == "Add 1 parameter"
        assert cancel_button.geometry().x() == cancel_x_initial

        tree.topLevelItem(2).child(0).setCheckState(0, Qt.CheckState.Checked)
        qapp.processEvents()
        assert ok_button.text() == "Add 2 parameters"
        assert cancel_button.geometry().x() == cancel_x_initial

        assert picker.selected_names() == ("zeta_count", "output_level")
        picker.close()

    def test_add_parameter_rows_fit_the_check_box_and_the_wrapped_description(self, qapp) -> None:
        long_text = " ".join(["A long description that wraps."] * 8)
        spec = KeywordSpec(
            name="wordy",
            file="param",
            kind="scalar",
            value_type="int",
            label="Wordy",
            description=long_text,
            category="general",
        )
        picker = param_dialog_module._AdvancedSelectionDialog([spec])
        picker.resize(480, 400)
        picker.show()
        qapp.processEvents()

        tree = picker._tree
        item = tree.topLevelItem(0).child(0)
        row_height = tree.visualItemRect(item).height()
        line_height = tree.fontMetrics().height()
        indicator = tree.style().pixelMetric(QStyle.PixelMetric.PM_IndicatorHeight, None, tree)
        assert row_height >= indicator
        assert row_height >= 2 * line_height
        picker.close()

    @pytest.mark.parametrize(
        "workflow",
        ["muon_relaxation", "quantum_corrections", "energy_barriers", "hyperfine_coupling"],
    )
    def test_add_parameter_from_the_catalog_offers_no_internal_keywords(
        self, qapp, workflow
    ) -> None:
        from mufinder.castep_io.gui_metadata import get_gui_keyword_specs_for_files

        specs = get_gui_keyword_specs_for_files(
            files=("param", "cell"), workflow_stage=workflow, include_advanced=True
        )
        dialog = ParameterDialog(specs=specs, workflow_stage=workflow)

        offered = {spec.name for spec in dialog._available_advanced_specs()}

        assert offered
        assert offered.isdisjoint(
            {"unit_cell", "num_farms", "magres_task", "devel_code", "tssearch_lst_max_iter"}
        )

    def test_add_parameter_leaves_out_obsolete_removed_and_dummy_level_keywords(
        self, qapp, tmp_path, monkeypatch
    ) -> None:
        dialog = _retired_keyword_dialog(tmp_path, monkeypatch)

        offered = {spec.name for spec in dialog._available_advanced_specs()}

        assert "nlxc_ppd_size_x" in offered
        assert offered.isdisjoint({"ppd_size_x", "nlxc_exchange_fraction", "atomic_init"})

    def test_obsolete_keyword_with_a_stored_value_still_shows_as_a_row(
        self, qapp, tmp_path, monkeypatch
    ) -> None:
        dialog = _retired_keyword_dialog(tmp_path, monkeypatch)
        dialog.set_values({"ppd_size_x": 2})
        dialog.set_advanced_names(())

        assert "ppd_size_x" in dialog._rows
        assert dialog.collect_values()["ppd_size_x"] == 2

    def test_removed_keyword_with_a_stored_value_still_shows_as_a_row(
        self, qapp, tmp_path, monkeypatch
    ) -> None:
        dialog = _retired_keyword_dialog(tmp_path, monkeypatch)
        dialog.set_values({"nlxc_exchange_fraction": 0.25})
        dialog.set_advanced_names(())

        assert "nlxc_exchange_fraction" in dialog._rows
        assert dialog.collect_values()["nlxc_exchange_fraction"] == 0.25

    @pytest.mark.parametrize("name", sorted(_VECTOR_KEYWORD_CATALOG))
    def test_vector_keyword_added_and_accepted_untouched_passes_validation(
        self, qapp, tmp_path, monkeypatch, name: str
    ) -> None:
        dialog = _vector_keyword_dialog(tmp_path, monkeypatch)
        offered = {spec.name for spec in dialog._available_advanced_specs()}
        if name not in offered:
            pytest.skip(f"{name} is a standing row in this workflow, not offered by Add Parameter")

        _add_through_add_parameter(dialog, monkeypatch, [name])
        assert name in dialog._rows

        accepted, warnings = _press_ok(dialog, monkeypatch)

        assert warnings == []
        assert accepted is True
        dialog.close()

    def test_every_keyword_add_parameter_offers_starts_at_a_value_validation_accepts(
        self, qapp, tmp_path, monkeypatch
    ) -> None:
        dialog = _vector_keyword_dialog(tmp_path, monkeypatch)
        offered = sorted(spec.name for spec in dialog._available_advanced_specs())
        assert {"kpoint_mp_offset", "supercell_kpoints_mp_offset", "quantization_axis"} <= set(
            offered
        )
        dialog.close()

        for name in offered:
            dialog = _vector_keyword_dialog(tmp_path, monkeypatch)
            _add_through_add_parameter(dialog, monkeypatch, [name])
            assert dialog.validate() == [], name
            dialog.close()

    def test_offsets_added_untouched_start_at_zero_or_blank(
        self, qapp, tmp_path, monkeypatch
    ) -> None:
        dialog = _vector_keyword_dialog(tmp_path, monkeypatch)
        _add_through_add_parameter(
            dialog, monkeypatch, ["kpoint_mp_offset", "supercell_kpoints_mp_offset"]
        )

        values = dialog.collect_values()

        # A real-vector offset starts at the origin; a text offset whose catalog
        # default is a tuple starts blank, so an untouched row writes nothing.
        assert values["kpoint_mp_offset"] == (0.0, 0.0, 0.0)
        assert "supercell_kpoints_mp_offset" not in values
        dialog.close()

    def test_parameter_dialog_search_matches_the_group_heading(self, qapp) -> None:
        dialog = ParameterDialog(specs=_dialog_specs(), workflow_stage="convergence_kpoint")
        assert dialog._task_editor is not None
        dialog._task_editor.set_value("GEOMETRYOPTIMIZATION")
        dialog._on_task_changed()

        dialog._search_input.setText("geometry optimisation")

        assert dialog._displayed_names() == ["geom_method"]

    def test_parameter_dialog_collects_an_unchecked_flag_as_false(self, qapp) -> None:
        dialog = ParameterDialog(
            specs=[_symmetry_flag_spec()],
            workflow_stage="pristine_relaxation",
            advanced_names={"symmetry_generate"},
        )
        assert dialog.collect_values()["symmetry_generate"] is True

        dialog._rows["symmetry_generate"].editor.set_value(False)

        assert dialog.collect_values()["symmetry_generate"] is False
        assert dialog.validate() == []

    def test_parameter_dialog_leaves_out_a_flag_that_has_no_row(self, qapp) -> None:
        dialog = ParameterDialog(
            specs=[_symmetry_flag_spec()],
            workflow_stage="pristine_relaxation",
        )

        assert "symmetry_generate" not in dialog.collect_values()

    def test_parameter_dialog_keeps_the_row_of_a_stored_disabled_flag(self, qapp) -> None:
        # Without its row the value would not be collected, so accepting the dialog
        # would hand the row back to the workflow default.
        dialog = ParameterDialog(
            specs=[_symmetry_flag_spec()],
            workflow_stage="pristine_relaxation",
            values={"symmetry_generate": False},
            advanced_names=(),
        )

        assert dialog._rows["symmetry_generate"].editor.value() is False
        assert dialog.collect_values()["symmetry_generate"] is False
        assert dialog.advanced_names() == ("symmetry_generate",)

    def test_parameter_dialog_removing_a_disabled_flag_returns_it_to_the_default(
        self, qapp
    ) -> None:
        dialog = ParameterDialog(
            specs=[_symmetry_flag_spec()],
            workflow_stage="pristine_relaxation",
            values={"symmetry_generate": False},
            advanced_names={"symmetry_generate"},
        )

        dialog._remove_advanced("symmetry_generate")

        assert "symmetry_generate" not in dialog.collect_values()
        assert dialog.advanced_names() == ()


NEB_LOCKED_VALUES = ("tssearch_method", "tssearch_neb_climbing")


NEB_EXPERT_KEYWORDS = (
    "tssearch_neb_spring_constant",
    "tssearch_neb_tangent_mode",
    "tssearch_neb_method",
    "tssearch_neb_max_iter",
    "tssearch_neb_normed",
)


def _info_button(dialog: ParameterDialog, name: str) -> QToolButton:
    """The ⓘ beside row ``name``'s name."""

    return next(
        button
        for button in dialog._rows[name].cells[0].findChildren(QToolButton)
        if button.objectName() == INFO_BUTTON_NAME
    )


def _remove_button(dialog: ParameterDialog, name: str) -> QToolButton:
    """The button that removes the added row ``name``."""

    member = dialog._rows[name].member
    return next(
        button
        for button in member.findChildren(QToolButton)
        if button.objectName() == REMOVE_BUTTON_NAME
    )


def _neb_dialog(**kwargs):
    from mufinder.app.workflow_controllers.energy_barriers import EnergyBarriersController
    from mufinder.app.workflow_dialogs import NudgedElasticBandConfigDialog

    return NudgedElasticBandConfigDialog(specs=EnergyBarriersController.parameter_specs(), **kwargs)


def _table_rows(dialog) -> list[str]:
    """Return what the dialog's table shows, top to bottom, by the first column's text."""

    layout = dialog._table_layout
    rows: dict[int, str] = {}
    for index in range(layout.count()):
        row, column, _row_span, _column_span = layout.getItemPosition(index)
        widget = layout.itemAt(index).widget()
        if column != 0 or row == 0:
            continue
        names = (
            [widget]
            if isinstance(widget, QLabel)
            else [
                child
                for child in widget.findChildren(QWidget)
                if isinstance(child, (QLabel, QRadioButton))
            ]
        )
        rows[row] = " | ".join(name.text() for name in names)
    return [rows[row] for row in sorted(rows)]


def _tall_parameter_dialog(*, read_only: bool) -> ParameterDialog:
    """A dialog too short for its rows, shown and active."""

    specs = _dialog_specs()
    xc_functional = next(spec for spec in specs if spec.name == "xc_functional")
    dialog = ParameterDialog(
        specs=[
            *specs,
            *(replace(xc_functional, name=f"xc_copy_{index}") for index in range(20)),
        ],
        workflow_stage="convergence_kpoint",
        read_only=read_only,
    )
    dialog.resize(dialog.width(), 320)
    dialog.show()
    dialog.activateWindow()
    assert QTest.qWaitForWindowActive(dialog)
    QApplication.processEvents()
    assert dialog._scroll_area.verticalScrollBar().maximum() > 0
    return dialog


def _controls_in(widget: QWidget) -> list[QWidget]:
    """The shown, enabled controls in ``widget`` that Tab can stop on, in no set order."""

    if widget.focusPolicy() & Qt.FocusPolicy.TabFocus:
        return [widget] if widget.isVisible() and widget.isEnabled() else []
    return [
        control
        for child in widget.children()
        if isinstance(child, QWidget)
        for control in _controls_in(child)
    ]


def _reading_order(dialog: ParameterDialog) -> list[QWidget]:
    """What Tab should reach after the search box, by where each control is on screen.

    The table's controls go row by row, left to right in each row, then come
    ``+ Add Parameter`` and the dialog's buttons as the style lays them out.
    """

    table = dialog._table_layout

    def place(control: QWidget) -> tuple[int, int]:
        cell = control
        while cell.parentWidget() is not dialog._table_widget:
            cell = cell.parentWidget()
        row = table.getItemPosition(table.indexOf(cell))[0]
        return row, control.mapTo(dialog._table_widget, QPoint(0, 0)).x()

    assert dialog._add_advanced_button.isEnabled()
    return [
        *sorted(_controls_in(dialog._table_widget), key=place),
        dialog._add_advanced_button,
        *buttons_left_to_right(dialog.findChild(QDialogButtonBox)),
    ]


def _assert_tab_follows_the_screen(dialog: ParameterDialog) -> None:
    expected = _reading_order(dialog)
    dialog._search_input.setFocus()

    forward = [press_key(Qt.Key.Key_Tab) for _ in expected]
    backward = [press_key(Qt.Key.Key_Tab, Qt.KeyboardModifier.ShiftModifier) for _ in expected]

    assert forward == expected
    assert backward == [*reversed(expected[:-1]), dialog._search_input]


# Both options of every either-or pair hold a value, so the dialog can open on either.
_EITHER_OR_VALUES = {
    "basis_precision": "FINE",
    "cut_off_energy": ValueWithUnit(500.0, "eV"),
    "kpoint_mp_grid": (4, 4, 4),
    "kpoint_mp_spacing": 0.05,
}


def _either_or_dialog(kind: str, chosen: str) -> ParameterDialog:
    """A dialog of ``kind`` that opens with ``chosen`` as the choice of its pair."""

    from mufinder.app.workflow_controllers.quantum_corrections import (
        QuantumCorrectionsController,
    )
    from mufinder.app.workflow_dialogs import QuantumCorrectionsConfigDialog

    if kind == "parameter":
        values = {name: _EITHER_OR_VALUES[name] for name in ("basis_precision", "cut_off_energy")}
        return ParameterDialog(
            specs=_dialog_specs(),
            workflow_stage="convergence_kpoint",
            values=values,
            preferred_exclusive=chosen,
            advanced_names=list(values),
        )
    if kind == "energy_barriers":
        return _neb_dialog(values=dict(_EITHER_OR_VALUES), preferred_exclusive=chosen)
    return QuantumCorrectionsConfigDialog(
        specs=QuantumCorrectionsController.parameter_specs(),
        values=dict(_EITHER_OR_VALUES),
        preferred_exclusive=chosen,
    )


_EITHER_OR_OPENINGS = [
    *(("parameter", chosen) for chosen in ("basis_precision", "cut_off_energy")),
    *(
        (kind, chosen)
        for kind in ("energy_barriers", "quantum_corrections")
        for chosen in _EITHER_OR_VALUES
    ),
]


def _tab_round(backward: bool = False) -> list[QWidget]:
    """Press Tab, or Shift+Tab, until focus comes back; return each control it stopped on.

    The last stop is the control it started from.
    """

    modifiers = Qt.KeyboardModifier.ShiftModifier if backward else Qt.KeyboardModifier.NoModifier
    start = QApplication.focusWidget()
    stops: list[QWidget] = []
    for _ in range(200):
        focused = press_key(Qt.Key.Key_Tab, modifiers)
        stops.append(focused)
        if focused is start:
            return stops
    raise AssertionError("Tab never came back to where it started")


def _is_info(widget: QWidget) -> bool:
    return isinstance(widget, QToolButton) and widget.objectName() == INFO_BUTTON_NAME


def _tab_past_info() -> QWidget:
    """Press Tab until it leaves the ⓘ buttons; return what it stops on."""

    focused = press_key(Qt.Key.Key_Tab)
    while _is_info(focused):
        focused = press_key(Qt.Key.Key_Tab)
    return focused


def _assert_tab_stops_on_the_chosen_options(
    dialog: ParameterDialog, *, backward: bool = False
) -> None:
    """Tab round the dialog stops on the chosen option of each pair, then on its value."""

    radios = {name: row.radio for name, row in dialog._rows.items() if row.radio is not None}
    assert radios

    stops = _tab_round(backward)

    for name, radio in radios.items():
        if not radio.isChecked():
            assert radio not in stops, f"Tab stopped on {name}, which is not chosen"
            continue
        assert radio in stops, f"Tab never stopped on {name}, which is chosen"
        if not backward:
            # The ⓘ buttons of the pair come between its choice and its value.
            following = stops[stops.index(radio) + 1 :] + stops[: stops.index(radio)]
            after = next(stop for stop in following if not _is_info(stop))
            assert dialog._rows[name].editor.isAncestorOf(after), name


class TestParameterDialogNebAndKeyboardFocus:
    def test_neb_dialog_default_rows_in_order(self, qapp) -> None:
        dialog = _neb_dialog(num_farms=2)

        assert _table_rows(dialog) == [
            "Basis precision | Cutoff energy",
            "SCF energy tolerance",
            "K-point MP grid | K-point MP spacing",
            "Images",
            "",  # The note on what the image count means.
            "Force tolerance (eV/Å)",
            "Farms",
            "XC functional",
            "Spin polarised",
            "TS search method",
            "Climbing image",
        ]
        assert dialog.num_farms() == 2
        assert dialog._num_farms_spin.accessibleName() == "Farms"
        dialog.close()

    def test_neb_dialog_says_what_the_image_count_means(self, qapp) -> None:
        dialog = _neb_dialog()

        note = next(row.value for row in dialog._workflow_rows if row.after.endswith("path_points"))
        assert "two more" in note.text()
        assert "rounded up" in note.text()
        dialog.close()

    @pytest.mark.parametrize(
        ("name", "label"),
        [
            ("tssearch_max_path_points", "Images"),
            ("tssearch_force_tol", "Force tolerance (eV/Å)"),
            ("tssearch_neb_spring_constant", "Spring constant (eV/Å²)"),
            ("tssearch_neb_tangent_mode", "Tangent"),
            ("tssearch_neb_method", "NEB method"),
            ("tssearch_neb_max_iter", "Max iterations"),
            ("tssearch_neb_normed", "Normed"),
            ("tssearch_neb_climbing", "Climbing image"),
        ],
    )
    def test_neb_keywords_have_plain_labels_on_any_catalog(
        self, name: str, label: str, tmp_path, monkeypatch
    ) -> None:
        from mufinder.castep_io.schema import get_keyword_spec

        starter = get_keyword_spec("param", name)
        assert starter is not None and starter.label == label

        refresh_from_catalog(tmp_path, monkeypatch, cell={}, param={name: catalog_entry("Real")})
        full = get_keyword_spec("param", name)
        assert full is not None and full.label == label

    def test_neb_dialog_units_are_in_the_labels_not_beside_the_editors(self, qapp) -> None:
        dialog = _neb_dialog(
            values={"tssearch_neb_spring_constant": ValueWithUnit(5.0, "eV/ang**2")}
        )

        for name in ("tssearch_force_tol", "tssearch_neb_spring_constant"):
            editor = dialog._rows[name].editor
            assert [label.text() for label in editor.findChildren(QLabel)] == []
        # The value keeps its CASTEP unit, and other keywords still show theirs.
        values = dialog.collect_values()
        assert values["tssearch_force_tol"] == ValueWithUnit(0.05, "eV/ang")
        assert values["tssearch_neb_spring_constant"] == ValueWithUnit(5.0, "eV/ang**2")
        cutoff = dialog._rows["cut_off_energy"].editor
        assert [label.text() for label in cutoff.findChildren(QLabel)] == ["eV"]
        dialog.close()

    def test_keyword_whose_unit_differs_from_its_label_keeps_the_unit_beside_the_editor(
        self, qapp
    ) -> None:
        from mufinder.app.param_widgets import PhysicalParamEditor
        from mufinder.castep_io.gui_metadata import keyword_unit_in_label

        spec = KeywordSpec(
            name="tssearch_force_tol",
            file="param",
            kind="scalar",
            value_type="physical",
            unit="ha/bohr",
            label="Force tolerance (eV/Å)",
        )

        assert keyword_unit_in_label(spec) is False
        editor = PhysicalParamEditor(spec)
        assert [label.text() for label in editor.findChildren(QLabel)] == ["Ha/bohr"]
        editor.deleteLater()

    @pytest.mark.parametrize(
        ("file", "name", "shown", "token"),
        [
            ("param", "cut_off_energy", "eV", "eV"),
            ("param", "geom_force_tol", "eV/Å", "eV/ang"),
            ("param", "geom_disp_tol", "Å", "ang"),
            ("param", "geom_frequency_est", "cm⁻¹", "cm-1"),
            ("cell", "kpoint_mp_spacing", "Å⁻¹", "1/ang"),
        ],
    )
    def test_physical_editor_shows_the_unit_in_ui_form_and_keeps_the_castep_token(
        self, qapp, file, name, shown, token
    ) -> None:
        from mufinder.app.param_widgets import PhysicalParamEditor
        from mufinder.castep_io.schema import get_keyword_spec

        spec = get_keyword_spec(file, name)
        assert spec is not None and spec.unit == token
        editor = PhysicalParamEditor(spec)
        editor.set_value(ValueWithUnit(0.5, token))

        assert [label.text() for label in editor.findChildren(QLabel)] == [shown]
        assert editor.value() == ValueWithUnit(0.5, token)
        editor.deleteLater()

    def test_physical_editor_without_a_unit_takes_a_typed_castep_unit(self, qapp) -> None:
        from mufinder.app.param_widgets import PhysicalParamEditor

        spec = KeywordSpec(name="custom_length", file="param", kind="scalar", value_type="physical")
        editor = PhysicalParamEditor(spec)
        editor.set_value(ValueWithUnit(1.5, "ang"))

        assert editor._unit_edit is not None and editor._unit_edit.text() == "ang"
        assert editor.value() == ValueWithUnit(1.5, "ang")
        editor.deleteLater()

    def test_neb_dialog_keeps_expert_keywords_behind_add_parameter(self, qapp) -> None:
        dialog = _neb_dialog()

        available = {spec.name for spec in dialog._available_advanced_specs()}
        assert set(NEB_EXPERT_KEYWORDS) <= available
        # An untouched dialog writes none of them, so CASTEP's defaults apply.
        assert set(NEB_EXPERT_KEYWORDS).isdisjoint(dialog.collect_values())
        assert set(NEB_EXPERT_KEYWORDS).isdisjoint(dialog._visible_names())
        dialog.close()

    def test_neb_dialog_shows_a_spring_constant_configured_earlier(self, qapp) -> None:
        stored = ValueWithUnit(3.5, "eV/ang**2")
        dialog = _neb_dialog(values={"tssearch_neb_spring_constant": stored})

        assert "tssearch_neb_spring_constant" in dialog._visible_names()
        assert dialog.advanced_names() == ("tssearch_neb_spring_constant",)
        assert dialog.collect_values()["tssearch_neb_spring_constant"] == stored
        assert _table_rows(dialog).index("Spring constant (eV/Å²)") > _table_rows(dialog).index(
            "Farms"
        )
        dialog.close()

    def test_neb_dialog_locks_the_workflow_rows(self, qapp) -> None:
        dialog = _neb_dialog(
            values={"tssearch_method": "LSTQST"},
        )

        for name in NEB_LOCKED_VALUES:
            assert dialog._rows[name].locked is True
            assert dialog._rows[name].editor is None
        assert dialog._rows["tssearch_method"].member.findChild(QLabel).text() == "NEB"
        assert dialog._rows["tssearch_neb_climbing"].member.findChild(QLabel).text() == "TRUE"
        assert dialog._task == "TRANSITIONSTATESEARCH"
        dialog.close()

    def test_neb_dialog_task_farm_row_survives_a_row_rebuild(self, qapp) -> None:
        dialog = _neb_dialog(num_farms=3, values={"tssearch_max_path_points": 11})
        spin = dialog._num_farms_spin
        spin.setValue(4)

        dialog.set_advanced_names(["tssearch_neb_max_iter"])

        assert dialog._num_farms_spin is spin
        assert dialog.num_farms() == 4
        assert "Max iterations" in _table_rows(dialog)
        assert _table_rows(dialog).count("Farms") == 1
        assert "11 images over 4 farms" in dialog._farm_hint.text()
        dialog.close()

    def test_neb_dialog_farm_hint_lists_each_farm_at_a_small_count(self, qapp) -> None:
        dialog = _neb_dialog(num_farms=4, values={"tssearch_max_path_points": 11})

        assert dialog._farm_hint.text() == (
            "Estimated split for 11 images over 4 farms → 3/3/3/2 per farm (92% balance). "
            "Needs at least 4 MPI ranks, ideally a multiple of 4."
        )
        dialog.close()

    def test_neb_dialog_farm_hint_counts_the_farms_at_a_large_count(self, qapp) -> None:
        dialog = _neb_dialog(num_farms=999, values={"tssearch_max_path_points": 11})

        assert dialog._farm_hint.text() == (
            "Estimated split for 11 images over 999 farms → 11 farms with 1 image, 988 with none (1% balance). "
            "Needs at least 999 MPI ranks, ideally a multiple of 999. "
            "988 farms may have no images."
        )
        dialog._num_farms_spin.setValue(10)
        assert dialog._farm_hint.text().startswith(
            "Estimated split for 11 images over 10 farms → 1 farm with 2 images, 9 with 1 image (55% balance)."
        )
        dialog.set_values({"tssearch_max_path_points": 41})
        dialog._num_farms_spin.setValue(20)
        assert dialog._farm_hint.text().startswith(
            "Estimated split for 41 images over 20 farms → 1 farm with 3 images, 19 with 2 images (68% balance)."
        )
        dialog._num_farms_spin.setValue(41)
        assert dialog._farm_hint.text().startswith(
            "Estimated split for 41 images over 41 farms → 1 image per farm"
        )
        dialog.close()

    def test_neb_dialog_farm_hint_counts_the_farms_when_a_farm_takes_many_images(
        self, qapp
    ) -> None:
        dialog = _neb_dialog(num_farms=8, values={"tssearch_max_path_points": 7991})
        assert dialog._farm_hint.text().startswith(
            "Estimated split for 7991 images over 8 farms → 999/999/999/999/999/999/999/998 per farm"
        )

        dialog.set_values({"tssearch_max_path_points": 8001})

        assert dialog._farm_hint.text().startswith(
            "Estimated split for 8001 images over 8 farms → 1 farm with 1001 images, 7 with 1000 images (100% balance)."
        )
        dialog.close()

    def test_neb_dialog_farm_hint_counts_one_image_in_the_singular(self, qapp) -> None:
        dialog = _neb_dialog(num_farms=2, values={"tssearch_max_path_points": 1})

        assert dialog._farm_hint.text().startswith(
            "Estimated split for 1 image over 2 farms → 1/0 per farm"
        )
        dialog.close()

    @pytest.mark.parametrize(
        ("farms", "images"),
        [(4, 11), (8, 7991), (8, 100_000_001), (12, 11), (999, 11), (999, 9999)],
    )
    def test_neb_dialog_farm_hint_stays_within_the_table(self, qapp, farms, images) -> None:
        dialog = _neb_dialog(num_farms=farms, values={"tssearch_max_path_points": images})
        dialog.show()
        qapp.processEvents()

        viewport = dialog._scroll_area.viewport()
        hint = dialog._farm_hint
        hint_right = hint.mapTo(viewport, hint.rect().topRight()).x()
        assert hint_right < viewport.width()
        assert dialog._scroll_area.horizontalScrollBar().maximum() == 0
        longest_word = max(hint.text().split(), key=hint.fontMetrics().horizontalAdvance)
        assert hint.fontMetrics().horizontalAdvance(longest_word) <= hint.contentsRect().width()
        # A changed row shows its Reset beside the value.
        editor = dialog._rows["tssearch_force_tol"].editor
        value = editor.value()
        editor.set_value(
            ValueWithUnit(value.value * 2, value.unit)
            if isinstance(value, ValueWithUnit)
            else value * 2
        )
        qapp.processEvents()
        reset = dialog._reset_buttons["tssearch_force_tol"]
        info = _info_button(dialog, "tssearch_force_tol")
        for button in (reset, info):
            assert button.isVisible()
            assert button.mapTo(viewport, button.rect().topRight()).x() < viewport.width()
        dialog.close()

    def test_neb_dialog_search_filters_the_rows_without_a_keyword(self, qapp) -> None:
        dialog = _neb_dialog()
        dialog.show()
        farms_row, note_row = dialog._workflow_rows[1], dialog._workflow_rows[0]

        dialog._search_input.setText("farm")
        assert farms_row.value.isVisible() is True
        assert note_row.value.isVisible() is False
        assert dialog._rows["tssearch_force_tol"].cells[0].isVisible() is False

        dialog._search_input.setText("force")
        assert farms_row.value.isVisible() is False
        assert dialog._rows["tssearch_force_tol"].cells[0].isVisible() is True

        # The note follows the Images row it explains.
        dialog._search_input.setText("images")
        assert note_row.value.isVisible() is True
        assert dialog._rows["tssearch_max_path_points"].cells[0].isVisible() is True

        dialog._search_input.clear()
        assert farms_row.value.isVisible() is True
        assert note_row.value.isVisible() is True
        dialog.close()

    def test_tab_reaches_every_row_in_view_without_stopping_on_the_scroll_area(
        self,
        fresh_focus_tracker,
    ) -> None:
        dialog = _tall_parameter_dialog(read_only=False)
        area = dialog._scroll_area
        viewport = area.viewport()
        dialog._search_input.setFocus()
        area.verticalScrollBar().setValue(area.verticalScrollBar().maximum())

        stops_in_area = 0
        furthest = 0
        for _ in range(80):
            QTest.keyClick(dialog.windowHandle(), Qt.Key.Key_Tab)
            QApplication.processEvents()
            focused = QApplication.focusWidget()
            assert focused is not area
            if focused is dialog._search_input:
                break
            if area.isAncestorOf(focused):
                stops_in_area += 1
                furthest = max(furthest, area.verticalScrollBar().value())
                top_left = focused.mapTo(viewport, QPoint(0, 0))
                assert viewport.rect().contains(focused.rect().translated(top_left)), focused

        assert focused is dialog._search_input
        assert stops_in_area >= 20
        assert furthest == area.verticalScrollBar().maximum()
        dialog.close()

    def test_read_only_dialog_keeps_the_stop_its_disabled_rows_need_and_covers_no_label(
        self,
        fresh_focus_tracker,
    ) -> None:
        dialog = _tall_parameter_dialog(read_only=True)
        area = dialog._scroll_area
        dialog._search_input.setFocus()
        pixels_before = area.viewport().grab().toImage()

        QTest.keyClick(dialog.windowHandle(), Qt.Key.Key_Tab)
        QApplication.processEvents()

        assert area.hasFocus()
        assert area.viewport().grab().toImage() == pixels_before
        QTest.keyClick(area, Qt.Key.Key_PageDown)
        assert area.verticalScrollBar().value() > 0
        dialog.close()

    def test_tab_follows_the_screen_after_a_parameter_is_added(self, qapp) -> None:
        dialog = _tall_parameter_dialog(read_only=False)

        dialog.set_advanced_names({"basis_precision"})

        assert "basis_precision" in dialog._displayed_names()
        _assert_tab_follows_the_screen(dialog)
        dialog.close()

    def test_tab_follows_the_screen_after_a_parameter_is_removed(self, qapp) -> None:
        dialog = _tall_parameter_dialog(read_only=False)
        dialog.set_advanced_names({"basis_precision"})

        dialog.set_advanced_names(())

        assert "basis_precision" not in dialog._rows
        _assert_tab_follows_the_screen(dialog)
        dialog.close()

    def test_tab_follows_the_screen_after_the_search_filters_the_rows(self, qapp) -> None:
        dialog = _tall_parameter_dialog(read_only=False)
        dialog._search_input.setFocus()

        QTest.keyClicks(dialog._search_input, "copy_1")
        QApplication.processEvents()

        shown = dialog._displayed_names()
        assert 1 < len(shown) < len(dialog._rows)
        _assert_tab_follows_the_screen(dialog)
        dialog.close()

    def test_tab_follows_the_screen_after_the_search_is_cleared(self, qapp) -> None:
        dialog = _tall_parameter_dialog(read_only=False)
        dialog._search_input.setFocus()
        QTest.keyClicks(dialog._search_input, "copy_1")
        QApplication.processEvents()

        dialog._search_input.clear()
        QApplication.processEvents()

        assert dialog._displayed_names() == list(dialog._rows)
        _assert_tab_follows_the_screen(dialog)
        dialog.close()

    def test_tab_follows_the_screen_after_a_parameter_is_added_and_removed_while_open(
        self, qapp
    ) -> None:
        dialog = _tall_parameter_dialog(read_only=False)
        dialog.set_advanced_names({"basis_precision"})
        _assert_tab_follows_the_screen(dialog)

        dialog.set_advanced_names(())

        assert "basis_precision" not in dialog._rows
        _assert_tab_follows_the_screen(dialog)
        dialog.close()

    def test_tab_from_a_newly_chosen_exclusive_option_reaches_its_value_after_a_restore(
        self, qapp
    ) -> None:
        dialog = ParameterDialog(
            specs=_dialog_specs(),
            workflow_stage="convergence_kpoint",
            advanced_names=["basis_precision", "cut_off_energy"],
        )
        dialog.show()
        dialog.activateWindow()
        assert QTest.qWaitForWindowActive(dialog)
        chosen = dialog._rows["basis_precision"].radio
        other = dialog._rows["cut_off_energy"].radio
        chosen.setFocus()
        # Qt takes Tab focus from the option that is not chosen while its partner has focus.
        assert not other.focusPolicy() & Qt.FocusPolicy.TabFocus
        dialog.showMinimized()
        QApplication.processEvents()
        dialog.showNormal()
        dialog.activateWindow()
        assert QTest.qWaitForWindowActive(dialog)
        chosen.setFocus()

        assert press_key(Qt.Key.Key_Down) is other
        focused = _tab_past_info()

        assert dialog._rows["cut_off_energy"].editor.isAncestorOf(focused)
        dialog.close()

    @pytest.mark.parametrize("backward", [False, True], ids=["tab", "shift_tab"])
    @pytest.mark.parametrize(("kind", "chosen"), _EITHER_OR_OPENINGS)
    def test_tab_stops_on_the_chosen_option_of_each_pair_from_the_moment_the_dialog_opens(
        self, qapp, kind: str, chosen: str, backward: bool
    ) -> None:
        dialog = _either_or_dialog(kind, chosen)
        assert dialog._rows[chosen].radio.isChecked()

        open_and_take_focus(dialog)

        _assert_tab_stops_on_the_chosen_options(dialog, backward=backward)
        dialog.close()

    @pytest.mark.parametrize("while_open", [False, True], ids=["before_opening", "while_open"])
    @pytest.mark.parametrize(("kind", "chosen"), _EITHER_OR_OPENINGS)
    def test_tab_stops_on_the_chosen_option_after_new_values_change_the_choice(
        self, qapp, kind: str, chosen: str, while_open: bool
    ) -> None:
        group = next(
            group
            for group in (
                ("basis_precision", "cut_off_energy"),
                ("kpoint_mp_grid", "kpoint_mp_spacing"),
            )
            if chosen in group
        )
        first = next(name for name in group if name != chosen)
        dialog = _either_or_dialog(kind, first)
        if while_open:
            open_and_take_focus(dialog)

        dialog.set_values(dict(_EITHER_OR_VALUES), preferred_exclusive=chosen)
        if not while_open:
            open_and_take_focus(dialog)

        assert dialog._rows[chosen].radio.isChecked()
        _assert_tab_stops_on_the_chosen_options(dialog)
        dialog.close()

    @pytest.mark.parametrize("kind", ["parameter", "energy_barriers", "quantum_corrections"])
    def test_tab_stops_on_an_option_chosen_without_the_keyboard(self, qapp, kind: str) -> None:
        dialog = _either_or_dialog(kind, "basis_precision")
        open_and_take_focus(dialog)

        dialog._rows["cut_off_energy"].radio.click()

        assert dialog._rows["cut_off_energy"].radio.isChecked()
        assert dialog._rows["cut_off_energy"].radio is not QApplication.focusWidget()
        _assert_tab_stops_on_the_chosen_options(dialog)
        dialog.close()

    def test_a_search_matching_one_option_shows_the_whole_pair_and_tab_keeps_the_choice(
        self, qapp
    ) -> None:
        dialog = _either_or_dialog("parameter", "basis_precision")
        open_and_take_focus(dialog)
        dialog._search_input.setFocus()

        QTest.keyClicks(dialog._search_input, "cut_off")
        QApplication.processEvents()

        # The pair is one row, shown while either option matches.
        assert dialog._rows["basis_precision"].radio.isVisible()
        assert dialog._rows["cut_off_energy"].radio.isVisible()
        _assert_tab_stops_on_the_chosen_options(dialog)
        dialog.close()

    def test_tab_reaches_the_enabled_option_when_the_chosen_one_cannot_be_changed(
        self, qapp
    ) -> None:
        dialog = ParameterDialog(
            specs=_dialog_specs(),
            workflow_stage="convergence_kpoint",
            values={"basis_precision": "FINE", "cut_off_energy": ValueWithUnit(500.0, "eV")},
            preferred_exclusive="basis_precision",
            advanced_names=["basis_precision", "cut_off_energy"],
            editable_names={"cut_off_energy"},
        )
        open_and_take_focus(dialog)
        chosen = dialog._rows["basis_precision"].radio
        enabled = dialog._rows["cut_off_energy"].radio
        assert chosen.isChecked() and not chosen.isEnabled()

        assert enabled in _tab_round()
        dialog.close()

    def test_tab_stops_on_the_chosen_option_after_values_load_while_the_dialog_is_disabled(
        self,
        qapp,
    ) -> None:
        dialog = _either_or_dialog("parameter", "basis_precision")
        open_and_take_focus(dialog)

        dialog.setEnabled(False)
        dialog.set_values(dict(_EITHER_OR_VALUES), preferred_exclusive="cut_off_energy")
        dialog.setEnabled(True)
        dialog._search_input.setFocus()

        _assert_tab_stops_on_the_chosen_options(dialog)
        dialog.close()

    @pytest.mark.parametrize("kind", ["parameter", "energy_barriers", "quantum_corrections"])
    def test_arrow_keys_still_move_the_choice_and_tab_follows_it(self, qapp, kind: str) -> None:
        dialog = _either_or_dialog(kind, "cut_off_energy")
        open_and_take_focus(dialog)
        chosen = dialog._rows["cut_off_energy"].radio
        other = dialog._rows["basis_precision"].radio
        start = QApplication.focusWidget()
        while QApplication.focusWidget() is not chosen:
            assert press_key(Qt.Key.Key_Tab) is not start

        assert press_key(Qt.Key.Key_Up) is other
        assert other.isChecked()
        assert dialog._rows["basis_precision"].editor.isAncestorOf(_tab_past_info())
        _assert_tab_stops_on_the_chosen_options(dialog)
        dialog.close()

    @pytest.mark.parametrize(
        ("options", "opening"),
        [
            ({}, "task"),
            ({"intro_text": "Cutoff convergence rows."}, "task"),
            ({"read_only": True}, "search"),
        ],
    )
    def test_parameter_dialog_opens_on_the_task_or_the_search_box_with_nothing_selected(
        self, qapp, options: dict[str, object], opening: str
    ) -> None:
        dialog = ParameterDialog(
            specs=_dialog_specs(), workflow_stage="convergence_kpoint", **options
        )
        task_choice = dialog._task_editor.findChild(QComboBox)

        focused = open_and_take_focus(dialog)

        assert focused is (task_choice if opening == "task" else dialog._search_input)
        assert selected_text(focused) == ""
        dialog.close()

    def test_neb_dialog_opens_on_the_search_box_beside_its_locked_task_in_words(self, qapp) -> None:
        dialog = _neb_dialog()

        focused = open_and_take_focus(dialog)

        # The task cannot change, so it reads as words and takes no focus.
        assert dialog._task_display.text() == "Transition-state search"
        assert focused is dialog._search_input
        assert selected_text(focused) == ""
        dialog.close()

    @pytest.mark.parametrize("added", [("basis_precision",), ("basis_precision", "cut_off_energy")])
    def test_removing_a_parameter_with_the_keyboard_returns_focus_to_the_task(
        self, qapp, added: tuple[str, ...]
    ) -> None:
        dialog = ParameterDialog(
            specs=_dialog_specs(), workflow_stage="convergence_kpoint", advanced_names=added
        )
        task_choice = dialog._task_editor.findChild(QComboBox)
        buttons = dialog.findChild(QDialogButtonBox)
        open_and_take_focus(dialog)
        assert dialog._add_advanced_button.isEnabled() is (len(added) == 1)
        _remove_button(dialog, added[-1]).setFocus()

        focused = press_key(Qt.Key.Key_Space)

        assert added[-1] not in dialog._rows
        assert focused is task_choice
        assert not buttons.isAncestorOf(focused)
        press_key(Qt.Key.Key_Space)
        task_choice.hidePopup()
        assert dialog.isVisible()
        assert dialog.result() != QDialog.DialogCode.Accepted
        dialog.close()

    def test_a_rebuild_while_the_dialog_is_inactive_returns_its_focus_to_the_task(
        self, qapp
    ) -> None:
        added = ("basis_precision", "cut_off_energy")
        dialog = ParameterDialog(
            specs=_dialog_specs(), workflow_stage="convergence_kpoint", advanced_names=added
        )
        task_choice = dialog._task_editor.findChild(QComboBox)
        open_and_take_focus(dialog)
        _remove_button(dialog, "cut_off_energy").setFocus()
        other = QWidget()
        open_and_take_focus(other)

        dialog.set_advanced_names(added[:1])
        other.close()
        focused = open_and_take_focus(dialog)

        assert "cut_off_energy" not in dialog._rows
        assert focused is task_choice
        dialog.close()


def _kpoint_exclusive_specs() -> list[KeywordSpec]:
    return [
        *_dialog_specs(),
        KeywordSpec(
            name="kpoint_mp_grid",
            file="cell",
            kind="scalar",
            value_type="int_triplet",
            widget_hint="int_triplet",
            category="kpoints",
            label="K-point MP grid",
            basic_workflows=("convergence_kpoint",),
            exclusive_group="kpoints",
            mutually_exclusive_with=("kpoint_mp_spacing",),
            default_value=(4, 4, 4),
        ),
        KeywordSpec(
            name="kpoint_mp_spacing",
            file="cell",
            kind="scalar",
            value_type="positive_float_with_optional_unit",
            widget_hint="unit_float",
            category="kpoints",
            label="K-point MP spacing",
            basic_workflows=("convergence_kpoint",),
            exclusive_group="kpoints",
            mutually_exclusive_with=("kpoint_mp_grid", "kpoints_list"),
            default_value=0.05,
        ),
        KeywordSpec(
            name="kpoints_list",
            file="cell",
            kind="block",
            value_type="block",
            widget_hint="block",
            category="kpoints",
            label="K-points list",
            advanced_workflows=("convergence_kpoint",),
            exclusive_group="kpoints",
            mutually_exclusive_with=("kpoint_mp_grid", "kpoint_mp_spacing"),
        ),
    ]


def _click_reset_button(dialog: ParameterDialog, label: str) -> None:

    # An either-or pair has one Reset, named after both its options.
    (button,) = [
        button
        for button in dialog.findChildren(QPushButton)
        if button.text() == "Reset"
        and label in button.accessibleName().removeprefix("Reset ").split(" or ")
    ]
    button.click()


def _add_offered_advanced_parameters(
    dialog: ParameterDialog, monkeypatch: pytest.MonkeyPatch, names: tuple[str, ...]
) -> None:
    """Click the real ``+ Add parameter`` button and verify ``names`` were offered."""

    picker = param_dialog_module._AdvancedSelectionDialog
    offered: list[set[str]] = []

    def _exec(self) -> int:
        offered.append(
            {
                str(item.data(0, Qt.ItemDataRole.UserRole))
                for item in self._parameter_items()
                if item.data(0, Qt.ItemDataRole.UserRole) is not None
            }
        )
        return int(QDialog.DialogCode.Accepted)

    monkeypatch.setattr(picker, "exec", _exec)
    monkeypatch.setattr(picker, "selected_names", lambda self: names)
    dialog._add_advanced_button.click()
    assert len(offered) == 1
    assert set(names) <= offered[0]


class TestParameterDialogIntroWrappingAndUnseededExclusive:
    def test_the_intro_line_shows_row_names_exactly_as_typed(self, qapp) -> None:
        intro = "Included rows: Si<i>O</i> & <b>x</b>\nA note on the next line."
        dialog = ParameterDialog(
            specs=_dialog_specs(), workflow_stage="convergence_kpoint", intro_text=intro
        )

        shown = dialog_intro(dialog)

        assert shown.text == intro
        assert shown.accessible_name == intro
        label = dialog.findChild(QLabel, "parameterDialogIntro")
        assert label.textFormat() == Qt.TextFormat.PlainText
        dialog.close()

    def test_a_long_row_name_does_not_widen_the_dialog(self, qapp) -> None:
        plain = ParameterDialog(
            specs=_dialog_specs(),
            workflow_stage="convergence_kpoint",
            intro_text="Included rows: a",
        )
        long_name = ParameterDialog(
            specs=_dialog_specs(),
            workflow_stage="convergence_kpoint",
            intro_text="Included rows: " + "relaxation_of_the_muon_site_" * 20,
        )

        assert long_name.minimumSizeHint().width() == plain.minimumSizeHint().width()
        assert long_name.sizeHint().width() == plain.sizeHint().width()
        plain.close()
        long_name.close()

    def test_a_long_row_name_wraps_inside_the_dialog_rather_than_being_cut(self, qapp) -> None:
        intro = "Included rows: " + "relaxation_of_the_muon_site_" * 20
        dialog = ParameterDialog(
            specs=_dialog_specs(), workflow_stage="convergence_kpoint", intro_text=intro
        )
        label = dialog.findChild(QLabel, "parameterDialogIntro")

        assert label.heightForWidth(300) > 4 * label.fontMetrics().height()
        assert dialog_intro(dialog).accessible_name == intro
        dialog.close()

    def test_the_intro_line_wraps_between_names_before_inside_one(self, qapp) -> None:
        name = "relax_{}_variable_cell_with_a_tight_force_tolerance"
        intro = "Included rows: " + ", ".join(name.format(n) for n in ("02", "03", "04"))
        dialog = ParameterDialog(
            specs=_dialog_specs(), workflow_stage="convergence_kpoint", intro_text=intro
        )
        dialog.resize(900, 700)
        dialog.show()
        QApplication.processEvents()
        label = dialog.findChild(QLabel, "parameterDialogIntro")
        # A line about two thirds of the intro wide, whatever the font: too narrow
        # for all three names, wide enough for any one of them.
        advance = label.fontMetrics().horizontalAdvance
        dialog.resize(dialog.width() - label.width() + advance(intro) * 2 // 3, 700)
        QApplication.processEvents()

        assert advance(intro) > label.width() > advance(name.format("02") + ", ")
        assert ZERO_WIDTH_SPACE not in label.text()
        # The baseline spacing can be smaller than the font height.
        assert label.height() >= label.heightForWidth(label.width()) > label.fontMetrics().height()
        dialog.close()

    def test_a_cut_short_intro_line_gives_every_name_in_its_tooltip(self, qapp) -> None:
        shown = "Included rows: a, b, c and 2 more\nA note."
        every = "Included rows: a, b, c, d, e\nA note."
        dialog = ParameterDialog(
            specs=_dialog_specs(),
            workflow_stage="convergence_kpoint",
            intro_text=shown,
            intro_full_text=every,
        )

        assert dialog_intro(dialog) == DialogIntro(shown, every, every)
        dialog.close()

    def test_the_intro_tooltip_wraps_and_shows_names_as_typed(self, qapp) -> None:
        every = "Included rows: " + ", ".join(f"x<{n}>&y" for n in range(30))
        dialog = ParameterDialog(
            specs=_dialog_specs(),
            workflow_stage="convergence_kpoint",
            intro_text="Included rows: x<0>&y, x<1>&y, x<2>&y and 27 more",
            intro_full_text=every,
        )
        label = dialog.findChild(QLabel, "parameterDialogIntro")

        # Rich text, which a tooltip word-wraps, with each name escaped.
        assert label.toolTip().startswith("<p")
        assert dialog_intro(dialog).tooltip == every
        dialog.close()

    def test_the_intro_tooltip_keeps_each_names_spacing(self, qapp) -> None:
        every = "Included rows: site  A, site A, site   A, site B\nA note."
        dialog = ParameterDialog(
            specs=_dialog_specs(),
            workflow_stage="convergence_kpoint",
            intro_text="Included rows: site  A, site A, site   A and 1 more\nA note.",
            intro_full_text=every,
        )

        assert dialog_intro(dialog).tooltip == every
        dialog.close()

    def test_a_name_too_long_for_the_line_wraps_in_the_intro_tooltip_too(self, qapp) -> None:
        long_name = "relaxation_of_the_muon_site_" * 20
        every = f"Included rows: a, b, c, {long_name}"
        dialog = ParameterDialog(
            specs=_dialog_specs(),
            workflow_stage="convergence_kpoint",
            intro_text="Included rows: a, b, c and 1 more",
            intro_full_text=every,
        )
        dialog.resize(500, 700)
        dialog.show()
        QApplication.processEvents()
        tooltip = dialog.findChild(QLabel, "parameterDialogIntro").toolTip()

        assert ZERO_WIDTH_SPACE.join("relax") in tooltip
        assert f"a,{ZERO_WIDTH_SPACE}" not in tooltip
        assert dialog_intro(dialog).tooltip == every
        dialog.close()

    def test_a_bigger_font_rewraps_a_long_name_without_a_resize(self, qapp) -> None:
        intro = "Included rows: relaxation_of_the_muon_site_with_a_long_name"
        dialog = ParameterDialog(
            specs=_dialog_specs(), workflow_stage="convergence_kpoint", intro_text=intro
        )
        label = dialog.findChild(QLabel, "parameterDialogIntro")
        name = intro.split(" ")[-1]
        dialog.resize(label.fontMetrics().horizontalAdvance(name) + 200, 700)
        dialog.show()
        QApplication.processEvents()
        assert ZERO_WIDTH_SPACE not in label.text()
        size = dialog.size()

        font = label.font()
        if font.pixelSize() > 0:
            font.setPixelSize(font.pixelSize() * 3)
        else:
            font.setPointSizeF(font.pointSizeF() * 3)
        label.setFont(font)
        QApplication.processEvents()

        assert dialog.size() == size
        assert ZERO_WIDTH_SPACE in label.text()
        assert label.text().replace(ZERO_WIDTH_SPACE, "") == intro
        dialog.close()

    def test_a_long_row_name_wraps_between_characters_never_inside_one(self, qapp) -> None:
        # A decomposed accent, an emoji sequence and a flag each draw as one character.
        intro = "Included rows: " + "site_é_\U0001f469‍\U0001f52c_\U0001f1ec\U0001f1e7_" * 30
        dialog = ParameterDialog(
            specs=_dialog_specs(), workflow_stage="convergence_kpoint", intro_text=intro
        )
        dialog.resize(400, 700)
        dialog.show()
        QApplication.processEvents()
        shown = dialog.findChild(QLabel, "parameterDialogIntro").text()

        assert ZERO_WIDTH_SPACE in shown
        assert shown.replace(ZERO_WIDTH_SPACE, "") == intro
        for piece in shown.split(ZERO_WIDTH_SPACE)[1:]:
            assert not unicodedata.combining(piece[0]), piece
            assert piece[0] not in "‍\U0001f52c\U0001f1e7", piece
        dialog.close()

    def test_a_smaller_font_takes_the_break_points_out_of_a_name_that_now_fits(self, qapp) -> None:
        name = "relaxation_of_the_muon_site_with_a_long_name"
        intro = f"Included rows: {name}"
        dialog = ParameterDialog(
            specs=_dialog_specs(), workflow_stage="convergence_kpoint", intro_text=intro
        )
        label = dialog.findChild(QLabel, "parameterDialogIntro")
        font = label.font()
        if font.pixelSize() > 0:
            font.setPixelSize(font.pixelSize() * 3)
        else:
            font.setPointSizeF(font.pointSizeF() * 3)
        label.setFont(font)
        dialog.show()
        QApplication.processEvents()
        dialog.resize(
            dialog.width() - label.width() + label.fontMetrics().horizontalAdvance(name) // 2, 700
        )
        QApplication.processEvents()
        assert ZERO_WIDTH_SPACE in label.text()

        label.setFont(QApplication.font())
        QApplication.processEvents()

        assert ZERO_WIDTH_SPACE not in label.text()
        assert dialog.minimumHeight() == dialog.layout().totalMinimumHeightForWidth(dialog.width())
        dialog.close()

    def test_a_name_joined_by_no_break_spaces_is_broken_as_one_word(self, qapp) -> None:
        part = "relaxation_of_the_muon_site"
        intro = "Included rows: " + " ".join([part] * 12)
        dialog = ParameterDialog(
            specs=_dialog_specs(), workflow_stage="convergence_kpoint", intro_text=intro
        )
        dialog.resize(500, 700)
        dialog.show()
        QApplication.processEvents()
        shown = dialog.findChild(QLabel, "parameterDialogIntro").text()

        assert ZERO_WIDTH_SPACE.join("relax") in shown
        assert shown.replace(ZERO_WIDTH_SPACE, "") == intro
        dialog.close()

    def test_a_dialog_with_no_wrapped_line_keeps_the_layouts_minimum_height(
        self, qapp, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            param_dialog_module, "keyword_catalog_status", lambda: SimpleNamespace(is_starter=False)
        )
        messages: list[str] = []
        previous = qInstallMessageHandler(lambda _kind, _context, text: messages.append(text))
        try:
            dialog = ParameterDialog(specs=_dialog_specs(), workflow_stage="convergence_kpoint")
            dialog.show()
            dialog.resize(dialog.width(), 1)
            QApplication.processEvents()
        finally:
            qInstallMessageHandler(previous)

        # Qt refuses a negative minimum, with a warning, rather than set it.
        assert not [text for text in messages if "Negative sizes" in text]
        assert not dialog.layout().hasHeightForWidth()
        assert dialog.minimumHeight() == dialog.layout().totalMinimumSize().height() > 0
        assert dialog.height() == dialog.minimumHeight()
        dialog.close()

    def test_the_intro_line_measures_a_pasted_tab_as_it_draws_it(self, qapp) -> None:
        intro = "Included rows: " + ", ".join("'relax_A\tcell_fixed\tstage_3'" for _ in range(3))
        dialog = ParameterDialog(
            specs=_dialog_specs(), workflow_stage="convergence_kpoint", intro_text=intro
        )
        label = dialog.findChild(QLabel, "parameterDialogIntro")
        drawn = QLabel(intro)
        drawn.setTextFormat(Qt.TextFormat.PlainText)
        drawn.setWordWrap(True)
        drawn.setFont(label.font())

        for width in (300, 600, 900):
            assert label.heightForWidth(width) == drawn.heightForWidth(width), width
        dialog.close()

    @pytest.mark.parametrize(
        ("read_only", "advanced"),
        [(False, ()), (True, ()), (False, ("max_scf_cycles",))],
        ids=["editable", "read-only", "with-added-parameter"],
    )
    def test_neb_dialog_keeps_row_controls_on_show_at_the_least_width(
        self, qapp, read_only: bool, advanced: tuple[str, ...]
    ) -> None:
        dialog = _neb_dialog(read_only=read_only, advanced_names=advanced)
        try:
            assert hidden_row_controls_at_least_width(dialog) == []
        finally:
            dialog.close()

    def test_neb_dialog_restores_minimum_width_after_clearing_search(self, qapp) -> None:
        from PySide6.QtWidgets import QLineEdit
        from tests.support.qt import find_control

        dialog = _neb_dialog()
        try:
            dialog.show()
            QApplication.processEvents()
            unfiltered_minimum = dialog.minimumWidth()
            search = find_control(dialog, "Search", QLineEdit)

            search.setFocus()
            QTest.keyClicks(search, "basis precision")
            QApplication.processEvents()
            dialog.resize(1, dialog.height())
            QApplication.processEvents()
            assert dialog.width() < unfiltered_minimum

            search.clear()
            QApplication.processEvents()

            assert dialog.minimumWidth() == unfiltered_minimum
            assert dialog.width() >= unfiltered_minimum
            assert dialog._scroll_area.horizontalScrollBar().maximum() == 0
            assert hidden_row_controls_at_least_width(dialog) == []
        finally:
            dialog.close()

    def test_parameter_dialog_minimum_width_stays_within_a_narrow_screen(
        self, qapp, monkeypatch
    ) -> None:
        from PySide6.QtCore import QRect
        from mufinder.app import screen_utils as screen_utils_module

        monkeypatch.setattr(
            screen_utils_module, "_available_geometry", lambda _w: QRect(0, 0, 1440, 900)
        )
        unclamped = _neb_dialog()
        try:
            unclamped.show()
            QApplication.processEvents()
            unclamped_width = unclamped.minimumWidth()
        finally:
            unclamped.close()
        narrow_width = max(250, unclamped_width - 80)
        assert unclamped_width > narrow_width

        monkeypatch.setattr(
            screen_utils_module, "_available_geometry", lambda _w: QRect(0, 0, narrow_width, 600)
        )
        dialog = _neb_dialog()
        try:
            dialog.show()
            QApplication.processEvents()

            assert dialog.minimumSizeHint().width() <= narrow_width
            assert dialog.minimumWidth() <= narrow_width
            assert dialog.minimumWidth() < unclamped_width
            assert dialog.width() <= narrow_width
            assert dialog.frameGeometry().width() <= narrow_width
        finally:
            dialog.close()

    def test_wrapped_label_refits_on_show_after_hidden_font_and_text_changes(self, qapp) -> None:
        name = "relaxation_of_the_muon_site_with_a_long_name"
        dialog = ParameterDialog(
            specs=_dialog_specs(),
            workflow_stage="convergence_kpoint",
            intro_text=f"Included rows: {name}",
        )
        try:
            label = dialog.findChild(QLabel, "parameterDialogIntro")
            assert label is not None
            font = label.font()
            if font.pixelSize() > 0:
                font.setPixelSize(font.pixelSize() * 3)
            else:
                font.setPointSizeF(font.pointSizeF() * 3)
            label.setFont(font)
            # While hidden, the label must not break text against Qt's un-laid-out width.
            assert ZERO_WIDTH_SPACE not in label.text()

            dialog.resize(450, 700)
            dialog.show()
            QApplication.processEvents()
            assert ZERO_WIDTH_SPACE in label.text()

            dialog.hide()
            updated = "Included rows: " + "very_long_hidden_update_" * 6
            label.setText(updated)
            assert label.text() == updated

            dialog.show()
            QApplication.processEvents()
            assert ZERO_WIDTH_SPACE in label.text()
            assert label.text().replace(ZERO_WIDTH_SPACE, "") == updated
        finally:
            dialog.close()

    def test_parameter_dialog_seeded_without_exclusive_member_leaves_group_unselected(
        self, qapp
    ) -> None:
        dialog = ParameterDialog(
            specs=_kpoint_exclusive_specs(),
            workflow_stage="convergence_kpoint",
            values={"xc_functional": "PBE"},
        )
        grid_row = dialog._rows["kpoint_mp_grid"]
        spacing_row = dialog._rows["kpoint_mp_spacing"]
        assert grid_row.radio is not None and spacing_row.radio is not None
        assert grid_row.editor is not None and spacing_row.editor is not None

        assert not grid_row.radio.isChecked()
        assert not spacing_row.radio.isChecked()
        assert not grid_row.editor.isEnabled()
        assert not spacing_row.editor.isEnabled()
        collected = dialog.collect_values()
        assert "kpoint_mp_grid" not in collected
        assert "kpoint_mp_spacing" not in collected

        # Selecting a radio enables its editor and collects its value.
        grid_row.radio.setChecked(True)
        assert grid_row.radio.isChecked()
        assert not spacing_row.radio.isChecked()
        assert grid_row.editor.isEnabled()
        assert not spacing_row.editor.isEnabled()
        assert dialog.collect_values()["kpoint_mp_grid"] == (4, 4, 4)
        assert "kpoint_mp_spacing" not in dialog.collect_values()

    def test_parameter_dialog_reset_unseeded_exclusive_group_unchecks_and_records_reset(
        self, qapp, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from mufinder.app import workflow_table_utils

        prompts: list[tuple[str, str, str, str, str]] = []
        answer = False

        def _confirm(
            _parent,
            title: str,
            text: str,
            detail: str = "",
            accept_label: str = "Remove",
            reject_label: str = "Cancel",
            **_kwargs,
        ) -> bool:
            prompts.append((title, text, detail, accept_label, reject_label))
            return answer

        monkeypatch.setattr(workflow_table_utils, "confirm_destructive", _confirm)
        dialog = ParameterDialog(
            specs=_kpoint_exclusive_specs(),
            workflow_stage="convergence_kpoint",
            values={"xc_functional": "PBE"},
        )
        grid_row = dialog._rows["kpoint_mp_grid"]
        spacing_row = dialog._rows["kpoint_mp_spacing"]
        assert grid_row.radio is not None and spacing_row.radio is not None
        assert grid_row.editor is not None and spacing_row.editor is not None

        # Clicking Reset while nothing is selected and not mixed does not prompt.
        _click_reset_button(dialog, "K-point MP grid")
        assert prompts == []

        grid_row.radio.setChecked(True)
        grid_row.editor.set_value((2, 2, 2))
        assert dialog.collect_values()["kpoint_mp_grid"] == (2, 2, 2)

        # Cancelling the confirmation keeps the active choice and its edited value.
        _click_reset_button(dialog, "K-point MP grid")
        assert len(prompts) == 1
        assert prompts[0][0] == "Reset parameter group"
        assert prompts[0][1] == "Reset these parameters to workflow defaults?"
        assert prompts[0][3] == "Reset"
        assert prompts[0][4] == "Keep current values"
        assert grid_row.radio.isChecked()
        assert grid_row.editor.value() == (2, 2, 2)
        assert dialog.collect_values()["kpoint_mp_grid"] == (2, 2, 2)
        assert dialog.reset_names() == frozenset()

        # Confirming the prompt restores defaults, unchecks both radios,
        # disables both editors, omits both keywords, and records the group reset.
        answer = True
        _click_reset_button(dialog, "K-point MP grid")
        assert len(prompts) == 2
        assert grid_row.editor.value() == (4, 4, 4)
        assert not grid_row.radio.isChecked()
        assert not spacing_row.radio.isChecked()
        assert not grid_row.editor.isEnabled()
        assert not spacing_row.editor.isEnabled()
        collected = dialog.collect_values()
        assert "kpoint_mp_grid" not in collected
        assert "kpoint_mp_spacing" not in collected
        assert dialog.reset_names() == frozenset({"kpoint_mp_grid", "kpoint_mp_spacing"})
        assert grid_row.radio.focusPolicy() & Qt.FocusPolicy.TabFocus
        assert spacing_row.radio.focusPolicy() & Qt.FocusPolicy.TabFocus

        # Re-selecting a radio clears the recorded reset for the group.
        spacing_row.radio.setChecked(True)
        assert spacing_row.radio.isChecked()
        assert spacing_row.editor.isEnabled()
        assert not grid_row.editor.isEnabled()
        assert dialog.reset_names() == frozenset()
        assert "kpoint_mp_spacing" in dialog.collect_values()

    def test_parameter_dialog_read_only_unseeded_exclusive_group_keeps_radios_unchecked(
        self, qapp
    ) -> None:
        dialog = ParameterDialog(
            specs=_kpoint_exclusive_specs(),
            workflow_stage="convergence_kpoint",
            values={"xc_functional": "PBE"},
            read_only=True,
        )
        grid_row = dialog._rows["kpoint_mp_grid"]
        spacing_row = dialog._rows["kpoint_mp_spacing"]
        assert grid_row.radio is not None and spacing_row.radio is not None
        assert grid_row.editor is None and spacing_row.editor is None

        assert not grid_row.radio.isChecked()
        assert not spacing_row.radio.isChecked()
        assert not grid_row.radio.isEnabled()
        assert not spacing_row.radio.isEnabled()
        collected = dialog.collect_values()
        assert "kpoint_mp_grid" not in collected
        assert "kpoint_mp_spacing" not in collected

    def test_parameter_dialog_unseeded_standalone_without_values_keeps_first_member_selected(
        self,
        qapp,
    ) -> None:
        dialog = ParameterDialog(
            specs=_kpoint_exclusive_specs(),
            workflow_stage="convergence_kpoint",
        )
        grid_row = dialog._rows["kpoint_mp_grid"]
        spacing_row = dialog._rows["kpoint_mp_spacing"]
        assert grid_row.radio is not None and spacing_row.radio is not None
        assert grid_row.editor is not None and spacing_row.editor is not None

        assert grid_row.radio.isChecked()
        assert not spacing_row.radio.isChecked()
        assert grid_row.editor.isEnabled()
        assert not spacing_row.editor.isEnabled()
        assert dialog.collect_values()["kpoint_mp_grid"] == (4, 4, 4)
        assert "kpoint_mp_spacing" not in dialog.collect_values()

    def test_parameter_dialog_unselected_group_stays_unselected_across_edits_and_rebuilds(
        self,
        qapp,
    ) -> None:
        dialog = ParameterDialog(
            specs=_kpoint_exclusive_specs(),
            workflow_stage="convergence_kpoint",
            values={"xc_functional": "PBE"},
        )
        # Editing an unrelated parameter and triggering a row rebuild must not
        # capture or select either unselected k-point member.
        assert dialog._rows["xc_functional"].editor is not None
        dialog._rows["xc_functional"].editor.set_value("LDA")
        dialog.set_advanced_names({"basis_precision"})

        grid_row = dialog._rows["kpoint_mp_grid"]
        spacing_row = dialog._rows["kpoint_mp_spacing"]
        assert grid_row.radio is not None and spacing_row.radio is not None
        assert grid_row.editor is not None and spacing_row.editor is not None
        assert not grid_row.radio.isChecked()
        assert not spacing_row.radio.isChecked()
        assert not grid_row.editor.isEnabled()
        assert not spacing_row.editor.isEnabled()
        collected = dialog.collect_values()
        assert collected["xc_functional"] == "LDA"
        assert "kpoint_mp_grid" not in collected
        assert "kpoint_mp_spacing" not in collected

    def test_parameter_dialog_adding_exclusive_member_interactively_selects_it(
        self, qapp, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        dialog = ParameterDialog(
            specs=_dialog_specs(),
            workflow_stage="convergence_kpoint",
            values={"xc_functional": "PBE"},
        )

        _add_offered_advanced_parameters(dialog, monkeypatch, ("basis_precision", "cut_off_energy"))

        bp_row = dialog._rows["basis_precision"]
        ce_row = dialog._rows["cut_off_energy"]
        assert bp_row.radio is not None and ce_row.radio is not None
        assert bp_row.radio.isChecked()
        assert not ce_row.radio.isChecked()
        assert dialog.collect_values()["basis_precision"] == "FINE"
        assert "cut_off_energy" not in dialog.collect_values()

    def test_parameter_dialog_adding_advanced_exclusive_alternative_preserves_active_selection(
        self, qapp, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        dialog = ParameterDialog(
            specs=_kpoint_exclusive_specs(),
            workflow_stage="convergence_kpoint",
            values={"xc_functional": "PBE", "kpoint_mp_grid": (3, 3, 3)},
        )
        assert dialog._rows["kpoint_mp_grid"].radio is not None
        assert dialog._rows["kpoint_mp_grid"].radio.isChecked()

        _add_offered_advanced_parameters(dialog, monkeypatch, ("kpoints_list",))

        grid_row = dialog._rows["kpoint_mp_grid"]
        list_row = dialog._rows["kpoints_list"]
        assert grid_row.radio is not None and grid_row.editor is not None
        assert list_row.radio is not None and list_row.editor is not None
        assert grid_row.radio.isChecked()
        assert grid_row.editor.isEnabled()
        assert not list_row.radio.isChecked()
        assert not list_row.editor.isEnabled()
        assert dialog.collect_values()["kpoint_mp_grid"] == (3, 3, 3)
        assert "kpoints_list" not in dialog.collect_values()

    def test_parameter_dialog_preserves_active_selection_when_exclusive_group_shrinks(
        self, qapp, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from tests.support.qt import find_control

        dialog = ParameterDialog(
            specs=_kpoint_exclusive_specs(),
            workflow_stage="convergence_kpoint",
            values={"xc_functional": "PBE"},
        )

        _add_offered_advanced_parameters(dialog, monkeypatch, ("kpoints_list",))

        # The newly added kpoints_list becomes selected in the 3-member group.
        assert dialog._rows["kpoints_list"].radio is not None
        assert dialog._rows["kpoints_list"].radio.isChecked()

        # Switching to kpoint_mp_grid, editing it, then removing kpoints_list must
        # preserve kpoint_mp_grid and its edited value in the 2-member group.
        grid_row = dialog._rows["kpoint_mp_grid"]
        assert grid_row.radio is not None and grid_row.editor is not None
        grid_row.radio.setChecked(True)
        grid_row.editor.set_value((2, 3, 4))

        remove_button = find_control(dialog, "Remove K-points list", QAbstractButton)
        remove_button.click()

        assert "kpoints_list" not in dialog._rows
        new_grid_row = dialog._rows["kpoint_mp_grid"]
        new_spacing_row = dialog._rows["kpoint_mp_spacing"]
        assert new_grid_row.radio is not None and new_grid_row.editor is not None
        assert new_spacing_row.radio is not None and new_spacing_row.editor is not None
        assert new_grid_row.radio.isChecked()
        assert new_grid_row.editor.isEnabled()
        assert not new_spacing_row.radio.isChecked()
        assert not new_spacing_row.editor.isEnabled()
        assert dialog.collect_values()["kpoint_mp_grid"] == (2, 3, 4)

    def test_parameter_dialog_mixed_unseeded_group_reset_requires_confirmation(
        self, qapp, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from mufinder.app import workflow_table_utils

        prompts: list[tuple[str, str, str, str, str]] = []
        answer = False

        def _confirm(
            _parent,
            title: str,
            text: str,
            detail: str = "",
            accept_label: str = "Remove",
            reject_label: str = "Cancel",
            **_kwargs,
        ) -> bool:
            prompts.append((title, text, detail, accept_label, reject_label))
            return answer

        monkeypatch.setattr(workflow_table_utils, "confirm_destructive", _confirm)

        dialog = ParameterDialog(
            specs=_kpoint_exclusive_specs(),
            workflow_stage="convergence_kpoint",
            values={"xc_functional": "PBE"},
            mixed_names={"kpoint_mp_grid"},
        )
        expected_mixed = {"kpoint_mp_grid", "kpoint_mp_spacing", "kpoints_list"}
        assert dialog.untouched_mixed_names() == expected_mixed
        assert not dialog._mixed_markers["kpoint_mp_grid"].isHidden()
        assert not dialog._mixed_markers["kpoint_mp_spacing"].isHidden()

        # Cancelling the prompt leaves the mixed group untouched.
        _click_reset_button(dialog, "K-point MP grid")
        assert len(prompts) == 1
        assert prompts[0][0] == "Reset mixed parameters"
        assert prompts[0][1] == "Reset these parameters for every selected row?"
        assert "workflow defaults apply" in prompts[0][2]
        assert prompts[0][3] == "Reset"
        assert prompts[0][4] == "Keep current values"
        assert dialog.untouched_mixed_names() == expected_mixed
        assert dialog.reset_names() == frozenset()
        assert not dialog._mixed_markers["kpoint_mp_grid"].isHidden()

        # Accepting the prompt clears the mixed group and records the reset.
        answer = True
        _click_reset_button(dialog, "K-point MP grid")
        assert len(prompts) == 2
        assert dialog.untouched_mixed_names() == set()
        assert dialog.reset_names() == frozenset({"kpoint_mp_grid", "kpoint_mp_spacing"})
        assert dialog._mixed_markers["kpoint_mp_grid"].isHidden()
        assert dialog._mixed_markers["kpoint_mp_spacing"].isHidden()
        collected = dialog.collect_values()
        assert "kpoint_mp_grid" not in collected
        assert "kpoint_mp_spacing" not in collected

    @pytest.mark.parametrize("rebuild_before_reselect", [False, True])
    def test_parameter_dialog_unseeded_group_reset_restores_every_member_editor_default(
        self, qapp, monkeypatch: pytest.MonkeyPatch, rebuild_before_reselect: bool
    ) -> None:
        from mufinder.app import workflow_table_utils

        monkeypatch.setattr(
            workflow_table_utils, "confirm_destructive", lambda *args, **kwargs: True
        )
        dialog = ParameterDialog(
            specs=_kpoint_exclusive_specs(),
            workflow_stage="convergence_kpoint",
            values={"xc_functional": "PBE"},
        )
        grid_row = dialog._rows["kpoint_mp_grid"]
        spacing_row = dialog._rows["kpoint_mp_spacing"]
        assert grid_row.radio is not None and grid_row.editor is not None
        assert spacing_row.radio is not None and spacing_row.editor is not None

        # Edit grid, switch to spacing, then reset spacing.
        grid_row.radio.setChecked(True)
        grid_row.editor.set_value((2, 2, 2))
        spacing_row.radio.setChecked(True)
        _click_reset_button(dialog, "K-point MP spacing")

        if rebuild_before_reselect:
            dialog.set_advanced_names({"basis_precision"})

        rebuilt_grid = dialog._rows["kpoint_mp_grid"]
        assert rebuilt_grid.radio is not None and rebuilt_grid.editor is not None
        rebuilt_grid.radio.setChecked(True)
        assert rebuilt_grid.editor.value() == (4, 4, 4)
        assert dialog.collect_values()["kpoint_mp_grid"] == (4, 4, 4)

    def test_parameter_dialog_honours_kpoints_list_preferred_exclusive_over_prefilled_grid_and_spacing(
        self,
        qapp,
    ) -> None:
        kpoints_list = BlockSection("kpoints_list", ((0.0, 0.0, 0.0, 1.0),))
        dialog = ParameterDialog(
            specs=_kpoint_exclusive_specs(),
            workflow_stage="convergence_kpoint",
            values={
                "xc_functional": "PBE",
                "kpoint_mp_grid": (2, 2, 2),
                "kpoint_mp_spacing": ValueWithUnit(0.05, "1/ang"),
                "kpoints_list": kpoints_list,
            },
            preferred_exclusive="kpoints_list",
        )

        list_row = dialog._rows["kpoints_list"]
        grid_row = dialog._rows["kpoint_mp_grid"]
        spacing_row = dialog._rows["kpoint_mp_spacing"]
        assert list_row.radio is not None and list_row.editor is not None
        assert grid_row.radio is not None and grid_row.editor is not None
        assert spacing_row.radio is not None and spacing_row.editor is not None

        assert list_row.radio.isChecked()
        assert not grid_row.radio.isChecked()
        assert not spacing_row.radio.isChecked()
        collected = dialog.collect_values()
        assert collected["kpoints_list"] == kpoints_list
        assert "kpoint_mp_grid" not in collected
        assert "kpoint_mp_spacing" not in collected

        # Toggling to grid selects the pre-filled grid and drops kpoints_list.
        grid_row.radio.setChecked(True)
        collected_grid = dialog.collect_values()
        assert collected_grid["kpoint_mp_grid"] == (2, 2, 2)
        assert "kpoints_list" not in collected_grid
        assert "kpoint_mp_spacing" not in collected_grid

    def test_parameter_dialog_mixed_kpoints_list_keeps_hint_and_seeds_grid_switch(
        self, qapp
    ) -> None:
        dialog = ParameterDialog(
            specs=_kpoint_exclusive_specs(),
            workflow_stage="convergence_kpoint",
            values={
                "xc_functional": "PBE",
                "kpoint_mp_grid": (6, 6, 6),
                "kpoint_mp_spacing": ValueWithUnit(0.05, "1/ang"),
            },
            preferred_exclusive="kpoints_list",
            advanced_names={"kpoints_list"},
            mixed_names={"kpoints_list"},
            defaults={"kpoint_mp_grid": (6, 6, 6)},
        )

        list_row = dialog._rows["kpoints_list"]
        grid_row = dialog._rows["kpoint_mp_grid"]
        spacing_row = dialog._rows["kpoint_mp_spacing"]
        assert list_row.radio is not None
        assert grid_row.radio is not None and grid_row.editor is not None
        assert spacing_row.radio is not None

        assert list_row.radio.isChecked()
        assert not dialog._mixed_markers["kpoints_list"].isHidden()
        assert not grid_row.radio.isChecked()
        assert not spacing_row.radio.isChecked()
        assert grid_row.editor.value() == (6, 6, 6)
        assert dialog.untouched_mixed_names() == {
            "kpoint_mp_grid",
            "kpoint_mp_spacing",
            "kpoints_list",
        }
        collected = dialog.collect_values()
        assert "kpoints_list" not in collected
        assert "kpoint_mp_grid" not in collected
        assert "kpoint_mp_spacing" not in collected

        # Toggling K-point MP grid without editing applies the pre-filled 6x6x6 grid.
        grid_row.radio.setChecked(True)
        assert dialog.untouched_mixed_names() == set()
        collected_grid = dialog.collect_values()
        assert collected_grid["kpoint_mp_grid"] == (6, 6, 6)
        assert "kpoints_list" not in collected_grid
        assert "kpoint_mp_spacing" not in collected_grid

    def test_parameter_dialog_removing_kpoints_list_with_mixed_grid_defaults_leaves_group_unselected(
        self,
        qapp,
    ) -> None:
        from PySide6.QtWidgets import QAbstractButton
        from tests.support.qt import find_control

        kpoints_list = BlockSection("kpoints_list", ((0.0, 0.0, 0.0, 1.0),))
        dialog = ParameterDialog(
            specs=_kpoint_exclusive_specs(),
            workflow_stage="convergence_kpoint",
            values={
                "xc_functional": "PBE",
                "kpoints_list": kpoints_list,
                "kpoint_mp_spacing": ValueWithUnit(0.05, "1/ang"),
            },
            preferred_exclusive="kpoints_list",
            advanced_names={"kpoints_list"},
            defaults={},
            mixed_defaults=("kpoint_mp_grid",),
        )

        remove_button = find_control(dialog, "Remove K-points list", QAbstractButton)
        remove_button.click()

        assert "kpoints_list" not in dialog._rows
        grid_row = dialog._rows["kpoint_mp_grid"]
        spacing_row = dialog._rows["kpoint_mp_spacing"]
        assert grid_row.radio is not None and spacing_row.radio is not None
        assert not grid_row.radio.isChecked()
        assert not spacing_row.radio.isChecked()
        collected = dialog.collect_values()
        assert "kpoints_list" not in collected
        assert "kpoint_mp_grid" not in collected
        assert "kpoint_mp_spacing" not in collected

        # Clicking Reset afterwards resets the whole exclusive family (including the removed list).
        _click_reset_button(dialog, "K-point MP grid")
        assert {"kpoint_mp_grid", "kpoint_mp_spacing", "kpoints_list"} <= dialog.reset_names()
