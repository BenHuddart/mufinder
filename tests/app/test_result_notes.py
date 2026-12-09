"""The shared note beside magnetic results calculated at an unrelaxed site."""

from __future__ import annotations

import subprocess
import sys

from PySide6.QtWidgets import QWidget

from mufinder.app.result_notes import older_method_results_note, unrelaxed_results_note
from mufinder.services.magnetic_field_results import UNRELAXED_RESULTS_NOTE


def test_the_note_starts_hidden_and_wraps(qapp) -> None:
    parent = QWidget()

    note = unrelaxed_results_note(parent)

    assert note.parent() is parent
    assert note.text() == UNRELAXED_RESULTS_NOTE
    assert note.wordWrap()
    assert note.isHidden()
    assert note.objectName() == "hintText"
    parent.close()


def test_the_older_method_note_starts_hidden_and_says_how_to_update(qapp) -> None:
    parent = QWidget()

    note = older_method_results_note(parent)

    assert note.text() == "Calculated with an older method. Calculate to update."
    assert note.wordWrap()
    assert note.isHidden()
    assert note.objectName() == "warningText"
    parent.close()


def test_polarisation_dialogs_do_not_load_the_magnetic_fields_page() -> None:
    code = (
        "import sys\n"
        "import mufinder.app.polarisation_configure_dialog\n"
        "import mufinder.app.polarisation_results_dialog\n"
        "assert 'mufinder.app.magnetic_field_widget' not in sys.modules, 'loaded'\n"
    )

    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )

    assert result.returncode == 0, result.stderr
