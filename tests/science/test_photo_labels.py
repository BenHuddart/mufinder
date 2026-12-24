"""What a figure's legend and labels say, from what the figure draws."""

from __future__ import annotations

from dataclasses import replace

import pytest

from mufinder.domain.photos import (
    AtomKey,
    AtomStyle,
    PhotoEdits,
    PhotoLabel,
    PhotoLegend,
    PhotoNotes,
    PhotoScene,
)
from mufinder.science.photo_labels import default_name, drawn_notes
from mufinder.science.photo_scene import drawing
from tests.support.photo_fakes import photo_atom

pytestmark = pytest.mark.unit

_FE = photo_atom("Fe", (1.0, 1.0, 1.0))
_O = photo_atom("O", (3.0, 1.0, 1.0))
_MUON = photo_atom("X", (2.0, 2.0, 2.0), group="Muon 2")
_OLD_O = photo_atom("O", (3.4, 1.0, 1.0), undistorted=True, partner=_O.key.name, moved=0.4)
_SCENE = PhotoScene((_FE, _O, _MUON, _OLD_O), ((4.0, 0.0, 0.0), (0.0, 4.0, 0.0), (0.0, 0.0, 4.0)))


def _notes(edits: PhotoEdits):
    return drawn_notes(_SCENE, edits, drawing(_SCENE, edits))


def _legend(edits: PhotoEdits, **parts) -> list[str]:
    notes = replace(edits.notes, legend=PhotoLegend(shown=True, **parts))
    return [entry.name for entry in _notes(replace(edits, notes=notes)).legend]


def test_the_legend_names_each_kind_that_is_drawn() -> None:
    assert _notes(PhotoEdits()).legend == ()
    assert _legend(PhotoEdits()) == ["Fe", "O", "μ(2)", "O, undistorted"]
    assert _legend(PhotoEdits(show_undistorted=False)) == ["Fe", "O", "μ(2)"]
    assert _legend(PhotoEdits(hidden_atoms=frozenset({_FE.key})), order=("Muon 2", "Fe")) == [
        "μ(2)",
        "O",
        "O, undistorted",
    ]
    named = PhotoEdits(notes=PhotoNotes(names={"Muon 2": "μ^+", "O": "oxygen"}))
    assert _legend(named, left_out=frozenset({"Fe"})) == ["oxygen", "μ^+", "O, undistorted"]


def test_an_entry_looks_like_its_kind_and_not_like_one_restyled_atom() -> None:
    edits = PhotoEdits(
        groups={"O": AtomStyle(radius=0.8, color=(0.0, 0.0, 1.0))},
        atoms={_FE.key: AtomStyle(radius=2.0)},
        notes=PhotoNotes(legend=PhotoLegend(shown=True)),
    )
    iron, oxygen, _muon, before = _notes(edits).legend
    assert iron.radius == _FE.radius
    assert (oxygen.radius, oxygen.color, oxygen.opacity) == (0.8, (0.0, 0.0, 1.0), 1.0)
    assert (before.color, before.opacity) == ((0.0, 0.0, 1.0), 0.26)


def test_a_muon_is_named_without_a_charge_and_a_label_as_it_is() -> None:
    assert [default_name(kind) for kind in ("Muon", "Muon 3", "Muons", "a_b")] == [
        "μ",
        "μ(3)",
        "Muons",
        "a\\_b",
    ]


def test_a_label_follows_its_atom_and_its_name() -> None:
    labels = {
        1: PhotoLabel(None, (2.0, 3.0), _MUON.key, like_atom=True, arrow=True),
        2: PhotoLabel("free", color=(1.0, 0.0, 0.0), size_pt=12.0, arrow=True, like_atom=True),
        3: PhotoLabel(None, atom=AtomKey(_O.key.name, (5, 0, 0))),
    }
    edits = PhotoEdits(notes=PhotoNotes(size_pt=9.0, names={"Muon 2": "μ^+"}, labels=labels))
    drawn = _notes(edits).labels
    # The third label's atom is outside the boundary.
    assert list(drawn) == [1, 2]
    assert (drawn[1].text, drawn[1].size_pt, drawn[1].arrow) == ("μ^+", 9.0, True)
    assert drawn[1].atom is not None and drawn[1].atom.key == _MUON.key
    assert drawn[1].color == _MUON.color
    assert (drawn[2].size_pt, drawn[2].color, drawn[2].arrow) == (12.0, (1.0, 0.0, 0.0), False)
