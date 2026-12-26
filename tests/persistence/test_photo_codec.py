"""A Photo mode figure written as JSON and read back."""

from __future__ import annotations

from dataclasses import fields, replace
import json

import pytest

from mufinder.domain.photos import (
    LIGHTING_STYLES,
    AtomKey,
    AtomStyle,
    BondStyle,
    PhotoEdits,
    PhotoLabel,
    PhotoLegend,
    PhotoLighting,
    PhotoNotes,
    PhotoSource,
    PolyhedraStyle,
    SpinStyle,
    SurfaceStyle,
    pair_of,
)
from mufinder.persistence.photo_codec import (
    figure_from_dict,
    figure_to_dict,
    read_sources,
    surface_file,
    surface_file_name,
)
from tests.support.photo_fakes import photo_atom, photo_figure, photo_surface

pytestmark = pytest.mark.unit

_FE, _FAR = AtomKey("#1 Fe"), AtomKey("#2 O", (1, 0, -1))
_RED = (1.0, 0.0, 0.0)
_EDITS = PhotoEdits(
    groups={"Fe": AtomStyle(radius=0.4), "O, undistorted": AtomStyle(opacity=0.5)},
    atoms={_FAR: AtomStyle(color=_RED)},
    bonds={("Fe", "O"): BondStyle(0.1, _RED, 2.5, False)},
    hidden_atoms=frozenset({_FE, _FAR}),
    hidden_bonds=frozenset({pair_of(_FE, _FAR)}),
    boundary=((-0.5, 1.5), (0.0, 1.0), (0.0, 2.0)),
    across="molecules",
    show_undistorted=False,
    undistorted_opacity=0.3,
    least_move=0.2,
    show_cell=False,
    show_bonds=True,
    cell_line_pt=1.5,
    cell_color=_RED,
    lighting=PhotoLighting("studio", (0.1, -0.2), 0.3, 0.4, 0.5),
    show_spins=False,
    spins=SpinStyle(1.5, 0.2, False, _RED, (0.0, 1.0, 0.0), frozenset({"O", "Fe"})),
    surfaces={1: SurfaceStyle(False, _RED, 0.7)},
    polyhedra={"Fe": PolyhedraStyle("O", 2.5, False, _RED, 0.7, False)},
    notes=PhotoNotes(
        font="Arial",
        size_pt=7.0,
        names={"Fe": "Fe^{3+}"},
        legend=PhotoLegend(True, True, (0.1, 0.2), ("O", "Fe"), frozenset({"Marker"})),
        labels={
            1: PhotoLabel("(a)", (0.0, 1.0), None, 10.0, True, _RED),
            4: PhotoLabel(None, (3.0, -2.0), _FAR, like_atom=True, arrow=True),
        },
    ),
)


def test_a_figure_comes_back_as_it_was() -> None:
    # Each part differs from its default, so one that is not written shows.
    for record in (_EDITS, _EDITS.notes, _EDITS.notes.legend, _EDITS.spins, _EDITS.lighting):
        for part in fields(record):
            assert getattr(record, part.name) != getattr(type(record)(), part.name), part.name
    atoms = (
        photo_atom("Fe", (0.1, 1 / 3, 2.0), key=_FE, spin=(0.0, 1.0, -2.5)),
        replace(
            photo_atom("Fe", (0.0, 0.0, 0.0), key=AtomKey("before")),
            undistorted=True,
            partner=_FE.name,
            moved=0.125,
        ),
        photo_atom("", (1.0, 1.0, 1.0), shape="diamond", on_top=True, opacity=0.5),
    )
    figure = photo_figure(atoms)
    figure = replace(figure, edits=_EDITS, show_axes=False)
    assert figure_from_dict(json.loads(json.dumps(figure_to_dict(figure)))) == figure


def test_a_part_not_written_takes_its_default_and_one_not_known_is_left_out() -> None:
    payload = figure_to_dict(photo_figure())
    payload["edits"] = {
        "lighting": {"style": "studio"},
        "later": 1,
        "bonds": [[["Fe", "O"], {"radius": 0.1}]],
    }
    payload["later"] = {}
    del payload["show_axes"]
    figure = figure_from_dict(payload)
    assert figure.edits == PhotoEdits(
        lighting=PhotoLighting("studio"), bonds={("Fe", "O"): BondStyle(radius=0.1)}
    )
    assert figure.show_axes


@pytest.mark.parametrize(
    ("written", "style"), [({}, "matt"), ({"glossy": False}, "matt"), ({"glossy": True}, "glossy")]
)
def test_a_photo_from_before_lighting_keeps_its_finish(written, style) -> None:
    payload = figure_to_dict(photo_figure())
    payload["edits"] = written
    assert figure_from_dict(payload).edits.lighting == LIGHTING_STYLES[style]


def test_the_first_camera_is_written_for_older_versions_and_never_read() -> None:
    figure = photo_figure()
    payload = figure_to_dict(figure)
    assert payload["first_camera"] == payload["camera"]
    payload["first_camera"] = {"direction": [1.0, 0.0, 0.0]}
    assert figure_from_dict(payload) == figure
    del payload["first_camera"]
    assert figure_from_dict(payload) == figure


@pytest.mark.parametrize("missing", ["scene", "edits", "camera", "page_mm"])
def test_a_damaged_figure_says_so(missing) -> None:
    payload = figure_to_dict(photo_figure())
    del payload[missing]
    with pytest.raises(ValueError, match="the figure is damaged"):
        figure_from_dict(payload)


@pytest.mark.parametrize("look", [-1, 99])
def test_an_atom_without_a_look_is_damage_and_takes_no_other_s(look) -> None:
    payload = figure_to_dict(photo_figure())
    payload["scene"]["atoms"]["look"][0] = look
    with pytest.raises(ValueError, match="the figure is damaged"):
        figure_from_dict(payload)


def test_a_figure_s_sources_are_read_by_themselves_and_checked() -> None:
    figure = photo_figure()
    name, record_id = figure.scene.atoms[0].key.name, "6f9619ff-8b86-4d01-b42d-00cf4fc964ff"
    source = PhotoSource("structure", record_id, (name,), "digest")
    figure = replace(figure, scene=replace(figure.scene, sources=(source,)))
    payload = json.loads(json.dumps(figure_to_dict(figure)))
    assert figure_from_dict(payload) == figure
    assert read_sources(payload) == (source,)

    written = payload["scene"]["sources"][0]
    written["kind"] = "of a later version"
    assert figure_from_dict(payload).scene.sources == ()
    written["kind"] = "structure"
    for part, damage in (("atoms", ["#9 Fe"]), ("id", "none")):
        payload["scene"]["sources"] = [{**written, part: damage}]
        with pytest.raises(ValueError, match="the figure is damaged"):
            figure_from_dict(payload)


def test_a_surface_is_named_in_the_figure_and_kept_in_a_file() -> None:
    surface = photo_surface()
    figure = photo_figure()
    figure = replace(figure, scene=replace(figure.scene, surfaces=(surface,)))
    payload = json.loads(json.dumps(figure_to_dict(figure)))
    files = {surface_file_name(surface): surface_file(surface)}
    assert payload["scene"]["surfaces"][0].keys() == {"name", "color", "opacity", "file"}
    assert figure_from_dict(payload, files.__getitem__) == figure

    moved, restyled = photo_surface(z=1.0), replace(surface, opacity=0.9)
    assert surface_file_name(moved) not in files
    assert surface_file_name(restyled) in files

    with pytest.raises(ValueError, match="file of one of its isosurfaces is missing"):
        figure_from_dict(payload)
    whole = next(iter(files.values()))
    for damaged in (b"", b"text", whole[:-40], surface_file(moved)):
        with pytest.raises(ValueError, match="the figure is damaged"):
            figure_from_dict(payload, lambda _name, damaged=damaged: damaged)


def test_a_photo_from_before_spins_and_surfaces_has_none() -> None:
    payload = figure_to_dict(photo_figure())
    del payload["scene"]["surfaces"], payload["scene"]["atoms"]["spin"]
    for part in ("show_spins", "spins", "surfaces"):
        del payload["edits"][part]
    assert figure_from_dict(payload) == photo_figure()
