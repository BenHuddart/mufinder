"""Writes a Photo mode figure as JSON and reads it back.

Only what differs from a figure's defaults needs to be there: a part left out, as in a
photo from a version before the part existed, takes its default. Atoms are written as
columns, with each look they share written once, as a structure can have thousands. The
points of its isosurfaces are not in the JSON, which only names the file of each
(``surface_file_name``), as they can take megabytes.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import fields
import hashlib
import io
from typing import Any, TypeVar, get_args
from uuid import UUID
from zipfile import BadZipFile
import zlib

import numpy as np

from mufinder.domain.photos import (
    LIGHTING_STYLES,
    AtomKey,
    AtomStyle,
    BondStyle,
    PhotoAtom,
    PhotoCamera,
    PhotoEdits,
    PhotoFigure,
    PhotoLabel,
    PhotoLegend,
    PhotoLighting,
    PhotoNotes,
    PhotoScene,
    PhotoSource,
    PhotoSurface,
    PolyhedraStyle,
    SourceKind,
    SpinStyle,
    SurfaceStyle,
)

_T = TypeVar("_T")
#: What atoms of one kind share.
#: The parts of a surface that its file holds.
_IN_FILE = ("points", "triangles")
_LOOK = ("symbol", "color", "radius", "opacity", "shape", "on_top", "group", "undistorted")


def figure_to_dict(figure: PhotoFigure) -> dict[str, Any]:
    """``figure`` as JSON holds it."""

    written = _plain(figure, leave_out=("scene", "edits"))
    return {
        **written,
        # Not read here; versions whose Reset view returned to it call a figure without
        # it damaged.
        "first_camera": written["camera"],
        "scene": {
            **_plain(figure.scene, leave_out=("atoms", "surfaces")),
            "atoms": _atoms(figure.scene),
            "surfaces": [
                {**_plain(surface, leave_out=_IN_FILE), "file": surface_file_name(surface)}
                for surface in figure.scene.surfaces
            ],
        },
        "edits": _edits(figure.edits),
    }


def surface_file_name(surface: PhotoSurface) -> str:
    """A name for the file of ``surface``'s points, which is of what is in it.

    A changed surface so never overwrites the file that an earlier save still names.
    """

    digest = hashlib.sha256(len(surface.points).to_bytes(8, "little"))
    digest.update(surface.points)
    digest.update(surface.triangles)
    return f"surface-{digest.hexdigest()[:32]}.npz"


def surface_file(surface: PhotoSurface) -> bytes:
    """What the file of ``surface``'s points holds."""

    buffer = io.BytesIO()
    parts = {name: np.frombuffer(getattr(surface, name), np.uint8) for name in _IN_FILE}
    np.savez_compressed(buffer, **parts)
    return buffer.getvalue()


def _no_files(name: str) -> bytes:
    raise FileNotFoundError(name)


def figure_from_dict(
    payload: Mapping[str, Any], read_file: Callable[[str], bytes] = _no_files
) -> PhotoFigure:
    """The figure of a ``figure_to_dict``, with what ``read_file`` gives for its files.

    Raises ``ValueError`` if it is not a whole one, or a file of it cannot be read.
    """

    try:
        scene = payload["scene"]
        atoms, sources = _read_atoms(scene["atoms"]), read_sources(payload)
        names = {atom.key.name for atom in atoms}
        if any(name not in names for source in sources for name in source.atoms):
            raise ValueError("a source has atoms that the figure lacks")
        return _made(
            PhotoFigure,
            payload,
            scene=_made(
                PhotoScene,
                scene,
                atoms=atoms,
                sources=sources,
                surfaces=tuple(
                    _read_surface(surface, read_file) for surface in scene.get("surfaces", ())
                ),
            ),
            edits=_read_edits(payload["edits"]),
            camera=_made(PhotoCamera, payload["camera"]),
        )
    except OSError as exc:
        raise ValueError("the file of one of its isosurfaces is missing") from exc
    except (KeyError, TypeError, IndexError, AttributeError, ValueError) as exc:
        raise ValueError("the figure is damaged") from exc


def _read_surface(payload: Mapping[str, Any], read_file: Callable[[str], bytes]) -> PhotoSurface:
    written = read_file(payload["file"])
    try:
        with np.load(io.BytesIO(written), allow_pickle=False) as file:
            parts = {name: file[name].tobytes() for name in _IN_FILE}
    except (EOFError, BadZipFile, zlib.error) as exc:
        raise ValueError("a file of the figure is damaged") from exc
    surface = _made(PhotoSurface, payload, **parts)
    if surface_file_name(surface) != payload["file"]:
        raise ValueError("a file of the figure holds another surface")
    return surface


def read_sources(payload: Mapping[str, Any]) -> tuple[PhotoSource, ...]:
    """What the figure of a ``figure_to_dict`` was made from, without reading the rest.

    Raises ``ValueError`` if that is damaged.
    """

    try:
        sources = tuple(
            _made(PhotoSource, source, id=str(UUID(source["id"])))
            for source in payload["scene"].get("sources", ())
        )
    except (KeyError, TypeError, AttributeError, ValueError) as exc:
        raise ValueError("the figure is damaged") from exc
    # A kind that a later version added is not known here, and is not checked.
    return tuple(source for source in sources if source.kind in get_args(SourceKind))


def _json(value: Any) -> Any:
    if isinstance(value, AtomKey):
        return [value.name, *map(int, value.cell)]
    if isinstance(value, frozenset):
        return sorted(map(_json, value))
    if isinstance(value, tuple):
        return [_json(part) for part in value]
    if isinstance(value, float):
        return float(value)
    return _plain(value) if hasattr(value, "__dataclass_fields__") else value


def _plain(record: Any, leave_out: tuple[str, ...] = ()) -> dict[str, Any]:
    return {
        part.name: _json(getattr(record, part.name))
        for part in fields(record)
        if part.name not in leave_out
    }


def _tuples(value: Any) -> Any:
    return tuple(map(_tuples, value)) if isinstance(value, list) else value


def _made(kind: type[_T], payload: Mapping[str, Any], **parts: Any) -> _T:
    """A ``kind`` of ``parts`` and, for the rest, what ``payload`` has of it."""

    known = {part.name for part in fields(kind)} - parts.keys()  # type: ignore[arg-type]
    return kind(**{name: _tuples(payload[name]) for name in known & payload.keys()}, **parts)


def _key(payload: list[Any]) -> AtomKey:
    name, a, b, c = payload
    return AtomKey(name, (a, b, c))


def _atoms(scene: PhotoScene) -> dict[str, Any]:
    looks: dict[tuple[Any, ...], int] = {}
    rows = [
        looks.setdefault(tuple(getattr(atom, part) for part in _LOOK), len(looks))
        for atom in scene.atoms
    ]
    return {
        "looks": [dict(zip(_LOOK, _json(look), strict=True)) for look in looks],
        "look": rows,
        "key": [_json(atom.key) for atom in scene.atoms],
        "position": [_json(tuple(map(float, atom.position))) for atom in scene.atoms],
        "partner": [atom.partner for atom in scene.atoms],
        "moved": [_json(atom.moved) for atom in scene.atoms],
        "spin": [_json(atom.spin) for atom in scene.atoms],
    }


def _read_atoms(payload: Mapping[str, Any]) -> tuple[PhotoAtom, ...]:
    looks = [{part: _tuples(value) for part, value in look.items()} for look in payload["looks"]]
    if min(payload["look"], default=0) < 0:
        # Python would count from the end, and give an atom another's look.
        raise ValueError("an atom has no look")
    columns = [payload[name] for name in ("look", "key", "position", "partner", "moved")]
    columns.append(payload.get("spin", [None] * len(payload["look"])))
    return tuple(
        _made(
            PhotoAtom,
            {},
            **{part: value for part, value in looks[look].items() if part in _LOOK},
            key=_key(key),
            position=_tuples(position),
            partner=partner,
            moved=moved,
            spin=_tuples(spin),
        )
        for look, key, position, partner, moved, spin in zip(*columns, strict=True)
    )


def _pairs(mapping: Mapping[Any, Any]) -> list[Any]:
    """A mapping as pairs, since a key of JSON is a text."""

    return [[_json(key), _json(value)] for key, value in mapping.items()]


def _read_pairs(payload: Any, key: Callable[[Any], Any], value: Callable[[Any], Any]) -> dict:
    return {key(first): value(second) for first, second in payload}


_EDIT_MAPS = ("groups", "atoms", "bonds", "surfaces", "polyhedra")


def _edits(edits: PhotoEdits) -> dict[str, Any]:
    notes = edits.notes
    return {
        **_plain(edits, leave_out=(*_EDIT_MAPS, "notes")),
        **{name: _pairs(getattr(edits, name)) for name in _EDIT_MAPS},
        "notes": {
            **_plain(notes, leave_out=("names", "labels")),
            "names": _pairs(notes.names),
            "labels": _pairs(notes.labels),
        },
    }


def _read_edits(payload: Mapping[str, Any]) -> PhotoEdits:
    notes = payload.get("notes", {})
    legend = notes.get("legend", {})
    spins = payload.get("spins", {})
    # A photo from before there was lighting was matt, or ``glossy``.
    before = LIGHTING_STYLES["glossy" if payload.get("glossy") else "matt"]

    def styles(kind: type[_T]) -> Callable[[Any], _T]:
        return lambda style: _made(kind, style)

    def label(written: Mapping[str, Any]) -> PhotoLabel:
        atom = written.get("atom")
        return _made(PhotoLabel, written, atom=None if atom is None else _key(atom))

    return _made(
        PhotoEdits,
        payload,
        groups=_read_pairs(payload.get("groups", []), str, styles(AtomStyle)),
        atoms=_read_pairs(payload.get("atoms", []), _key, styles(AtomStyle)),
        bonds=_read_pairs(payload.get("bonds", []), _tuples, styles(BondStyle)),
        surfaces=_read_pairs(payload.get("surfaces", []), int, styles(SurfaceStyle)),
        polyhedra=_read_pairs(payload.get("polyhedra", []), str, styles(PolyhedraStyle)),
        spins=_made(SpinStyle, spins, left_out=frozenset(spins.get("left_out", []))),
        lighting=_made(PhotoLighting, payload["lighting"]) if "lighting" in payload else before,
        hidden_atoms=frozenset(map(_key, payload.get("hidden_atoms", []))),
        hidden_bonds=frozenset(
            (_key(first), _key(second)) for first, second in payload.get("hidden_bonds", [])
        ),
        notes=_made(
            PhotoNotes,
            notes,
            names=_read_pairs(notes.get("names", []), str, str),
            legend=_made(PhotoLegend, legend, left_out=frozenset(legend.get("left_out", []))),
            labels=_read_pairs(notes.get("labels", []), int, label),
        ),
    )
