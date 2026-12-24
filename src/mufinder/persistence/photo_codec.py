"""Writes a Photo mode figure as JSON and reads it back.

Only what differs from a figure's defaults needs to be there: a part left out, as in a
photo from a version before the part existed, takes its default. Atoms are written as
columns, with each look they share written once, as a structure can have thousands.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import fields
from typing import Any, TypeVar, get_args
from uuid import UUID

from mufinder.domain.photos import (
    AtomKey,
    AtomStyle,
    BondStyle,
    PhotoAtom,
    PhotoCamera,
    PhotoEdits,
    PhotoFigure,
    PhotoLabel,
    PhotoLegend,
    PhotoNotes,
    PhotoScene,
    PhotoSource,
    SourceKind,
)

_T = TypeVar("_T")
#: What atoms of one kind share.
_LOOK = ("symbol", "color", "radius", "opacity", "shape", "on_top", "group", "undistorted")


def figure_to_dict(figure: PhotoFigure) -> dict[str, Any]:
    """``figure`` as JSON holds it."""

    return {
        **_plain(figure, leave_out=("scene", "edits")),
        "scene": {**_plain(figure.scene, leave_out=("atoms",)), "atoms": _atoms(figure.scene)},
        "edits": _edits(figure.edits),
    }


def figure_from_dict(payload: Mapping[str, Any]) -> PhotoFigure:
    """The figure of a ``figure_to_dict``. Raises ``ValueError`` if it is not a whole one."""

    try:
        scene = payload["scene"]
        atoms, sources = _read_atoms(scene["atoms"]), read_sources(payload)
        names = {atom.key.name for atom in atoms}
        if any(name not in names for source in sources for name in source.atoms):
            raise ValueError("a source has atoms that the figure lacks")
        return _made(
            PhotoFigure,
            payload,
            scene=_made(PhotoScene, scene, atoms=atoms, sources=sources),
            edits=_read_edits(payload["edits"]),
            camera=_made(PhotoCamera, payload["camera"]),
            first_camera=_made(PhotoCamera, payload["first_camera"]),
        )
    except (KeyError, TypeError, IndexError, AttributeError, ValueError) as exc:
        raise ValueError("the figure is damaged") from exc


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
    }


def _read_atoms(payload: Mapping[str, Any]) -> tuple[PhotoAtom, ...]:
    looks = [{part: _tuples(value) for part, value in look.items()} for look in payload["looks"]]
    if min(payload["look"], default=0) < 0:
        # Python would count from the end, and give an atom another's look.
        raise ValueError("an atom has no look")
    columns = (payload[name] for name in ("look", "key", "position", "partner", "moved"))
    return tuple(
        _made(
            PhotoAtom,
            {},
            **{part: value for part, value in looks[look].items() if part in _LOOK},
            key=_key(key),
            position=_tuples(position),
            partner=partner,
            moved=moved,
        )
        for look, key, position, partner, moved in zip(*columns, strict=True)
    )


def _pairs(mapping: Mapping[Any, Any]) -> list[Any]:
    """A mapping as pairs, since a key of JSON is a text."""

    return [[_json(key), _json(value)] for key, value in mapping.items()]


def _read_pairs(payload: Any, key: Callable[[Any], Any], value: Callable[[Any], Any]) -> dict:
    return {key(first): value(second) for first, second in payload}


_EDIT_MAPS = ("groups", "atoms", "bonds")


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
