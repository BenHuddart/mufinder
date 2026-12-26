"""What a Photo mode figure draws, and the view of it on the page."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import replace
from itertools import combinations_with_replacement, product
import math

from ase.data import atomic_numbers, covalent_radii
import numpy as np

from mufinder.domain.photos import (
    MM_PER_PT,
    AtomKey,
    AtomStyle,
    BondStyle,
    Pair,
    PhotoAtom,
    PhotoBond,
    PhotoCamera,
    PhotoDrawing,
    PhotoEdits,
    PhotoScene,
    PolyhedraStyle,
    UndistortedAtoms,
    Vector,
    pair_of,
)
from mufinder.science.lattice import cartesian_to_fractional, nearest_image_cartesian_delta
from mufinder.science.photo_polyhedra import centre_groups, drawn_polyhedra
from mufinder.science.photo_spins import spin_arrows
from mufinder.science.photo_surfaces import boundary_corners, drawn_surfaces
from mufinder.science.photo_contents import BOND_REACH, bonded_rows, bonds_of, shown_atoms

#: The share of the page a fitted structure fills along its tighter side.
_FIT_SHARE = 0.92
#: How far inside each atom's surface a bond's end lies, as a share of the atom's radius.
_BOND_SURFACE_MARGIN = 0.06
#: The closest an up vector may lie to the line of sight, as the cosine between them.
_MOST_ALIGNED_UP = 0.96
#: The cosine of y below which x and z turn the structure about the same line.
_LEAST_COSINE = 1e-6


#: How far below the least distance moved still counts, in Å: rounding, and no more.
_MOVE_SLACK = 1e-6


def _unit(vector: np.ndarray) -> np.ndarray:
    return vector / np.linalg.norm(vector)


def _vector(values: np.ndarray) -> Vector:
    return (float(values[0]), float(values[1]), float(values[2]))


def default_bond_radii(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """The radii of bonds between atoms of radii ``first`` and ``second``."""

    return np.clip(0.18 * np.minimum(first, second), 0.06, 0.16)


def bond_trims(
    first: np.ndarray, second: np.ndarray, lengths: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """How far from each atom's centre a bond is drawn: from just inside its surface.

    Under half the bond from each end, so the midpoint always stays visible.
    """

    inside = 1.0 - _BOND_SURFACE_MARGIN
    return np.minimum(first * inside, 0.45 * lengths), np.minimum(second * inside, 0.45 * lengths)


def drawing(scene: PhotoScene, edits: PhotoEdits) -> PhotoDrawing:
    """``scene`` as ``edits`` have it drawn."""

    bonds = bonds_of(scene, edits)
    shown, endless = shown_atoms(scene, edits, bonds)
    unmoved = {
        atom.key.name
        for atom in scene.atoms
        if atom.moved is not None and atom.moved < edits.least_move - _MOVE_SLACK
    }
    atoms = tuple(
        as_styled(atom, edits, edits.atoms.get(atom.key))
        for atom in shown
        if atom.key not in edits.hidden_atoms
        and not (atom.undistorted and not edits.show_undistorted)
        and atom.key.name not in unmoved
    )
    return PhotoDrawing(
        atoms=atoms,
        bonds=_bonds(atoms, edits, bonded_rows(scene, atoms, bonds, unmoved))
        if edits.show_bonds
        else (),
        cell=scene.cell,
        show_cell=edits.show_cell,
        cell_line_pt=edits.cell_line_pt,
        cell_color=edits.cell_color,
        lighting=edits.lighting,
        boundary=edits.boundary,
        across=edits.across,
        endless=endless,
        arrows=spin_arrows(scene, edits, atoms),
        surfaces=drawn_surfaces(scene, edits),
        polyhedra=drawn_polyhedra(scene, edits, atoms),
    )


def styled(atom: PhotoAtom, style: AtomStyle | None) -> PhotoAtom:
    """``atom`` with the parts that ``style`` sets."""

    if style is None:
        return atom
    return replace(
        atom,
        radius=atom.radius if style.radius is None else style.radius,
        color=atom.color if style.color is None else style.color,
        opacity=atom.opacity if style.opacity is None else style.opacity,
    )


def as_styled(atom: PhotoAtom, edits: PhotoEdits, own: AtomStyle | None = None) -> PhotoAtom:
    """``atom`` in its group's style, and then in its ``own``."""

    atom = styled(atom, edits.groups.get(atom.group))
    if atom.undistorted:
        atom = replace(atom, opacity=edits.undistorted_opacity)
        atom = styled(atom, edits.groups.get(atom.styled_as))
    return styled(atom, own)


def _bonds(
    atoms: Sequence[PhotoAtom], edits: PhotoEdits, pairs: Iterable[tuple[int, int]]
) -> tuple[PhotoBond, ...]:
    """The bonds between the ``pairs`` of rows of ``atoms``, as they are drawn.

    A bond is as faint as the fainter of its atoms.
    """

    radii = np.array([atom.radius for atom in atoms])
    bonds = []
    for first, second in pairs:
        one, other = atoms[first], atoms[second]
        if pair_of(one.key, other.key) in edits.hidden_bonds:
            continue
        style = edits.bonds.get(pair_of(one.group, other.group), BondStyle())
        if not style.shown:
            continue
        bonds.append(
            PhotoBond(
                first=first,
                second=second,
                radius=(
                    float(default_bond_radii(radii[first], radii[second]))
                    if style.radius is None
                    else style.radius
                ),
                first_color=style.color or one.color,
                second_color=style.color or other.color,
                opacity=min(one.opacity, other.opacity),
            )
        )
    return tuple(bonds)


def default_longest(scene: PhotoScene, groups: Pair) -> float:
    """How far apart atoms of two groups still bond when no length is set, in Å."""

    symbols = {atom.group: atom.symbol for atom in scene.atoms}
    return BOND_REACH * float(sum(covalent_radii[atomic_numbers[symbols[g]]] for g in groups))


def _bonding_groups(scene: PhotoScene) -> dict[Pair, None]:
    """The pairs of groups whose atoms bond without edits."""

    return dict.fromkeys(
        pair_of(scene.atoms[row].group, scene.atoms[other].group)
        for row, bonds in enumerate(bonds_of(scene, PhotoEdits()))
        for other, _step in bonds
    )


def bonded_groups(scene: PhotoScene) -> list[Pair]:
    """Every pair of groups whose atoms may bond, those that do without edits first."""

    groups = list(
        dict.fromkeys(atom.group for atom in scene.atoms if atom.symbol in atomic_numbers)
    )
    bonding = _bonding_groups(scene)
    every = (pair_of(one, other) for one, other in combinations_with_replacement(groups, 2))
    return [*bonding, *(groups for groups in every if groups not in bonding)]


def default_polyhedra(scene: PhotoScene, centre: str, neighbour: str = "") -> PolyhedraStyle:
    """The polyhedra about ``centre`` as they start: out to the atoms it bonds to.

    Without a ``neighbour`` their corners are at a group that ``centre`` bonds to, another
    than its own if there is one.
    """

    if not neighbour:
        bonded = [
            one if other == centre else other
            for one, other in _bonding_groups(scene)
            if centre in (one, other)
        ]
        choices = bonded or centre_groups(scene)
        neighbour = next((group for group in choices if group != centre), centre)
    longest = default_longest(scene, pair_of(centre, neighbour))
    # Shown to 2 decimals, so set to 2: typing the same number again changes nothing. Rounded
    # up, as the longest bond is to be within it.
    return PolyhedraStyle(neighbour, math.ceil(100.0 * longest) / 100.0)


def undistorted_atoms(
    undistorted: UndistortedAtoms,
    relaxed: Sequence[PhotoAtom],
    looks: Sequence[PhotoAtom],
    cell: tuple[Vector, Vector, Vector],
) -> list[PhotoAtom]:
    """The undistorted atoms of a scene, each beside the ``relaxed`` atom it is compared with.

    It looks like that atom, whatever its own label. ``looks`` gives the symbol, colour and
    radius of one with no counterpart.
    """

    atoms = []
    for number, (place, row, look) in enumerate(
        zip(undistorted.fractional_positions, undistorted.partners, looks, strict=True), start=1
    ):
        partner = None if row is None else relaxed[row]
        if partner is None:
            position = _vector(np.asarray(place) @ np.asarray(cell))
            name, moved = f"#{number} {look.group}, undistorted, unmatched", None
        else:
            at = cartesian_to_fractional(partner.position, cell)
            step = np.asarray(nearest_image_cartesian_delta(place, at, cell))
            position = _vector(np.asarray(partner.position) + step)
            name, moved = f"{partner.key.name}, undistorted", float(np.linalg.norm(step))
        atoms.append(
            replace(
                look if partner is None else partner,
                position=position,
                key=AtomKey(name),
                undistorted=True,
                partner=None if partner is None else partner.key.name,
                moved=moved,
                spin=None,
            )
        )
    return atoms


def on_page(camera: PhotoCamera, points: np.ndarray) -> np.ndarray:
    """Where ``points`` are drawn, in mm right of and above the page's centre."""

    offsets = np.asarray(points, dtype=float).reshape(-1, 3) - np.asarray(camera.focus)
    return camera.mm_per_ang * offsets @ np.column_stack(view_axes(camera))


def picked(
    drawn: PhotoDrawing, camera: PhotoCamera, right_mm: float, up_mm: float, slack_mm: float
) -> PhotoAtom | PhotoBond | None:
    """What is drawn frontmost at a point of the page, or ``None``.

    The point is in mm right of and above the page's centre. Where nothing is
    drawn, a bond passing within ``slack_mm`` is picked, so a thin one is easy to click.
    """

    right, up = view_axes(camera)
    toward = np.asarray(camera.direction)
    point = np.asarray(camera.focus) + (right_mm * right + up_mm * up) / camera.mm_per_ang
    found: list[tuple[bool, float, PhotoAtom | PhotoBond]] = []
    for atom in drawn.atoms:
        depth = _FRONTS[atom.shape](point - np.asarray(atom.position), toward, atom.radius)
        if depth is not None:
            found.append((atom.on_top, depth, atom))
    if drawn.bonds:
        beside = _beside_bonds(drawn, camera, np.array([right_mm, up_mm]))
        widths = np.array([bond.radius for bond in drawn.bonds]) * camera.mm_per_ang
        for row in np.flatnonzero(beside <= widths):
            depth = _tube_front(drawn, drawn.bonds[row], point, toward)
            if depth is not None:
                found.append((False, depth, drawn.bonds[row]))
        if not found and beside.min() <= slack_mm:
            return drawn.bonds[int(beside.argmin())]
    return max(found, key=lambda entry: entry[:2])[2] if found else None


def _beside_bonds(drawn: PhotoDrawing, camera: PhotoCamera, place: np.ndarray) -> np.ndarray:
    """How far from ``place`` each bond's axis passes on the page, in mm."""

    places = on_page(camera, np.array([atom.position for atom in drawn.atoms]))
    starts = places[[bond.first for bond in drawn.bonds]]
    axes = places[[bond.second for bond in drawn.bonds]] - starts
    shares = np.einsum("ij,ij->i", place - starts, axes) / np.maximum(
        np.einsum("ij,ij->i", axes, axes), 1e-12
    )
    return np.linalg.norm(starts + np.clip(shares, 0.0, 1.0)[:, None] * axes - place, axis=1)


# Each of these gives how far from ``point`` towards the viewer a line of sight meets the
# front of a shape, or ``None`` where it misses it.


def _sphere_front(point: np.ndarray, toward: np.ndarray, radius: float) -> float | None:
    nearest = -float(point @ toward)
    beside = float(point @ point) - nearest**2
    return nearest + math.sqrt(radius**2 - beside) if beside <= radius**2 else None


def _diamond_front(point: np.ndarray, toward: np.ndarray, radius: float) -> float | None:
    """For an octahedron with its corners ``radius`` along each axis: eight faces."""

    room = radius - _DIAMOND_NORMALS @ point
    slopes = _DIAMOND_NORMALS @ toward
    if np.any(room[np.abs(slopes) < 1e-12] < 0.0):
        return None
    front = float((room[slopes >= 1e-12] / slopes[slopes >= 1e-12]).min())
    back = float((room[slopes <= -1e-12] / slopes[slopes <= -1e-12]).max())
    return front if front >= back else None


def edge_of(atom: PhotoAtom, camera: PhotoCamera, right: float, up: float) -> float:
    """How far from its middle an atom's outline is, in Å, in a direction on the page."""

    away = right * view_axes(camera)[0] + up * view_axes(camera)[1]
    length = float(np.linalg.norm(away))
    if atom.shape != "diamond" or length < 1e-12:
        return atom.radius
    away = away / length
    towards = np.asarray(camera.direction)
    # Points of the page are lines through the octahedron |x| + |y| + |z| ≤ radius. One
    # just touches it where the sum, least where some coordinate is 0, is the radius.
    turns = [-away[axis] / towards[axis] for axis in range(3) if abs(towards[axis]) > 1e-12]
    return atom.radius / min(float(np.abs(away + turn * towards).sum()) for turn in turns)


_DIAMOND_NORMALS = np.array(list(product((-1.0, 1.0), repeat=3)))
_FRONTS = {"sphere": _sphere_front, "diamond": _diamond_front}


def _tube_front(
    drawn: PhotoDrawing, bond: PhotoBond, point: np.ndarray, toward: np.ndarray
) -> float | None:
    """For a bond's tube as drawn, open and trimmed to its atoms."""

    first, second = drawn.atoms[bond.first], drawn.atoms[bond.second]
    start = np.asarray(first.position)
    axis = np.asarray(second.position) - start
    length = float(np.linalg.norm(axis))
    if length < 1e-12:
        return None
    axis = axis / length
    trims = bond_trims(np.array(first.radius), np.array(second.radius), np.array(length))
    along, slope = float((point - start) @ axis), float(toward @ axis)
    offset, across = point - start - along * axis, toward - slope * axis
    # Where the line is the tube's radius from its axis: a t² + 2 b t + c = 0.
    a, b = float(across @ across), float(offset @ across)
    c = float(offset @ offset) - bond.radius**2
    if a < 1e-12 or b * b < a * c:
        return None
    root = math.sqrt(b * b - a * c)
    for depth in ((-b + root) / a, (-b - root) / a):
        if float(trims[0]) <= along + depth * slope <= length - float(trims[1]):
            return depth
    return None


def view_axes(camera: PhotoCamera) -> tuple[np.ndarray, np.ndarray]:
    """The unit vectors that point right and up on the page."""

    up = np.asarray(camera.up)
    return np.cross(up, np.asarray(camera.direction)), up


def looking_from(direction: Sequence[float], up: Sequence[float]) -> PhotoCamera:
    """A camera on the ``direction`` side with ``up`` as near upwards as it can be."""

    towards = _unit(np.asarray(direction, dtype=float))
    upwards = np.asarray(up, dtype=float)
    upwards = _unit(upwards - np.dot(upwards, towards) * towards)
    return PhotoCamera(_vector(towards), _vector(upwards), (0.0, 0.0, 0.0), 1.0)


def looking_along(scene: PhotoScene, axis: int) -> PhotoCamera:
    """A camera looking along lattice vector ``axis``, with another lattice vector upwards.

    ``c`` points up when looking along ``a`` or ``b``, and ``a`` when looking along ``c``,
    as in the structure viewer, unless the two vectors are nearly parallel.
    """

    vectors = [_unit(np.asarray(vector, dtype=float)) for vector in scene.cell]
    others = {0: (2, 1), 1: (2, 0), 2: (0, 1)}[axis]
    up = next(
        (
            vectors[other]
            for other in others
            if abs(float(np.dot(vectors[axis], vectors[other]))) < _MOST_ALIGNED_UP
        ),
        vectors[others[-1]],
    )
    return looking_from(vectors[axis], up)


def fitted(
    camera: PhotoCamera, scene: PhotoDrawing, width_mm: float, height_mm: float
) -> PhotoCamera:
    """``camera`` moved and zoomed so all of ``scene`` is centred on the page and fills it."""

    right, up = view_axes(camera)
    low, high, depth = _extent(camera, scene)
    middle = 0.5 * (low + high)
    span = np.maximum(high - low, 1e-6)
    return replace(
        camera,
        focus=_vector(middle[0] * right + middle[1] * up + depth * np.asarray(camera.direction)),
        mm_per_ang=_FIT_SHARE * float(min(width_mm / span[0], height_mm / span[1])),
    )


def extent_mm(
    camera: PhotoCamera, scene: PhotoDrawing
) -> tuple[tuple[float, float], tuple[float, float]]:
    """How far ``scene`` reaches left and right of the page's centre, and below and above it."""

    # These edges have a width on the page, whatever the zoom.
    edges = scene.show_cell or scene.polyhedra
    line_mm = scene.cell_line_pt * MM_PER_PT if edges else 0.0
    low, high, _depth = _extent(camera, scene, 0.5 * line_mm / camera.mm_per_ang)
    centre = np.asarray(camera.focus) @ np.column_stack(view_axes(camera))
    (left, below), (right, above) = ((side - centre) * camera.mm_per_ang for side in (low, high))
    return (float(left), float(right)), (float(below), float(above))


def _extent(
    camera: PhotoCamera, scene: PhotoDrawing, cell_radius: float = 0.0
) -> tuple[np.ndarray, np.ndarray, float]:
    """The least and greatest reach right and up of ``scene``, and its middle's depth, in Å.

    The edges of the cell and of polyhedra are ``cell_radius`` thick, from their middle.
    """

    right, up = view_axes(camera)
    points = np.array([atom.position for atom in scene.atoms], dtype=float).reshape(-1, 3)
    radii = np.array([atom.radius for atom in scene.atoms], dtype=float)
    for bond in scene.bonds:
        # A bond may be thicker than the atoms it joins.
        for row in (bond.first, bond.second):
            radii[row] = max(radii[row], bond.radius)
    if scene.show_cell or not len(points):
        corners = np.array(
            [[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], dtype=float
        ) @ np.asarray(scene.cell, dtype=float)
        points = np.vstack([points, corners])
        radii = np.concatenate([radii, np.full(len(corners), cell_radius)])
    if scene.arrows:
        ends = np.array([end for arrow in scene.arrows for end in (arrow.start, arrow.end)])
        points = np.vstack([points, ends])
        radii = np.concatenate([radii, np.repeat([a.head_radius for a in scene.arrows], 2)])
    if scene.surfaces:
        corners = boundary_corners(scene.cell, scene.boundary)
        points = np.vstack([points, corners])
        radii = np.concatenate([radii, np.zeros(len(corners))])
    if scene.polyhedra:
        corners = np.array([corner for shape in scene.polyhedra for corner in shape.corners])
        points = np.vstack([points, corners])
        radii = np.concatenate([radii, np.full(len(corners), cell_radius)])
    across = points @ np.column_stack([right, up])
    low = (across - radii[:, None]).min(axis=0)
    high = (across + radii[:, None]).max(axis=0)
    direction = np.asarray(camera.direction)
    # On the plane through the middle of the structure, so depth stays balanced about it.
    depth = 0.5 * float((points @ direction).min() + (points @ direction).max())
    return low, high, depth


def turned(camera: PhotoCamera, right_deg: float, up_deg: float) -> PhotoCamera:
    """``camera`` after the structure is turned to the right and upwards about its focus."""

    right, up = view_axes(camera)
    direction = np.asarray(camera.direction)
    yaw, pitch = math.radians(-right_deg), math.radians(-up_deg)
    towards = direction * math.cos(yaw) + right * math.sin(yaw)
    towards_after = towards * math.cos(pitch) + up * math.sin(pitch)
    up_after = up * math.cos(pitch) - towards * math.sin(pitch)
    turned_view = looking_from(towards_after, up_after)
    return replace(camera, direction=turned_view.direction, up=turned_view.up)


def turned_about(camera: PhotoCamera, axis: int, angle_deg: float) -> PhotoCamera:
    """``camera`` after the structure is turned about its own Cartesian ``axis``.

    The line turned about passes through the focus. The structure turns anticlockwise seen
    from the axis's tip.
    """

    from scipy.spatial.transform import Rotation

    # To the structure, the reader goes round the axis the other way.
    around = Rotation.from_euler("xyz"[axis], -angle_deg, degrees=True)
    view = looking_from(around.apply(camera.direction), around.apply(camera.up))
    return replace(camera, direction=view.direction, up=view.up)


def at_angles(camera: PhotoCamera, angles_deg: Vector) -> PhotoCamera:
    """``camera`` with the structure turned about its focus to the angles given.

    From the Cartesian x axis pointing right, y up and z at the reader, the structure turns
    about the page's own x, then y, then z axis, anticlockwise seen from the axis's tip.
    This is ASE's ``rotation="10x,20y,30z"``.
    """

    from scipy.spatial.transform import Rotation

    _right, up, direction = Rotation.from_euler("xyz", angles_deg, degrees=True).as_matrix()
    view = looking_from(direction, up)
    return replace(camera, direction=view.direction, up=view.up)


def view_angles(camera: PhotoCamera) -> Vector:
    """The angles in degrees that ``at_angles`` turns the structure to for this view.

    y is from -90 to 90. At either end x and z turn about the same line, and x is 0.
    """

    right, up = view_axes(camera)
    minus_sin_y, sin_x, cos_x = camera.direction
    cos_y = math.hypot(sin_x, cos_x)
    y = math.atan2(-minus_sin_y, cos_y)
    if cos_y < _LEAST_COSINE:
        x, z = 0.0, math.atan2(-right[1], up[1])
    else:
        x, z = math.atan2(sin_x, cos_x), math.atan2(up[0], right[0])
    return (math.degrees(x), math.degrees(y), math.degrees(z))


def moved(camera: PhotoCamera, right_mm: float, up_mm: float) -> PhotoCamera:
    """``camera`` after the structure is moved on the page."""

    right, up = view_axes(camera)
    shift = (right_mm * right + up_mm * up) / camera.mm_per_ang
    return replace(camera, focus=_vector(np.asarray(camera.focus) - shift))


def zoomed(camera: PhotoCamera, factor: float, right_mm: float, up_mm: float) -> PhotoCamera:
    """``camera`` with the structure ``factor`` times larger about a point of the page.

    The point is given in mm to the right of and above the page's centre, and what is
    drawn there stays there.
    """

    closer = replace(camera, mm_per_ang=camera.mm_per_ang * factor)
    return moved(closer, right_mm * (1.0 - factor), up_mm * (1.0 - factor))
