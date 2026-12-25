"""Telling whether a photo is still what the project has, and updating it."""

from __future__ import annotations

from dataclasses import replace
import json

import numpy as np
import pytest

from mufinder.domain.charge_states import POSITIVE_MUON_CHARGE_STATE
from mufinder.domain.enums import WorkflowStage
from mufinder.domain.models import Job, MuonSite, StoppingSite, Structure
from mufinder.domain.photos import (
    LIGHTING_STYLES,
    AtomKey,
    AtomStyle,
    PhotoEdits,
    PhotoScene,
    PhotoSource,
    PhotoState,
)
from mufinder.science.photo_scene import undistorted_atoms
from mufinder.science.relaxation_analysis import analyze_displacements, undistorted_positions
from mufinder.persistence.photo_codec import figure_from_dict, figure_to_dict
from mufinder.services.photo_sources import PhotoSources
from tests.support.photo_fakes import photo_figure
from tests.support.muon_sites import (
    POSITIVE_RELAXATION_CALC_TYPE,
    attach_completed_relaxation_result,
    bind_muon_relaxation_row,
    host_project,
)
from tests.support.photo_fakes import photo_atom

pytestmark = pytest.mark.unit


def _symbols(species):
    """What the structure viewer draws: a muon is ``X``."""

    return ["X" if label == "H:mu" else label for label in species]


def _looks(species):
    return [photo_atom(symbol, (0.0, 0.0, 0.0)) for symbol in _symbols(species)]


def _atoms(structure: Structure):
    positions = np.array(structure.fractional_positions) @ np.array(structure.lattice_vectors)
    return tuple(
        photo_atom(symbol, tuple(map(float, position)), key=AtomKey(f"#{number} {symbol}"))
        for number, (symbol, position) in enumerate(
            zip(_symbols(structure.species), positions, strict=True), start=1
        )
    )


def _of(kind, record_id, atoms) -> PhotoSource:
    return PhotoSource(kind, str(record_id), tuple(atom.key.name for atom in atoms))


def _scene(structure: Structure, *extra) -> PhotoScene:
    """A scene of ``structure``, and of markers given as a kind, a record's id and a place."""

    atoms, cell = _atoms(structure), np.array(structure.lattice_vectors)
    markers = [
        photo_atom("", tuple(map(float, np.array(place) @ cell)), key=AtomKey(f"#{n} Marker"))
        for n, (_kind, _id, place) in enumerate(extra, start=1)
    ]
    sources = [_of("structure", structure.id, atoms)]
    sources += [_of(kind, i, [m]) for (kind, i, _p), m in zip(extra, markers, strict=True) if kind]
    return PhotoScene(
        (*atoms, *markers), tuple(tuple(map(float, row)) for row in cell), sources=tuple(sources)
    )


@pytest.fixture
def project(tmp_path):
    _service, document, host = host_project(tmp_path)
    return document, host


def test_only_a_change_of_geometry_makes_a_photo_out_of_date(project) -> None:
    document, host = project
    scene = PhotoSources(document).linked(_scene(host))

    def state():
        return PhotoSources(document).check(scene.sources).state

    assert state() is PhotoState.CURRENT
    host.label = "Another name"
    host.properties["atomic_spins"] = [1.0]
    assert state() is PhotoState.CURRENT
    host.fractional_positions[0][0] += 0.01
    assert state() is PhotoState.OUT_OF_DATE
    host.fractional_positions[0][0] -= 0.01
    del document.structures[host.id]
    assert state() is PhotoState.SOURCE_DELETED


def test_what_is_not_shown_as_the_project_has_it_is_not_linked(project) -> None:
    document, host = project
    other = replace(host, fractional_positions=[[0.4, 0.4, 0.4]] * len(host.species))
    for scene in (
        _scene(other),
        _scene(replace(host, species=["Ge"] * len(host.species))),
        _scene(replace(host, lattice_vectors=(1.1 * np.array(host.lattice_vectors)).tolist())),
        _scene(
            Structure(
                species=["Si"], fractional_positions=[[0, 0, 0]], lattice_vectors=np.eye(3).tolist()
            )
        ),
    ):
        linked = PhotoSources(document).linked(scene)
        assert linked.sources == ()
        check = PhotoSources(document).check(linked.sources, len(scene.atoms))
        assert (check.state, check.can_update) == (PhotoState.NOT_LINKED, False)


@pytest.mark.parametrize(
    ("label", "symbol", "state"),
    [
        ("Fe:1", "Fe", PhotoState.CURRENT),
        # The structure viewer draws a muon as X, and CASTEP's output lists it as hydrogen.
        ("H:mu", "X", PhotoState.CURRENT),
        ("Li:mu", "X", PhotoState.CURRENT),
        ("H:mu", "H", PhotoState.CURRENT),
        ("H", "X", PhotoState.NOT_LINKED),
    ],
)
def test_a_species_label_is_linked_as_it_is_drawn(project, label, symbol, state) -> None:
    document, host = project
    host.species, host.fractional_positions = ["Si", label], [[0, 0, 0], [0.5, 0.5, 0.5]]
    linked = PhotoSources(document).linked(_scene(replace(host, species=["Si", symbol])))
    assert PhotoSources(document).check(linked.sources).state is state


def test_an_update_moves_the_atoms_and_keeps_the_edits(project) -> None:
    document, host = project
    scene = PhotoSources(document).linked(_scene(host))
    key = scene.atoms[0].key
    edits = PhotoEdits(atoms={key: AtomStyle(radius=2.0)}, lighting=LIGHTING_STYLES["glossy"])
    host.fractional_positions[0][2] += 0.02
    sources = PhotoSources(document)
    assert sources.check(scene.sources).can_update
    update = sources.updated(scene, edits, _looks)
    assert (update.edits, update.lost) == (edits, ())
    assert update.scene.atoms[0].position == pytest.approx(_atoms(host)[0].position)
    assert PhotoSources(document).check(update.scene.sources).state is PhotoState.CURRENT


def test_atoms_gone_take_their_edits_along(project) -> None:
    document, host = project
    host.species, host.fractional_positions = ["Si", "O"], [[0, 0, 0], [0.5, 0.5, 0.5]]
    scene = PhotoSources(document).linked(_scene(host))
    host.species, host.fractional_positions = ["Si"], [[0, 0, 0]]
    edits = PhotoEdits(atoms={AtomKey("#2 O"): AtomStyle(radius=2.0)})
    update = PhotoSources(document).updated(scene, edits, _looks)
    assert update.lost == ("the style of #2 O",)
    assert update.edits.atoms == {}
    assert [atom.key.name for atom in update.scene.atoms] == ["#1 Si"]


def test_each_kind_of_muon_is_followed_by_itself(project) -> None:
    document, host = project
    generated = MuonSite(label="Mu1", initial_fractional_position=[0.1, 0.2, 0.3])
    stopping = StoppingSite(name="Site 1", fractional_position=[0.4, 0.2, 0.3])
    document.sites[generated.id] = generated
    elsewhere = StoppingSite(name="Site 2", fractional_position=[0.8, 0.8, 0.8])
    for site in (stopping, elsewhere):
        document.stopping_sites[site.id] = site
    job = Job(
        label="mu1",
        workflow_stage=WorkflowStage.MUON_RELAXATION,
        calc_type=POSITIVE_RELAXATION_CALC_TYPE,
    )
    document.jobs[job.id] = job
    attach_completed_relaxation_result(document, host, generated, job, position=(0.7, 0.2, 0.3))
    bind_muon_relaxation_row(document, generated, job, POSITIVE_MUON_CHARGE_STATE)
    scene = _scene(
        host,
        ("muon_site", generated.id, (0.1, 0.2, 0.3)),
        ("stopping_site", stopping.id, (0.4, 0.2, 0.3)),
        ("relaxation", job.id, (0.7, 0.2, 0.3)),
        (None, None, (0.9, 0.9, 0.9)),
        # Drawn at a symmetry copy of the site, so it does not follow it.
        ("stopping_site", elsewhere.id, (0.6, 0.2, 0.3)),
    )
    linked = PhotoSources(document).linked(scene)
    assert [source.kind for source in linked.sources] == [
        "structure",
        "muon_site",
        "stopping_site",
        "relaxation",
    ]
    assert PhotoSources(document).check(linked.sources, len(linked.atoms)).unlinked == 2

    stopping.fractional_position = [0.45, 0.2, 0.3]
    relaxed = document.structures[
        document.results[
            document.runs[generated.relaxation_run_id].result_id
        ].derived_structure_ids[0]
    ]
    relaxed.fractional_positions[-1] = [0.72, 0.2, 0.3]
    update = PhotoSources(document).updated(linked, PhotoEdits(), _looks)
    a = float(np.linalg.norm(host.lattice_vectors[0]))
    moves = [
        np.linalg.norm(np.subtract(now.position, before.position)) / a
        for now, before in zip(update.scene.atoms, linked.atoms, strict=True)
    ]
    assert moves[-5:] == pytest.approx([0.0, 0.05, 0.02, 0.0, 0.0], abs=1e-6)
    assert PhotoSources(document).check(update.scene.sources).state is PhotoState.CURRENT

    # A site that no longer stands for a cluster is as good as deleted; the rest still updates.
    stopping.stale_reason = "The grouping changed"
    host.fractional_positions[0][0] += 0.01
    check = PhotoSources(document).check(update.scene.sources)
    assert (check.state, check.can_update) == (PhotoState.SOURCE_DELETED, True)
    again = PhotoSources(document).updated(update.scene, PhotoEdits(), _looks)
    check = PhotoSources(document).check(again.scene.sources)
    assert (check.state, check.can_update) == (PhotoState.SOURCE_DELETED, False)


def test_undistorted_positions_are_worked_out_again(project) -> None:
    document, host = project
    host.species, host.fractional_positions = ["Si", "Si"], [[0, 0, 0], [0.5, 0.5, 0.5]]
    relaxed = replace(
        host,
        id=MuonSite().id,
        species=["Si", "Si", "H:mu"],
        fractional_positions=[[0.01, 0, 0], [0.5, 0.5, 0.5], [0.25, 0.25, 0.25]],
    )
    document.structures[relaxed.id] = relaxed
    result = analyze_displacements(
        relaxed_structure=relaxed,
        comparison_structure=host,
        muon_fractional_position=(0.25, 0.25, 0.25),
    )
    scene = _scene(relaxed)
    layer = undistorted_atoms(
        undistorted_positions(relaxed, result, host.id),
        scene.atoms,
        _looks(result.comparison_structure.species),
        scene.cell,
    )
    scene = PhotoSources(document).linked(
        replace(
            scene,
            atoms=(*scene.atoms, *layer),
            sources=(*scene.sources, _of("undistorted", host.id, layer)),
        )
    )
    assert [source.kind for source in scene.sources] == ["structure", "undistorted"]
    host.fractional_positions[0] = [0.03, 0, 0]
    update = PhotoSources(document).updated(scene, PhotoEdits(), _looks)
    a = float(np.linalg.norm(host.lattice_vectors[0]))
    moved = {atom.partner: atom.moved / a for atom in update.scene.atoms if atom.undistorted}
    assert moved == pytest.approx({"#1 Si": 0.02, "#2 Si": 0.0}, abs=1e-6)
    assert PhotoSources(document).check(update.scene.sources).state is PhotoState.CURRENT

    # Only the relaxed atoms are in another order, but both layers have new names.
    relaxed.species, relaxed.fractional_positions = (
        ["H:mu", "Si", "Si"],
        [[0.25, 0.25, 0.25], [0.01, 0, 0], [0.5, 0.5, 0.5]],
    )
    update = PhotoSources(document).updated(update.scene, PhotoEdits(), _looks)
    figure = replace(photo_figure(), scene=update.scene, edits=update.edits)
    assert figure_from_dict(json.loads(json.dumps(figure_to_dict(figure)))) == figure
    assert update.scene.sources[1].atoms == ("#2 Si, undistorted", "#3 Si, undistorted")

    # Each needs the other, so neither changes alone.
    relaxed.fractional_positions[0] = [0.02, 0, 0]
    del document.structures[host.id]
    check = PhotoSources(document).check(update.scene.sources)
    assert (check.state, check.can_update) == (PhotoState.SOURCE_DELETED, False)


@pytest.mark.parametrize("name", ["atomic_spins", "initial_magnetic_moments"])
def test_spins_are_followed_where_the_figure_draws_the_structure_s_own(project, name) -> None:
    document, host = project
    plain = _scene(host)
    host.properties[name] = [1.0] + [0.0] * (len(host.species) - 1)

    def linked(spin) -> PhotoScene:
        atoms = (replace(plain.atoms[0], spin=(0.0, 0.0, spin)), *plain.atoms[1:])
        return PhotoSources(document).linked(replace(plain, atoms=atoms))

    own, of_a_page, without = linked(1.0), linked(2.0), PhotoSources(document).linked(plain)
    host.properties[name][0] = -1.0
    states = [PhotoSources(document).check(s.sources).state for s in (own, of_a_page, without)]
    assert states == [PhotoState.OUT_OF_DATE, PhotoState.CURRENT, PhotoState.CURRENT]
    update = PhotoSources(document).updated(own, PhotoEdits(), _looks)
    assert update.scene.atoms[0].spin == (0.0, 0.0, -1.0)
    assert PhotoSources(document).check(update.scene.sources).state is PhotoState.CURRENT
