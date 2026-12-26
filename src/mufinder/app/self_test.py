"""Check that an installed MuFinder is complete, for the release and preview builds.

A packaged application holds only the modules its build collected, so a missing one shows
up as an import error in a user's hands. ``mufinder --self-test REPORT`` runs this in the
started application and exits. A windowed Windows program has no console, so the outcome
is written to ``REPORT`` as well as being the exit code.
"""

from __future__ import annotations

from collections.abc import Callable
import importlib
from importlib.util import find_spec
import logging
from pathlib import Path
import pkgutil
import sys
import traceback

from mufinder._version import current_version

_LOGGER = logging.getLogger(__name__)

#: Third-party modules that MuFinder imports only once a feature is used.
LAZY_MODULES = (
    "ase.build",
    "ase.calculators.singlepoint",
    "ase.constraints",
    "ase.io",
    "ase.mep",
    "ase.neighborlist",
    "lfclib",
    "matplotlib.backends.backend_pdf",
    "matplotlib.backends.backend_qtagg",
    "matplotlib.backends.backend_svg",
    "mulfc",
    "paramiko",
    "pyvista",
    "pyvistaqt",
    "scipy.cluster",
    "scipy.fft",
    "scipy.ndimage",
    "scipy.optimize",
    "scipy.sparse.csgraph",
    "scipy.spatial.transform",
    "scipy.special",
    "scipy.stats",
    "soprano.analyse.phylogen",
    "soprano.collection",
)
#: Packages of the ``scientific-backends`` extra, which a source install may do without.
#: A packaged application must hold them all.
OPTIONAL_PACKAGES = frozenset({"lfclib", "muesr", "mulfc", "soprano"})


def _load_lazy_modules() -> None:
    """Import each module, and name every one that fails rather than only the first."""

    from mufinder.science._muesr_compat import muesr_imports

    absent = set()
    if not getattr(sys, "frozen", False):
        absent = {package for package in OPTIONAL_PACKAGES if find_spec(package) is None}
    if "lfclib" in absent:
        # muesr's field engine is built on it.
        absent.add("muesr")
    failures = []
    with muesr_imports():
        for name in (*LAZY_MODULES, "muesr.core.sample", "muesr.engines.clfc"):
            if name.partition(".")[0] in absent:
                continue
            try:
                importlib.import_module(name)
            except Exception as exc:  # noqa: BLE001 - reported with the others.
                failures.append(f"{name}: {type(exc).__name__}: {exc}")
    if failures:
        raise ImportError("\n".join(failures))


def _load_vtk_modules() -> None:
    """Load every VTK module there is, and so each native library it links to."""

    import vtkmodules

    names = [
        module.name
        for module in pkgutil.iter_modules(vtkmodules.__path__)
        if module.name.startswith("vtk")
    ]
    if not names:
        raise RuntimeError("no VTK modules were found")
    for name in names:
        importlib.import_module(f"vtkmodules.{name}")


def _read_structure_data() -> None:
    """Use the data files that ASE and spglib read at run time."""

    import spglib
    from ase.spacegroup import crystal

    rutile = crystal(
        ["Ti", "O"],
        [(0, 0, 0), (0.3, 0.3, 0)],
        spacegroup=136,
        cellpar=[4.6, 4.6, 2.95, 90, 90, 90],
    )
    cell = (rutile.cell[:], rutile.get_scaled_positions(), rutile.numbers)
    symmetry = spglib.get_symmetry_dataset(cell)
    if symmetry is None or symmetry.number != 136:
        raise RuntimeError(f"rutile has the wrong symmetry: {symmetry}")


def _draw_structure() -> None:
    """Draw one atom off screen, and the same atom in a structure viewer."""

    from PySide6.QtWidgets import QApplication

    from mufinder.app.atomic_structure_viewer import AtomicStructureViewer
    from mufinder.app.photo_renderer import PhotoRenderer
    from mufinder.domain.models import Structure
    from mufinder.domain.photos import AtomKey, PhotoAtom, PhotoCamera, PhotoDrawing

    lattice = ((4.0, 0.0, 0.0), (0.0, 4.0, 0.0), (0.0, 0.0, 4.0))
    renderer = PhotoRenderer()
    try:
        atom = PhotoAtom(
            "Si", (2.0, 2.0, 2.0), (1.0, 0.0, 0.0), 1.0, key=AtomKey("Si 1"), group="Si"
        )
        renderer.set_scene(PhotoDrawing((atom,), (), lattice))
        camera = PhotoCamera((0.0, 0.0, 1.0), (0.0, 1.0, 0.0), (2.0, 2.0, 2.0), 10.0)
        image = renderer.scene_image(camera, 100, 100, 2.0)
    finally:
        renderer.shutdown()
    if image.pixelColor(50, 50).red() < 100:
        raise RuntimeError("the atom is missing from the off-screen image")

    viewer = AtomicStructureViewer()
    try:
        viewer.resize(400, 400)
        viewer.set_structure(
            Structure(
                lattice_vectors=[list(vector) for vector in lattice],
                species=["Si"],
                fractional_positions=[[0.5, 0.5, 0.5]],
            )
        )
        viewer.show()
        QApplication.processEvents()
        if not viewer.has_drawn_atoms():
            raise RuntimeError("the structure viewer drew no atoms")
    finally:
        viewer.close()


def run_self_test(report: Path, *, draw: bool = True) -> int:
    """Run every check, write the outcome to ``report`` and return the exit code.

    Without ``draw`` nothing is rendered: VTK ends the process where there is no OpenGL.
    A report that cannot be written is a failure too.
    """

    try:
        return _run_checks(report, draw=draw)
    except OSError:
        _LOGGER.exception("The self-test could not write its report to %s", report)
        return 1


def _run_checks(report: Path, *, draw: bool) -> int:

    checks: list[Callable[[], None]] = [
        _load_lazy_modules,
        _load_vtk_modules,
        _read_structure_data,
    ]
    if draw:
        checks.append(_draw_structure)
    lines = [f"MuFinder {current_version()}"]
    failed = False
    for check in checks:
        name = check.__name__.strip("_").replace("_", " ")
        # Written before each check, so the report names one that ends the process.
        report.write_text("\n".join([*lines, f"started: {name}", ""]), encoding="utf-8")
        try:
            check()
        except Exception:  # noqa: BLE001 - every failure belongs in the report.
            failed = True
            lines.append(f"FAILED: {name}\n{traceback.format_exc()}")
        else:
            lines.append(f"passed: {name}")
    report.write_text("\n".join([*lines, ""]), encoding="utf-8")
    return int(failed)
