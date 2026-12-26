"""What the packaged application holds and leaves out, read by ``mufinder.spec``.

VTK is most of the bundle, and MuFinder uses about a quarter of its modules. PyVista
looks its VTK modules up by name at run time, so PyInstaller cannot find them itself.
"""

from __future__ import annotations

#: The VTK modules in the bundle. The native libraries they link to follow by themselves.
#: The test suite refuses to import any other (``tests/support/bundled_vtk.py``): a
#: feature that needs one adds it here.
VTK_MODULES = (
    "vtkChartsCore",
    "vtkCommonColor",
    "vtkCommonCore",
    "vtkCommonDataModel",
    "vtkCommonExecutionModel",
    "vtkCommonMath",
    "vtkCommonMisc",
    "vtkCommonSystem",
    "vtkCommonTransforms",
    "vtkFiltersCore",
    "vtkFiltersExtraction",
    "vtkFiltersGeneral",
    "vtkFiltersGeometry",
    "vtkFiltersHybrid",
    "vtkFiltersPython",
    "vtkFiltersSources",
    "vtkFiltersVerdict",
    "vtkIOCore",
    "vtkIOImage",
    "vtkImagingCore",
    "vtkImagingMath",
    "vtkImagingSources",
    "vtkInteractionStyle",
    "vtkInteractionWidgets",
    "vtkParallelCore",
    "vtkPythonContext2D",
    "vtkRenderingAnnotation",
    "vtkRenderingContext2D",
    "vtkRenderingContextOpenGL2",
    "vtkRenderingCore",
    "vtkRenderingFreeType",
    "vtkRenderingHyperTreeGrid",
    "vtkRenderingLabel",
    "vtkRenderingMatplotlib",
    "vtkRenderingOpenGL2",
    "vtkRenderingUI",
    "vtkRenderingVolume",
    "vtkRenderingVolumeOpenGL2",
    "vtkViewsContext2D",
    "vtkViewsCore",
)

#: Pure Python parts of ``vtkmodules`` that PyVista and pyvistaqt import.
VTK_PACKAGES = (
    "vtkmodules.numpy_interface",
    "vtkmodules.qt",
    "vtkmodules.util",
)

#: Modules that a dependency can import but MuFinder never reaches.
EXCLUDED_MODULES = (
    # ``vtk`` imports every VTK module, and so would undo VTK_MODULES.
    "vtk",
    "vtkmodules.all",
    "vtkmodules.gtk",
    "vtkmodules.test",
    "vtkmodules.tk",
    "vtkmodules.util.xarray_support",
    "vtkmodules.web",
    "vtkmodules.wx",
    # PyVista's command line, and what only that imports.
    "cyclopts",
    "pydantic",
    "pygments",
    "pyvista._cli",
    "rich",
    "rich_rst",
    # Optional table support in PyVista and Soprano's scripts.
    "pandas",
    "soprano.scripts",
    # Other toolkits, developer tools and their tests.
    "IPython",
    "ase.gui",
    "docutils",
    "gi",
    "muesr.tests",
    "pytest",
    "setuptools",
    "sphinx",
    "tkinter",
    # Qt modules that only qtpy offers.
    "PySide6.QtDBus",
    "PySide6.QtDataVisualization",
    "PySide6.QtNetwork",
    "PySide6.QtPdf",
    "PySide6.QtQml",
    "PySide6.QtQuick",
)

#: Parts of the names of Qt files that PyInstaller adds for plugins MuFinder does not use:
#: PDF images, the on-screen keyboard (which needs Qt Quick), GTK dialogs, and the
#: translations of Qt's own text, which MuFinder never loads.
_UNUSED_QT_FILES = (
    "qpdf",
    "qtvirtualkeyboard",
    "platformthemes/libqgtk",
    "Qt/translations/",
    "PySide6/translations/",
    "DataVisualization",
    "Pdf",
    "Qml",
    "Quick",
    "VirtualKeyboard",
)


def is_unused_qt_file(bundle_path: str) -> bool:
    """Whether the file at ``bundle_path`` in the bundle belongs to an unused part of Qt."""

    path = bundle_path.replace("\\", "/")
    return "PySide6/" in path and any(part in path for part in _UNUSED_QT_FILES)
