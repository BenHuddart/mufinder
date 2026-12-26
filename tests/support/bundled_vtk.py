"""Keep the tests to the VTK modules that the packaged application holds.

The release bundle leaves out the VTK modules nobody uses. Without this, a feature
that starts to use one passes every test and fails only once installed.
"""

from __future__ import annotations

from collections.abc import Sequence
from importlib.abc import MetaPathFinder
from importlib.machinery import ModuleSpec
from pathlib import Path
import runpy
import sys
from types import ModuleType

BUNDLE_CONTENTS = (
    Path(__file__).resolve().parents[2] / "packaging" / "pyinstaller" / "bundle_contents.py"
)


class _BundledVtkOnly(MetaPathFinder):
    def __init__(self, bundled: frozenset[str]) -> None:
        self._bundled = bundled

    def find_spec(
        self,
        fullname: str,
        path: Sequence[str] | None = None,
        target: ModuleType | None = None,
    ) -> ModuleSpec | None:
        package, _, name = fullname.partition(".")
        if package == "vtkmodules" and name.startswith("vtk") and name not in self._bundled:
            raise ImportError(
                f"{fullname} is not in the packaged application. If MuFinder needs it, add "
                "it to VTK_MODULES in packaging/pyinstaller/bundle_contents.py."
            )
        return None


def import_bundled_vtk_only() -> None:
    """Refuse every VTK module left out of the bundle, for the rest of this process."""

    # VTK puts an import hook of its own first when it is imported; this must precede it.
    import vtkmodules  # noqa: F401

    if not any(isinstance(finder, _BundledVtkOnly) for finder in sys.meta_path):
        contents = runpy.run_path(str(BUNDLE_CONTENTS))
        sys.meta_path.insert(0, _BundledVtkOnly(frozenset(contents["VTK_MODULES"])))
