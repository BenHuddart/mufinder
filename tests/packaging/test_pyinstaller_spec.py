from __future__ import annotations

import ast
import importlib
from pathlib import Path
import runpy

import pytest

from tests.support.bundled_vtk import BUNDLE_CONTENTS


BUNDLED_FONT_ASSETS = [
    "Inter-Regular.ttf",
    "Inter-Medium.ttf",
    "Inter-SemiBold.ttf",
    "Inter-Bold.ttf",
    "Fraunces-Regular.ttf",
    "Fraunces-SemiBold.ttf",
    "Fraunces-Bold.ttf",
    "Inter-OFL.txt",
    "Fraunces-OFL.txt",
]


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _pyinstaller_spec_text() -> str:
    return (_repo_root() / "packaging" / "pyinstaller" / "mufinder.spec").read_text(
        encoding="utf-8"
    )


def test_pyproject_packages_runtime_assets_and_science_data() -> None:
    repo_root = _repo_root()
    pyproject_text = (repo_root / "pyproject.toml").read_text(encoding="utf-8")

    assert (
        '"mufinder.assets" = ["*.png", "*.ico", "*.icns", "*.yaml", "fonts/*.ttf", "fonts/*.txt", "icons/*.svg", "icons/*.txt", "shell/*.sh"]'
        in pyproject_text
    )
    assert '"mufinder.data" = ["*.ini"]' in pyproject_text

    assets_root = repo_root / "src" / "mufinder" / "assets"
    for suffix in ("png", "ico", "icns"):
        assert (assets_root / f"mufinder_logo.{suffix}").is_file()

    # Bundled fonts must ship so typography is identical on every platform.
    fonts_root = assets_root / "fonts"
    for font_name in BUNDLED_FONT_ASSETS:
        assert (fonts_root / font_name).is_file()

    # The shell scripts sent to a cluster are templates loaded at runtime.
    assert sorted((assets_root / "shell").glob("*.sh"))

    assert (repo_root / "src" / "mufinder" / "data" / "isotopes.ini").is_file()


def test_pyinstaller_spec_bundles_mufinder_runtime_assets_and_data() -> None:
    spec_text = _pyinstaller_spec_text()

    assert "if str(src_root) not in sys.path:" in spec_text
    assert "sys.path.insert(0, str(src_root))" in spec_text
    assert "def _module_is_available(module_name: str) -> bool:" in spec_text
    assert "def _require_installed_modules(*module_names: str) -> None:" in spec_text
    assert "PyInstaller build requires installed runtime modules:" in spec_text
    assert 'collect_data_files("mufinder.assets")' in spec_text
    assert 'collect_data_files("mufinder.data")' in spec_text
    assert 'copy_metadata("mufinder")' in spec_text


def test_pyinstaller_spec_bundles_ase_spacegroup_data() -> None:
    spec_text = _pyinstaller_spec_text()

    assert 'collect_data_files("ase")' in spec_text


def test_pyinstaller_spec_bundles_pyvista_and_only_the_vtk_modules_in_use() -> None:
    spec_text = _pyinstaller_spec_text()

    assert 'collect_data_files("pyvista")' in spec_text
    assert 'collect_submodules("pyvista", filter=_is_wanted)' in spec_text
    assert 'collect_submodules("pyvistaqt")' in spec_text
    assert 'contents["VTK_MODULES"]' in spec_text
    assert 'excludes=list(contents["EXCLUDED_MODULES"])' in spec_text
    # Either would bring back every VTK library.
    assert 'collect_submodules("vtkmodules")' not in spec_text
    assert 'collect_dynamic_libs("vtkmodules")' not in spec_text


def test_the_bundle_keeps_what_mufinder_imports() -> None:
    contents = runpy.run_path(str(BUNDLE_CONTENTS))
    vtk_modules, excluded = contents["VTK_MODULES"], contents["EXCLUDED_MODULES"]
    assert list(vtk_modules) == sorted(set(vtk_modules))
    assert "vtk" in excluded

    imported: set[str] = set()
    for source in (_repo_root() / "src" / "mufinder").rglob("*.py"):
        for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                imported.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                imported.add(node.module)
                imported.update(f"{node.module}.{alias.name}" for alias in node.names)

    used_vtk = {name.split(".")[1] for name in imported if name.startswith("vtkmodules.vtk")}
    assert used_vtk and used_vtk <= set(vtk_modules)
    left_out = {
        name
        for name in imported
        if any(name == module or name.startswith(f"{module}.") for module in excluded)
    }
    assert left_out == set()


def test_tests_refuse_a_vtk_module_left_out_of_the_bundle() -> None:
    with pytest.raises(ImportError, match="VTK_MODULES"):
        importlib.import_module("vtkmodules.vtkIOExodus")


@pytest.mark.parametrize(
    ("path", "unused"),
    [
        ("PySide6/Qt/plugins/imageformats/libqpdf.so", True),
        ("PySide6\\plugins\\imageformats\\qpdf.dll", True),
        ("PySide6/Qt/lib/QtQuick.framework/Versions/A/QtQuick", True),
        ("PySide6\\Qt6Qml.dll", True),
        ("PySide6\\translations\\qtbase_de.qm", True),
        ("PySide6/Qt/plugins/platforms/libqcocoa.dylib", False),
        ("PySide6\\Qt6Svg.dll", False),
        ("PySide6/Qt/plugins/imageformats/libqsvg.so", False),
        ("matplotlib/mpl-data/fonts/pdfcorefonts/Quick.afm", False),
    ],
)
def test_only_unused_parts_of_qt_are_left_out(path: str, unused: bool) -> None:
    assert runpy.run_path(str(BUNDLE_CONTENTS))["is_unused_qt_file"](path) is unused


def test_pyinstaller_spec_bundles_the_vector_formats_of_plots() -> None:
    spec_text = _pyinstaller_spec_text()

    assert '"matplotlib.backends.backend_pdf"' in spec_text
    assert '"matplotlib.backends.backend_svg"' in spec_text


def test_macos_bundle_has_the_version_and_no_local_symbols() -> None:
    spec_text = _pyinstaller_spec_text()

    assert "version=app_version" in spec_text
    assert '["strip", "-x", str(copy)]' in spec_text


def test_pyinstaller_spec_bundles_soprano_clustering_modules() -> None:
    spec_text = _pyinstaller_spec_text()

    assert '_optional_collect_data_files("soprano")' in spec_text
    assert '_optional_collect_submodules("soprano")' in spec_text


def test_pyinstaller_spec_bundles_magnetic_field_backend_modules() -> None:
    spec_text = _pyinstaller_spec_text()

    assert '_optional_collect_data_files("muesr")' in spec_text
    assert '_optional_collect_submodules("muesr")' in spec_text
    assert '_optional_collect_submodules("mulfc")' in spec_text
    assert '_module_is_available("lfclib")' in spec_text


def test_pyinstaller_spec_uses_the_platform_icons() -> None:
    spec_text = _pyinstaller_spec_text()

    assert 'build_root = project_root / "packaging" / "build"' in spec_text
    assert 'exe_icon = _build_icon(".ico") if sys.platform.startswith("win") else None' in spec_text
    assert "icon=exe_icon" in spec_text
    assert 'shutil.copyfile(assets_root / f"mufinder_logo{extension}", output)' in spec_text
    assert 'bundle_icon = _build_icon(".icns") if sys.platform == "darwin" else None' in spec_text
    assert "icon=bundle_icon" in spec_text


def test_windows_installer_uses_application_icon() -> None:
    iss_text = (_repo_root() / "packaging" / "windows" / "mufinder.iss").read_text(encoding="utf-8")

    assert "SetupIconFile={#IconFile}" in iss_text
    assert "UninstallDisplayIcon={app}\\mufinder.ico" in iss_text
    assert 'Source: "{#IconFile}"; DestDir: "{app}"; DestName: "mufinder.ico"' in iss_text
    assert 'IconFilename: "{app}\\mufinder.ico"' in iss_text


def test_windows_upgrade_removes_the_libraries_of_the_old_version() -> None:
    iss_text = (_repo_root() / "packaging" / "windows" / "mufinder.iss").read_text(encoding="utf-8")

    assert "[InstallDelete]" in iss_text
    assert 'Type: filesandordirs; Name: "{app}\\_internal"' in iss_text
