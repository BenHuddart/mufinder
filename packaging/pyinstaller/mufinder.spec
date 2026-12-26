# -*- mode: python ; coding: utf-8 -*-

from __future__ import annotations

import importlib.util
import runpy
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_submodules, copy_metadata


project_root = Path.cwd()
src_root = project_root / "src"
build_root = project_root / "packaging" / "build"
assets_root = src_root / "mufinder" / "assets"
contents = runpy.run_path(str(project_root / "packaging" / "pyinstaller" / "bundle_contents.py"))
app_version = tomllib.loads((project_root / "pyproject.toml").read_text(encoding="utf-8"))[
    "project"
]["version"]

if str(src_root) not in sys.path:
    sys.path.insert(0, str(src_root))


def _module_is_available(module_name: str) -> bool:
    return importlib.util.find_spec(module_name) is not None


def _require_installed_modules(*module_names: str) -> None:
    missing = [module_name for module_name in module_names if not _module_is_available(module_name)]
    if missing:
        missing_text = ", ".join(sorted(missing))
        raise ModuleNotFoundError(
            f"PyInstaller build requires installed runtime modules: {missing_text}"
        )


def _optional_collect_data_files(module_name: str):
    if not _module_is_available(module_name):
        return []
    return collect_data_files(module_name)


def _is_wanted(module_name: str) -> bool:
    return not any(
        module_name == excluded or module_name.startswith(f"{excluded}.")
        for excluded in contents["EXCLUDED_MODULES"]
    )


def _optional_collect_submodules(module_name: str):
    if not _module_is_available(module_name):
        return []
    return collect_submodules(module_name, filter=_is_wanted)


def _strip_local_symbols(binaries):
    """Point the macOS libraries of ``binaries`` at copies without their local symbols.

    Local symbols are only names for a debugger, yet they are over half of VTK's largest
    libraries. PyInstaller's own ``strip`` option keeps them on macOS. It signs every
    collected library afterwards, so the copies need no signature here.
    """

    stripped_root = build_root / "stripped"
    shutil.rmtree(stripped_root, ignore_errors=True)
    stripped = []
    for name, source, kind in binaries:
        if kind in ("BINARY", "EXTENSION") and name.endswith((".dylib", ".so")):
            copy = stripped_root / name
            copy.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, copy)
            subprocess.run(["strip", "-x", str(copy)], check=True)
            source = str(copy)
        stripped.append((name, source, kind))
    return stripped


def _build_icon(extension: str) -> str:
    build_root.mkdir(parents=True, exist_ok=True)
    output = build_root / f"mufinder{extension}"
    shutil.copyfile(assets_root / f"mufinder_logo{extension}", output)
    return str(output)


exe_icon = _build_icon(".ico") if sys.platform.startswith("win") else None
bundle_icon = _build_icon(".icns") if sys.platform == "darwin" else None

_require_installed_modules(
    "PySide6",
    "ase",
    "paramiko",
    "pyvista",
    "pyvistaqt",
    "vtkmodules",
)

datas = collect_data_files("mufinder.assets")
datas += collect_data_files("mufinder.data")
# Expose the source tree's mufinder.egg-info to importlib.metadata so PyInstaller
# can copy runtime package metadata even when CI builds from an editable checkout.
_mufinder_metadata = copy_metadata("mufinder")
if not _mufinder_metadata:
    raise RuntimeError(
        "copy_metadata('mufinder') returned no files — the package has no dist-info. "
        "Run 'pip install -e .' before building so that a .dist-info directory exists."
    )
datas += _mufinder_metadata
# ASE's CIF reader resolves symmetry data relative to ase.spacegroup.__file__.
# Bundle ASE package data so frozen macOS apps can load spacegroup.dat.
datas += collect_data_files("ase")
# muesr ships core lookup data alongside its Python modules.
datas += _optional_collect_data_files("muesr")
# Soprano resolves static chemistry tables via pkgutil.get_data at runtime.
datas += _optional_collect_data_files("soprano")
datas += collect_data_files("pyvista")
# Relaxed-site clustering imports Soprano's phylogenetic clustering stack lazily
# when the batch-search clustering window is opened.
# Magnetic-field calculations import muesr/muLFC only when a calculation starts.
optional_hiddenimports = (["lfclib"] if _module_is_available("lfclib") else []) + (
    _optional_collect_submodules("muesr")
    + _optional_collect_submodules("mulfc")
    + _optional_collect_submodules("soprano")
)

hiddenimports = optional_hiddenimports + [
    # Matplotlib picks the writer of an exported plot by its file format.
    "matplotlib.backends.backend_pdf",
    "matplotlib.backends.backend_svg",
    "mufinder.app.main_window",
    "mufinder.app.splash_screen",
    "mufinder.app.theme",
    "mufinder.branding",
    "mufinder.castep_setup",
] + (
    collect_submodules("ase.io")
    + collect_submodules("mufinder.app")
    + collect_submodules("paramiko")
    + collect_submodules("pyvista", filter=_is_wanted)
    + collect_submodules("pyvistaqt")
    # PyInstaller follows these to the native VTK libraries they link to.
    + [f"vtkmodules.{module}" for module in contents["VTK_MODULES"]]
    + [
        module
        for package in contents["VTK_PACKAGES"]
        for module in collect_submodules(package, filter=_is_wanted)
    ]
)

a = Analysis(
    [str(src_root / "mufinder" / "main.py")],
    pathex=[str(src_root)],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=list(contents["EXCLUDED_MODULES"]),
    noarchive=False,
)

a.binaries = [entry for entry in a.binaries if not contents["is_unused_qt_file"](entry[0])]
a.datas = [entry for entry in a.datas if not contents["is_unused_qt_file"](entry[0])]
if sys.platform == "darwin":
    a.binaries = _strip_local_symbols(a.binaries)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="MuFinder",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    argv_emulation=False,
    icon=exe_icon,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="MuFinder",
)

if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name="MuFinder.app",
        icon=bundle_icon,
        bundle_identifier="io.github.benhuddart.mufinder",
        version=app_version,
    )
