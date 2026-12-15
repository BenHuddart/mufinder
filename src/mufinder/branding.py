"""Helpers for MuFinder branding assets."""

from __future__ import annotations

from importlib.resources import files
import sys

from PySide6.QtGui import QIcon

PRODUCT_NAME = "MuFinder"
PRODUCT_TAGLINE = "Muon stopping-site workflows with CASTEP."
DOCUMENTATION_URL = "https://benhuddart.github.io/mufinder/"
REPOSITORY_URL = "https://github.com/BenHuddart/mufinder"


def logo_path() -> str:
    """Return the packaged MuFinder logo path."""

    return str(files("mufinder.assets").joinpath("mufinder_logo.png"))


def windows_icon_path() -> str:
    """Return the packaged Windows ICO asset path."""

    return str(files("mufinder.assets").joinpath("mufinder_logo.ico"))


def app_icon() -> QIcon:
    """Return the packaged MuFinder application icon."""

    if sys.platform == "darwin":
        return QIcon(str(files("mufinder.assets").joinpath("mufinder_logo.icns")))

    # Qt can use the embedded ICO frames on Linux as well as Windows.
    icon = QIcon(windows_icon_path())
    if not sys.platform.startswith("win"):
        icon.addFile(logo_path())
    return icon
