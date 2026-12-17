"""MuFinder's application settings, shared by startup and the desktop UI."""

from pathlib import Path

from PySide6.QtCore import QSettings


def application_settings() -> QSettings:
    """Use native preferences normally and the redirected INI store in tests and screenshots."""
    # The two-string constructor always uses NativeFormat, ignoring setDefaultFormat.
    return QSettings(QSettings.defaultFormat(), QSettings.Scope.UserScope, "MuFinder", "MuFinder")


def use_temporary_settings(root: Path) -> None:
    """Point every file-backed QSettings store under ``root``.

    Application settings follow the default format. Use INI because setPath
    cannot redirect native macOS preferences or the Windows registry.
    """

    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    for settings_format in (QSettings.Format.NativeFormat, QSettings.Format.IniFormat):
        for scope in (QSettings.Scope.UserScope, QSettings.Scope.SystemScope):
            QSettings.setPath(settings_format, scope, str(root / scope.name))
