"""MuFinder's application settings, shared by startup and the desktop UI."""

from PySide6.QtCore import QSettings


def application_settings() -> QSettings:
    """Use native preferences normally and the redirected INI store in tests and screenshots."""
    # The two-string constructor always uses NativeFormat, ignoring setDefaultFormat.
    return QSettings(QSettings.defaultFormat(), QSettings.Scope.UserScope, "MuFinder", "MuFinder")
