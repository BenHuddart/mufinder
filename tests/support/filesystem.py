"""Controlled filesystem failures for temporary test trees."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import errno
import os
from pathlib import Path
import stat

import pytest


@contextmanager
def refuse_path(
    path: Path, owner: object, operation: str, code: int = errno.EACCES
) -> Iterator[None]:
    """Fail one operation on one path, preserving all other filesystem calls."""

    original = getattr(owner, operation)

    def checked(candidate, *args, **kwargs):
        if not isinstance(candidate, int) and Path(candidate) == path:
            raise OSError(code, os.strerror(code), str(path))
        return original(candidate, *args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(owner, operation, checked)
        yield


@contextmanager
def unreadable(path: Path, owner: object, operation: str) -> Iterator[None]:
    """Use real mode denial when enforced, otherwise refuse the specified read."""

    mode = stat.S_IMODE(path.stat().st_mode)
    path.chmod(0)
    try:
        if os.access(path, os.R_OK):
            with refuse_path(path, owner, operation):
                yield
        else:
            yield
    finally:
        path.chmod(mode)
