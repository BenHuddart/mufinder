"""Package exports that import their module on first use.

A package whose ``__init__`` imports every submodule makes ``import package.anything``
load them all, and startup pays for libraries no first screen needs.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from importlib import import_module
import sys
from typing import Any


def lazy_exports(
    package: str, exports: Mapping[str, str]
) -> tuple[Callable[[str], Any], Callable[[], Iterable[str]]]:
    """Return the module ``__getattr__`` and ``__dir__`` of ``package``.

    ``exports`` maps each exported name to the module that defines it. A name is
    looked up once and then kept on the package.
    """

    def __getattr__(name: str) -> Any:
        module = exports.get(name)
        if module is None:
            raise AttributeError(f"module {package!r} has no attribute {name!r}")
        value = getattr(import_module(module), name)
        setattr(sys.modules[package], name, value)
        return value

    def __dir__() -> Iterable[str]:
        return {*vars(sys.modules[package]), *exports}

    return __getattr__, __dir__
