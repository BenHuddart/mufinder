"""Tests for the packages whose exports load on first use."""

from __future__ import annotations

from importlib import import_module

import pytest

from mufinder import science
from mufinder._lazy_exports import lazy_exports


@pytest.mark.parametrize("package_name", ["domain", "science", "services"])
def test_every_export_resolves_to_its_module(package_name: str) -> None:
    package = import_module(f"mufinder.{package_name}")

    assert set(package._EXPORTS) <= set(package.__all__)
    for name in package.__all__:
        assert getattr(package, name) is not None
    for name, module in package._EXPORTS.items():
        assert getattr(package, name) is getattr(import_module(module), name)


def test_an_unknown_export_is_an_attribute_error() -> None:
    with pytest.raises(AttributeError, match="'mufinder.science' has no attribute 'missing'"):
        lazy_exports("mufinder.science", {})[0]("missing")


def test_tab_completion_lists_an_export_before_it_is_loaded() -> None:
    _getattr, listed = lazy_exports("mufinder.science", {"not_loaded_yet": "no.such.module"})

    assert "not_loaded_yet" in listed()
    assert set(science.__all__) <= set(dir(science))
