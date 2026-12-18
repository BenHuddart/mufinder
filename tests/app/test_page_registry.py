"""Tests for the declarative navigator route-to-page registry."""

from __future__ import annotations

import pytest

from mufinder.app.page_registry import PageEntry, PageRegistry
from mufinder.domain.enums import WorkflowStage
from mufinder.domain.workflows import stage_spec


def test_register_and_resolve_static_routes() -> None:
    fallback = object()
    host = object()
    uep = object()
    shown: list[str] = []

    registry = PageRegistry(fallback=fallback)
    registry.register("host_structure", host)
    registry.register(WorkflowStage.UEP, uep, on_show=lambda: shown.append("uep"))

    uep_route = stage_spec(WorkflowStage.UEP).route_key
    assert registry.fallback is fallback
    assert registry.static_routes == ("host_structure", uep_route)
    assert registry.has_static_route("host_structure") is True
    assert registry.has_static_route(uep_route) is True
    assert registry.has_static_route(WorkflowStage.UEP) is True
    assert registry.widget_for(WorkflowStage.UEP) is uep
    assert registry.has_static_route("missing") is False
    assert registry.has_static_route(None) is False

    widget, on_show = registry.resolve("host_structure")
    assert widget is host
    assert on_show is None

    widget, on_show = registry.resolve("uep")
    assert widget is uep
    assert on_show is not None
    assert shown == []

    assert registry.activate("uep") is uep
    assert shown == ["uep"]
    assert registry.activate(WorkflowStage.UEP) is uep
    assert shown == ["uep", "uep"]


def test_lazy_route_constructs_widget_before_running_on_show() -> None:
    events: list[str] = []
    created: list[object] = []

    def build_page() -> object:
        events.append("build")
        if not created:
            created.append(object())
        return created[0]

    registry = PageRegistry(fallback=object())
    registry.register(
        "energy_barriers",
        build_page,
        on_show=lambda: events.append("on_show"),
        lazy=True,
    )

    # widget_for resolves the lazy factory without invoking on_show.
    first = registry.widget_for("energy_barriers")
    assert first is created[0]
    assert events == ["build"]

    # activate resolves the factory first, then invokes on_show.
    events.clear()
    activated = registry.activate("energy_barriers")
    assert activated is created[0]
    assert events == ["build", "on_show"]


def test_dynamic_resolvers_run_in_order_when_no_static_route_matches() -> None:
    fallback = object()
    static_page = object()
    ws_page = object()
    cmp_page = object()
    events: list[str] = []

    registry = PageRegistry(fallback=fallback)
    registry.register("static_route", static_page)

    def resolve_workspace(route: object):
        if isinstance(route, str) and route.startswith("ws/"):
            ws_id = route.removeprefix("ws/")
            return ws_page, lambda: events.append(f"ws:{ws_id}")
        return None

    def resolve_comparison(route: object):
        if isinstance(route, str) and route.startswith("cmp/"):
            return cmp_page, None
        return None

    registry.register_resolver(resolve_workspace)
    registry.register_resolver(resolve_comparison)

    # Static entry wins before resolvers.
    assert registry.activate("static_route") is static_page

    # First matching dynamic resolver handles the route and runs its on_show.
    assert registry.activate("ws/alpha") is ws_page
    assert events == ["ws:alpha"]

    # Second dynamic resolver handles routes the first ignores.
    assert registry.activate("cmp/42") is cmp_page

    # widget_for only queries static routes.
    assert registry.widget_for("ws/alpha") is None
    assert registry.widget_for(123) is None


def test_unknown_and_non_string_routes_return_fallback() -> None:
    fallback = object()
    registry = PageRegistry(fallback=fallback)
    registry.register("host_structure", object())
    registry.register_resolver(lambda _route: None)

    for unknown in ("no_such_route", "", None, 42, object()):
        widget, on_show = registry.resolve(unknown)
        assert widget is fallback
        assert on_show is None
        assert registry.activate(unknown) is fallback


def test_register_validates_route_keys_and_lazy_factories() -> None:
    registry = PageRegistry(fallback=object())
    registry.register("host_structure", object())

    with pytest.raises(ValueError, match="non-empty"):
        registry.register("", object())
    with pytest.raises(ValueError, match="non-empty"):
        registry.register("   ", object())
    with pytest.raises(ValueError, match="already registered"):
        registry.register("host_structure", object())
    with pytest.raises(TypeError, match="callable"):
        registry.register("lazy_bad", object(), lazy=True)

    with pytest.raises(TypeError, match="callable"):
        PageEntry(widget=object(), lazy=True).resolve_widget()


def test_navigator_route_alias_resolves_parent_route() -> None:
    page = object()
    shown: list[str] = []
    registry = PageRegistry(fallback=object())
    registry.register("magnetic_fields", page, on_show=lambda: shown.append("local"))
    registry.register(
        "magnetic_fields:polarisation",
        page,
        on_show=lambda: shown.append("polarisation"),
        navigator_route="magnetic_fields",
    )

    assert registry.navigator_route_for("magnetic_fields") == "magnetic_fields"
    assert registry.navigator_route_for("magnetic_fields:polarisation") == "magnetic_fields"
    assert registry.navigator_route_for("unknown") == "unknown"
    assert registry.navigator_route_for(None) is None
    assert registry.activate("magnetic_fields:polarisation") is page
    assert shown == ["polarisation"]

    with pytest.raises(ValueError, match="Navigator route"):
        registry.register("bad_nav", page, navigator_route="   ")


def test_existing_magnetic_page_is_shared_by_all_three_routes(qapp):
    from unittest.mock import Mock
    from mufinder.app.magnetic_field_widget import MagneticFieldWidget
    from mufinder.app.polarisation_controller import register_magnetic_fields_routes

    registry = PageRegistry(fallback=object())
    view = MagneticFieldWidget()
    fields, polarisation = Mock(), Mock()
    register_magnetic_fields_routes(registry, view, fields, polarisation)
    for route, tab in (
        ("polarisation", "polarisation"),
        ("magnetic_fields", "local_fields"),
        ("magnetic_fields:polarisation", "polarisation"),
    ):
        assert registry.activate(route) is view
        assert view.active_tab_key() == tab
    assert fields.refresh_view.call_count == polarisation.refresh_view.call_count == 3
