"""Declarative navigator-route to page-widget registry.

Maps static navigator routes (such as ``"host_structure"`` or
``stage_spec(WorkflowStage.UEP).route_key``) and dynamic child-workspace route
resolvers (comparison tables, relaxation-analysis workspaces) to the page
widget to show and an optional ``on_show`` callback run immediately before
switching the page stack.

Layering: lives in ``mufinder.app`` and imports no other ``mufinder.app``
modules, so ``MainWindow`` and unit tests can build and exercise a registry in
isolation.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from mufinder.domain.enums import WorkflowStage
from mufinder.domain.workflows import stage_spec

_OnShow = Callable[[], None]
_ResolvedPage = tuple[object, _OnShow | None]
_RouteResolver = Callable[[object], _ResolvedPage | None]


def _normalize_route_key(route: str | WorkflowStage) -> str:
    """Resolve a :class:`WorkflowStage` to its canonical navigator route key."""

    if isinstance(route, WorkflowStage):
        return stage_spec(route).route_key
    return route


@dataclass(frozen=True, slots=True)
class PageEntry:
    """One static route registration in :class:`PageRegistry`.

    ``widget`` may be either an already-constructed page widget or a zero-arg
    factory that constructs and returns the widget when ``lazy`` is true.
    ``on_show`` is an optional zero-arg callback invoked immediately before the
    page is shown (after ``widget`` has been resolved). ``navigator_route`` is
    an optional parent navigator row route to highlight when this route opens a
    sub-view (such as a tab inside another workflow page).
    """

    widget: object
    on_show: _OnShow | None = None
    lazy: bool = False
    navigator_route: str | None = None

    def resolve_widget(self) -> object:
        """Return the page widget, invoking the factory when ``lazy`` is true."""

        if self.lazy:
            if not callable(self.widget):
                raise TypeError("Lazy PageEntry requires a callable widget factory")
            return self.widget()
        return self.widget


class PageRegistry:
    """Resolve navigator routes to ``(widget, on_show)`` pairs.

    Static routes are looked up first; when no static entry matches, registered
    dynamic route resolvers are tried in registration order. When neither
    matches, :meth:`resolve` returns ``(fallback, None)``.
    """

    def __init__(self, fallback: object) -> None:
        self._fallback = fallback
        self._static: dict[str, PageEntry] = {}
        self._resolvers: list[_RouteResolver] = []

    @property
    def fallback(self) -> object:
        """Default page returned when a route matches no static entry or resolver."""

        return self._fallback

    @property
    def static_routes(self) -> tuple[str, ...]:
        """Registered static route keys in registration order."""

        return tuple(self._static)

    def register(
        self,
        route: str | WorkflowStage,
        widget: object,
        *,
        on_show: _OnShow | None = None,
        lazy: bool = False,
        navigator_route: str | None = None,
    ) -> None:
        """Register static ``route`` to ``widget`` (or a lazy factory when ``lazy=True``).

        ``route`` may be a navigator route string or a :class:`WorkflowStage`,
        which resolves through :func:`~mufinder.domain.workflows.stage_spec`.
        ``navigator_route`` names the navigator row to highlight when ``route``
        opens a sub-view of another page; omit it to highlight ``route`` itself.
        Raises :class:`ValueError` if the resolved route key is empty or
        already registered, and :class:`TypeError` if ``lazy=True`` with a
        non-callable ``widget``.
        """

        key = _normalize_route_key(route)
        if not isinstance(key, str) or not key.strip():
            raise ValueError("Route key must be a non-empty string")
        if key in self._static:
            raise ValueError(f"Route {key!r} is already registered")
        if lazy and not callable(widget):
            raise TypeError(f"Lazy route {key!r} requires a callable widget factory")
        if navigator_route is not None and (
            not isinstance(navigator_route, str) or not navigator_route.strip()
        ):
            raise ValueError("Navigator route must be a non-empty string or None")
        self._static[key] = PageEntry(
            widget=widget,
            on_show=on_show,
            lazy=lazy,
            navigator_route=navigator_route,
        )

    def register_resolver(self, resolver: _RouteResolver) -> None:
        """Register a dynamic resolver tried in order when no static route matches.

        A resolver receives the raw route object and returns either
        ``(widget, on_show)`` when it handles the route or ``None`` otherwise.
        """

        self._resolvers.append(resolver)

    def has_static_route(self, route: object) -> bool:
        """Return whether ``route`` matches a registered static entry."""

        if isinstance(route, WorkflowStage):
            route = stage_spec(route).route_key
        return isinstance(route, str) and route in self._static

    def navigator_route_for(self, route: object) -> str | None:
        """Return the navigator row route to highlight for ``route``."""

        if isinstance(route, WorkflowStage):
            route = stage_spec(route).route_key
        if not isinstance(route, str):
            return None
        entry = self._static.get(route)
        if entry is not None and entry.navigator_route is not None:
            return entry.navigator_route
        return route

    def widget_for(self, route: object) -> object | None:
        """Return the widget registered for static ``route`` without running ``on_show``.

        For lazy entries, invokes the factory so the widget is created and
        returned. Returns ``None`` when ``route`` is not a registered static route.
        """

        if isinstance(route, WorkflowStage):
            route = stage_spec(route).route_key
        if not isinstance(route, str):
            return None
        entry = self._static.get(route)
        if entry is None:
            return None
        return entry.resolve_widget()

    def resolve(self, route: object) -> _ResolvedPage:
        """Resolve ``route`` to ``(widget, on_show)``, falling back to :attr:`fallback`."""

        if isinstance(route, WorkflowStage):
            route = stage_spec(route).route_key
        if isinstance(route, str):
            entry = self._static.get(route)
            if entry is not None:
                return entry.resolve_widget(), entry.on_show
        for resolver in self._resolvers:
            resolved = resolver(route)
            if resolved is not None:
                return resolved
        return self._fallback, None

    def activate(self, route: object) -> object:
        """Resolve ``route``, run its ``on_show`` hook if present, and return the widget."""

        widget, on_show = self.resolve(route)
        if on_show is not None:
            on_show()
        return widget


__all__ = ["PageEntry", "PageRegistry"]
