"""Repository harness checks for agent-legible development."""

from __future__ import annotations

import ast
from bisect import bisect_left
import gc
import math
import re
import subprocess
import textwrap
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.check_test_durations import PINNED_SLOW_SCOPES, PINNED_SLOW_TESTS
from tests.support import codata
from tests.support.ui_text import filter_descriptions, title_case_words

pytestmark = pytest.mark.xdist_group("harness")


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "src" / "mufinder"


REQUIRED_AGENT_DOCS = (
    "docs/agent_harness.rst",
    "docs/architecture.rst",
    "docs/project_specification.rst",
    "docs/quality_and_automation.rst",
    "docs/compatibility_policy.rst",
    "docs/ui_text.rst",
    "REVIEW.md",
)

INDEXED_DOCS = (
    "agent_harness",
    "architecture",
    "quality_and_automation",
    "compatibility_policy",
    "ui_text",
)

PR_TEMPLATE_PATH = ".github/PULL_REQUEST_TEMPLATE.md"

PR_TEMPLATE_SECTIONS = (
    "## Why",
    "## What changed",
    "## Reviewer notes",
    "## Reviews",
    "## Verification",
    "## Gates",
)

FORBIDDEN_LAYER_IMPORTS = {
    "domain": {
        "app",
        "castep_io",
        "persistence",
        "science",
        "services",
        "workflow",
    },
    "castep_io": {"app", "persistence", "science", "services", "workflow"},
    "persistence": {"app", "castep_io", "science", "services", "workflow"},
    "science": {"app", "persistence", "services", "workflow"},
    "workflow": {"app", "science", "services"},
    "services": {"app"},
}


# Submit/materialize handlers allowed on ``MainWindow``.
#
# Every workflow's submit -> materialize -> result -> refresh cycle lives on a
# ``mufinder.app.workflow_controllers`` controller (docs/architecture.rst,
# Workflow controllers), and the Job Dashboard's submit entry points on
# ``mufinder.app.jobs_controller``. No ``_on_submit_*`` / ``_materialize_*``
# name may remain on ``MainWindow``. This set is a ratchet: it may only shrink,
# and a new handler on ``MainWindow`` fails the test.
PINNED_MAIN_WINDOW_SUBMIT_HANDLERS: frozenset[str] = frozenset()

# The size of ``app/main_window.py``: its line count and the number of methods
# defined on the ``MainWindow`` class. Both are ratchets that follow the file
# down: a value above its pin fails, and so does a value below it, with the
# new number to pin, so a move off ``MainWindow`` lowers the pin in the same PR.
PINNED_MAIN_WINDOW_LINES = 2710
PINNED_MAIN_WINDOW_METHODS = 111


# App modules that still build their matplotlib canvas directly instead of
# through ``mufinder.app.plot_canvas.create_plot_canvas``. Each of these already
# uses constrained or tight layout, so they are not clipping today. The set may only shrink:
# a new embedded plot must use the shared helper.
PINNED_DIRECT_FIGURE_CANVAS_MODULES: frozenset[str] = frozenset()


# Modules whose job-staging widgets are expected to share one implementation of
# each cross-workflow concern (docs/architecture.rst, Shared workflow
# infrastructure). The ratchet below pins, for every private method name that
# appears in two or more of them, how many of them define it. No new shared name
# may appear, and the fix for a missing capability is to extend the helper in
# the shared home, not to copy a sibling's method.
WORKFLOW_WIDGET_MODULES = (
    "convergence_widget.py",
    "kpoint_convergence_widget.py",
    "relaxation_widget.py",
    "muon_relaxation_widget.py",
    "uep_widget.py",
    "hyperfine_coupling_widget.py",
    "quantum_corrections_widget.py",
    "energy_barriers_widget.py",
    "magnetic_field_widget.py",
    "magnetic_component_dialogs.py",
    "magnetic_texture_dialog.py",
    "magnetic_structure_builder.py",
    "magnetic_field_distribution_dialog.py",
    "demagnetizing_dialogs.py",
    "magnetic_analysis_dialogs.py",
)

# The Magnetic Fields page and dialog modules share these names only: each
# definition builds, loads or refreshes its own page or dialog, so there is no
# common behaviour to move.
PINNED_DUPLICATED_WIDGET_METHODS: dict[str, int] = {
    "_build_layout": 4,
    "_load_component": 2,
    "_refresh_preview": 2,
}


# Qt widget and GUI imports are confined to ``mufinder.app``. The layer packages
# may use ``PySide6.QtCore`` (signals, threads, settings) but never widgets, so
# services, workflow and science code stays testable without a window and the
# documented "services must not import PySide widgets" rule is executable.
# ``mufinder.main`` and ``mufinder.branding`` sit outside the layers and are
# allowed to (application entry point and icons).
FORBIDDEN_QT_MODULES_OUTSIDE_APP = ("PySide6.QtWidgets", "PySide6.QtGui")

NON_APP_LAYER_PACKAGES = ("domain", "castep_io", "persistence", "science", "workflow", "services")


# Cross-workflow baseline test modules that intentionally exercise every page,
# table, dialog or plot rather than mirroring one ``src/mufinder`` module.
REGISTERED_BASELINE_MODULES: frozenset[str] = frozenset(
    {
        "tests/app/test_accessible_names.py",
        "tests/app/test_job_table_baseline.py",
        "tests/app/test_keyboard_baseline.py",
        "tests/app/test_page_header_baseline.py",
        "tests/app/test_parameter_dialog_baseline.py",
        "tests/app/test_plot_canvas_layout.py",
    }
)


# Physical constants have one home, ``mufinder.domain.constants``, which takes
# them from ``scipy.constants`` (AGENTS.md, Reuse before you write). It is also
# the only module that imports ``scipy.constants`` or ``ase.units``.
CONSTANTS_HOME = SOURCE_ROOT / "domain" / "constants.py"

# A number in source within this relative distance of a physical constant is a
# typed-out copy of it. Loose enough to catch a rounded copy such as 27.211.
CONSTANT_LITERAL_RTOL = 1e-4

# Modules that may type a constant out, each with its reason.
CONSTANT_LITERAL_ALLOWLIST = {
    # A saved-project migration must reproduce the factor older projects were
    # written with, so it keeps its historical value rather than tracking CODATA.
    SOURCE_ROOT / "persistence" / "migrations.py",
}

CONSTANT_SOURCE_MODULES = ("scipy.constants", "ase.units")

# Names that held a typed-out constant before the home existed. A module that
# assigns one of these, or a name the home defines, is redefining a constant.
RETIRED_CONSTANT_NAMES = frozenset(
    {"ANGSTROM_TO_M", "AMU_TO_KG", "BOHR_TO_ANG", "HBAR", "MU0", "MU0_OVER_4PI", "MU_B", "MU_N"}
)


@cache
def _read_text(path: Path) -> str:
    """Cache UTF-8 file text by ``Path`` across harness checks."""
    return path.read_text(encoding="utf-8")


@cache
def _parse(source: str) -> ast.Module:
    """Share read-only trees between checks, keyed by the exact source text."""
    return ast.parse(source)


@cache
def _parse_file(path: Path) -> ast.Module:
    try:
        return _parse(_read_text(path))
    except SyntaxError as error:
        error.filename = str(path)
        raise


@cache
def _all_source_files() -> tuple[Path, ...]:
    return tuple(sorted(SOURCE_ROOT.rglob("*.py")))


@cache
def _app_source_files() -> tuple[Path, ...]:
    return tuple(sorted((SOURCE_ROOT / "app").rglob("*.py")))


@cache
def _script_files() -> tuple[Path, ...]:
    return tuple(sorted((PROJECT_ROOT / "scripts").rglob("*.py")))


@cache
def _all_test_files() -> tuple[Path, ...]:
    return tuple(sorted((PROJECT_ROOT / "tests").rglob("*.py")))


def _iter_statements(root: ast.AST) -> Iterator[ast.stmt]:
    """Yield every statement in ``root`` without descending into expressions."""

    stack: list[ast.stmt] = list(getattr(root, "body", ()))
    while stack:
        stmt = stack.pop()
        yield stmt
        body = getattr(stmt, "body", None)
        if body:
            stack.extend(body)
        orelse = getattr(stmt, "orelse", None)
        if orelse:
            stack.extend(orelse)
        finalbody = getattr(stmt, "finalbody", None)
        if finalbody:
            stack.extend(finalbody)
        handlers = getattr(stmt, "handlers", None)
        if handlers:
            for handler in handlers:
                stack.extend(handler.body)
        cases = getattr(stmt, "cases", None)
        if cases:
            for case in cases:
                stack.extend(case.body)


@cache
def _python_files(package: str) -> tuple[Path, ...]:
    return tuple(sorted((SOURCE_ROOT / package).rglob("*.py")))


@cache
def _read_stripped(path: Path) -> str:
    """Cache string-and-comment-stripped file text by ``Path`` across harness checks."""
    return _strip_strings_and_comments(_read_text(path))


@dataclass(frozen=True, slots=True)
class _AppTreeScan:
    """Single-pass AST summary shared across ``src/mufinder/app`` harness checks."""

    calls: tuple[ast.Call, ...]
    scoped_calls: tuple[
        tuple[
            ast.Call,
            ast.ClassDef | None,
            tuple[ast.FunctionDef | ast.AsyncFunctionDef, ...],
            str,
            bool,
        ],
        ...,
    ]
    class_nodes: tuple[ast.ClassDef, ...]
    class_defs: tuple[tuple[str, str, tuple[str | None, ...]], ...]
    wiring_self_uses: tuple[tuple[str, str], ...]
    has_entry_point: bool


@pytest.fixture(scope="module", autouse=True)
def _harness_module_lifecycle() -> Iterator[None]:
    """Pause cyclic GC across the read-only AST checks and clear all caches on exit.

    Every cached AST is strictly acyclic, so pausing cyclic GC avoids repeated
    gen-2 sweeps over ~2M live AST nodes while reference counting still frees
    temporaries immediately; caches are cleared before GC is re-enabled.
    """

    was_enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        teardown_module()
        if was_enabled:
            gc.enable()


def teardown_module() -> None:
    """Release cached file text and syntax trees before this worker moves on."""
    for cached in (
        _read_text,
        _read_stripped,
        _parse,
        _parse_file,
        _all_source_files,
        _app_source_files,
        _script_files,
        _all_test_files,
        _python_files,
        _app_module_trees,
        _scan_app_tree,
        _tree_calls,
        _static_workflow_registry,
    ):
        cached.cache_clear()


MAIN_WINDOW_PATH = SOURCE_ROOT / "app" / "main_window.py"


def _class_method_names(source: str, class_name: str) -> list[str]:
    """Return the names of the methods defined directly in the body of ``class_name``.

    Nested functions and nested classes' methods are not counted; a name defined
    twice (a property getter and setter, say) counts twice.
    """

    tree = _parse(source)
    cls = next(
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name
    )
    return [
        member.name
        for member in cls.body
        if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]


def _main_window_submit_handler_methods() -> set[str]:
    """Return ``MainWindow`` method names matching the submit/materialize patterns."""

    source = _read_text(MAIN_WINDOW_PATH)
    return {
        name
        for name in _class_method_names(source, "MainWindow")
        if name.startswith("_on_submit_") or name.startswith("_materialize_")
    }


def _imports_figure_canvas(path: Path) -> bool:
    if "FigureCanvasQTAgg" not in _read_text(path):
        return False
    tree = _parse_file(path)
    return any(
        isinstance(node, ast.ImportFrom)
        and (node.module or "").startswith("matplotlib.backends.backend_qt")
        and any(alias.name == "FigureCanvasQTAgg" for alias in node.names)
        for node in _iter_statements(tree)
    )


def _mufinder_import_layers(path: Path) -> set[str]:
    tree = _parse_file(path)
    layers: set[str] = set()
    for node in _iter_statements(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                parts = alias.name.split(".")
                if len(parts) >= 2 and parts[0] == "mufinder":
                    layers.add(parts[1])
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            parts = module.split(".")
            if len(parts) >= 2 and parts[0] == "mufinder":
                layers.add(parts[1])
    return layers


def test_agents_md_is_short_map_to_repository_system_of_record() -> None:
    agents = (PROJECT_ROOT / "AGENTS.md").read_text(encoding="utf-8")
    assert len(agents.splitlines()) <= 140
    for doc in REQUIRED_AGENT_DOCS:
        assert doc in agents
        assert (PROJECT_ROOT / doc).is_file()


def test_harness_docs_are_indexed_by_sphinx() -> None:
    index = (PROJECT_ROOT / "docs" / "index.rst").read_text(encoding="utf-8")
    for doc in INDEXED_DOCS:
        assert f"\n   {doc}\n" in f"\n{index}\n"


def test_architecture_doc_lists_layer_packages() -> None:
    architecture = (PROJECT_ROOT / "docs" / "architecture.rst").read_text(encoding="utf-8")
    for layer in (
        "mufinder.domain",
        "mufinder.castep_io",
        "mufinder.persistence",
        "mufinder.science",
        "mufinder.workflow",
        "mufinder.services",
        "mufinder.app",
    ):
        assert layer in architecture


_RST_HEADING_UNDERLINE = re.compile(r"^([=\-~^\"'`#*+])\1{3,}$")


def _rst_section_body(text: str, title: str) -> str:
    """Return the text under heading ``title`` up to the next heading of any level."""

    lines = text.splitlines()
    start = next(
        index + 2
        for index in range(len(lines) - 1)
        if lines[index] == title and _RST_HEADING_UNDERLINE.match(lines[index + 1])
    )
    end = next(
        (
            index
            for index in range(start, len(lines) - 1)
            if lines[index].strip() and _RST_HEADING_UNDERLINE.match(lines[index + 1])
        ),
        len(lines),
    )
    return "\n".join(lines[start:end])


def _is_mufinder_module_path(dotted: str) -> bool:
    path = SOURCE_ROOT.parent.joinpath(*dotted.split("."))
    return path.with_suffix(".py").is_file() or (path / "__init__.py").is_file()


def test_shared_homes_table_names_existing_modules() -> None:
    """Every shared home in docs/architecture.rst names a real module or package.

    The table under "Shared workflow infrastructure" is the inventory ``AGENTS.md``
    sends agents to before they add a helper, so a renamed or deleted home must
    not linger in it. The check reads the file system only; nothing is imported.
    """

    architecture = (PROJECT_ROOT / "docs" / "architecture.rst").read_text(encoding="utf-8")
    section = _rst_section_body(architecture, "Shared workflow infrastructure")
    homes = sorted(set(re.findall(r"``(mufinder(?:\.\w+)+)``", section)))
    assert homes, "No ``mufinder.*`` homes found under Shared workflow infrastructure."
    missing = [home for home in homes if not _is_mufinder_module_path(home)]
    assert not missing, (
        f"The shared-homes table in docs/architecture.rst (Shared workflow "
        f"infrastructure) has rotted: {missing} name no module or package under "
        "src/mufinder. Update the row to the module's current dotted path, or drop "
        "it if the home is gone."
    )


def test_package_layers_do_not_import_forbidden_higher_layers() -> None:
    violations: list[str] = []
    for package, forbidden_layers in FORBIDDEN_LAYER_IMPORTS.items():
        needles = tuple(f"mufinder.{layer}" for layer in sorted(forbidden_layers))
        for path in _python_files(package):
            text = _read_text(path)
            if "mufinder." not in text or not any(needle in text for needle in needles):
                continue
            imported_layers = _mufinder_import_layers(path)
            illegal_layers = sorted(imported_layers & forbidden_layers)
            if illegal_layers:
                rel_path = path.relative_to(PROJECT_ROOT)
                violations.append(f"{rel_path}: imports {', '.join(illegal_layers)}")

    assert not violations, "\n".join(violations)


def test_main_window_submit_handlers_do_not_grow() -> None:
    """Pin MainWindow's per-workflow submit/materialize handler set as a ratchet.

    New ``_on_submit_*`` / ``_materialize_*`` methods must not appear on
    ``MainWindow``: workflow submission logic belongs on a
    ``mufinder.app.workflow_controllers`` controller. A handler that moves off
    ``MainWindow`` is removed from ``PINNED_MAIN_WINDOW_SUBMIT_HANDLERS`` (the
    set may only shrink).
    """

    actual = _main_window_submit_handler_methods()
    new_handlers = sorted(actual - PINNED_MAIN_WINDOW_SUBMIT_HANDLERS)
    assert not new_handlers, (
        "New per-workflow submit/materialize handler(s) appeared on MainWindow: "
        f"{new_handlers}. Put submission logic on a workflow_controllers controller "
        "instead of MainWindow."
    )
    removed_handlers = sorted(PINNED_MAIN_WINDOW_SUBMIT_HANDLERS - actual)
    assert not removed_handlers, (
        "Handler(s) removed from MainWindow but still pinned: "
        f"{removed_handlers}. Update PINNED_MAIN_WINDOW_SUBMIT_HANDLERS (shrink it) "
        "when a workflow migrates onto a controller."
    )


def _function_node(path: Path, qualified_name: str) -> ast.FunctionDef:
    """Return the function ``qualified_name`` (``Class.method`` or ``function``) in ``path``."""

    tree = _parse_file(path)
    *owners, name = qualified_name.split(".")
    scope: list[ast.stmt] = tree.body
    for owner in owners:
        scope = next(
            node.body for node in scope if isinstance(node, ast.ClassDef) and node.name == owner
        )
    return next(node for node in scope if isinstance(node, ast.FunctionDef) and node.name == name)


def _names_used(node: ast.AST) -> set[str]:
    """Return every name, attribute and keyword argument ``node`` uses."""

    names: set[str] = set()
    for child in ast.walk(node):
        if isinstance(child, ast.Name):
            names.add(child.id)
        elif isinstance(child, ast.Attribute):
            names.add(child.attr)
        elif isinstance(child, ast.keyword) and child.arg is not None:
            names.add(child.arg)
    return names


def test_a_submission_creates_no_job_before_it_is_accepted() -> None:
    """The submission plan only plans jobs; creating them waits for the accept step.

    ``WorkflowSubmissionCoordinator.submission_plan`` and
    ``WorkflowJobController._submit`` may not use ``materialize`` (which
    creates and writes jobs at once) or a ``rematerialize`` step; the plan's
    jobs come from ``plan_jobs`` and every group carries ``on_accepted``. No
    module under ``src/mufinder`` may define a per-controller switch for
    creating jobs before the dialog.
    """

    plan = _function_node(
        SOURCE_ROOT / "app" / "workflow_submission.py",
        "WorkflowSubmissionCoordinator.submission_plan",
    )
    submit = _function_node(
        SOURCE_ROOT / "app" / "workflow_controllers" / "base.py", "WorkflowJobController._submit"
    )
    for node, where in ((plan, "submission_plan"), (submit, "WorkflowJobController._submit")):
        used = _names_used(node)
        forbidden = sorted(used & {"materialize", "rematerialize", "save_materialized"})
        assert not forbidden, (
            f"{where} uses {forbidden}: a submission must not create, write or save jobs "
            "before it is accepted (see docs/architecture.rst, Jobs created on acceptance)."
        )
    submit_names = _names_used(submit)
    assert {"plan_jobs", "plan_values", "on_accepted"} <= submit_names, (
        "WorkflowJobController._submit must plan with plan_jobs and give every group on_accepted."
    )
    switch = [
        path.relative_to(SOURCE_ROOT).as_posix()
        for path in _all_source_files()
        if "defers_job_creation" in _read_text(path)
    ]
    assert not switch, f"A switch for creating jobs before the dialog is defined in: {switch}"


def test_class_method_count_reads_only_the_class_body() -> None:
    source = (
        "def helper():\n"
        "    pass\n"
        "class Other:\n"
        "    def elsewhere(self): ...\n"
        "class MainWindow:\n"
        "    attribute = 1\n"
        "    def __init__(self):\n"
        "        def nested(): ...\n"
        "    async def load(self): ...\n"
        "    @property\n"
        "    def title(self): ...\n"
        "    @title.setter\n"
        "    def title(self, value): ...\n"
        "    class Inner:\n"
        "        def inner(self): ...\n"
    )

    assert _class_method_names(source, "MainWindow") == ["__init__", "load", "title", "title"]


def test_main_window_size_only_falls() -> None:
    """Pin the line count of ``app/main_window.py`` and the methods on ``MainWindow``.

    Logic that would grow ``MainWindow`` belongs on a ``WorkflowJobController`` or in
    ``services``, ``workflow`` or ``science`` (docs/architecture.rst). When the file
    shrinks, lower the pins to the new values.
    """

    source = _read_text(MAIN_WINDOW_PATH)
    actual = {
        "PINNED_MAIN_WINDOW_LINES": len(source.splitlines()),
        "PINNED_MAIN_WINDOW_METHODS": len(_class_method_names(source, "MainWindow")),
    }
    pinned = {
        "PINNED_MAIN_WINDOW_LINES": PINNED_MAIN_WINDOW_LINES,
        "PINNED_MAIN_WINDOW_METHODS": PINNED_MAIN_WINDOW_METHODS,
    }
    grown = {
        name: f"{pinned[name]} -> {count}" for name, count in actual.items() if count > pinned[name]
    }
    assert not grown, (
        f"app/main_window.py grew: {grown}. Put the logic on a WorkflowJobController "
        "(mufinder.app.workflow_controllers), or in services, workflow or science, as "
        "docs/architecture.rst describes."
    )
    stale = [f"{name} = {count}" for name, count in actual.items() if count < pinned[name]]
    assert not stale, (
        f"app/main_window.py shrank. Lower the pins in tests/test_agent_harness.py to "
        f"{', '.join(stale)} so the ratchet keeps its bite."
    )


def test_app_figures_do_not_use_fractional_subplot_margins() -> None:
    """Forbid ``subplots_adjust`` margins in widgets; they clip labels when small.

    A figure-fraction margin reserves a share of the canvas while tick and axis
    labels need fixed pixels, so a small dialog cuts them off (minus signs
    included). Use ``mufinder.app.plot_canvas.create_plot_canvas``, whose
    constrained layout sizes margins from the rendered labels.
    """

    offenders = sorted(
        str(path.relative_to(PROJECT_ROOT))
        for path in _python_files("app")
        if "subplots_adjust(" in _read_text(path)
    )
    assert not offenders, (
        f"subplots_adjust() margins found in {offenders}. Build the figure with "
        "mufinder.app.plot_canvas.create_plot_canvas instead."
    )


#: A plot text size typed as a number or as one of matplotlib's named sizes.
TYPED_PLOT_TEXT_SIZE = re.compile(
    r"\b(?:fontsize|labelsize|tick_labelsize|title_fontsize)\s*=\s*"
    r"(?:\d|[\"'](?:xx-|x-)?(?:small|large)[\"']|[\"']medium[\"'])"
)


def test_plot_text_sizes_come_from_the_theme() -> None:
    """Keep plot text at the interface's sizes, which follow the desktop's text size."""

    offenders = sorted(
        str(path.relative_to(PROJECT_ROOT))
        for path in _python_files("app")
        if TYPED_PLOT_TEXT_SIZE.search(_read_text(path))
    )
    assert not offenders, (
        f"Typed plot text sizes found in {offenders}. Leave the size out for the default, "
        "or use mufinder.app.theme.plot_text_sizes()."
    )


#: The modules that define the look of the application and may hold colour literals.
THEME_STYLING_HOMES = frozenset({"app/theme.py", "app/splash_screen.py"})

HEX_COLOUR_LITERAL = re.compile(r"#[0-9a-fA-F]{6}(?:[0-9a-fA-F]{2})?\b")
TRANSPARENT_STYLESHEET = re.compile(r"\bbackground(?:-color)?\s*:\s*transparent\b")

#: Hex colours that must stay outside ``theme.py``, per module, with the reason.
PINNED_HEX_COLOUR_LITERALS: dict[str, tuple[frozenset[str], str]] = {}

#: Modules that may still set a transparent stylesheet, with the reason.
PINNED_TRANSPARENT_STYLESHEETS: dict[str, str] = {}


def test_styling_stays_in_the_theme_module() -> None:
    """Keep colours and transparency workarounds in ``theme.py``.

    A ``#rrggbb`` literal elsewhere does not follow the theme, and labels and
    checkboxes are already transparent through the application stylesheet.
    Containers use ``style_transparent_surface``. A module on an allow-list
    must still need it, so the lists can only shrink.
    """

    hex_offenders: dict[str, set[str]] = {}
    hex_seen: dict[str, set[str]] = {}
    transparent_offenders: list[str] = []
    transparent_seen: set[str] = set()
    for path in _all_source_files():
        module = path.relative_to(SOURCE_ROOT).as_posix()
        if module in THEME_STYLING_HOMES:
            continue
        text = _read_text(path)
        literals = set(HEX_COLOUR_LITERAL.findall(text)) if "#" in text else set()
        allowed = PINNED_HEX_COLOUR_LITERALS.get(module, (frozenset(), ""))[0]
        if literals - allowed:
            hex_offenders[module] = literals - allowed
        if literals:
            hex_seen[module] = literals
        if "transparent" in text and TRANSPARENT_STYLESHEET.search(text):
            transparent_seen.add(module)
            if module not in PINNED_TRANSPARENT_STYLESHEETS:
                transparent_offenders.append(module)

    assert not hex_offenders, (
        f"Hex colours outside theme.py: {hex_offenders}. Take plot colours from "
        "plot_series_colours() and everything else from the palette in mufinder.app.theme."
    )
    assert not transparent_offenders, (
        f"Transparent stylesheets outside theme.py: {transparent_offenders}. Labels and "
        "checkboxes need none; use style_transparent_surface for a container."
    )
    stale_hex = {
        module: sorted(allowed - hex_seen.get(module, set()))
        for module, (allowed, _reason) in PINNED_HEX_COLOUR_LITERALS.items()
        if allowed - hex_seen.get(module, set())
    }
    assert not stale_hex, f"Remove these from PINNED_HEX_COLOUR_LITERALS: {stale_hex}"
    stale_transparent = set(PINNED_TRANSPARENT_STYLESHEETS) - transparent_seen
    assert not stale_transparent, (
        f"Remove these from PINNED_TRANSPARENT_STYLESHEETS: {sorted(stale_transparent)}"
    )


#: The layout and font calls whose literal values should come from the scales.
LITERAL_STYLE_CALLS = (
    "setContentsMargins",
    "setSpacing",
    "setHorizontalSpacing",
    "setVerticalSpacing",
    "addSpacing",
    "insertSpacing",
    "setPixelSize",
)

#: How many calls outside ``theme.py`` still pass each one a literal size. Zero is
#: "none" and not a step on a scale, so a call whose literals are all zero is not
#: counted. The two margins keep content off a frame's 1 px border, and the font sizes are
#: those of the splash screen, which is drawn before the theme is applied.
PINNED_LITERAL_STYLE_CALLS: dict[str, int] = {
    "setContentsMargins": 2,
    "setSpacing": 0,
    "setHorizontalSpacing": 0,
    "setVerticalSpacing": 0,
    "addSpacing": 0,
    "insertSpacing": 0,
    "setPixelSize": 3,
}


def _literal_style_calls() -> dict[str, int]:
    counts = dict.fromkeys(LITERAL_STYLE_CALLS, 0)
    app_trees = _app_module_trees()
    for path in _app_source_files():
        rel = path.relative_to(SOURCE_ROOT).as_posix()
        if rel == "app/theme.py":
            continue
        text = _read_text(path)
        if not any(name in text for name in LITERAL_STYLE_CALLS):
            continue
        for node in _tree_calls(app_trees[rel]):
            if not (isinstance(node.func, ast.Attribute) and node.func.attr in counts):
                continue
            literals = [
                inner.value
                for argument in node.args
                for inner in ast.walk(argument)
                if isinstance(inner, ast.Constant) and isinstance(inner.value, int | float)
            ]
            if any(literals):
                counts[node.func.attr] += 1
    return counts


def test_literal_margins_spacing_and_font_sizes_only_fall() -> None:
    """Keep new layouts on the scales in ``theme.py``.

    Use ``page_margins``, ``card_margins``, ``form_spacing``, ``SPACING`` and
    ``type_scale`` instead of a number. The pinned counts may only fall.
    """

    actual = _literal_style_calls()
    grown = {
        name: f"{PINNED_LITERAL_STYLE_CALLS[name]} -> {count}"
        for name, count in actual.items()
        if count > PINNED_LITERAL_STYLE_CALLS[name]
    }
    assert not grown, (
        f"New literal sizes outside theme.py: {grown}. Use page_margins(), card_margins(), "
        "form_spacing(), SPACING or type_scale() from mufinder.app.theme."
    )
    stale = {
        name: f"pinned {PINNED_LITERAL_STYLE_CALLS[name]}, actual {count}"
        for name, count in actual.items()
        if count < PINNED_LITERAL_STYLE_CALLS[name]
    }
    assert not stale, (
        f"Literal sizes fell for {stale}. Lower PINNED_LITERAL_STYLE_CALLS so the ratchet "
        "keeps its bite."
    )


#: ``QMessageBox.question`` and the Yes/No standard buttons (``YesToAll`` and
#: ``NoToAll`` included) answer a question with "Yes" or "No" instead of the
#: action, and the static ``question`` keeps Qt's default button, which is
#: "Yes" when none is given.
YES_NO_PROMPT_PATTERN = re.compile(
    r"QMessageBox\.question\b|StandardButton\.(?:Yes|No)|QMessageBox\.(?:Yes|No)\b"
)


def test_app_confirmations_name_their_actions() -> None:
    """Forbid Yes/No message boxes in ``mufinder.app``; use the shared helpers.

    ``workflow_table_utils.confirm_destructive`` (delete, remove, reset, cancel,
    dismiss) and ``workflow_table_utils.confirm_choice`` (any other question)
    label every button with its action and make the safe choice the default
    and the Escape answer.
    """

    offenders = sorted(
        f"{path.relative_to(PROJECT_ROOT)}:{number}"
        for path in _python_files("app")
        if YES_NO_PROMPT_PATTERN.search(_read_text(path))
        for number, line in enumerate(_read_text(path).splitlines(), start=1)
        if YES_NO_PROMPT_PATTERN.search(line)
    )
    assert not offenders, (
        f"Yes/No message boxes found at {offenders}. Ask through "
        "workflow_table_utils.confirm_destructive or confirm_choice, with buttons "
        "that name the action."
    )


def test_message_box_details_go_through_the_shared_home() -> None:
    """Only ``workflow_table_utils.set_message_box_details`` gives a message box details.

    It names the toggle ``Show details…`` / ``Hide details``, keeps Enter on the
    box's default and keeps the open box on screen; a direct ``setDetailedText``
    would show Qt's ``Show Details...`` and none of that.
    """

    home = SOURCE_ROOT / "app" / "workflow_table_utils.py"
    offenders = sorted(
        f"{path.relative_to(PROJECT_ROOT)}:{number}"
        for path in _python_files("app")
        if path != home and ".setDetailedText(" in _read_text(path)
        for number, line in enumerate(_read_text(path).splitlines(), start=1)
        if ".setDetailedText(" in line
    )
    assert not offenders, (
        f"Message box details set directly at {offenders}. Use "
        "workflow_table_utils.set_message_box_details."
    )


#: Dialog classes in ``src/mufinder/app/`` that build a ``QDialogButtonBox`` with
#: ``StandardButton.Ok`` and intentionally keep ``OK``: pure value-entry editors
#: and the five settings-like dialog families. Every other dialog class that adds
#: ``StandardButton.Ok`` to a ``QDialogButtonBox`` must rename it to its action.
VALUE_DIALOGS_KEEP_OK: dict[str, str] = {
    "AtomPhaseDialog": "Value-entry dialog (Per-atom phases); edits per-atom phase offsets.",
    "BlockParameterDialog": "Value-entry dialog; edits one CASTEP %BLOCK parameter value.",
    "ClusterSetupDialog": "Settings dialog (Remote cluster connections); edits cluster profiles.",
    "ContactShellDialog": "Value-entry dialog (Contact shell); edits contact-shell parameters.",
    "HubbardUDialog": "Value-entry dialog (Hubbard U); edits per-species Hubbard U values.",
    "MagneticFieldConfigureDialog": (
        "Settings dialog (Configure Magnetic Fields); edits field calculation settings."
    ),
    "ParameterDialog": "Settings dialog (Configure … parameters); edits CASTEP workflow parameters.",
    "ProjectDefaultsDialog": (
        "Settings dialog (Project defaults); edits project-wide default settings."
    ),
    "QBasisDialog": "Value-entry dialog (Edit propagation-vector basis); edits q-basis vectors.",
    "TemplateEditorDialog": "Settings dialog (Job script template); edits one cluster template.",
}

_STATIC_INPUT_DIALOG_METHODS = frozenset({"getText", "getItem"})
_PROMPT_TEXT_HOME = "src/mufinder/app/workflow_table_utils.py"


def _root_attr_name(node: ast.AST) -> str | None:
    while isinstance(node, ast.Attribute):
        node = node.value
    return node.id if isinstance(node, ast.Name) else None


def _is_dialog_button_box_ok(node: ast.AST) -> bool:
    """Return whether ``node`` references ``QDialogButtonBox.StandardButton.Ok`` (or a bitmask with it)."""

    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        return _is_dialog_button_box_ok(node.left) or _is_dialog_button_box_ok(node.right)
    if not isinstance(node, ast.Attribute) or node.attr != "Ok":
        return False
    if _root_attr_name(node.value) == "QMessageBox":
        return False
    if isinstance(node.value, ast.Attribute) and node.value.attr == "StandardButton":
        return True
    return isinstance(node.value, ast.Name) and node.value.id in {
        "StandardButton",
        "QDialogButtonBox",
    }


def _is_ok_button_lookup(node: ast.AST) -> bool:
    """Return whether ``node`` returns the ``Ok`` button from ``button(...)`` or ``addButton(...)``."""

    if not isinstance(node, ast.Call):
        return False
    if not isinstance(node.func, ast.Attribute) or node.func.attr not in {"button", "addButton"}:
        return False
    return bool(node.args) and _is_dialog_button_box_ok(node.args[0])


def _is_non_ok_label_expr(node: ast.AST) -> bool:
    """Return False when ``node`` is a literal ``OK`` (with optional ``&``) or empty string."""

    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        normalised = node.value.replace("&", "").strip().casefold()
        return normalised not in {"", "ok"}
    if isinstance(node, ast.IfExp):
        return _is_non_ok_label_expr(node.body) and _is_non_ok_label_expr(node.orelse)
    return True


def _walk_without_nested_classes(root: ast.AST) -> Iterator[ast.AST]:
    """Yield AST nodes under ``root`` without descending into nested ``ClassDef`` bodies."""

    stack: list[ast.AST] = list(ast.iter_child_nodes(root))
    while stack:
        node = stack.pop()
        if isinstance(node, ast.ClassDef):
            continue
        yield node
        stack.extend(ast.iter_child_nodes(node))


_CLASS_HEADER_RE = re.compile(r"^[ \t]*class[ \t]+(\w+)(?:[ \t]*\(([^)]*)\))?[ \t]*:", re.MULTILINE)


def _iter_class_defs(root: ast.AST) -> Iterator[ast.ClassDef]:
    """Yield every ``ClassDef`` under ``root`` without walking expression subtrees."""

    stack: list[ast.AST] = [root]
    while stack:
        node = stack.pop()
        if isinstance(node, ast.ClassDef):
            yield node
        for attr in ("body", "orelse", "finalbody"):
            stmts = getattr(node, attr, None)
            if isinstance(stmts, list):
                stack.extend(stmts)
        handlers = getattr(node, "handlers", None)
        if isinstance(handlers, list):
            stack.extend(handlers)


def _inspect_class_ok_button(cls: ast.ClassDef) -> tuple[bool, bool]:
    """Return ``(builds_ok, renames_ok)`` for ``cls`` in a single pass over its methods."""

    builds_ok = False
    renames_ok = False
    self_ok_attrs: set[str] = set()
    deferred_self_settext_attrs: set[str] = set()

    def _visit_method(method: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        nonlocal builds_ok, renames_ok
        local_ok_vars: set[str] = set()
        pending_local_settext: set[str] = set()
        for node in _walk_without_nested_classes(method):
            if isinstance(node, ast.Call):
                called = _called_name(node)
                if not builds_ok:
                    if called == "QDialogButtonBox":
                        args = list(node.args) + [
                            kw.value for kw in node.keywords if kw.arg == "buttons"
                        ]
                        if any(_is_dialog_button_box_ok(arg) for arg in args):
                            builds_ok = True
                    elif called in {"addButton", "setStandardButtons"} and node.args:
                        if _is_dialog_button_box_ok(node.args[0]):
                            builds_ok = True
                if (
                    not renames_ok
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "setText"
                    and node.args
                    and _is_non_ok_label_expr(node.args[0])
                ):
                    receiver = node.func.value
                    if _is_ok_button_lookup(receiver):
                        renames_ok = True
                    elif isinstance(receiver, ast.Name):
                        pending_local_settext.add(receiver.id)
                    elif (
                        isinstance(receiver, ast.Attribute)
                        and isinstance(receiver.value, ast.Name)
                        and receiver.value.id == "self"
                    ):
                        deferred_self_settext_attrs.add(receiver.attr)
            elif isinstance(node, ast.Assign) and _is_ok_button_lookup(node.value):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        local_ok_vars.add(target.id)
                    elif (
                        isinstance(target, ast.Attribute)
                        and isinstance(target.value, ast.Name)
                        and target.value.id == "self"
                    ):
                        self_ok_attrs.add(target.attr)
            elif (
                isinstance(node, ast.AnnAssign)
                and node.value is not None
                and _is_ok_button_lookup(node.value)
            ):
                if isinstance(node.target, ast.Name):
                    local_ok_vars.add(node.target.id)
                elif (
                    isinstance(node.target, ast.Attribute)
                    and isinstance(node.target.value, ast.Name)
                    and node.target.value.id == "self"
                ):
                    self_ok_attrs.add(node.target.attr)
            elif (
                isinstance(node, ast.NamedExpr)
                and _is_ok_button_lookup(node.value)
                and isinstance(node.target, ast.Name)
            ):
                local_ok_vars.add(node.target.id)
        if not renames_ok and (pending_local_settext & local_ok_vars):
            renames_ok = True

    for stmt in cls.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            _visit_method(stmt)
        elif not isinstance(stmt, ast.ClassDef):
            for node in _walk_without_nested_classes(stmt):
                if isinstance(node, ast.Call):
                    called = _called_name(node)
                    if called == "QDialogButtonBox":
                        args = list(node.args) + [
                            kw.value for kw in node.keywords if kw.arg == "buttons"
                        ]
                        if any(_is_dialog_button_box_ok(arg) for arg in args):
                            builds_ok = True
                    elif called in {"addButton", "setStandardButtons"} and node.args:
                        if _is_dialog_button_box_ok(node.args[0]):
                            builds_ok = True
    if not renames_ok and (deferred_self_settext_attrs & self_ok_attrs):
        renames_ok = True
    return builds_ok, renames_ok


def _dialog_ok_button_findings(
    trees: Mapping[str, ast.Module],
    keep_ok: Mapping[str, str],
    *,
    extra_bases: Mapping[str, set[str]] | None = None,
    sources: Mapping[str, list[str]] | None = None,
) -> tuple[list[str], list[str]]:
    """Return ``(offenders, stale)`` for dialogs keeping ``QDialogButtonBox`` ``OK``."""

    class_records: list[tuple[str, ast.ClassDef, bool, bool]] = []
    bases_by_name: dict[str, set[str]] = {}
    builds_ok_by_name: dict[str, bool] = {}
    renames_ok_by_name: dict[str, bool] = {}

    if extra_bases:
        for name, bases in extra_bases.items():
            bases_by_name.setdefault(name, set()).update(bases)
            builds_ok_by_name.setdefault(name, False)
            renames_ok_by_name.setdefault(name, False)

    for rel, tree in trees.items():
        file_lines = sources.get(rel) if sources is not None else None
        for node in _iter_class_defs(tree):
            if (
                file_lines is not None
                and node.end_lineno is not None
                and "Ok" not in "\n".join(file_lines[node.lineno - 1 : node.end_lineno])
            ):
                builds_ok, renames_ok = False, False
            else:
                builds_ok, renames_ok = _inspect_class_ok_button(node)
            class_records.append((rel, node, builds_ok, renames_ok))
            bases = {
                base_name for base in node.bases if (base_name := _simple_name(base)) is not None
            }
            bases_by_name.setdefault(node.name, set()).update(bases)
            builds_ok_by_name[node.name] = builds_ok_by_name.get(node.name, False) or builds_ok
            renames_ok_by_name[node.name] = renames_ok_by_name.get(node.name, False) or renames_ok

    def _ancestors(name: str) -> set[str]:
        seen: set[str] = set()
        queue = list(bases_by_name.get(name, ()))
        while queue:
            current = queue.pop()
            if current in seen:
                continue
            seen.add(current)
            queue.extend(bases_by_name.get(current, ()))
        return seen

    def _inherits_rename(name: str, self_renames: bool) -> bool:
        return self_renames or any(renames_ok_by_name.get(base, False) for base in _ancestors(name))

    def _inherits_keep_ok(name: str) -> bool:
        return name in keep_ok or any(base in keep_ok for base in _ancestors(name))

    offenders: list[str] = []
    for rel, cls, builds_ok, renames_ok in class_records:
        if not builds_ok:
            continue
        if _inherits_rename(cls.name, renames_ok) or _inherits_keep_ok(cls.name):
            continue
        offenders.append(f"{rel}:{cls.lineno} ({cls.name})")

    stale: list[str] = []
    for name in sorted(keep_ok):
        if name not in builds_ok_by_name:
            stale.append(f"{name}: class not found in src/mufinder/app")
        elif not builds_ok_by_name[name] and not any(
            builds_ok_by_name.get(base, False) for base in _ancestors(name)
        ):
            stale.append(f"{name}: no longer builds a QDialogButtonBox with StandardButton.Ok")
        elif _inherits_rename(name, renames_ok_by_name.get(name, False)):
            stale.append(f"{name}: renames StandardButton.Ok and no longer keeps OK")
    return sorted(offenders), stale


def _static_input_dialog_findings(trees: Mapping[str, ast.Module]) -> list[str]:
    """Return calls to static ``QInputDialog.getText`` / ``getItem`` outside the shared prompt helper."""

    offenders: list[str] = []
    for rel, tree in trees.items():
        if rel == _PROMPT_TEXT_HOME:
            continue
        input_dialog_names = {"QInputDialog"}
        calls: list[ast.Call] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if alias.name == "QInputDialog":
                        input_dialog_names.add(alias.asname or alias.name)
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in _STATIC_INPUT_DIALOG_METHODS
            ):
                calls.append(node)
        for node in calls:
            receiver = node.func.value
            if (isinstance(receiver, ast.Name) and receiver.id in input_dialog_names) or (
                isinstance(receiver, ast.Attribute) and receiver.attr == "QInputDialog"
            ):
                offenders.append(f"{rel}:{node.lineno} (QInputDialog.{node.func.attr})")
    return sorted(offenders)


def test_dialog_ok_button_rule_catches_unlisted_ok_honours_inheritance_and_flags_stale() -> None:
    trees = {
        "src/mufinder/app/sample.py": _parse(
            textwrap.dedent(
                """\
                class ActionDialog(QDialog):
                    def __init__(self):
                        buttons = QDialogButtonBox(
                            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
                        )

                class StandardButtonsActionDialog(QDialog):
                    def __init__(self):
                        buttons = QDialogButtonBox()
                        buttons.setStandardButtons(QDialogButtonBox.StandardButton.Ok)

                class LiteralOkRenameDialog(QDialog):
                    def __init__(self):
                        buttons = QDialogButtonBox(
                            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
                        )
                        ok = buttons.button(QDialogButtonBox.StandardButton.Ok)
                        ok.setText("OK")
                        ok.setText("&Ok")
                        ok.setText("")

                class AddButtonRenameDialog(QDialog):
                    def __init__(self):
                        buttons = QDialogButtonBox()
                        ok = buttons.addButton(QDialogButtonBox.StandardButton.Ok)
                        ok.setText("Run")

                class DirectRenameDialog(QDialog):
                    def __init__(self):
                        buttons = QDialogButtonBox(
                            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
                        )
                        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Run")

                class AttrRenameDialog(QDialog):
                    def __init__(self):
                        buttons = QDialogButtonBox()
                        buttons.addButton(QDialogButtonBox.StandardButton.Ok)
                        self._ok = buttons.button(QDialogButtonBox.StandardButton.Ok)
                    def _label(self):
                        self._ok.setText("Apply")

                class ValueBaseDialog(QDialog):
                    def __init__(self):
                        buttons = QDialogButtonBox(
                            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
                        )

                class LookupOnlyWidget(QWidget):
                    def tweak(self, dialog):
                        box = dialog.findChild(QDialogButtonBox)
                        box.button(QDialogButtonBox.StandardButton.Ok).setEnabled(False)

                class CloseOnlyDialog(QDialog):
                    def __init__(self):
                        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
                """
            )
        ),
        "src/mufinder/app/subclasses.py": _parse(
            textwrap.dedent(
                """\
                class ValueChildDialog(ValueBaseDialog):
                    def __init__(self):
                        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok)

                class RenamedChildDialog(DirectRenameDialog):
                    def __init__(self):
                        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok)
                """
            )
        ),
    }
    keep_ok = {
        "ValueBaseDialog": "Value dialog.",
        "DirectRenameDialog": "Stale because renamed.",
        "CloseOnlyDialog": "Stale because no Ok button.",
        "MissingDialog": "Stale because deleted.",
    }
    offenders, stale = _dialog_ok_button_findings(trees, keep_ok)
    assert offenders == [
        "src/mufinder/app/sample.py:1 (ActionDialog)",
        "src/mufinder/app/sample.py:12 (LiteralOkRenameDialog)",
        "src/mufinder/app/sample.py:7 (StandardButtonsActionDialog)",
    ]
    assert stale == [
        "CloseOnlyDialog: no longer builds a QDialogButtonBox with StandardButton.Ok",
        "DirectRenameDialog: renames StandardButton.Ok and no longer keeps OK",
        "MissingDialog: class not found in src/mufinder/app",
    ]


def test_action_dialogs_name_their_accept_button_instead_of_ok() -> None:
    """Every action dialog with ``StandardButton.Ok`` renames it; only value/settings dialogs keep ``OK``."""

    ok_trees: dict[str, ast.Module] = {}
    ok_sources: dict[str, list[str]] = {}
    extra_bases: dict[str, set[str]] = {}
    for path in _app_source_files():
        text = _read_text(path)
        if "Ok" in text:
            rel = path.relative_to(PROJECT_ROOT).as_posix()
            ok_trees[rel] = _parse_file(path)
            ok_sources[rel] = text.splitlines()
        elif "class " in text:
            for match in _CLASS_HEADER_RE.finditer(text):
                raw_bases = match.group(2) or ""
                bases = {
                    part.strip().rsplit(".", 1)[-1] for part in raw_bases.split(",") if part.strip()
                }
                extra_bases.setdefault(match.group(1), set()).update(bases)
    offenders, stale = _dialog_ok_button_findings(
        ok_trees, VALUE_DIALOGS_KEEP_OK, extra_bases=extra_bases, sources=ok_sources
    )
    assert not offenders, (
        "Dialog(s) keep QDialogButtonBox StandardButton.Ok without naming their action: "
        f"{offenders}. Rename the Ok button with button(StandardButton.Ok).setText(...) "
        "or, for a pure value-entry or settings dialog, list it in VALUE_DIALOGS_KEEP_OK."
    )
    assert not stale, f"Stale VALUE_DIALOGS_KEEP_OK entries: {stale}"


def test_static_input_dialog_rule_catches_get_text_and_get_item_outside_shared_helper() -> None:
    trees = {
        "src/mufinder/app/bad.py": _parse(
            textwrap.dedent(
                """\
                from PySide6.QtWidgets import QInputDialog as InputBox
                def ask(parent):
                    QInputDialog.getText(parent, "Title", "Label")
                    InputBox.getItem(parent, "Pick", "Item", ["a"])
                """
            )
        ),
        "src/mufinder/app/ok.py": _parse(
            textwrap.dedent(
                '''\
                """Not ``QInputDialog.getItem``, which keeps OK."""
                def ask(parent):
                    return workflow_table_utils.prompt_text(
                        parent, "Rename site", "Name", accept_label="Rename"
                    )
                '''
            )
        ),
        _PROMPT_TEXT_HOME: _parse(
            textwrap.dedent(
                """\
                def prompt_text(parent):
                    return QInputDialog.getText(parent, "Title", "Label")
                """
            )
        ),
    }
    assert _static_input_dialog_findings(trees) == [
        "src/mufinder/app/bad.py:3 (QInputDialog.getText)",
        "src/mufinder/app/bad.py:4 (QInputDialog.getItem)",
    ]


def test_text_prompts_go_through_the_shared_helper() -> None:
    """Forbid static ``QInputDialog.getText`` / ``getItem`` in ``src/mufinder/app/``.

    Static Qt input dialogs keep ``OK`` as their accept button; ask through
    ``workflow_table_utils.prompt_text`` (or a dedicated dialog) with an
    action-named accept button instead.
    """

    trees = {
        path.relative_to(PROJECT_ROOT).as_posix(): _parse_file(path)
        for path in _app_source_files()
        if "QInputDialog" in _read_text(path)
    }
    offenders = _static_input_dialog_findings(trees)
    assert not offenders, (
        f"Static QInputDialog.getText/getItem found at {offenders}. Use "
        "workflow_table_utils.prompt_text with an action-named accept_label instead."
    )


def test_direct_figure_canvas_modules_do_not_grow() -> None:
    """Ratchet the app modules that build a matplotlib canvas without the helper."""

    actual = {
        path.name
        for path in _python_files("app")
        if path.name != "plot_canvas.py" and _imports_figure_canvas(path)
    }
    new_modules = sorted(actual - PINNED_DIRECT_FIGURE_CANVAS_MODULES)
    assert not new_modules, (
        f"{new_modules} build a FigureCanvasQTAgg directly. Use "
        "mufinder.app.plot_canvas.create_plot_canvas so the plot keeps its labels visible."
    )
    migrated_modules = sorted(PINNED_DIRECT_FIGURE_CANVAS_MODULES - actual)
    assert not migrated_modules, (
        f"{migrated_modules} no longer build a canvas directly. Shrink "
        "PINNED_DIRECT_FIGURE_CANVAS_MODULES."
    )


def test_pull_request_template_is_discoverable_by_agents() -> None:
    """Guard the PR template and the pointers agents rely on to find it.

    ``gh pr create --body`` bypasses GitHub's web-form template injection, so
    agents only follow the template if the file they load at session start
    (``AGENTS.md``) points at it. ``CLAUDE.md`` must keep importing ``AGENTS.md``
    so Claude Code sees the same rules. This pins the template's section
    headings and both pointers so neither can silently rot.
    """

    template = (PROJECT_ROOT / PR_TEMPLATE_PATH).read_text(encoding="utf-8")
    missing_sections = [section for section in PR_TEMPLATE_SECTIONS if section not in template]
    assert not missing_sections, (
        f"{PR_TEMPLATE_PATH} is missing section heading(s): {missing_sections}"
    )
    agents = (PROJECT_ROOT / "AGENTS.md").read_text(encoding="utf-8")
    assert PR_TEMPLATE_PATH in agents, (
        f"AGENTS.md no longer references {PR_TEMPLATE_PATH}; agents discover the "
        "PR template through that pointer."
    )
    claude = (PROJECT_ROOT / "CLAUDE.md").read_text(encoding="utf-8")
    assert "@AGENTS.md" in claude, (
        "CLAUDE.md no longer imports AGENTS.md; Claude Code would stop seeing the "
        "canonical agent guide."
    )


def test_repository_does_not_track_python_bytecode_artifacts() -> None:
    result = subprocess.run(
        ["git", "ls-files", "src", "tests", "docs"],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    tracked_bytecode = sorted(
        line
        for line in result.stdout.splitlines()
        if "/__pycache__/" in line or line.endswith((".pyc", ".pyo"))
    )
    assert not tracked_bytecode, "\n".join(tracked_bytecode)


def _private_method_names(path: Path) -> set[str]:
    """Return the single-underscore method names defined on classes in ``path``."""

    tree = _parse_file(path)
    names: set[str] = set()
    for node in _iter_statements(tree):
        if not isinstance(node, ast.ClassDef):
            continue
        for member in node.body:
            if (
                isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef))
                and member.name.startswith("_")
                and not member.name.startswith("__")
            ):
                names.add(member.name)
    return names


def _duplicated_widget_methods() -> dict[str, int]:
    counts: dict[str, int] = {}
    for module in WORKFLOW_WIDGET_MODULES:
        for name in _private_method_names(SOURCE_ROOT / "app" / module):
            counts[name] = counts.get(name, 0) + 1
    return {name: count for name, count in counts.items() if count >= 2}


def test_workflow_widgets_do_not_grow_duplicated_private_methods() -> None:
    """Ratchet the private methods copied between workflow widgets.

    Each cross-workflow concern has one shared home (docs/architecture.rst,
    Shared workflow infrastructure). A private method that two or more widget
    modules define is a copy; the pinned count per name may only fall, and no
    new shared name may appear.
    """

    actual = _duplicated_widget_methods()
    new_names = sorted(set(actual) - set(PINNED_DUPLICATED_WIDGET_METHODS))
    assert not new_names, (
        f"Private method(s) {new_names} are now defined by two or more workflow "
        "widgets. Move the shared behaviour into its home module (see "
        "docs/architecture.rst, Shared workflow infrastructure) instead of copying it."
    )
    grown = sorted(
        f"{name}: {PINNED_DUPLICATED_WIDGET_METHODS[name]} -> {count}"
        for name, count in actual.items()
        if count > PINNED_DUPLICATED_WIDGET_METHODS[name]
    )
    assert not grown, (
        f"More workflow widgets now define {grown}. Use the shared helper instead of "
        "adding another copy."
    )
    stale = sorted(
        f"{name}: pinned {pinned}, actual {actual.get(name, 0)}"
        for name, pinned in PINNED_DUPLICATED_WIDGET_METHODS.items()
        if actual.get(name, 0) < pinned
    )
    assert not stale, (
        f"Duplication shrank for {stale}. Lower or remove the pinned counts in "
        "PINNED_DUPLICATED_WIDGET_METHODS so the ratchet keeps its bite."
    )


def _qt_modules_imported(path: Path) -> set[str]:
    if "PySide6" not in _read_text(path):
        return set()
    tree = _parse_file(path)
    modules: set[str] = set()
    for node in _iter_statements(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if module == "PySide6":
                modules.update(f"PySide6.{alias.name}" for alias in node.names)
            else:
                modules.add(module)
    return modules


def test_qt_widgets_are_only_imported_by_the_app_layer() -> None:
    violations: list[str] = []
    for package in NON_APP_LAYER_PACKAGES:
        for path in _python_files(package):
            offending = sorted(
                module
                for module in _qt_modules_imported(path)
                if module.startswith(FORBIDDEN_QT_MODULES_OUTSIDE_APP)
            )
            if offending:
                rel_path = path.relative_to(PROJECT_ROOT)
                violations.append(f"{rel_path}: imports {', '.join(offending)}")

    assert not violations, "Qt widget/GUI imports outside mufinder.app:\n" + "\n".join(violations)


def test_no_coverage_companion_test_files_exist() -> None:
    """Forbid ``*coverage*.py`` test files under ``tests/`` with zero tolerance."""

    offenders = sorted(
        path.relative_to(PROJECT_ROOT).as_posix()
        for path in _all_test_files()
        if "coverage" in path.name.lower()
    )
    assert not offenders, (
        f"Coverage-companion test file(s) are forbidden under tests/: {offenders}. "
        "Close coverage gaps with behaviour tests in the owning module's test file instead."
    )


def _physical_constant_references() -> list[tuple[float, str]]:
    """Each physical constant MuFinder uses, with the home name to import instead.

    Values come from ``tests.support.codata`` (pure stdlib CODATA 2022 reference
    table pinned against ``scipy.constants`` by ``tests/domain/test_constants.py``)
    so the harness never imports ``scipy`` or ``numpy`` at runtime.
    """

    cm_inv_to_ev = (
        codata.PLANCK_CONSTANT_J_S * codata.LIGHT_SPEED_M_S * 100.0 / codata.ELEMENTARY_CHARGE_C
    )
    return [
        (codata.PLANCK_CONSTANT_J_S, "PLANCK_CONSTANT_J_S"),
        (codata.HBAR_J_S, "HBAR_J_S"),
        (codata.LIGHT_SPEED_M_S, "LIGHT_SPEED_M_S"),
        (codata.ELEMENTARY_CHARGE_C, "ELEMENTARY_CHARGE_C"),
        (codata.BOLTZMANN_J_K, "BOLTZMANN_J_K"),
        (codata.BOLTZMANN_J_K / codata.ELEMENTARY_CHARGE_C, "BOLTZMANN_J_K / ELEMENTARY_CHARGE_C"),
        (codata.MU0_T_M_PER_A, "MU0_T_M_PER_A"),
        (codata.VACUUM_PERMITTIVITY_F_PER_M, "VACUUM_PERMITTIVITY_F_PER_M"),
        (codata.BOHR_MAGNETON_J_PER_T, "BOHR_MAGNETON_J_PER_T"),
        (codata.NUCLEAR_MAGNETON_J_PER_T, "NUCLEAR_MAGNETON_J_PER_T"),
        (codata.ATOMIC_MASS_KG, "ATOMIC_MASS_KG"),
        (codata.BOHR_RADIUS_M, "BOHR_RADIUS_ANGSTROM * METRES_PER_ANGSTROM"),
        (codata.BOHR_RADIUS_ANGSTROM, "BOHR_RADIUS_ANGSTROM"),
        (1.0 / codata.BOHR_RADIUS_ANGSTROM, "1 / BOHR_RADIUS_ANGSTROM"),
        (codata.HARTREE_EV, "HARTREE_EV"),
        (codata.MUON_MASS_AMU, "MUON_MASS_AMU"),
        (codata.MUON_MASS_KG, "MUON_MASS_KG"),
        (codata.MUON_GAMMA_RAD_S_T, "MUON_GAMMA_RAD_S_T"),
        (codata.MUON_GAMMA_OVER_2PI_MHZ_T, "MUON_GAMMA_OVER_2PI_MHZ_T"),
        (cm_inv_to_ev, "PLANCK_CONSTANT_J_S * LIGHT_SPEED_M_S * 100 / ELEMENTARY_CHARGE_C"),
        (1.0 / cm_inv_to_ev, "ELEMENTARY_CHARGE_C / (PLANCK_CONSTANT_J_S * LIGHT_SPEED_M_S * 100)"),
    ]


def _is_power_of_ten(value: float) -> bool:
    exponent = math.log10(abs(value))
    return math.isclose(exponent, round(exponent), abs_tol=1e-12)


# Every reference physical constant has at least 4 significant figures (or an
# exponent), so a single digit-anchored regex with no alternation skips almost
# all source text in C. Leading dots (``.529177``) and adjacent arithmetic
# operators (``27.211+1``) are recovered on matched tokens.
_NUMERIC_LITERAL_RE = re.compile(r"[0-9][0-9_.eExXoObB+-]{3,}")
_NON_EXP_SIGN_RE = re.compile(r"(?<![eE])[+-]")


def _match_constant_reference(
    value: float, sorted_values: Sequence[float], sorted_refs: Sequence[tuple[float, str]]
) -> str | None:
    if value <= 0.0 or not math.isfinite(value):
        return None
    idx = bisect_left(sorted_values, value)
    for pos in (idx - 1, idx):
        if 0 <= pos < len(sorted_refs):
            reference, home_name = sorted_refs[pos]
            if math.isclose(value, reference, rel_tol=CONSTANT_LITERAL_RTOL):
                if _is_power_of_ten(value):
                    return None
                return home_name
    return None


def _text_may_contain_typed_constant(
    text: str,
    ref_ranges: Sequence[tuple[float, float]],
) -> bool:
    for match in _NUMERIC_LITERAL_RE.finditer(text):
        raw = match.group(0)
        start = match.start()
        parts = _NON_EXP_SIGN_RE.split(raw) if ("+" in raw or "-" in raw) else (raw,)
        for idx, token in enumerate(parts):
            if not token:
                continue
            if idx == 0 and start > 0 and text[start - 1] == ".":
                token = "." + token
            try:
                value = (
                    float(int(token, 0))
                    if len(token) > 2 and token[0] == "0" and token[1] in "xXoObB"
                    else float(token)
                )
            except ValueError:
                continue
            if value <= 0.0:
                continue
            for lo, hi in ref_ranges:
                if lo <= value <= hi:
                    return True
    return False


def _typed_out_constants(
    path: Path,
    sorted_values: Sequence[float],
    sorted_refs: Sequence[tuple[float, str]],
    ref_ranges: Sequence[tuple[float, float]],
) -> list[str]:
    if not _text_may_contain_typed_constant(_read_text(path), ref_ranges):
        return []
    tree = _parse_file(path)
    found: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Constant) or type(node.value) not in (int, float):
            continue
        home_name = _match_constant_reference(float(node.value), sorted_values, sorted_refs)
        if home_name is not None:
            found.append(f"line {node.lineno}: {node.value!r} is {home_name}")
    return found


def _constant_scan_files() -> tuple[Path, ...]:
    """The application source and the scripts that build its documentation data."""

    return _all_source_files() + _script_files()


def test_physical_constants_prefilter_catches_edge_literals() -> None:
    """Fast numeric prefilter preserves leading-dot and operator-adjacent constant literals."""

    sorted_refs = sorted(_physical_constant_references(), key=lambda item: item[0])
    ref_ranges = tuple(
        (ref * (1.0 - CONSTANT_LITERAL_RTOL), ref * (1.0 + CONSTANT_LITERAL_RTOL))
        for ref, _name in sorted_refs
    )
    assert _text_may_contain_typed_constant("x = 27.211+1", ref_ranges) is True
    assert _text_may_contain_typed_constant("x = 1.6022e-19+y", ref_ranges) is True
    assert _text_may_contain_typed_constant("x = .529177", ref_ranges) is True
    assert _text_may_contain_typed_constant("x = 8066", ref_ranges) is True
    assert _text_may_contain_typed_constant("x = 1.0 + 2.5 + 1000", ref_ranges) is False


def test_physical_constants_are_not_typed_out_outside_their_home() -> None:
    """No module but ``mufinder.domain.constants`` types out a physical constant."""

    sorted_refs = sorted(_physical_constant_references(), key=lambda item: item[0])
    sorted_values = [ref for ref, _name in sorted_refs]
    ref_ranges = tuple(
        (ref * (1.0 - CONSTANT_LITERAL_RTOL), ref * (1.0 + CONSTANT_LITERAL_RTOL))
        for ref, _name in sorted_refs
    )
    violations: list[str] = []
    for path in _constant_scan_files():
        if path == CONSTANTS_HOME or path in CONSTANT_LITERAL_ALLOWLIST:
            continue
        rel_path = path.relative_to(PROJECT_ROOT)
        violations.extend(
            f"{rel_path} {finding}"
            for finding in _typed_out_constants(path, sorted_values, sorted_refs, ref_ranges)
        )
    assert not violations, (
        "Physical constants typed out outside mufinder.domain.constants. Import the "
        "named constant from mufinder.domain.constants (or build the expression from "
        "its constants) instead:\n" + "\n".join(violations)
    )


def _constant_source_imports(path: Path) -> list[str]:
    text = _read_text(path)
    if not (
        "scipy.constants" in text
        or "ase.units" in text
        or ("from scipy import" in text and "constants" in text)
        or ("from ase import" in text and "units" in text)
    ):
        return []
    tree = _parse_file(path)
    found: list[str] = []
    for node in _iter_statements(tree):
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            modules = [module, *(f"{module}.{alias.name}" for alias in node.names)]
        else:
            continue
        if any(module in CONSTANT_SOURCE_MODULES for module in modules):
            found.append(f"line {node.lineno}")
    return found


def test_constant_libraries_are_only_imported_by_the_constants_home() -> None:
    """``scipy.constants`` and ``ase.units`` are read in ``mufinder.domain.constants`` only."""

    violations = [
        f"{path.relative_to(PROJECT_ROOT)} {finding}"
        for path in _constant_scan_files()
        if path != CONSTANTS_HOME
        for finding in _constant_source_imports(path)
    ]
    assert not violations, (
        "scipy.constants or ase.units imported outside mufinder.domain.constants. Add "
        "the constant there and import it from the home instead:\n" + "\n".join(violations)
    )


def _module_level_names(path: Path) -> list[tuple[str, int]]:
    tree = _parse_file(path)
    names: list[tuple[str, int]] = []
    for node in tree.body:
        targets = node.targets if isinstance(node, ast.Assign) else []
        if isinstance(node, ast.AnnAssign):
            targets = [node.target]
        names.extend((target.id, node.lineno) for target in targets if isinstance(target, ast.Name))
    return names


_TOP_UPPER_ASSIGN_RE = re.compile(r"^_*([A-Z][A-Z0-9_]*)[ \t]*[=:]", re.MULTILINE)


def test_constant_names_are_only_defined_in_their_home() -> None:
    """No module redefines a constant the home holds, whatever value it writes.

    The value scan skips powers of ten and expressions, so ``MU0_OVER_4PI = 1e-7``
    or ``MU0 = 4 * pi * 1e-7`` would pass it; this check catches them by name.
    """

    home_names = {name for name, _ in _module_level_names(CONSTANTS_HOME) if name.isupper()}
    forbidden = home_names | RETIRED_CONSTANT_NAMES
    violations = [
        f"{path.relative_to(PROJECT_ROOT)} line {lineno}: {name}"
        for path in _constant_scan_files()
        if path != CONSTANTS_HOME
        and path not in CONSTANT_LITERAL_ALLOWLIST
        and any(
            candidate in forbidden for candidate in _TOP_UPPER_ASSIGN_RE.findall(_read_text(path))
        )
        for name, lineno in _module_level_names(path)
        if name.lstrip("_") in forbidden
    ]
    assert not violations, (
        "Module-level names that redefine a physical constant outside "
        "mufinder.domain.constants. Import the constant from the home instead:\n"
        + "\n".join(violations)
    )


#: Text the UI style (``docs/ui_text.rst``) rules out: ``(s)`` instead of a count
#: that agrees with its number (``mufinder.domain.text.plural``), three dots
#: instead of the one-character ellipsis, ``->`` instead of ``Setup > CASTEP``
#: in a menu path (or ``→`` for a change from one value to another), and the
#: ASCII forms of units and symbols (``Ang``, ``dE``, ``<=``). CASTEP's own unit
#: tokens are lower case (``1/ang``, ``eV/ang``) and pass: they are file text,
#: shown through ``unit_display_text``.
UI_TEXT_FORBIDDEN = (
    (re.compile(r"\w\(s\)"), "'(s)': write the count with mufinder.domain.text.plural"),
    (re.compile(r"\.\.\."), "'...': use the one-character ellipsis '…'"),
    (re.compile(r"->"), "'->': write menu paths as 'Setup > CASTEP', a change as '→'"),
    (re.compile(r"\bAng(?:stroms?)?\b"), "'Ang', 'Angstrom': write Å, Å⁻¹, eV/Å"),
    (re.compile(r"\bd[EFS]\b"), "'dE', 'dF', 'dS': write ΔE, ΔF, ΔS"),
    (re.compile(r" [<>]= "), "'<=', '>=': write ≤, ≥"),
)

#: Literals that match a rule above because they are file text or CASTEP's own
#: names, by ``(file, problem)``, with how many there are. ``dE/ion`` is the name
#: CASTEP gives the energy row of its geometry table, matched when parsing it; a
#: CIF spells ``Å`` as ``Angstrom``, since the format is ASCII. A pin only falls.
PINNED_UI_TEXT_EXCEPTIONS: dict[tuple[str, str], int] = {
    ("src/mufinder/castep_io/geometry_progress.py", UI_TEXT_FORBIDDEN[4][1]): 1,
    ("src/mufinder/app/geometry_progress_dialog.py", UI_TEXT_FORBIDDEN[4][1]): 1,
    ("src/mufinder/science/structure_io.py", UI_TEXT_FORBIDDEN[3][1]): 2,
}

#: ``numpy.einsum`` subscripts use ``...`` and ``->`` as syntax, not as text.
EINSUM_SUBSCRIPTS = re.compile(r"^[a-z.,]+->[a-z.]*$")


_UI_TEXT_PREFILTER = re.compile(r"\(s\)|\.\.\.|->|\bAng(?:stroms?)?\b|\bd[EFS]\b| [<>]= ")
_STRING_OR_COMMENT_RE = re.compile(
    r"#[^\n]*"
    r'|"""[^"\\]*(?:(?:\\.|"(?!""))[^"\\]*)*"""'
    r"|'''[^'\\]*(?:(?:\\.|'(?!''))[^'\\]*)*'''"
    r'|"[^"\\\n]*(?:\\.[^"\\\n]*)*"'
    r"|'[^'\\\n]*(?:\\.[^'\\\n]*)*'",
)


_CONTROL_FLOW_HEADER_PREFIXES = (
    "if ",
    "if(",
    "elif ",
    "elif(",
    "else:",
    "else ",
    "for ",
    "async for ",
    "while ",
    "while(",
    "try:",
    "try ",
    "except:",
    "except ",
    "except*",
    "finally:",
    "finally ",
    "with ",
    "async with ",
    "match ",
    "case ",
)


def _strip_strings_and_comments(source: str) -> str:
    """Replace string literals and comments with matching newlines, preserving line structure."""

    return _STRING_OR_COMMENT_RE.sub(lambda m: "\n" * m.group(0).count("\n"), source)


def _is_probable_docstring(source: str, start: int, token: str) -> bool:
    if not (token.startswith('"""') or token.startswith("'''")):
        return False
    line_start = source.rfind("\n", 0, start) + 1
    if source[line_start:start].strip():
        return False
    # Walk back to the previous non-blank, non-comment line.
    cursor = line_start - 1
    while cursor > 0:
        prev_start = source.rfind("\n", 0, cursor) + 1
        prev_line = source[prev_start:cursor]
        stripped = prev_line.strip()
        if stripped and not stripped.startswith("#"):
            code = stripped.split("#", 1)[0].rstrip()
            return code.endswith(":") and not code.startswith(_CONTROL_FLOW_HEADER_PREFIXES)
        cursor = prev_start - 1
    return True


def _has_candidate_ui_text_string(source: str) -> bool:
    tokens = _STRING_OR_COMMENT_RE.findall(source)
    candidate_tokens = [tok for tok in tokens if tok[0] != "#" and len(tok) >= 4]
    if not candidate_tokens:
        return False
    joined = "\n".join(candidate_tokens)
    if (
        "(s)" not in joined
        and "..." not in joined
        and "->" not in joined
        and "Ang" not in joined
        and "dE" not in joined
        and "dF" not in joined
        and "dS" not in joined
        and " <= " not in joined
        and " >= " not in joined
    ):
        return False
    if not _UI_TEXT_PREFILTER.search(joined):
        return False
    for match in _STRING_OR_COMMENT_RE.finditer(source):
        token = match.group(0)
        if token[0] == "#" or len(token) < 4:
            continue
        if _UI_TEXT_PREFILTER.search(token) and not _is_probable_docstring(
            source, match.start(), token
        ):
            inner = token[3:-3] if token.startswith(('"""', "'''")) else token[1:-1]
            if EINSUM_SUBSCRIPTS.match(inner):
                continue
            return True
    return False


def _ui_text_violations(source: str) -> list[tuple[int, str]]:
    """Return ``(line, problem)`` for each string literal that breaks the UI style.

    Every string literal counts except docstrings and einsum subscripts, so a
    message built in ``services`` or ``science`` and shown by the app is held to
    the same rules as a label in ``app``. An f-string is read whole, with each
    replacement field standing in as a word, so ``f"{noun}(s)"`` is caught.
    """

    if not _has_candidate_ui_text_string(source):
        return []
    tree = _parse(source)
    skipped: set[int] = set()
    texts: list[tuple[int, str]] = []
    stack: list[ast.AST] = [tree]
    pop = stack.pop
    append = stack.append
    AST = ast.AST
    Module = ast.Module
    ClassDef = ast.ClassDef
    FunctionDef = ast.FunctionDef
    AsyncFunctionDef = ast.AsyncFunctionDef
    Expr = ast.Expr
    Constant = ast.Constant
    JoinedStr = ast.JoinedStr
    skip_types = (ast.Name, ast.Load, ast.Store, ast.Del, ast.arg)
    while stack:
        node = pop()
        node_type = type(node)
        if node_type in (Module, ClassDef, FunctionDef, AsyncFunctionDef):
            body = node.body
            if body:
                first = body[0]
                if type(first) is Expr and type(first.value) is Constant:
                    skipped.add(id(first.value))
        elif node_type is JoinedStr:
            skipped.update(id(value) for value in node.values)
            texts.append(
                (
                    node.lineno,
                    "".join(
                        value.value if isinstance(value, Constant) else "x" for value in node.values
                    ),
                )
            )
            for value in node.values:
                if type(value) is ast.FormattedValue:
                    append(value.value)
            continue
        elif node_type is Constant:
            if isinstance(node.value, str) and id(node) not in skipped:
                texts.append((node.lineno, node.value))
            continue
        for value in node.__dict__.values():
            value_type = type(value)
            if value_type is list:
                for item in value:
                    if isinstance(item, AST) and type(item) not in skip_types:
                        append(item)
            elif isinstance(value, AST) and value_type not in skip_types:
                append(value)
    return [
        (line, problem)
        for line, text in texts
        if not EINSUM_SUBSCRIPTS.match(text)
        for pattern, problem in UI_TEXT_FORBIDDEN
        if pattern.search(text)
    ]


def test_ui_text_check_flags_text_and_skips_docstrings_and_einsum() -> None:
    source = (
        '"""Module docstring with job(s)... and a -> b."""\n'
        "def f(n):\n"
        '    """Docstring: Setup -> CASTEP..."""\n'
        '    np.einsum("...i,ij->...j", a, b)\n'
        '    label = "Export..."\n'
        '    return f"Submitted {n} job(s) in Setup -> CASTEP"\n'
        'deleted = f"Deleted {n} {noun}(s)"\n'
        'swap = "Fe->Co"\n'
        'axis = "K-point spacing (1/Ang)"\n'
        'header = ("dE (eV)", "a (Angstrom)")\n'
        'rule = f"dF <= {force} eV/ang"\n'
    )

    assert sorted(_ui_text_violations(source)) == sorted(
        [
            (5, UI_TEXT_FORBIDDEN[1][1]),
            (6, UI_TEXT_FORBIDDEN[0][1]),
            (6, UI_TEXT_FORBIDDEN[2][1]),
            (7, UI_TEXT_FORBIDDEN[0][1]),
            (8, UI_TEXT_FORBIDDEN[2][1]),
            (9, UI_TEXT_FORBIDDEN[3][1]),
            (10, UI_TEXT_FORBIDDEN[4][1]),
            (10, UI_TEXT_FORBIDDEN[3][1]),
            (11, UI_TEXT_FORBIDDEN[4][1]),
            (11, UI_TEXT_FORBIDDEN[5][1]),
        ]
    )
    # An f-string plural alone (no other forbidden token in the file) must still pass the prefilter.
    assert _ui_text_violations('deleted = f"Deleted {n} {noun}(s)"\n') == [
        (1, UI_TEXT_FORBIDDEN[0][1])
    ]


def test_ui_text_follows_the_style_page() -> None:
    """No ``(s)``, ``...``, ``->``, ``Ang``, ``dE`` or ``<=`` in any string MuFinder can show.

    The rules are ``docs/ui_text.rst``'s; ``PINNED_UI_TEXT_EXCEPTIONS`` holds the
    file text and CASTEP names that match them.
    """

    found: dict[tuple[str, str], list[int]] = {}
    for path in _all_source_files():
        relative = path.relative_to(PROJECT_ROOT).as_posix()
        for line, problem in _ui_text_violations(_read_text(path)):
            found.setdefault((relative, problem), []).append(line)
    violations = [
        f"{relative}:{line}: {problem}"
        for (relative, problem), lines in sorted(found.items())
        if len(lines) != PINNED_UI_TEXT_EXCEPTIONS.get((relative, problem), 0)
        for line in lines
    ]
    stale = [
        f"{relative}: {problem} (pinned {count}, found {len(found.get((relative, problem), []))})"
        for (relative, problem), count in PINNED_UI_TEXT_EXCEPTIONS.items()
        if len(found.get((relative, problem), [])) < count
    ]
    assert not violations, "UI text breaks docs/ui_text.rst:\n" + "\n".join(violations)
    assert not stale, "Lower these pins in PINNED_UI_TEXT_EXCEPTIONS:\n" + "\n".join(stale)


#: American spellings ruled out in user-facing text (``docs/ui_text.rst``).
#: Checked case-insensitively as whole words on non-docstring string literals
#: that contain a space, so single-token identifiers, settings keys and CASTEP
#: keywords pass automatically.
AMERICAN_SPELLING_RE = re.compile(
    r"\b(?:"
    r"optimiz\w*|analyz\w*|demagnetiz\w*|magnetiz\w*|polariz\w*|"
    r"normaliz\w*|minimiz\w*|visualiz\w*|"
    r"color|center|neighbor\w*|behavior\w*|canceled|gray|catalog"
    r")\b",
    re.IGNORECASE,
)

_AMERICAN_SPELLING_STEMS = (
    "optimiz",
    "analyz",
    "demagnetiz",
    "magnetiz",
    "polariz",
    "normaliz",
    "minimiz",
    "visualiz",
    "color",
    "center",
    "neighbor",
    "behavior",
    "canceled",
    "gray",
    "catalog",
)

_AMERICAN_SPELLING_PREFILTER_RE = re.compile(
    r"(?:"
    r"optimiz\w*|analyz\w*|demagnetiz\w*|magnetiz\w*|polariz\w*|"
    r"normaliz\w*|minimiz\w*|visualiz\w*|"
    r"color|center|neighbor\w*|behavior\w*|canceled|gray|catalog"
    r")\b",
    re.IGNORECASE,
)

#: HTML tags (including inline ``style="..."`` and ``align="center"`` attributes)
#: and CSS property declarations that must keep standard CSS/HTML spellings.
_HTML_TAG_RE = re.compile(r"<[^<>]+>")
_CSS_DECLARATION_RE = re.compile(
    r"text-align\s*:\s*center\b"
    r"|[\w-]+-color\s*:[^;{}]*"
    r"|(?:^|[;{\n])\s*color\s*:\s*[^;{}\n]+[;}]",
    re.IGNORECASE,
)

#: Multi-word string literals that must keep an American spelling because they
#: match CASTEP output or name an internal Python class, mapped by relative
#: path to ``(count, reason)``. A pin only falls.
PINNED_BRITISH_SPELLING_EXCEPTIONS: dict[str, tuple[int, str]] = {
    "src/mufinder/castep_io/geometry_progress.py": (
        2,
        "Matches CASTEP's own geometry-optimisation progress lines "
        "('Geometry optimization', 'optimization method').",
    ),
    "src/mufinder/castep_io/run_parameters.py": (
        8,
        "Matches CASTEP's own output section headers and statements "
        "('geometry optimization', 'Geometry Optimization Parameters', "
        "'treating system as [non-]spin-polarized').",
    ),
    "src/mufinder/services/magnetic_samples.py": (
        1,
        "Names the Python class DemagnetizingSample in a ValueError message.",
    ),
}


def _is_re_compile_call(node: ast.Call) -> bool:
    func = node.func
    return (
        isinstance(func, ast.Attribute)
        and func.attr == "compile"
        and isinstance(func.value, ast.Name)
        and func.value.id == "re"
    )


def _is_stylesheet_call(node: ast.Call) -> bool:
    return isinstance(node.func, ast.Attribute) and node.func.attr == "setStyleSheet"


def _strip_markup_and_css(text: str) -> str:
    cleaned = _HTML_TAG_RE.sub(" ", text)
    return _CSS_DECLARATION_RE.sub(" ", cleaned)


def _has_candidate_american_spelling_string(source: str) -> bool:
    lowered = source.lower()
    if not any(stem in lowered for stem in _AMERICAN_SPELLING_STEMS):
        return False
    for match in _STRING_OR_COMMENT_RE.finditer(source):
        token = match.group(0)
        if token[0] == "#":
            continue
        token_lower = token.lower()
        if not any(stem in token_lower for stem in _AMERICAN_SPELLING_STEMS):
            continue
        if _is_probable_docstring(source, match.start(), token):
            continue
        if " " not in token:
            before = source[: match.start()].rstrip()
            after = source[match.end() :].lstrip()
            if not (
                before.endswith(('"', "'"))
                or after.startswith(('"', "'", 'f"', "f'", 'F"', "F'", 'r"', "r'", 'R"', "R'"))
            ):
                continue
        if _AMERICAN_SPELLING_PREFILTER_RE.search(_strip_markup_and_css(token)):
            return True
    return False


def _british_spelling_violations(source: str) -> list[tuple[int, str]]:
    """Return ``(line, word)`` for each multi-word string literal using an American spelling.

    Skips docstrings, ``re.compile(...)`` pattern calls, ``setStyleSheet(...)``
    calls, Matplotlib ``loc=`` and ``color=`` keyword arguments, HTML tag
    attributes (``<...>``), and CSS style declarations.
    """

    if not _has_candidate_american_spelling_string(source):
        return []
    tree = _parse(source)
    skipped: set[int] = set()
    texts: list[tuple[int, str]] = []
    stack: list[ast.AST] = [tree]
    pop = stack.pop
    append = stack.append
    AST = ast.AST
    Module = ast.Module
    ClassDef = ast.ClassDef
    FunctionDef = ast.FunctionDef
    AsyncFunctionDef = ast.AsyncFunctionDef
    Expr = ast.Expr
    Constant = ast.Constant
    JoinedStr = ast.JoinedStr
    Call = ast.Call
    keyword = ast.keyword
    skip_types = (ast.Name, ast.Load, ast.Store, ast.Del, ast.arg)
    while stack:
        node = pop()
        node_type = type(node)
        if node_type in (Module, ClassDef, FunctionDef, AsyncFunctionDef):
            body = node.body
            if body:
                first = body[0]
                if type(first) is Expr and type(first.value) is Constant:
                    skipped.add(id(first.value))
        elif node_type is Call and (_is_re_compile_call(node) or _is_stylesheet_call(node)):
            continue
        elif node_type is keyword and node.arg in ("loc", "color"):
            continue
        elif node_type is JoinedStr:
            skipped.update(id(value) for value in node.values)
            texts.append(
                (
                    node.lineno,
                    "".join(
                        value.value if isinstance(value, Constant) else "\x00"
                        for value in node.values
                    ),
                )
            )
            for value in node.values:
                if type(value) is ast.FormattedValue:
                    append(value.value)
            continue
        elif node_type is Constant:
            if isinstance(node.value, str) and id(node) not in skipped:
                texts.append((node.lineno, node.value))
            continue
        for value in node.__dict__.values():
            value_type = type(value)
            if value_type is list:
                for item in value:
                    if isinstance(item, AST) and type(item) not in skip_types:
                        append(item)
            elif isinstance(value, AST) and value_type not in skip_types:
                append(value)

    violations: list[tuple[int, str]] = []
    for line, text in texts:
        if " " not in text:
            continue
        cleaned = _strip_markup_and_css(text)
        match = AMERICAN_SPELLING_RE.search(cleaned)
        if match is not None:
            violations.append((line, match.group(0)))
    return violations


def test_british_spelling_check_flags_american_ui_text_and_skips_markup() -> None:
    source = (
        '"""Docstring with optimization, catalog and color."""\n'
        "import re\n"
        'PATTERN = re.compile(r"Geometry optimization failed")\n'
        'KEY = "spin_polarized"\n'
        'SINGLE = "catalog"\n'
        "def render(fig, label, colour, indent, prefix):\n"
        '    """Docstring with demagnetizing behavior."""\n'
        '    fig.legend(loc="outside lower center", color="gray")\n'
        '    label.setStyleSheet("color: red")\n'
        '    css = f"color: {colour}; background-color: {colour}; text-align: center;"\n'
        '    css_block = "QLabel { color: red }"\n'
        '    html = \'<p style="text-align: center; color: red;" align="center">Ok text</p>\'\n'
        "    bad_html = '<p align=\"center\">Use normalized values</p>'\n"
        '    msg = "Open the keyword catalog for geometry optimization"\n'
        '    tip = f"Choose {item} color for nearest-neighbor behavior"\n'
        '    status = "Job canceled in gray center"\n'
        '    concat = ("keyword " "catalog")\n'
        '    colon_label = "Isosurface color: red"\n'
        '    adj_f = f"{indent}Optimization failed"\n'
        '    single_f = f"{prefix}color"\n'
    )

    assert sorted(_british_spelling_violations(source)) == [
        (13, "normalized"),
        (14, "catalog"),
        (15, "color"),
        (16, "canceled"),
        (17, "catalog"),
        (18, "color"),
        (19, "Optimization"),
    ]
    # Escaped newlines before an American word alone must still pass the raw-source prefilter.
    assert _british_spelling_violations('msg = "Failed.\\nOptimization failed"\n') == [
        (1, "Optimization")
    ]
    assert _british_spelling_violations('tip = f"{indent}Optimization failed"\n') == [
        (1, "Optimization")
    ]
    assert _british_spelling_violations('label.setStyleSheet("color: red")\n') == []


def test_ui_text_is_in_british_spelling() -> None:
    """User-facing strings under ``src/mufinder`` use British spelling (``docs/ui_text.rst``).

    Checks multi-word non-docstring string literals against ``AMERICAN_SPELLING_RE``,
    skipping CSS declarations, HTML tags, ``re.compile`` patterns and Matplotlib
    ``loc=``/``color=`` keyword arguments. ``PINNED_BRITISH_SPELLING_EXCEPTIONS``
    holds the CASTEP output and internal-name literals that must keep their spelling.
    """

    for relative, (_count, reason) in PINNED_BRITISH_SPELLING_EXCEPTIONS.items():
        assert reason.strip(), (
            f"PINNED_BRITISH_SPELLING_EXCEPTIONS[{relative!r}] must document a reason."
        )

    found: dict[str, list[tuple[int, str]]] = {}
    for path in _all_source_files():
        relative = path.relative_to(PROJECT_ROOT).as_posix()
        hits = _british_spelling_violations(_read_text(path))
        if hits:
            found[relative] = hits

    violations = [
        f"{relative}:{line}: '{word}'"
        for relative, hits in sorted(found.items())
        if len(hits) > PINNED_BRITISH_SPELLING_EXCEPTIONS.get(relative, (0, ""))[0]
        for line, word in hits
    ]
    stale = [
        f"{relative}: pinned {count}, found {len(found.get(relative, ()))}"
        for relative, (count, _reason) in sorted(PINNED_BRITISH_SPELLING_EXCEPTIONS.items())
        if len(found.get(relative, ())) < count
    ]
    assert not violations, (
        "American spelling in UI text; use British spelling (-ise / keyword catalogue, "
        "see docs/ui_text.rst):\n" + "\n".join(violations)
    )
    assert not stale, "Lower these pins in PINNED_BRITISH_SPELLING_EXCEPTIONS:\n" + "\n".join(stale)


#: Qt calls that put text on screen, for the raw-unit check below.
UNIT_TEXT_SINKS = frozenset(
    {"QLabel", "QTableWidgetItem", "QTreeWidgetItem", "setText", "setToolTip", "addItem"}
)


def _names_a_spec(node: ast.expr) -> bool:
    """Whether ``node`` is ``spec``, ``x_spec``, ``self.spec`` or ``self._spec``."""

    name = node.id if isinstance(node, ast.Name) else getattr(node, "attr", None)
    return isinstance(name, str) and (name.lstrip("_") == "spec" or name.endswith("_spec"))


def _raw_keyword_units_from_tree(tree: ast.Module) -> list[int]:
    lines: list[int] = []
    stack: list[ast.AST] = [tree]
    pop = stack.pop
    append = stack.append
    FormattedValue = ast.FormattedValue
    Call = ast.Call
    Attribute = ast.Attribute
    AST = ast.AST
    skip_types = (ast.Name, ast.Constant, ast.Load, ast.Store, ast.Del, ast.arg)
    while stack:
        node = pop()
        node_type = type(node)
        if node_type is FormattedValue:
            candidate = node.value
            if (
                isinstance(candidate, Attribute)
                and candidate.attr == "unit"
                and _names_a_spec(candidate.value)
            ):
                lines.append(candidate.lineno)
        elif node_type is Call:
            func = node.func
            name = func.attr if isinstance(func, Attribute) else getattr(func, "id", None)
            if name in UNIT_TEXT_SINKS:
                for candidate in node.args:
                    if (
                        isinstance(candidate, Attribute)
                        and candidate.attr == "unit"
                        and _names_a_spec(candidate.value)
                    ):
                        lines.append(candidate.lineno)
        for value in node.__dict__.values():
            value_type = type(value)
            if value_type is list:
                for item in value:
                    if isinstance(item, AST) and type(item) not in skip_types:
                        append(item)
            elif isinstance(value, AST) and value_type not in skip_types:
                append(value)
    return lines


def _raw_keyword_units(source: str) -> list[int]:
    """Lines where a keyword spec's CASTEP unit token reaches the screen as written.

    ``spec.unit`` (or ``<name>_spec.unit``) inside an f-string field, or passed
    straight to a Qt text call, is the token CASTEP writes (``1/ang``); the app
    shows it through ``unit_display_text`` (``Å⁻¹``).
    """

    return _raw_keyword_units_from_tree(_parse(source))


def test_raw_keyword_unit_check_flags_spec_units() -> None:
    source = (
        "QLabel(spec.unit)\n"
        'text = f"Unit: {spec.unit}"\n'
        "QLabel(unit_display_text(spec.unit))\n"
        "item.setText(other_spec.unit)\n"
        "edit.setText(value.unit)\n"
        "QLabel(self.spec.unit)\n"
        "item.setText(self._spec.unit)\n"
    )

    assert sorted(_raw_keyword_units(source)) == [1, 2, 4, 6, 7]


def test_keyword_units_are_shown_through_the_display_map() -> None:
    """No CASTEP unit token from a keyword spec is shown as written (``docs/ui_text.rst``)."""

    violations = [
        f"{path.relative_to(PROJECT_ROOT)}:{line}"
        for path in _app_source_files()
        if "spec.unit" in _read_text(path)
        for line in _raw_keyword_units_from_tree(_parse_file(path))
    ]
    assert not violations, (
        "A keyword's unit token is shown as CASTEP writes it; pass it through "
        "mufinder.castep_io.gui_metadata.unit_display_text:\n" + "\n".join(violations)
    )


#: The one home for user-facing grid, dimension and supercell formatting
#: (``grid_text``, ``dimensions_text``, ``supercell_text``).
GRID_FORMAT_HOME = "domain/text.py"

#: Persisted or matched ASCII grid strings that must stay unchanged for saved
#: projects, sweep keys and job names, pinned by ``module -> (scopes, reason)``.
#: Each entry must point to ``docs/compatibility_policy.rst`` and may only shrink.
PINNED_GRID_FORMAT_EXCEPTIONS: dict[str, tuple[frozenset[str], str]] = {
    "app/convergence_adapter.py": (
        frozenset({"_sweep_label_suffix"}),
        "Persisted k-point convergence job names (kgrid_4x4x6); see docs/compatibility_policy.rst.",
    ),
    "app/convergence_pages.py": (
        frozenset({"grid_key"}),
        "Persisted k-point sweep mapping keys (4x4x6); see docs/compatibility_policy.rst.",
    ),
    "services/convergence_sweeps.py": (
        frozenset({"_SweepStage.mapping_key", "kpoint_job_by_label"}),
        "Persisted k-point sweep mapping keys and fallback job names; see docs/compatibility_policy.rst.",
    ),
    "services/project_service.py": (
        frozenset({"ProjectService.set_recommended_kpoint_grid"}),
        "Persisted journal provenance description for recommended k-point grids; see docs/compatibility_policy.rst.",
    ),
    "services/supercell_assets.py": (
        frozenset({"default_supercell_asset_label"}),
        "Persisted default supercell asset labels (2x2x2 supercell); see docs/compatibility_policy.rst.",
    ),
    "workflow/convergence.py": (
        frozenset({"_patch_for_value"}),
        "Persisted k-point convergence job names (kgrid_4x4x6); see docs/compatibility_policy.rst.",
    ),
}

_GRID_SEPARATOR_RE = re.compile(r"\s*[x×]\s*")
_GRID_SEP_SOURCE = r"(?:[x×]|\\N\{MULTIPLICATION SIGN\}|\\u00[dD]7|\\U000000[dD]7|\\x[dD]7)"
_GRID_FORMAT_PREFILTER = re.compile(rf"(?:\}}|['\"])\s*{_GRID_SEP_SOURCE}\s*(?:\{{|['\"])")


def _is_grid_fstring(node: ast.JoinedStr) -> bool:
    """Whether ``node`` formats three fields separated by ``x`` or ``×`` (with or without spaces)."""

    values = node.values
    for index in range(len(values) - 4):
        if (
            isinstance(values[index], ast.FormattedValue)
            and isinstance(values[index + 1], ast.Constant)
            and isinstance(values[index + 1].value, str)
            and _GRID_SEPARATOR_RE.fullmatch(values[index + 1].value)
            and isinstance(values[index + 2], ast.FormattedValue)
            and isinstance(values[index + 3], ast.Constant)
            and isinstance(values[index + 3].value, str)
            and _GRID_SEPARATOR_RE.fullmatch(values[index + 3].value)
            and isinstance(values[index + 4], ast.FormattedValue)
        ):
            return True
    return False


def _is_grid_join_call(node: ast.Call) -> bool:
    """Whether ``node`` is ``"<sep>".join(...)`` with an ``x`` or ``×`` separator."""

    return (
        isinstance(node.func, ast.Attribute)
        and node.func.attr == "join"
        and isinstance(node.func.value, ast.Constant)
        and isinstance(node.func.value.value, str)
        and bool(_GRID_SEPARATOR_RE.fullmatch(node.func.value.value))
    )


def _grid_format_sites_from_tree(tree: ast.Module) -> list[tuple[int, str, str]]:
    """Return ``(line, scope, kind)`` for hand-formatted grid f-strings and ``x``/``×`` joins."""

    sites: list[tuple[int, str, str]] = []

    def visit(node: ast.AST, scope_parts: tuple[str, ...]) -> None:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            next_scope = (*scope_parts, node.name)
            for decorator in node.decorator_list:
                visit(decorator, scope_parts)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for default in (*node.args.defaults, *node.args.kw_defaults):
                    if default is not None:
                        visit(default, scope_parts)
            for child in node.body:
                visit(child, next_scope)
            return
        if isinstance(node, ast.JoinedStr) and _is_grid_fstring(node):
            scope = ".".join(scope_parts) or "<module>"
            sites.append((node.lineno, scope, "f-string grid"))
        elif isinstance(node, ast.Call) and _is_grid_join_call(node):
            scope = ".".join(scope_parts) or "<module>"
            sites.append((node.lineno, scope, "x/× join"))
        for child in ast.iter_child_nodes(node):
            visit(child, scope_parts)

    visit(tree, ())
    return sites


def _grid_format_findings(
    trees: Mapping[str, ast.Module],
    exceptions: Mapping[str, tuple[frozenset[str], str]],
) -> tuple[list[str], list[str]]:
    """Check ``trees`` against the shared grid-formatting rule and pinned ``exceptions``."""

    offenders: list[str] = []
    seen_by_module: dict[str, set[str]] = {}
    for module, tree in sorted(trees.items()):
        if module == GRID_FORMAT_HOME:
            continue
        sites = _grid_format_sites_from_tree(tree)
        if not sites:
            continue
        allowed = exceptions.get(module, (frozenset(), ""))[0]
        seen = seen_by_module.setdefault(module, set())
        for line, scope, kind in sites:
            seen.add(scope)
            if scope not in allowed:
                offenders.append(f"src/mufinder/{module}:{line} ({scope}): {kind}")
    stale = [
        f"src/mufinder/{module} ({scope})"
        for module, (allowed, _reason) in sorted(exceptions.items())
        for scope in sorted(allowed - seen_by_module.get(module, set()))
    ]
    return offenders, stale


def test_grid_format_check_catches_forbidden_shapes_and_respects_home_and_pins() -> None:
    bad_source = (
        "def bad_fstrings(a, b, c):\n"
        '    s1 = f"{a}x{b}x{c}"\n'
        '    s2 = f"{a} x {b} x {c}"\n'
        '    s3 = f"{a} × {b} × {c}"\n'
        '    s4 = f"{a}×{b}×{c}"\n'
        "    return s1, s2, s3, s4\n"
        "def bad_joins(vals):\n"
        '    j1 = "x".join(vals)\n'
        '    j2 = " x ".join(vals)\n'
        '    j3 = "×".join(vals)\n'
        '    j4 = " × ".join(vals)\n'
        "    return j1, j2, j3, j4\n"
        "def allowed_prose(n, m):\n"
        '    return f"{n} × {m} nodes", f"{n}x{m}"\n'
        "class Persisted:\n"
        "    def key(self, g):\n"
        '        return f"{g[0]}x{g[1]}x{g[2]}"\n'
    )
    trees = {
        GRID_FORMAT_HOME: _parse('def grid_text(v): return "×".join(v)\n'),
        "app/sample.py": _parse(bad_source),
    }
    pins = {
        "app/sample.py": (
            frozenset({"Persisted.key", "Stale.scope"}),
            "Persisted test key; see docs/compatibility_policy.rst.",
        )
    }

    offenders, stale = _grid_format_findings(trees, pins)

    assert offenders == [
        "src/mufinder/app/sample.py:2 (bad_fstrings): f-string grid",
        "src/mufinder/app/sample.py:3 (bad_fstrings): f-string grid",
        "src/mufinder/app/sample.py:4 (bad_fstrings): f-string grid",
        "src/mufinder/app/sample.py:5 (bad_fstrings): f-string grid",
        "src/mufinder/app/sample.py:8 (bad_joins): x/× join",
        "src/mufinder/app/sample.py:9 (bad_joins): x/× join",
        "src/mufinder/app/sample.py:10 (bad_joins): x/× join",
        "src/mufinder/app/sample.py:11 (bad_joins): x/× join",
    ]
    assert stale == ["src/mufinder/app/sample.py (Stale.scope)"]
    # Each forbidden form (including split implicit concatenation and escaped
    # multiplication-sign spellings) must pass both the prefilter and AST check.
    for snippet in (
        'f"{a}x{b}x{c}"',
        'f"{a} x {b} x {c}"',
        'f"{a} × {b} × {c}"',
        'f"{a}" " x " f"{b}" " x " f"{c}"',
        '"x".join(v)',
        '" x ".join(v)',
        '"×".join(v)',
        r'"\N{MULTIPLICATION SIGN}".join(v)',
        r'" \N{MULTIPLICATION SIGN} ".join(v)',
        r'"\u00d7".join(v)',
        r'"\u00D7".join(v)',
        r'"\U000000d7".join(v)',
        r'"\U000000D7".join(v)',
        r'"\xd7".join(v)',
        r'"\xD7".join(v)',
        r'f"{a}\N{MULTIPLICATION SIGN}{b}\N{MULTIPLICATION SIGN}{c}"',
        r'f"{a}\u00d7{b}\u00d7{c}"',
        r'f"{a}\xd7{b}\xd7{c}"',
    ):
        assert _GRID_FORMAT_PREFILTER.search(snippet), snippet
        snippet_offenders, _ = _grid_format_findings({"app/snippet.py": _parse(snippet)}, {})
        assert len(snippet_offenders) == 1, snippet


def test_grids_and_supercells_are_formatted_through_domain_text() -> None:
    """All display grids and supercells format through ``mufinder.domain.text`` (``docs/ui_text.rst``)."""

    for module, (_scopes, reason) in PINNED_GRID_FORMAT_EXCEPTIONS.items():
        assert "docs/compatibility_policy.rst" in reason, (
            f"PINNED_GRID_FORMAT_EXCEPTIONS[{module!r}] must cite docs/compatibility_policy.rst."
        )

    trees = {
        path.relative_to(SOURCE_ROOT).as_posix(): _parse_file(path)
        for path in _all_source_files()
        if _GRID_FORMAT_PREFILTER.search(_read_text(path))
    }
    offenders, stale = _grid_format_findings(trees, PINNED_GRID_FORMAT_EXCEPTIONS)
    assert not offenders, (
        "Hand-formatted grid/supercell strings found outside mufinder.domain.text; use "
        "grid_text, dimensions_text or supercell_text instead:\n" + "\n".join(offenders)
    )
    assert not stale, "Remove stale entries from PINNED_GRID_FORMAT_EXCEPTIONS:\n" + "\n".join(
        stale
    )


#: Qt calls that set a window's title from a literal: method -> the title's
#: argument index, for calls on the class named. ``"__init__"`` is the class's
#: own constructor (``QMessageBox(icon, title, text)``).
QT_TITLE_CALLS: dict[str, dict[str, int]] = {
    "QMessageBox": {
        **dict.fromkeys(("warning", "information", "question", "critical", "about"), 1),
        "__init__": 1,
    },
    "QFileDialog": {"__init__": 1}
    | dict.fromkeys(
        (
            "getOpenFileName",
            "getOpenFileNames",
            "getSaveFileName",
            "getExistingDirectory",
            "getOpenFileUrl",
            "getOpenFileUrls",
            "getSaveFileUrl",
            "getExistingDirectoryUrl",
        ),
        1,
    ),
    "QInputDialog": dict.fromkeys(
        ("getText", "getInt", "getDouble", "getItem", "getMultiLineText"), 1
    ),
    "QColorDialog": {"getColor": 2},
}

#: Keywords a title is passed by (Qt's file dialogs call it ``caption``).
TITLE_KEYWORDS = frozenset({"title", "caption"})

#: Calls whose ``title`` keyword becomes a window title, or its end, later and
#: out of sight of the call graph the check follows: a configure request is
#: read by the dialog runner, and a ``PlotFrame``'s pop-out window is titled
#: ``<dialog title> - <plot title>``.
TITLE_FIELD_CALLS = frozenset({"SourceConfigureRequest", "QuantumConfigureRequest", "PlotFrame"})

#: A workflow controller's dependencies and context, which open a titled box
#: with the parent already bound: name -> title index, for calls on a receiver
#: named in ``BOUND_TITLE_RECEIVERS`` (``self._context.show_info(title, text)``
#: or a local ``context``). Other calls on them are read as any other call.
BOUND_TITLE_CALLS: dict[str, int] = {"show_warning": 0, "show_info": 0, "confirm_choice": 0}
BOUND_TITLE_RECEIVERS = frozenset({"_deps", "_context", "deps", "context"})

#: Dialog titles that still break sentence case (``docs/ui_text.rst``), with the
#: number of places each is set. Every literal dialog title is now in sentence
#: case, so this pin table stays empty.
PINNED_TITLE_CASE_DIALOG_TITLES: dict[str, int] = {}


def _literal_title(node: ast.AST) -> list[str]:
    """The literal titles ``node`` can give: both arms of a conditional, ``{}`` per field."""

    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [node.value]
    if isinstance(node, ast.JoinedStr):
        return [
            "".join(
                value.value if isinstance(value, ast.Constant) else "{}" for value in node.values
            )
        ]
    if isinstance(node, ast.IfExp):
        return _literal_title(node.body) + _literal_title(node.orelse)
    return []


def _title_argument(call: ast.Call, index: int) -> ast.AST | None:
    if len(call.args) > index and not any(
        isinstance(arg, ast.Starred) for arg in call.args[: index + 1]
    ):
        return call.args[index]
    return next((kw.value for kw in call.keywords if kw.arg in TITLE_KEYWORDS), None)


def _called_name(call: ast.Call) -> str | None:
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    if isinstance(call.func, ast.Name):
        return call.func.id
    return None


def _title_node(call: ast.Call, sinks: Mapping[str, int]) -> ast.AST | None:
    """The argument ``call`` passes as a window title, if it opens or titles one."""

    name = _called_name(call)
    receiver = call.func.value if isinstance(call.func, ast.Attribute) else None
    if isinstance(receiver, ast.Name) and name in QT_TITLE_CALLS.get(receiver.id, {}):
        return _title_argument(call, QT_TITLE_CALLS[receiver.id][name])
    if isinstance(call.func, ast.Name) and name in QT_TITLE_CALLS:
        index = QT_TITLE_CALLS[name].get("__init__")
        return None if index is None else _title_argument(call, index)
    receiver_name = (
        receiver.attr
        if isinstance(receiver, ast.Attribute)
        else receiver.id
        if isinstance(receiver, ast.Name)
        else None
    )
    if receiver_name in BOUND_TITLE_RECEIVERS and name in BOUND_TITLE_CALLS:
        return _title_argument(call, BOUND_TITLE_CALLS[name])
    if name in sinks:
        return _title_argument(call, sinks[name])
    if name in TITLE_FIELD_CALLS:
        return next((kw.value for kw in call.keywords if kw.arg == "title"), None)
    return None


def _title_parameter(function: ast.FunctionDef) -> int | None:
    """The index of ``function``'s ``title`` parameter, ``self`` not counted."""

    params = [arg.arg for arg in (*function.args.posonlyargs, *function.args.args)]
    if params[:1] in (["self"], ["cls"]):
        params = params[1:]
    params += [arg.arg for arg in function.args.kwonlyargs]
    return params.index("title") if "title" in params else None


def _title_attributes(function: ast.FunctionDef) -> set[str]:
    """The ``self`` attributes ``function`` stores its ``title`` parameter in."""

    return {
        target.attr
        for node in ast.walk(function)
        if isinstance(node, ast.Assign | ast.AnnAssign)
        and isinstance(node.value, ast.Name)
        and node.value.id == "title"
        for target in (node.targets if isinstance(node, ast.Assign) else [node.target])
        if isinstance(target, ast.Attribute)
        and isinstance(target.value, ast.Name)
        and target.value.id == "self"
    }


_SCAN_POP_CLASS = object()
_SCAN_POP_FN = object()
_SCAN_RESTORE_WIRING = object()


@cache
def _scan_app_tree(tree: ast.Module) -> _AppTreeScan:
    """Walk ``tree`` once iteratively to feed style, title, control-label and wiring checks."""

    calls: list[ast.Call] = []
    scoped_calls: list[
        tuple[
            ast.Call,
            ast.ClassDef | None,
            tuple[ast.FunctionDef | ast.AsyncFunctionDef, ...],
            str,
            bool,
        ]
    ] = []
    class_nodes: list[ast.ClassDef] = []
    class_defs: list[tuple[str, str, tuple[str | None, ...]]] = []
    wiring_self_uses: list[tuple[str, str]] = []
    has_entry_point = False

    classes: list[ast.ClassDef] = []
    fn_stack: list[ast.FunctionDef | ast.AsyncFunctionDef] = []
    # Track whether the current direct container is a ClassDef (where local-name
    # resolution returns frozenset()) vs a FunctionDef or Module.
    scope_kinds: list[bool] = [False]
    scope_names: list[str] = []
    scope_str = "<module>"
    fn_tuple: tuple[ast.FunctionDef | ast.AsyncFunctionDef, ...] = ()
    in_wiring_body = True
    wiring_stack: list[bool] = []

    ClassDef = ast.ClassDef
    FunctionDef = ast.FunctionDef
    AsyncFunctionDef = ast.AsyncFunctionDef
    Name = ast.Name
    Attribute = ast.Attribute
    Call = ast.Call
    AST = ast.AST
    self_wiring = SELF_WIRING_NAMES
    entry_points = JOB_TABLE_ENTRY_POINTS
    skip_types = frozenset(
        (
            int,
            str,
            bytes,
            bool,
            float,
            type(None),
            ast.Constant,
            ast.Load,
            ast.Store,
            ast.Del,
            ast.arg,
        )
    )

    stack: list[object] = list(reversed(tree.body))
    pop = stack.pop
    append = stack.append

    while stack:
        item = pop()
        if item is _SCAN_POP_CLASS:
            classes.pop()
            scope_kinds.pop()
            scope_names.pop()
            scope_str = ".".join(scope_names) if scope_names else "<module>"
            fn_tuple = () if scope_kinds[-1] else tuple(fn_stack)
            continue
        if item is _SCAN_POP_FN:
            fn_stack.pop()
            scope_kinds.pop()
            scope_names.pop()
            scope_str = ".".join(scope_names) if scope_names else "<module>"
            fn_tuple = () if scope_kinds[-1] else tuple(fn_stack)
            continue
        if item is _SCAN_RESTORE_WIRING:
            in_wiring_body = wiring_stack.pop()
            continue

        node_type = type(item)
        if node_type in skip_types:
            continue
        if node_type is Name:
            if in_wiring_body:
                nid = item.id  # type: ignore[attr-defined]
                if nid in self_wiring:
                    wiring_self_uses.append((scope_str, nid))
                if nid in entry_points:
                    has_entry_point = True
            continue
        if node_type is Attribute:
            if in_wiring_body:
                attr = item.attr  # type: ignore[attr-defined]
                if attr in self_wiring:
                    wiring_self_uses.append((scope_str, attr))
                if attr in entry_points:
                    has_entry_point = True
            val = item.value  # type: ignore[attr-defined]
            if type(val) not in skip_types:
                append(val)
            continue
        if node_type is ClassDef:
            cls_node: ast.ClassDef = item  # type: ignore[assignment]
            # Body runs after class push, decorators/bases/keywords run in outer scope.
            append(_SCAN_POP_CLASS)
            for stmt in reversed(cls_node.body):
                append(stmt)
            # Push class-enter sentinel as a tuple to transition between signature and body.
            append((_SCAN_POP_CLASS, cls_node))
            if cls_node.decorator_list or cls_node.bases or cls_node.keywords:
                wiring_stack.append(in_wiring_body)
                append(_SCAN_RESTORE_WIRING)
                in_wiring_body = False
                for outer in reversed(cls_node.keywords):
                    append(outer)
                for outer in reversed(cls_node.bases):
                    append(outer)
                for outer in reversed(cls_node.decorator_list):
                    append(outer)
            continue
        if node_type is FunctionDef or node_type is AsyncFunctionDef:
            fn_node: ast.FunctionDef | ast.AsyncFunctionDef = item  # type: ignore[assignment]
            append(_SCAN_POP_FN)
            for stmt in reversed(fn_node.body):
                append(stmt)
            append((_SCAN_POP_FN, fn_node))
            fn_args = fn_node.args
            has_arg_exprs = bool(
                fn_args.defaults or any(d is not None for d in fn_args.kw_defaults)
            )
            if fn_node.decorator_list or fn_node.returns is not None or has_arg_exprs:
                wiring_stack.append(in_wiring_body)
                append(_SCAN_RESTORE_WIRING)
                in_wiring_body = False
                if fn_node.returns is not None:
                    append(fn_node.returns)
                if has_arg_exprs:
                    for default in reversed(fn_args.kw_defaults):
                        if default is not None and type(default) not in skip_types:
                            append(default)
                    for default in reversed(fn_args.defaults):
                        if type(default) not in skip_types:
                            append(default)
                for outer in reversed(fn_node.decorator_list):
                    append(outer)
            continue
        if node_type is tuple:
            marker, target = item  # type: ignore[misc]
            if marker is _SCAN_POP_CLASS:
                classes.append(target)
                class_nodes.append(target)
                scope_kinds.append(True)
                scope_names.append(target.name)
                scope_str = ".".join(scope_names)
                fn_tuple = ()
                if in_wiring_body:
                    bases = tuple(_simple_name(base) for base in target.bases)
                    class_defs.append((scope_str, target.name, bases))
            else:
                fn_stack.append(target)
                scope_kinds.append(False)
                scope_names.append(target.name)
                scope_str = ".".join(scope_names)
                fn_tuple = tuple(fn_stack)
                if in_wiring_body:
                    fn_name = target.name
                    if fn_name in self_wiring:
                        wiring_self_uses.append((scope_str, fn_name))
                    if fn_name in entry_points:
                        has_entry_point = True
            continue
        if node_type is Call:
            call_node: ast.Call = item  # type: ignore[assignment]
            calls.append(call_node)
            scoped_calls.append(
                (call_node, classes[-1] if classes else None, fn_tuple, scope_str, in_wiring_body)
            )
            for kw in reversed(call_node.keywords):
                if type(kw.value) not in skip_types:
                    append(kw.value)
            for arg in reversed(call_node.args):
                if type(arg) not in skip_types:
                    append(arg)
            if type(call_node.func) not in skip_types:
                append(call_node.func)
            continue
        for value in item.__dict__.values():
            value_type = type(value)
            if value_type in skip_types:
                continue
            if value_type is list:
                for child in reversed(value):
                    child_type = type(child)
                    if child_type not in skip_types and isinstance(child, AST):
                        append(child)
            elif isinstance(value, AST):
                append(value)

    return _AppTreeScan(
        calls=tuple(calls),
        scoped_calls=tuple(scoped_calls),
        class_nodes=tuple(class_nodes),
        class_defs=tuple(class_defs),
        wiring_self_uses=tuple(wiring_self_uses),
        has_entry_point=has_entry_point,
    )


@cache
def _tree_calls(tree: ast.Module) -> tuple[ast.Call, ...]:
    """Cache every ``ast.Call`` inside ``tree`` across harness checks."""

    return _scan_app_tree(tree).calls


def _fast_calls(root: ast.AST) -> list[ast.Call]:
    """Return every ``ast.Call`` inside ``root`` without ``ast.walk`` generator overhead."""

    calls: list[ast.Call] = []
    stack: list[ast.AST] = [root]
    pop = stack.pop
    append = stack.append
    Call = ast.Call
    AST = ast.AST
    skip_types = (ast.Name, ast.Constant, ast.Load, ast.Store, ast.Del, ast.arg)
    while stack:
        node = pop()
        node_type = type(node)
        if node_type in skip_types:
            continue
        if node_type is Call:
            calls.append(node)
        for value in node.__dict__.values():
            value_type = type(value)
            if value_type is list:
                for item in value:
                    if isinstance(item, AST) and type(item) not in skip_types:
                        append(item)
            elif isinstance(value, AST) and value_type not in skip_types:
                append(value)
    return calls


def _dialog_title_sinks(trees: Sequence[ast.Module]) -> dict[str, int]:
    """Name -> title argument index of every app function that shows its ``title``.

    Starts from ``setWindowTitle`` and the Qt dialogs' own calls, and adds each
    function (a class, for its ``__init__``) that passes its ``title`` parameter
    on to a known sink, until no more are found. A title a method stores on
    ``self`` counts as passed on wherever its class passes that attribute to a
    sink. Methods are counted without ``self``.
    """

    # (name, title index, pre-extracted calls in body, what stands for the title there)
    functions: list[tuple[str, int, list[ast.Call], set[str]]] = []
    class_calls_cache: dict[int, list[ast.Call]] = {}
    for tree in trees:
        owners: list[ast.AST] = [tree, *_scan_app_tree(tree).class_nodes]
        for owner in owners:
            for node in owner.body:
                if not isinstance(node, ast.FunctionDef):
                    continue
                index = _title_parameter(node)
                if index is None:
                    continue
                if isinstance(owner, ast.Module):
                    functions.append((node.name, index, _fast_calls(node), set()))
                    continue
                name = owner.name if node.name == "__init__" else node.name
                functions.append((name, index, _fast_calls(node), set()))
                attributes = _title_attributes(node)
                if attributes:
                    owner_id = id(owner)
                    owner_calls = class_calls_cache.get(owner_id)
                    if owner_calls is None:
                        owner_calls = _fast_calls(owner)
                        class_calls_cache[owner_id] = owner_calls
                    functions.append((name, index, owner_calls, attributes))

    def passes_title(argument: ast.AST | None, attributes: set[str]) -> bool:
        if not attributes:
            return isinstance(argument, ast.Name) and argument.id == "title"
        return (
            isinstance(argument, ast.Attribute)
            and isinstance(argument.value, ast.Name)
            and argument.value.id == "self"
            and argument.attr in attributes
        )

    sinks: dict[str, int] = {"setWindowTitle": 0}
    found = True
    while found:
        found = False
        for name, index, calls, attributes in functions:
            if name in sinks:
                continue
            if any(passes_title(_title_node(call, sinks), attributes) for call in calls):
                sinks[name] = index
                found = True
    return sinks


def _dialog_titles_from_trees(trees: Sequence[tuple[str, ast.Module]]) -> list[tuple[str, str]]:
    """``(where, title)`` for every literal dialog title in ``(name, tree)`` modules."""

    sinks = _dialog_title_sinks([tree for _where, tree in trees])
    candidate_names = (
        set(sinks)
        | set(TITLE_FIELD_CALLS)
        | set(BOUND_TITLE_CALLS)
        | set(QT_TITLE_CALLS)
        | {method for methods in QT_TITLE_CALLS.values() for method in methods}
    )
    Attribute = ast.Attribute
    Name = ast.Name
    titles: list[tuple[str, str]] = []
    for where, tree in trees:
        for call in _tree_calls(tree):
            func = call.func
            func_type = type(func)
            name = func.attr if func_type is Attribute else func.id if func_type is Name else None
            if name not in candidate_names:
                continue
            argument = _title_node(call, sinks)
            for title in _literal_title(argument) if argument is not None else ():
                titles.append((f"{where}:{call.lineno}", title))
    return titles


def _dialog_titles(sources: Sequence[tuple[str, str]]) -> list[tuple[str, str]]:
    """``(where, title)`` for every literal dialog title in ``(name, source)`` modules."""

    return _dialog_titles_from_trees([(where, _parse(source)) for where, source in sources])


def test_dialog_title_check_follows_titles_through_helpers() -> None:
    source = (
        "def ask(parent, title, text):\n"
        "    box = QMessageBox(parent)\n"
        "    box.setWindowTitle(title)\n"
        "def confirm(parent, title):\n"
        "    return ask(parent, title, 'Sure?')\n"
        "class Editor(QDialog):\n"
        "    def __init__(self, *, title):\n"
        "        self.setWindowTitle(title)\n"
        "class Frame:\n"
        "    def __init__(self, canvas, *, title):\n"
        "        self._title = title\n"
        "    def pop_out(self):\n"
        "        Editor(title=self._title)\n"
        "def page():\n"
        "    confirm(None, 'Remove Rows')\n"
        "    Editor(title='Edit Plane' if edit else 'Add plane')\n"
        "    Frame(canvas, title='Moment Plot')\n"
        "    QMessageBox.warning(None, f'Export {name} Failed', 'text')\n"
        "    QMessageBox(QMessageBox.Icon.Warning, 'Load Failed', 'text')\n"
        "    QFileDialog.getOpenFileName(None, caption='Choose File')\n"
        "    QColorDialog.getColor(colour, None, 'Choose Colour')\n"
        "    logger.warning('%s', 'Not A Title')\n"
        "    make_card(title='Recent Projects')\n"
        "    self._deps.confirm_choice('Change functional?', 'Use The Default?')\n"
        "    self._context.show_info('No Project', 'Open One First.')\n"
        "    context.show_warning('Cleanup Failed', 'Could Not Delete.')\n"
        "    self._context.confirm(None, 'Keep Files')\n"
    )

    titles = [title for _where, title in _dialog_titles([("m", source)])]

    assert sorted(titles) == [
        "Add plane",
        "Change functional?",
        "Choose Colour",
        "Choose File",
        "Cleanup Failed",
        "Edit Plane",
        "Export {} Failed",
        "Keep Files",
        "Load Failed",
        "Moment Plot",
        "No Project",
        "Remove Rows",
    ]
    assert title_case_words("Add plane") == []
    assert title_case_words("Configure K-Point Parameters") == ["Point", "Parameters"]
    assert title_case_words("Inspect NEB parameters") == []
    assert title_case_words("Configure K-point parameters") == []
    assert title_case_words("Run Magnetic Fields") == []
    assert title_case_words("Export Muon Sites CIF") == ["Muon", "Sites"]
    assert title_case_words("Invalid Hubbard U table") == []
    assert title_case_words("About Qt") == []
    assert title_case_words("Configure Quantum Corrections parameters") == []
    assert title_case_words("Configure Quantum Corrections parameters", pages=False) == [
        "Quantum",
        "Corrections",
    ]


def test_dialog_titles_are_in_sentence_case() -> None:
    """Window, message-box and Qt dialog titles follow ``docs/ui_text.rst``.

    Only literal titles are read; a title held in a variable or a class constant
    (the parameter dialogs' subjects) is checked where it is shown, in
    ``tests/app/test_parameter_dialog_baseline.py``.
    """

    titles = _dialog_titles_from_trees(list(_app_module_trees().items()))
    breaking: dict[str, list[str]] = {}
    for where, title in titles:
        if title_case_words(title):
            breaking.setdefault(title, []).append(where)
    grown = {
        title: places
        for title, places in breaking.items()
        if len(places) > PINNED_TITLE_CASE_DIALOG_TITLES.get(title, 0)
    }
    fallen = {
        title: len(breaking.get(title, ()))
        for title, count in PINNED_TITLE_CASE_DIALOG_TITLES.items()
        if len(breaking.get(title, ())) < count
    }

    assert not grown, (
        "Dialog titles in title case; write them in sentence case (docs/ui_text.rst): "
        + "; ".join(f"{title!r} at {', '.join(places)}" for title, places in sorted(grown.items()))
    )
    assert not fallen, f"Fewer title-case titles; lower their pins (0 removes one): {fallen}"


#: Receiver-name markers whose ``.setTitle(...)`` sets a ``QGroupBox`` title.
UI_GROUP_BOX_RECEIVER_WORDS = ("group", "box")

#: Keyword arguments on helper calls that supply a group-box title.
UI_GROUP_TITLE_KEYWORDS = frozenset({"jobs_group_title", "table_group_title"})

#: Receiver-name markers whose ``.setText(...)`` sets a button or menu-action label.
UI_CONTROL_RECEIVER_WORDS = ("button", "btn", "action", "toggle")

#: Keyword arguments on helper calls that supply a button's label.
UI_BUTTON_LABEL_KEYWORDS = frozenset(
    {
        "action_text",
        "continue_label",
        "setup_label",
        "accept_text",
        "accept_label",
        "reject_label",
        "cancel_label",
    }
)


def _is_control_set_text_receiver(node: ast.AST) -> bool:
    """Whether ``node`` is a button, menu action or toggle whose ``setText`` labels a control."""

    name = _simple_name(node)
    if name is not None:
        lower = name.lower()
        return any(word in lower for word in UI_CONTROL_RECEIVER_WORDS)
    if isinstance(node, ast.Call):
        called = _called_name(node)
        return called in ("button", "toggleViewAction")
    return False


def _is_group_box_receiver(
    node: ast.AST, enclosing_class: ast.ClassDef | None, group_classes: frozenset[str]
) -> bool:
    """Whether ``node`` is a ``QGroupBox`` receiver (by name, or ``self`` in a subclass)."""

    name = _simple_name(node)
    if name is None:
        return False
    if name == "self" and enclosing_class is not None and enclosing_class.name in group_classes:
        return True
    lower = name.lower()
    return any(word in lower for word in UI_GROUP_BOX_RECEIVER_WORDS)


def _is_menu_receiver(
    node: ast.AST, enclosing_class: ast.ClassDef | None, menu_classes: frozenset[str]
) -> bool:
    """Whether ``node`` is a ``QMenu`` receiver (by name, or ``self`` in a ``QMenu`` subclass)."""

    name = _simple_name(node)
    if name is None:
        return False
    if name == "self" and enclosing_class is not None and enclosing_class.name in menu_classes:
        return True
    return "menu" in name.lower()


def _module_dotted_name(where: str) -> str:
    """Convert ``"app/foo/bar.py"`` to ``"mufinder.app.foo.bar"`` (or keep synthetic names)."""

    if not where.endswith(".py"):
        return where
    stem = where.removesuffix(".py")
    if stem.endswith("/__init__"):
        stem = stem.removesuffix("/__init__")
    return "mufinder." + stem.replace("/", ".")


def _resolve_import_module(where: str, module: str | None, level: int) -> str | None:
    """Resolve an absolute or relative ``ImportFrom`` target to a dotted module name."""

    if level == 0:
        return module
    current = _module_dotted_name(where).split(".")
    is_package = where.endswith("/__init__.py")
    base_parts = current if is_package else current[:-1]
    drop = level - 1
    if drop > len(base_parts):
        return None
    prefix = base_parts[: len(base_parts) - drop]
    if module:
        return ".".join([*prefix, module])
    return ".".join(prefix) if prefix else None


def _assigned_string_literals(body: Sequence[ast.stmt]) -> dict[str, list[str]]:
    """Collect direct ``NAME = <literal>`` bindings in ``body`` (empty literals kept as ``[]``)."""

    bindings: dict[str, list[str]] = {}
    for stmt in body:
        targets: list[ast.expr] = []
        value: ast.expr | None = None
        if isinstance(stmt, ast.Assign):
            targets = list(stmt.targets)
            value = stmt.value
        elif isinstance(stmt, ast.AnnAssign):
            targets = [stmt.target]
            value = stmt.value
        if value is None:
            continue
        raw = _literal_title(value)
        if not raw:
            continue
        literals = [text for text in raw if text]
        for target in targets:
            if isinstance(target, ast.Name):
                slot = bindings.setdefault(target.id, [])
                for text in literals:
                    if text not in slot:
                        slot.append(text)
    return bindings


def _assigned_string_sequences(body: Sequence[ast.stmt]) -> dict[str, list[str]]:
    """Collect direct ``NAME = ("a", "b")`` / ``["a", "b"]`` sequence bindings in ``body``."""

    bindings: dict[str, list[str]] = {}
    for stmt in body:
        targets: list[ast.expr] = []
        value: ast.expr | None = None
        if isinstance(stmt, ast.Assign):
            targets = list(stmt.targets)
            value = stmt.value
        elif isinstance(stmt, ast.AnnAssign):
            targets = [stmt.target]
            value = stmt.value
        if not isinstance(value, (ast.Tuple, ast.List)):
            continue
        literals = [text for elt in value.elts for text in _literal_title(elt) if text]
        if not literals and value.elts:
            continue
        for target in targets:
            if isinstance(target, ast.Name):
                slot = bindings.setdefault(target.id, [])
                for text in literals:
                    if text not in slot:
                        slot.append(text)
    return bindings


def _scoped_constant_bindings(
    trees: Sequence[tuple[str, ast.Module]],
) -> tuple[
    dict[str, dict[str, list[str]]],
    dict[str, dict[str, str]],
    dict[str, dict[str, list[str]]],
    dict[str, dict[str, list[str]]],
    dict[str, dict[str, list[str]]],
]:
    """Collect module-scoped constants, imported module aliases and per-class attributes.

    Only top-level module statements contribute to ``module_constants``,
    ``module_sequences`` and ``module_aliases`` so function-local imports never
    leak to sibling functions. ``from ... import`` bindings (including relative
    imports and re-exports) are resolved to a fixed point.
    """

    dotted_to_where: dict[str, str] = {}
    module_constants: dict[str, dict[str, list[str]]] = {}
    module_sequences: dict[str, dict[str, list[str]]] = {}
    module_aliases: dict[str, dict[str, str]] = {}
    class_attributes: dict[str, dict[str, list[str]]] = {}
    class_sequences: dict[str, dict[str, list[str]]] = {}

    for where, tree in trees:
        dotted_to_where[_module_dotted_name(where)] = where
        module_constants[where] = _assigned_string_literals(tree.body)
        module_sequences[where] = _assigned_string_sequences(tree.body)
        module_aliases[where] = {}
        for node in _scan_app_tree(tree).class_nodes:
            cls_slot = class_attributes.setdefault(node.name, {})
            for attr, vals in _assigned_string_literals(node.body).items():
                attr_slot = cls_slot.setdefault(attr, [])
                for text in vals:
                    if text not in attr_slot:
                        attr_slot.append(text)
            cls_seq_slot = class_sequences.setdefault(node.name, {})
            for attr, vals in _assigned_string_sequences(node.body).items():
                attr_seq_slot = cls_seq_slot.setdefault(attr, [])
                for text in vals:
                    if text not in attr_seq_slot:
                        attr_seq_slot.append(text)

    from_imports: list[tuple[str, str, str, str]] = []
    for where, tree in trees:
        local_aliases = module_aliases[where]
        for stmt in tree.body:
            if isinstance(stmt, ast.ImportFrom):
                resolved_mod = _resolve_import_module(where, stmt.module, stmt.level)
                if not resolved_mod:
                    continue
                target_where = dotted_to_where.get(resolved_mod)
                for alias in stmt.names:
                    local_name = alias.asname or alias.name
                    if target_where is not None:
                        from_imports.append((where, target_where, alias.name, local_name))
                    sub_where = dotted_to_where.get(f"{resolved_mod}.{alias.name}")
                    if sub_where is not None:
                        local_aliases[local_name] = sub_where
            elif isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    target_where = dotted_to_where.get(alias.name)
                    if target_where is not None and alias.asname:
                        local_aliases[alias.asname] = target_where

    changed = True
    while changed:
        changed = False
        for where, target_where, orig_name, local_name in from_imports:
            for table in (module_constants, module_sequences):
                vals = table[target_where].get(orig_name)
                if not vals:
                    continue
                slot = table[where].setdefault(local_name, [])
                for text in vals:
                    if text not in slot:
                        slot.append(text)
                        changed = True

    return (
        module_constants,
        module_aliases,
        class_attributes,
        module_sequences,
        class_sequences,
    )


def _ordered_class_bases(trees: Sequence[tuple[str, ast.Module]]) -> dict[str, list[str]]:
    """Map each class name to its declared base class names in declaration order."""

    bases_by_name: dict[str, list[str]] = {}
    for _where, tree in trees:
        for node in _iter_statements(tree):
            if isinstance(node, ast.ClassDef):
                slot = bases_by_name.setdefault(node.name, [])
                for base in node.bases:
                    base_name = _simple_name(base)
                    if base_name and base_name not in slot:
                        slot.append(base_name)
    return bases_by_name


def _effective_class_attribute(
    class_name: str,
    attr: str,
    *,
    definitions: list[tuple[str, set[str | None]]],
    bases_by_name: Mapping[str, Sequence[str]],
    class_attributes: Mapping[str, Mapping[str, list[str]]],
) -> list[str]:
    """Resolve the effective ``self.<attr>`` values for ``class_name`` and its subclasses.

    For each concrete receiver class ``R`` (``class_name`` and every subclass of it),
    walks ``R`` upward through its bases and stops at the first class declaring
    ``attr``. A subclass override therefore shadows its base class's value rather than
    triggering on a shadowed base literal, while a base-class call reading an abstract
    placeholder still checks every concrete subclass override.
    """

    found: list[str] = []
    receivers = sorted(_subclasses(definitions, {class_name}))
    for receiver in receivers:
        seen: set[str] = set()
        queue = [receiver]
        while queue:
            current = queue.pop(0)
            if current in seen:
                continue
            seen.add(current)
            attrs = class_attributes.get(current, {})
            if attr in attrs:
                for text in attrs[attr]:
                    if text not in found:
                        found.append(text)
                break
            queue.extend(bases_by_name.get(current, ()))
    return found


def _function_local_names(function: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    """Return parameter and local target names bound directly inside ``function``."""

    names: set[str] = {
        arg.arg
        for arg in (
            *function.args.posonlyargs,
            *function.args.args,
            *function.args.kwonlyargs,
        )
    }
    if function.args.vararg is not None:
        names.add(function.args.vararg.arg)
    if function.args.kwarg is not None:
        names.add(function.args.kwarg.arg)

    def _collect_target(target: ast.AST) -> None:
        t_type = type(target)
        if t_type is ast.Name:
            names.add(target.id)  # type: ignore[attr-defined]
        elif t_type is ast.Tuple or t_type is ast.List:
            for elt in target.elts:  # type: ignore[attr-defined]
                _collect_target(elt)
        elif t_type is ast.Starred:
            _collect_target(target.value)  # type: ignore[attr-defined]

    # Walk only statements in this function's own scope (not nested defs/classes)
    # plus NamedExpr expressions if any appear.
    stmt_stack: list[ast.stmt] = list(function.body)
    Assign = ast.Assign
    AnnAssign = ast.AnnAssign
    For = ast.For
    AsyncFor = ast.AsyncFor
    With = ast.With
    AsyncWith = ast.AsyncWith
    Import = ast.Import
    ImportFrom = ast.ImportFrom
    FunctionDef = ast.FunctionDef
    AsyncFunctionDef = ast.AsyncFunctionDef
    ClassDef = ast.ClassDef
    If = ast.If
    While = ast.While
    Try = ast.Try
    TryStar = getattr(ast, "TryStar", Try)
    Match = ast.Match
    NamedExpr = ast.NamedExpr

    while stmt_stack:
        stmt = stmt_stack.pop()
        st = type(stmt)
        if st is FunctionDef or st is AsyncFunctionDef or st is ClassDef:
            names.add(stmt.name)  # type: ignore[attr-defined]
            continue
        if st is Assign:
            for target in stmt.targets:  # type: ignore[attr-defined]
                _collect_target(target)
        elif st is AnnAssign:
            _collect_target(stmt.target)  # type: ignore[attr-defined]
        elif st is For or st is AsyncFor:
            _collect_target(stmt.target)  # type: ignore[attr-defined]
            stmt_stack.extend(stmt.body)  # type: ignore[attr-defined]
            stmt_stack.extend(stmt.orelse)  # type: ignore[attr-defined]
        elif st is With or st is AsyncWith:
            for item in stmt.items:  # type: ignore[attr-defined]
                if item.optional_vars is not None:
                    _collect_target(item.optional_vars)
            stmt_stack.extend(stmt.body)  # type: ignore[attr-defined]
        elif st is Import or st is ImportFrom:
            for alias in stmt.names:  # type: ignore[attr-defined]
                names.add(alias.asname or alias.name.split(".")[0])
        elif st is If or st is While:
            stmt_stack.extend(stmt.body)  # type: ignore[attr-defined]
            stmt_stack.extend(stmt.orelse)  # type: ignore[attr-defined]
            # Catch walrus targets in conditions (e.g. ``if (x := ...):``).
            test = stmt.test  # type: ignore[attr-defined]
            if type(test) is NamedExpr:
                _collect_target(test.target)
        elif st is Try or st is TryStar:
            stmt_stack.extend(stmt.body)  # type: ignore[attr-defined]
            stmt_stack.extend(stmt.orelse)  # type: ignore[attr-defined]
            stmt_stack.extend(stmt.finalbody)  # type: ignore[attr-defined]
            for handler in stmt.handlers:  # type: ignore[attr-defined]
                if handler.name:
                    names.add(handler.name)
                stmt_stack.extend(handler.body)
        elif st is Match:
            for case in stmt.cases:  # type: ignore[attr-defined]
                stmt_stack.extend(case.body)
    return names


def _method_return_literals(cls: ast.ClassDef | None, method_name: str) -> list[str]:
    """Return every literal string returned directly by ``cls.<method_name>``."""

    if cls is None:
        return []
    found: list[str] = []

    def _walk_body(node: ast.AST) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                continue
            if isinstance(child, ast.Return) and child.value is not None:
                found.extend(_literal_title(child.value))
            _walk_body(child)

    for member in cls.body:
        if isinstance(member, ast.FunctionDef) and member.name == method_name:
            for stmt in member.body:
                if isinstance(stmt, ast.Return) and stmt.value is not None:
                    found.extend(_literal_title(stmt.value))
                elif not isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    _walk_body(stmt)
    return found


def _resolve_control_strings(
    node: ast.AST | None,
    *,
    where: str,
    module_constants: Mapping[str, Mapping[str, list[str]]],
    module_aliases: Mapping[str, Mapping[str, str]],
    class_attributes: Mapping[str, Mapping[str, list[str]]],
    definitions: list[tuple[str, set[str | None]]],
    bases_by_name: Mapping[str, Sequence[str]],
    enclosing_class: ast.ClassDef | None,
    local_names: frozenset[str],
) -> list[str]:
    """Resolve literal strings from ``node`` within the current module and class hierarchy."""

    if node is None:
        return []
    if isinstance(node, ast.IfExp):
        return _resolve_control_strings(
            node.body,
            where=where,
            module_constants=module_constants,
            module_aliases=module_aliases,
            class_attributes=class_attributes,
            definitions=definitions,
            bases_by_name=bases_by_name,
            enclosing_class=enclosing_class,
            local_names=local_names,
        ) + _resolve_control_strings(
            node.orelse,
            where=where,
            module_constants=module_constants,
            module_aliases=module_aliases,
            class_attributes=class_attributes,
            definitions=definitions,
            bases_by_name=bases_by_name,
            enclosing_class=enclosing_class,
            local_names=local_names,
        )
    direct = _literal_title(node)
    if direct:
        return direct
    if isinstance(node, ast.Name):
        if node.id in local_names:
            return []
        return list(module_constants.get(where, {}).get(node.id, ()))
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        if node.value.id == "self" and enclosing_class is not None:
            return _effective_class_attribute(
                enclosing_class.name,
                node.attr,
                definitions=definitions,
                bases_by_name=bases_by_name,
                class_attributes=class_attributes,
            )
        if node.value.id in local_names:
            return []
        target_where = module_aliases.get(where, {}).get(node.value.id)
        if target_where is not None:
            return list(module_constants.get(target_where, {}).get(node.attr, ()))
        if node.value.id in class_attributes:
            return list(class_attributes[node.value.id].get(node.attr, ()))
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "self"
    ):
        return _method_return_literals(enclosing_class, node.func.attr)
    return []


def _is_bound_receiver_call(call: ast.Call) -> bool:
    """Whether ``call`` is invoked on a bound context/deps receiver (parent already bound)."""

    receiver = call.func.value if isinstance(call.func, ast.Attribute) else None
    receiver_name = (
        receiver.attr
        if isinstance(receiver, ast.Attribute)
        else receiver.id
        if isinstance(receiver, ast.Name)
        else None
    )
    return receiver_name in BOUND_TITLE_RECEIVERS


def _positional_arg(call: ast.Call, index: int) -> ast.AST | None:
    """Return positional argument ``index`` of ``call`` unless preceded by ``*args``."""

    if len(call.args) > index and not any(
        isinstance(arg, ast.Starred) for arg in call.args[: index + 1]
    ):
        return call.args[index]
    return None


def _extract_ui_sequence_strings(
    node: ast.AST | None,
    resolve_fn,
    *,
    resolve_sequence_fn=None,
    pair_first_only: bool = False,
) -> list[str]:
    """Extract literal strings from a tuple/list/concatenation/conditional of UI strings."""

    if node is None:
        return []
    if isinstance(node, ast.IfExp):
        return _extract_ui_sequence_strings(
            node.body,
            resolve_fn,
            resolve_sequence_fn=resolve_sequence_fn,
            pair_first_only=pair_first_only,
        ) + _extract_ui_sequence_strings(
            node.orelse,
            resolve_fn,
            resolve_sequence_fn=resolve_sequence_fn,
            pair_first_only=pair_first_only,
        )
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _extract_ui_sequence_strings(
            node.left,
            resolve_fn,
            resolve_sequence_fn=resolve_sequence_fn,
            pair_first_only=pair_first_only,
        ) + _extract_ui_sequence_strings(
            node.right,
            resolve_fn,
            resolve_sequence_fn=resolve_sequence_fn,
            pair_first_only=pair_first_only,
        )
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in ("list", "tuple")
        and len(node.args) == 1
        and not node.keywords
    ):
        return _extract_ui_sequence_strings(
            node.args[0],
            resolve_fn,
            resolve_sequence_fn=resolve_sequence_fn,
            pair_first_only=pair_first_only,
        )
    if isinstance(node, (ast.Tuple, ast.List)):
        elts = node.elts
        if (
            pair_first_only
            and elts
            and all(isinstance(elt, (ast.Tuple, ast.List)) and len(elt.elts) == 2 for elt in elts)
        ):
            found: list[str] = []
            for elt in elts:
                assert isinstance(elt, (ast.Tuple, ast.List))
                found.extend(resolve_fn(elt.elts[0]))
            return found
        found = []
        for elt in elts:
            if isinstance(elt, ast.Starred):
                found.extend(
                    _extract_ui_sequence_strings(
                        elt.value,
                        resolve_fn,
                        resolve_sequence_fn=resolve_sequence_fn,
                        pair_first_only=pair_first_only,
                    )
                )
            else:
                found.extend(resolve_fn(elt))
        return found
    if resolve_sequence_fn is not None:
        seq_vals = resolve_sequence_fn(node)
        if seq_vals:
            return seq_vals
    return resolve_fn(node)


def _is_mathtext_label(text: str) -> bool:
    """Whether ``text`` contains Matplotlib mathtext (``$`` or ``\\mathrm``)."""

    return "$" in text or "\\mathrm" in text


def _ui_control_labels_from_trees(
    trees: Sequence[tuple[str, ast.Module]],
) -> list[tuple[str, str, str]]:
    """``(where, kind, label)`` for every menu, button, tab, group, header, plot and filter."""

    scans = [(where, tree, _scan_app_tree(tree)) for where, tree in trees]
    definitions: list[tuple[str, set[str | None]]] = []
    bases_by_name: dict[str, list[str]] = {}
    for _where, _tree, scan in scans:
        for _scope, cls_name, bases in scan.class_defs:
            definitions.append((cls_name, set(bases)))
            slot = bases_by_name.setdefault(cls_name, [])
            for base_name in bases:
                if base_name and base_name not in slot:
                    slot.append(base_name)
    button_classes = frozenset(_subclasses(definitions, {"QPushButton", "QToolButton"}))
    menu_classes = frozenset(_subclasses(definitions, {"QMenu"}))
    action_classes = frozenset(_subclasses(definitions, {"QAction"}))
    group_classes = frozenset(_subclasses(definitions, {"QGroupBox"}))
    (
        module_constants,
        module_aliases,
        class_attributes,
        module_sequences,
        class_sequences,
    ) = _scoped_constant_bindings(trees)
    labels: list[tuple[str, str, str]] = []

    interesting_calls = (
        {"addMenu", "setTitle", "__init__", "addAction", "RowMenuAction", "addButton", "setText"}
        | {"addTab", "insertTab", "setTabText", "_add_lazy_tab", "add_table"}
        | {"confirm_destructive", "confirm_choice"}
        | {"create_workflow_table", "setHorizontalHeaderLabels", "setHeaderLabels"}
        | {"set_xlabel", "set_ylabel", "set_title", "suptitle"}
        | {
            "getOpenFileName",
            "getOpenFileNames",
            "getSaveFileName",
            "setNameFilter",
            "setNameFilters",
            "get_open_file_name",
            "get_save_file_name",
            "ExportFormat",
        }
        | button_classes
        | menu_classes
        | action_classes
        | group_classes
    )

    Attribute = ast.Attribute
    Name = ast.Name
    for where, tree, scan in scans:
        fn_locals_cache: dict[ast.FunctionDef | ast.AsyncFunctionDef, set[str]] = {}
        tuple_locals_cache: dict[
            tuple[ast.FunctionDef | ast.AsyncFunctionDef, ...], frozenset[str]
        ] = {(): frozenset()}
        enclosing: ast.ClassDef | None = None
        current_fn_tuple: tuple[ast.FunctionDef | ast.AsyncFunctionDef, ...] = ()

        def _current_locals() -> frozenset[str]:
            cached = tuple_locals_cache.get(current_fn_tuple)
            if cached is not None:
                return cached
            computed: set[str] = set()
            for fn_node in current_fn_tuple:
                local_set = fn_locals_cache.get(fn_node)
                if local_set is None:
                    local_set = _function_local_names(fn_node)
                    fn_locals_cache[fn_node] = local_set
                computed.update(local_set)
            result = frozenset(computed)
            tuple_locals_cache[current_fn_tuple] = result
            return result

        def _resolve(node: ast.AST | None) -> list[str]:
            if node is None:
                return []
            if type(node) is ast.Constant:
                return [node.value] if isinstance(node.value, str) else []
            return _resolve_control_strings(
                node,
                where=where,
                module_constants=module_constants,
                module_aliases=module_aliases,
                class_attributes=class_attributes,
                definitions=definitions,
                bases_by_name=bases_by_name,
                enclosing_class=enclosing,
                local_names=_current_locals(),
            )

        def _resolve_sequence(node: ast.AST | None) -> list[str]:
            if not isinstance(node, (ast.Name, ast.Attribute)):
                return []
            return _resolve_control_strings(
                node,
                where=where,
                module_constants=module_sequences,
                module_aliases=module_aliases,
                class_attributes=class_sequences,
                definitions=definitions,
                bases_by_name=bases_by_name,
                enclosing_class=enclosing,
                local_names=_current_locals(),
            )

        def _record(lineno: int, kind: str, node: ast.AST | None) -> None:
            for text in _resolve(node):
                if text:
                    labels.append((f"{where}:{lineno}", kind, text))

        def _record_filters(lineno: int, node: ast.AST | None, *, sequence: bool = False) -> None:
            raw = (
                _extract_ui_sequence_strings(node, _resolve, resolve_sequence_fn=_resolve_sequence)
                if sequence
                else _resolve(node)
            )
            for text in raw:
                for description in filter_descriptions(text):
                    labels.append((f"{where}:{lineno}", "filter", description))

        def _first_string_arg(
            call: ast.Call, indices: Sequence[int], keyword: str = "text"
        ) -> list[str]:
            for index in indices:
                arg = _positional_arg(call, index)
                if arg is not None:
                    found = _resolve(arg)
                    if found:
                        return found
            kw_node = next((kw.value for kw in call.keywords if kw.arg == keyword), None)
            return _resolve(kw_node)

        def _scan_named_constants(body: Sequence[ast.stmt], cls_node: ast.ClassDef | None) -> None:
            nonlocal enclosing, current_fn_tuple
            enclosing = cls_node
            current_fn_tuple = ()
            for stmt in body:
                targets: list[ast.expr] = []
                value: ast.expr | None = None
                if isinstance(stmt, ast.Assign):
                    targets = list(stmt.targets)
                    value = stmt.value
                elif isinstance(stmt, ast.AnnAssign):
                    targets = [stmt.target]
                    value = stmt.value
                if value is None:
                    continue
                for target in targets:
                    if not isinstance(target, ast.Name):
                        continue
                    target_name = target.id
                    if target_name.endswith("_GROUP_TITLE") or target_name == "RUN_JOBS_TITLE":
                        _record(stmt.lineno, "group", value)
                    elif (
                        target_name.endswith(("_HEADERS", "_COLUMNS"))
                        or target_name == "_KEY_COLUMN_LABEL"
                    ) and "CSV" not in target_name.upper():
                        for text in _extract_ui_sequence_strings(
                            value,
                            _resolve,
                            pair_first_only=target_name.endswith("_COLUMNS"),
                        ):
                            if text:
                                labels.append((f"{where}:{stmt.lineno}", "header", text))

        _scan_named_constants(tree.body, None)
        for cls_node in scan.class_nodes:
            _scan_named_constants(cls_node.body, cls_node)

        for node, call_class, call_fns, _scope_str, _in_wiring in scan.scoped_calls:
            func = node.func
            func_type = type(func)
            name = func.attr if func_type is Attribute else func.id if func_type is Name else None
            has_interesting_name = name in interesting_calls
            kws = node.keywords
            has_button_kw = bool(kws) and any(kw.arg in UI_BUTTON_LABEL_KEYWORDS for kw in kws)
            has_group_kw = bool(kws) and any(kw.arg in UI_GROUP_TITLE_KEYWORDS for kw in kws)
            if not has_interesting_name and not has_button_kw and not has_group_kw:
                continue
            enclosing = call_class
            current_fn_tuple = call_fns
            line = node.lineno
            if has_interesting_name:
                if name == "addMenu" or name in menu_classes:
                    for text in _first_string_arg(node, (0, 1), keyword="title"):
                        labels.append((f"{where}:{line}", "menu", text))
                elif name in group_classes:
                    for text in _first_string_arg(node, (0,), keyword="title"):
                        labels.append((f"{where}:{line}", "group", text))
                elif name == "setTitle" and isinstance(node.func, ast.Attribute) and node.args:
                    if _is_menu_receiver(node.func.value, enclosing, menu_classes):
                        _record(line, "menu", node.args[0])
                    elif _is_group_box_receiver(node.func.value, enclosing, group_classes):
                        _record(line, "group", node.args[0])
                elif (
                    name == "__init__"
                    and isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Call)
                    and _called_name(node.func.value) == "super"
                    and enclosing is not None
                ):
                    enclosing_name = enclosing.name
                    if enclosing_name in menu_classes:
                        for text in _first_string_arg(node, (0,), keyword="title"):
                            labels.append((f"{where}:{line}", "menu", text))
                    elif enclosing_name in group_classes:
                        for text in _first_string_arg(node, (0,), keyword="title"):
                            labels.append((f"{where}:{line}", "group", text))
                    elif enclosing_name in action_classes:
                        for text in _first_string_arg(node, (0, 1)):
                            labels.append((f"{where}:{line}", "menu action", text))
                    elif enclosing_name in button_classes:
                        for text in _first_string_arg(node, (0, 1)):
                            labels.append((f"{where}:{line}", "button", text))
                elif name == "addAction" or name in action_classes:
                    for text in _first_string_arg(node, (0, 1)):
                        labels.append((f"{where}:{line}", "menu action", text))
                elif name == "RowMenuAction":
                    for text in _first_string_arg(node, (0,)):
                        labels.append((f"{where}:{line}", "menu action", text))
                elif name in button_classes:
                    for text in _first_string_arg(node, (0, 1)):
                        labels.append((f"{where}:{line}", "button", text))
                elif name == "addButton":
                    for text in _first_string_arg(node, (0,)):
                        labels.append((f"{where}:{line}", "button", text))
                elif (
                    name == "setText"
                    and isinstance(node.func, ast.Attribute)
                    and _is_control_set_text_receiver(node.func.value)
                    and node.args
                ):
                    _record(line, "button", node.args[0])
                elif name in ("addTab", "insertTab"):
                    indices = (2, 1, 0) if name == "addTab" else (3, 2, 1)
                    for text in _first_string_arg(node, indices, keyword="label"):
                        labels.append((f"{where}:{line}", "tab", text))
                elif name in ("setTabText", "_add_lazy_tab", "add_table"):
                    kw = "title" if name == "_add_lazy_tab" else "label"
                    for text in _first_string_arg(node, (1,), keyword=kw):
                        labels.append((f"{where}:{line}", "tab", text))
                elif name == "confirm_destructive":
                    bound = _is_bound_receiver_call(node)
                    accept_idx, reject_idx = (3, 4) if bound else (4, 5)
                    _record(line, "button", _positional_arg(node, accept_idx))
                    _record(line, "button", _positional_arg(node, reject_idx))
                elif name == "confirm_choice":
                    choices_idx = 2 if _is_bound_receiver_call(node) else 3
                    choices_node = _positional_arg(node, choices_idx) or next(
                        (kw.value for kw in node.keywords if kw.arg == "choices"), None
                    )
                    if isinstance(choices_node, (ast.List, ast.Tuple)):
                        for item in choices_node.elts:
                            if isinstance(item, (ast.List, ast.Tuple)) and len(item.elts) >= 2:
                                _record(line, "button", item.elts[1])
                elif name in (
                    "create_workflow_table",
                    "setHorizontalHeaderLabels",
                    "setHeaderLabels",
                ):
                    kw_name = "headers" if name == "create_workflow_table" else "labels"
                    headers_node = _positional_arg(node, 0) or next(
                        (kw.value for kw in node.keywords if kw.arg == kw_name), None
                    )
                    for text in _extract_ui_sequence_strings(
                        headers_node, _resolve, resolve_sequence_fn=_resolve_sequence
                    ):
                        if text:
                            labels.append((f"{where}:{line}", "header", text))
                elif name in ("set_xlabel", "set_ylabel", "set_title", "suptitle"):
                    kw_name = {
                        "set_xlabel": "xlabel",
                        "set_ylabel": "ylabel",
                        "set_title": "label",
                        "suptitle": "t",
                    }[name]
                    for text in _first_string_arg(node, (0,), keyword=kw_name):
                        if text and not _is_mathtext_label(text):
                            labels.append((f"{where}:{line}", "plot", text))
                elif name in ("getOpenFileName", "getOpenFileNames", "getSaveFileName"):
                    filter_node = _positional_arg(node, 3) or next(
                        (kw.value for kw in node.keywords if kw.arg == "filter"), None
                    )
                    _record_filters(line, filter_node)
                elif name == "setNameFilter":
                    filter_node = _positional_arg(node, 0) or next(
                        (kw.value for kw in node.keywords if kw.arg == "filter"), None
                    )
                    _record_filters(line, filter_node)
                elif name == "setNameFilters":
                    filter_node = _positional_arg(node, 0) or next(
                        (kw.value for kw in node.keywords if kw.arg == "filters"), None
                    )
                    _record_filters(line, filter_node, sequence=True)
                elif name in ("get_open_file_name", "get_save_file_name"):
                    filter_node = _positional_arg(node, 1) or next(
                        (kw.value for kw in node.keywords if kw.arg == "file_filter"), None
                    )
                    _record_filters(line, filter_node)
                elif name == "ExportFormat":
                    desc_node = _positional_arg(node, 1) or next(
                        (kw.value for kw in node.keywords if kw.arg == "description"), None
                    )
                    _record_filters(line, desc_node)
            if has_button_kw:
                for kw in node.keywords:
                    if kw.arg in UI_BUTTON_LABEL_KEYWORDS:
                        _record(line, "button", kw.value)
            if has_group_kw:
                for kw in node.keywords:
                    if kw.arg in UI_GROUP_TITLE_KEYWORDS:
                        _record(line, "group", kw.value)

    return labels


def _ui_control_labels(sources: Sequence[tuple[str, str]]) -> list[tuple[str, str, str]]:
    """``(where, kind, label)`` for every menu entry, button and tab label in ``sources``."""

    return _ui_control_labels_from_trees([(where, _parse(source)) for where, source in sources])


def test_ui_control_label_check_reads_menus_buttons_and_tabs() -> None:
    unrelated = (
        'LABEL = "Output Files"\n'
        'BAD_LOCAL = "Internal Name"\n'
        "class Unrelated:\n"
        '    _EXAMINE_TEXT = "Should Not Collide"\n'
    )
    shared = 'SHARED_RUN = "Run Selected Locally"\n'
    source = (
        "from mufinder.app.shared import SHARED_RUN\n"
        'ADD_TEXT = "Add Cutoff"\n'
        'RESET_TEXT = "Reset View"\n'
        'BAD_LOCAL = "Run now"\n'
        "def diagnostic():\n"
        "    from mufinder.app.unrelated import BAD_LOCAL\n"
        "    return BAD_LOCAL\n"
        "class RecentMenu(QMenu):\n"
        "    def __init__(self, parent=None):\n"
        '        super().__init__("Open &Recent", parent)\n'
        '        self.addAction("&Clear Recent Projects")\n'
        "class BasePage(QWidget):\n"
        '    _EXAMINE_TEXT = ""\n'
        '    _SHADOWED = "Internal Base"\n'
        "    def build_base(self):\n"
        "        QPushButton(self._EXAMINE_TEXT)\n"
        "class Page(BasePage):\n"
        '    _EXAMINE_TEXT = "Examine K-Point Convergence"\n'
        '    _SHADOWED = "Run now"\n'
        "    def _adopt_text(self):\n"
        "        def inner():\n"
        '            return "Nested Non Label"\n'
        '        return f"Set {self._val} as Project Default"\n'
        "    def build(self, menu, tabs, buttons, LABEL):\n"
        "        if cond:\n"
        "            def nested():\n"
        '                ADD_TEXT = "shadowed only inside nested"\n'
        '        menu.addMenu(icon("f"), "&File")\n'
        '        menu.setTitle("Sub &Menu")\n'
        '        menu.addAction(icon("x"), "Re&move Imported Relaxations…")\n'
        '        QPushButton(RESET_TEXT if cond else "Cancel")\n'
        "        QPushButton(ADD_TEXT)\n"
        "        QPushButton(BAD_LOCAL)\n"
        "        QPushButton(self._SHADOWED)\n"
        "        QPushButton(LABEL)\n"
        "        self._run_button.setText(SHARED_RUN if count else ADD_TEXT)\n"
        '        buttons.addButton("Create Plane", role)\n'
        '        buttons.button(Ok).setText("Use Structure")\n'
        "        self._adopt_button.setText(self._adopt_text())\n"
        '        tabs.addTab(w, "Phonon Modes")\n'
        '        tabs.insertTab(0, "Inserted Tab")\n'
        '        tabs.setTabText(0, "Batch Search")\n'
        '        self._add_lazy_tab(tabs, "Muon Coupling", fn)\n'
        '        confirm_choice(self, "Title", "Text", [("a", "Open Setup > HPC Clusters…")])\n'
        '        self._deps.confirm_choice("Title", "Text", [("b", "Change Functional")])\n'
        '        confirm_destructive(self, "Title", "Text", "Detail", "Clear Phases")\n'
        '        resolve_target_keys(cancel_label="Keep Running")\n'
        '        make_card(action_text="Open Cutoff Convergence")\n'
        '        self._status_label.setText("Not A Button")\n'
    )

    found = sorted(
        (kind, text)
        for _where, kind, text in _ui_control_labels(
            [
                ("app/unrelated.py", unrelated),
                ("app/shared.py", shared),
                ("app/page.py", source),
            ]
        )
    )

    assert found == sorted(
        [
            ("menu", "Open &Recent"),
            ("menu action", "&Clear Recent Projects"),
            ("button", "Examine K-Point Convergence"),
            ("menu", "&File"),
            ("menu", "Sub &Menu"),
            ("menu action", "Re&move Imported Relaxations…"),
            ("button", "Reset View"),
            ("button", "Cancel"),
            ("button", "Add Cutoff"),
            ("button", "Run now"),
            ("button", "Run now"),
            ("button", "Run Selected Locally"),
            ("button", "Add Cutoff"),
            ("button", "Create Plane"),
            ("button", "Use Structure"),
            ("button", "Set {} as Project Default"),
            ("tab", "Phonon Modes"),
            ("tab", "Inserted Tab"),
            ("tab", "Batch Search"),
            ("tab", "Muon Coupling"),
            ("button", "Open Setup > HPC Clusters…"),
            ("button", "Change Functional"),
            ("button", "Clear Phases"),
            ("button", "Keep Running"),
            ("button", "Open Cutoff Convergence"),
        ]
    )
    assert title_case_words("Re&move imported relaxations…", controls=True) == []
    assert title_case_words("Re&move Imported Relaxations…", controls=True) == [
        "Imported",
        "Relaxations",
    ]
    assert title_case_words("Open Setup > HPC clusters…", controls=True) == []
    assert title_case_words("Open Setup > HPC Clusters…", controls=True) == ["Clusters"]
    assert title_case_words("Open CASTEP Setup…", controls=True) == ["Setup"]
    assert title_case_words("Open Cutoff Energy", controls=True) == []
    assert title_case_words("Open K-Point Grid", controls=True) == []
    assert title_case_words("Go to Analysis →", controls=True) == []
    assert title_case_words("Open in Analysis →", controls=True) == []
    assert title_case_words("Delete Analysis…", controls=True) == ["Analysis"]
    assert title_case_words("Open Analysis", controls=True) == ["Analysis"]
    assert title_case_words("Go to Muon Sites →", controls=True) == []
    assert title_case_words("Open Journal", controls=True) == []
    assert title_case_words("Export Journal", controls=True) == ["Journal"]
    assert title_case_words("Add Fourier term", controls=True) == []
    assert title_case_words("&Job Dashboard", controls=True) == []


def test_ui_control_label_check_reads_groups_headers_plots_and_filters() -> None:
    shared = 'SHARED_LABELS = ("Imported Header",)\n'
    source = (
        "from mufinder.app.shared import SHARED_LABELS\n"
        'RUN_JOBS_TITLE = "Run Jobs"\n'
        'PHOTO_FILTER = "Images (*.png);;All Files (*)"\n'
        'AXIS_LABEL = "Cutoff Energy (eV)"\n'
        '_CSV_HEADERS = ("Group / Site", "Mean |B| (T)")\n'
        '_TABLE_HEADERS = ("Group / Site", "Mean Bx (T)")\n'
        '_PAIR_COLUMNS = (("Total Energy (eV)", "Tooltip with Title Case"), ("Wyckoff", "Site"))\n'
        "_NUMBER_COLUMNS = (1, 2)\n"
        'LABELS = ("Total Energy",)\n'
        'FILTERS = ["All Files (*)"]\n'
        'SHADOWED = ("Should Not Leak",)\n'
        "class Page(QWidget):\n"
        '    _SWEEP_GROUP_TITLE = "Cutoff Sweeps"\n'
        '    _KEY_COLUMN_LABEL = "K-Point Grid"\n'
        '    _CLASS_LABELS = ("Class Header",)\n'
        "    def build(self, table, tree, ax, fig, dlg, file_dialogs, SHADOWED):\n"
        '        QGroupBox("Field Calculations")\n'
        '        self._saved_group.setTitle("Saved Supercells")\n'
        '        self._build_layout(table_group_title="Relaxation Jobs")\n'
        '        self._build_unified(jobs_group_title="Phonon Jobs")\n'
        '        create_workflow_table(("Label", "Max |Force| (eV/Å)"))\n'
        "        create_workflow_table(SHARED_LABELS)\n"
        "        create_workflow_table(SHADOWED)\n"
        '        table.setHorizontalHeaderLabels(["Site / Start", "Min–Max |B| (T)"])\n'
        "        table.setHorizontalHeaderLabels(LABELS)\n"
        "        table.setHorizontalHeaderLabels(list(self._CLASS_LABELS))\n"
        '        tree.setHeaderLabels(["Column One"])\n'
        "        ax.set_xlabel(AXIS_LABEL)\n"
        '        ax.set_ylabel("Radial Displacement (Å)")\n'
        '        ax.set_title("Energy Profile")\n'
        '        fig.suptitle("Band Structure")\n'
        '        ax.set_xlabel(r"$B$ (T)")\n'
        '        ax.set_ylabel(r"$p(B)$ ($\\mathrm{T}^{-1}$)")\n'
        '        QFileDialog.getOpenFileName(self, "Open", "", "JSON Files (*.json);;All Files (*)")\n'
        '        QFileDialog.getSaveFileName(self, "Save", "", PHOTO_FILTER)\n'
        '        dlg.setNameFilter("Shell Scripts (*.sh)")\n'
        '        dlg.setNameFilters(["Text Files (*.txt)", "All Files (*)"])\n'
        "        dlg.setNameFilters(FILTERS)\n"
        '        file_dialogs.get_open_file_name("Open", "Structure Files (*.cif);;All Files (*)", "x")\n'
        '        ExportFormat("CIF", "CIF Files", ".cif")\n'
    )

    found = sorted(
        (kind, text)
        for _where, kind, text in _ui_control_labels(
            [("app/shared.py", shared), ("app/p.py", source)]
        )
    )

    assert found == sorted(
        [
            ("group", "Run Jobs"),
            ("header", "Group / Site"),
            ("header", "Mean Bx (T)"),
            ("header", "Total Energy (eV)"),
            ("header", "Wyckoff"),
            ("group", "Cutoff Sweeps"),
            ("header", "K-Point Grid"),
            ("group", "Field Calculations"),
            ("group", "Saved Supercells"),
            ("group", "Relaxation Jobs"),
            ("group", "Phonon Jobs"),
            ("header", "Label"),
            ("header", "Max |Force| (eV/Å)"),
            ("header", "Imported Header"),
            ("header", "Site / Start"),
            ("header", "Min–Max |B| (T)"),
            ("header", "Total Energy"),
            ("header", "Class Header"),
            ("header", "Column One"),
            ("plot", "Cutoff Energy (eV)"),
            ("plot", "Radial Displacement (Å)"),
            ("plot", "Energy Profile"),
            ("plot", "Band Structure"),
            ("filter", "JSON Files"),
            ("filter", "All Files"),
            ("filter", "Images"),
            ("filter", "All Files"),
            ("filter", "Shell Scripts"),
            ("filter", "Text Files"),
            ("filter", "All Files"),
            ("filter", "All Files"),
            ("filter", "Structure Files"),
            ("filter", "All Files"),
            ("filter", "CIF Files"),
        ]
    )
    assert title_case_words("Mean Bx (T)", controls=True) == []
    assert title_case_words("Mean By (T)", controls=True) == []
    assert title_case_words("Mean Bz (T)", controls=True) == []
    assert title_case_words("Total Re part", controls=True) == []
    assert title_case_words("Total Im part", controls=True) == []
    assert title_case_words("Energy (Ha)", controls=True) == []
    assert title_case_words("Host Wyckoff site", controls=True) == []
    assert title_case_words("Show Cartesian axes", controls=True) == []
    assert title_case_words("Export Markdown", controls=True) == []
    assert title_case_words("Reset to 'Auto'", controls=True) == []
    assert title_case_words("Reset to Auto", controls=True) == ["Auto"]
    assert title_case_words("Managed by 'Muon constraint'", controls=True) == []
    assert title_case_words("Field Calculations", controls=True) == ["Calculations"]
    assert title_case_words("Total Energy (eV)", controls=True) == ["Energy"]
    assert title_case_words("Radial Displacement (Å)", controls=True) == ["Displacement"]
    assert title_case_words("CIF Files", controls=True) == ["Files"]


def test_menus_buttons_and_tabs_are_in_sentence_case() -> None:
    """Menus, buttons, tabs, group boxes, table headers, plots and filters follow sentence case."""

    labels = _ui_control_labels_from_trees(list(_app_module_trees().items()))
    breaking: dict[tuple[str, str], list[str]] = {}
    for where, kind, text in labels:
        if title_case_words(text, controls=True):
            breaking.setdefault((kind, text), []).append(where)

    assert not breaking, (
        "UI control, group-box, table-header, plot or filter labels in title case; "
        "write them in sentence case (docs/ui_text.rst): "
        + "; ".join(
            f"{kind} {text!r} at {', '.join(places)}"
            for (kind, text), places in sorted(breaking.items())
        )
    )


def test_scroll_areas_come_from_the_shared_helpers() -> None:
    """Whether a scroll area is a Tab stop is chosen once, in ``theme.py``.

    ``controls_scroll_area`` is not a stop and ``reading_scroll_area`` is; the second also
    leaves the focus ring room. ``docs/architecture.rst``, Cross-platform appearance.
    """

    pattern = re.compile(r"\bQScrollArea\(")
    offenders = [
        path.relative_to(SOURCE_ROOT).as_posix()
        for path in _app_source_files()
        if path.name != "theme.py"
        and "QScrollArea(" in _read_text(path)
        and pattern.search(_read_text(path))
    ]
    assert not offenders, f"Use theme.controls_scroll_area or reading_scroll_area: {offenders}"


def test_save_dialogs_come_from_the_shared_helpers() -> None:
    """A save dialog is opened in ``export_dialogs.py`` or ``file_dialogs.py`` only.

    An export asks through ``export_dialogs.ask_save_path``, which guarantees an offered
    extension, and reports through ``report_export_saved`` / ``report_export_failed``;
    project and structure files use the remembered folders of ``file_dialogs``.
    ``docs/architecture.rst``, Shared workflow infrastructure.
    """

    pattern = re.compile(r"\bgetSaveFileName\b")
    homes = {SOURCE_ROOT / "app" / "export_dialogs.py", SOURCE_ROOT / "app" / "file_dialogs.py"}
    offenders = [
        path.relative_to(SOURCE_ROOT).as_posix()
        for path in _all_source_files()
        if path not in homes
        and "getSaveFileName" in _read_text(path)
        and pattern.search(_read_text(path))
    ]
    assert not offenders, f"Ask through export_dialogs.ask_save_path: {offenders}"


#: The one home of a job table's wiring: its row menu, the keyboard's menu keys
#: and the run buttons' enabled state (``docs/architecture.rst``, Shared workflow
#: infrastructure).
JOB_TABLE_WIRING_HOME = "app/workflow_table_utils.py"

#: The entry points through which a page wires a job table. A module that uses one
#: builds its tables only through ``create_workflow_table``.
JOB_TABLE_ENTRY_POINTS = frozenset(
    {"wire_job_table", "bind_row_context_menu", "SelectionFeedback", "standard_row_actions"}
)

#: Table classes a module could build a table from instead of ``create_workflow_table``;
#: their subclasses in ``mufinder.app`` count too.
TABLE_CLASSES = frozenset({"QTableWidget", "QTableView", "TabStopTable"})

#: Names whose use means a module opens a menu on a table, or reads the keyboard's
#: menu keys, itself rather than through ``bind_row_context_menu`` / ``wire_job_table``.
#: Building or subclassing ``QMenu`` or a subclass of it counts as ``<Menu>(``.
SELF_WIRING_NAMES = frozenset(
    {
        # Row menus.
        "customContextMenuRequested",
        "CustomContextMenu",
        "ActionsContextMenu",
        "contextMenuEvent",
        "ContextMenu",
        "QContextMenuEvent",
        "open_row_context_menu",
        # The Menu key and Shift+F10.
        "Key_Menu",
        "Key_F10",
        "asks_for_context_menu",
        "KEYBOARD_MENU_ECHO",
        "KeyboardMenuEcho",
        "KeyboardRowMenu",
    }
)

#: Calls that set a run button's state, which ``SelectionFeedback`` owns (and
#: ``standard_row_actions`` for the row menu's Run entries). A run button is a name
#: with a word in ``RUN_WORDS`` (``snake_case`` or ``camelCase``) whose last
#: word is one of ``RUN_CONTROL_SUFFIXES``. A control reached any other way (a loop
#: variable, a call's result) is not seen.
RUN_BUTTON_SETTERS = frozenset({"setEnabled", "setDisabled", "setToolTip"})
RUN_CONTROL_SUFFIXES = frozenset({"button", "btn", "action"})
RUN_WORDS = frozenset({"run", "submit", "rerun", "resubmit"})

#: What each module may still do, as ``<class.function>: <use>`` (the scope the use
#: sits in, ``<module>`` at the top level), with the reason. A use elsewhere in the
#: same module is not excused. Each entry must still be needed, so the list can
#: only shrink.
JOB_TABLE_WIRING_EXCEPTIONS: dict[str, tuple[frozenset[str], str]] = {
    "app/job_dashboard.py": (
        frozenset(
            {
                "JobDashboard.__init__: RowControlsTable(",
                "JobDashboard.__init__: CustomContextMenu",
                "JobDashboard.__init__: customContextMenuRequested",
                "JobDashboard._open_context_menu_on_row: QMenu(",
                "JobDashboard.eventFilter: asks_for_context_menu",
                "JobDashboard.eventFilter: KEYBOARD_MENU_ECHO",
            }
        ),
        "The Job Dashboard keeps its own menu: it lists jobs, not workflow rows, and anchors "
        "the menu below a focused row button. It shares asks_for_context_menu and "
        "KEYBOARD_MENU_ECHO with the job tables. Its table is a RowControlsTable, which "
        "create_workflow_table does not build, and moving it would change how it looks. "
        "A row's Resubmit… button sets its own enabled state and tooltip, from the rule "
        "and reason its menu entry uses (action_applies, resubmit_blocked_reason).",
    ),
    "app/photo_text_panel.py": (
        frozenset({"PhotoTextPanel.__init__: QMenu("}),
        "The Align button of Photo mode opens a menu of edges. It belongs to no table.",
    ),
    "app/project_navigator.py": (
        frozenset(
            {
                "ProjectNavigator.__init__: CustomContextMenu",
                "ProjectNavigator.__init__: customContextMenuRequested",
                "ProjectNavigator.context_menu: QMenu(",
            }
        ),
        "The project tree's menu; the navigator is a tree, not a job table.",
    ),
    "app/muon_generation_widget.py": (
        frozenset(
            {
                "MuonGenerationWidget.__init__: CustomContextMenu",
                "MuonGenerationWidget.__init__: customContextMenuRequested",
                "MuonGenerationWidget._open_site_table_menu: QMenu(",
            }
        ),
        "Candidate Sites lists sites before any job, so it is not a job table "
        "(NOT_JOB_TABLES in tests/app/test_job_table_baseline.py).",
    ),
    "app/sweep_convergence_widget.py": (
        frozenset(
            {
                "SweepConvergenceWidget.eventFilter: ContextMenu",
                "SweepConvergenceWidget.eventFilter: QContextMenuEvent",
                "SweepConvergenceWidget.sweep_tab_menu: QMenu(",
            }
        ),
        "The sweep tab bar's menu (Rename…, Remove Sweep); the rows' menu is wired "
        "through wire_job_table.",
    ),
    "app/fact_card.py": (
        frozenset(
            {
                "_FactValue.contextMenuEvent: contextMenuEvent",
                "_FactValue.contextMenuEvent: QMenu(",
            }
        ),
        "A fact card's Copy menu; not a table.",
    ),
    "app/relaxation_analysis_widget.py": (
        frozenset(
            {
                "RelaxationAnalysisWidget._build_workspace_tab: QMenu(",
                "RelaxationAnalysisWidget._build_workspace_tab: CustomContextMenu",
                "RelaxationAnalysisWidget._build_workspace_tab: customContextMenuRequested",
                "RelaxationAnalysisWidget._build_site_tree_menu: QMenu(",
            }
        ),
        "The Export Relaxed button's menu and the workspace site tree's Remove menu; "
        "the workspace tree is a QTreeWidget of analysis members, not a job table.",
    ),
    "app/recent_projects.py": (
        frozenset({"RecentProjectsMenu: QMenu("}),
        "File > Open Recent; not a row menu.",
    ),
    "app/main_window.py": (
        frozenset({"MainWindow._build_menu: RecentProjectsMenu("}),
        "File > Open Recent; not a row menu.",
    ),
    "app/submission_dialog.py": (
        frozenset({"LocalSubmissionDialog._refresh_checks: run_button.setEnabled"}),
        "The submission dialog's own Run button, held back by its farm-count check; "
        "not a job table's.",
    ),
    "app/convergence_examiner.py": (
        frozenset({"ConvergenceExaminerDialog._update_availability: _run_button.setEnabled"}),
        "The examiner's Run button fits the finished jobs; it runs no job.",
    ),
}


def _simple_name(node: ast.AST) -> str | None:
    """``x`` for ``x`` and ``a.b.x``, else ``None``."""

    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


_CAMEL_WORD = re.compile(r"[A-Z]?[a-z0-9]+|[A-Z]+(?![a-z])")


def _is_run_button(name: str) -> bool:
    """Whether ``name`` names a run button or run action (``_run_local_button``, ``runBtn``)."""

    words = [word.lower() for part in name.split("_") for word in _CAMEL_WORD.findall(part)]
    return bool(words) and words[-1] in RUN_CONTROL_SUFFIXES and bool(RUN_WORDS & set(words))


def _subclasses(definitions: list[tuple[str, set[str | None]]], roots: set[str]) -> set[str]:
    """``roots`` and every class in ``definitions`` that derives from one, at any depth."""

    classes = set(roots)
    grown = True
    while grown:
        found = {name for name, bases in definitions if bases & classes} - classes
        classes |= found
        grown = bool(found)
    return classes


def _class_definitions(tree: ast.AST) -> list[tuple[str, set[str | None]]]:
    return [
        (node.name, {_simple_name(base) for base in node.bases})
        for node in _iter_statements(tree)
        if isinstance(node, ast.ClassDef)
    ]


def _wiring_uses_from_scan(
    scan: _AppTreeScan,
    table_classes: frozenset[str],
    menu_classes: frozenset[str],
) -> tuple[set[str], set[str]]:
    """Extract ``(uses, tables)`` for one module from a cached ``_AppTreeScan``."""

    uses: set[str] = {f"{scope}: {name}" for scope, name in scan.wiring_self_uses}
    tables: set[str] = set()
    Attribute = ast.Attribute
    for scope, _cls_name, bases in scan.class_defs:
        for base in bases:
            if base in menu_classes:
                uses.add(f"{scope}: {base}(")
            if base in table_classes:
                tables.add(f"{scope}: {base}(")
    for call, _cls, _fns, scope, in_wiring in scan.scoped_calls:
        if not in_wiring:
            continue
        func = call.func
        callee = _simple_name(func)
        if callee in menu_classes:
            uses.add(f"{scope}: {callee}(")
        elif isinstance(func, Attribute) and _simple_name(func.value) == "QMenu":
            uses.add(f"{scope}: QMenu(")
        if callee in table_classes:
            tables.add(f"{scope}: {callee}(")
        if isinstance(func, Attribute) and func.attr in RUN_BUTTON_SETTERS:
            receiver = _simple_name(func.value)
            if receiver and _is_run_button(receiver):
                uses.add(f"{scope}: {receiver}.{func.attr}")
    return uses, tables


def _job_table_wiring_findings(
    trees: dict[str, ast.Module],
    exceptions: dict[str, tuple[frozenset[str], str]],
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """``(offenders, stale)``: uses outside the home not excused, and excuses not used.

    A table built from a table class counts only in a module that wires a job table:
    one that names a ``JOB_TABLE_ENTRY_POINTS`` helper, or defines a class derived from
    such a helper or from a class defined in such a module (a page that inherits its
    wiring). Classes are matched by their bare names across ``mufinder.app``.
    """

    scans = {module: _scan_app_tree(tree) for module, tree in trees.items()}
    definitions = {
        module: [(cls_name, set(bases)) for _scope, cls_name, bases in scan.class_defs]
        for module, scan in scans.items()
    }
    every_definition = [entry for entries in definitions.values() for entry in entries]
    table_classes = frozenset(_subclasses(every_definition, set(TABLE_CLASSES)))
    menu_classes = frozenset(_subclasses(every_definition, {"QMenu"}))
    entry_modules = {
        module
        for module, scan in scans.items()
        if module != JOB_TABLE_WIRING_HOME and scan.has_entry_point
    }
    wiring_classes = _subclasses(
        every_definition,
        {name for module in entry_modules for name, _bases in definitions[module]}
        | JOB_TABLE_ENTRY_POINTS,
    )
    offenders: dict[str, list[str]] = {}
    seen: dict[str, set[str]] = {}
    for module, scan in scans.items():
        if module == JOB_TABLE_WIRING_HOME:
            continue
        uses, tables = _wiring_uses_from_scan(scan, table_classes, menu_classes)
        wires_a_job_table = module in entry_modules or any(
            name in wiring_classes for name, _bases in definitions[module]
        )
        seen[module] = uses | tables if wires_a_job_table else uses
        allowed = exceptions.get(module, (frozenset(), ""))[0]
        if seen[module] - allowed:
            offenders[module] = sorted(seen[module] - allowed)
    stale = {
        module: sorted(allowed - seen.get(module, set()))
        for module, (allowed, _reason) in exceptions.items()
        if allowed - seen.get(module, set())
    }
    return offenders, stale


@cache
def _app_module_trees() -> dict[str, ast.Module]:
    return {
        path.relative_to(SOURCE_ROOT).as_posix(): _parse_file(path) for path in _app_source_files()
    }


def test_job_tables_are_wired_only_through_the_shared_helpers() -> None:
    """A job table's row menu, menu keys and run buttons come from one home.

    A page builds a job table with ``create_workflow_table`` and wires it with
    ``wire_job_table``, or, for a source table, ``bind_row_context_menu`` and
    ``SelectionFeedback``. It opens no menu on a table, reads no menu key and sets
    no run button's state itself. The job-table baseline's
    ``test_every_job_table_is_registered`` checks that every table is registered.
    """

    offenders, stale = _job_table_wiring_findings(_app_module_trees(), JOB_TABLE_WIRING_EXCEPTIONS)
    assert not offenders, (
        "Wire job tables through mufinder.app.workflow_table_utils (create_workflow_table, "
        "wire_job_table, bind_row_context_menu, SelectionFeedback), or name a table that is "
        f"not a job table in JOB_TABLE_WIRING_EXCEPTIONS with the reason: {offenders}"
    )
    assert not stale, f"Remove these from JOB_TABLE_WIRING_EXCEPTIONS: {stale}"


_SELF_WIRED_PAGE = """
class SelfWiredPage(QWidget):
    def __init__(self):
        self._table = TabStopTable(0, 3, self)
        self._table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self._table.customContextMenuRequested.connect(self._open_menu)
        self._feedback = SelectionFeedback(self._table)

    def _open_menu(self, position):
        menu = QMenu(self)
        menu.exec(position)
        RowMenu(self).exec(position)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Menu:
            self._open_menu(QPoint())

    def _update(self, can_run):
        self._run_local_button.setEnabled(can_run)
        self.runClusterBtn.setDisabled(not can_run)
        self._run_local_action.setToolTip("")
        self._resubmit_button.setEnabled(can_run)
        self._browse_mpirun_button.setEnabled(can_run)
"""

#: Synthetic modules for the rule's own test, so it does not follow the real pages.
_WIRING_RULE_FIXTURES = {
    "app/self_wired_page.py": _SELF_WIRED_PAGE,
    # A subclass of a menu or table class is one too.
    "app/row_menu.py": "class RowMenu(QMenu): pass",
    "app/derived_table.py": "class DerivedTable(TabStopTable): pass",
    "app/derived_page.py": (
        "def build():\n    wire_job_table(DerivedTable(0, 2))\n    QTableWidget(0, 2)"
    ),
    # A page that inherits its wiring, from a page base or a shared helper, builds its
    # tables through create_workflow_table too.
    "app/row_base.py": (
        "class RowBase(QWidget):\n    def _wire(self, table):\n        wire_job_table(table)"
    ),
    "app/inherited_page.py": (
        "class InheritedPage(RowBase):\n"
        "    def _create_tables(self):\n"
        "        return [TabStopTable(0, 2)]"
    ),
    "app/own_feedback.py": (
        "class OwnFeedback(SelectionFeedback): pass\n\ndef build():\n    return QTableWidget(0, 2)"
    ),
    # An exception covers its own scope, not a second menu elsewhere in the module.
    "app/tab_menu_page.py": (
        "class TabMenuPage(QWidget):\n"
        "    def tab_menu(self):\n"
        "        return QMenu(self)\n"
        "\n"
        "    def row_menu(self):\n"
        "        return QMenu(self)"
    ),
    # A table in a module that wires no job table is not this rule's business.
    "app/plain_dialog.py": "TabStopTable(0, 2)",
}


def test_job_table_wiring_rule_fails_on_a_page_that_wires_itself() -> None:
    trees = {module: _parse(source) for module, source in _WIRING_RULE_FIXTURES.items()}
    exceptions = {
        "app/row_menu.py": (frozenset({"RowMenu: QMenu("}), "the fixture's own menu"),
        "app/tab_menu_page.py": (frozenset({"TabMenuPage.tab_menu: QMenu("}), "a tab menu"),
    }

    offenders, stale = _job_table_wiring_findings(trees, exceptions)

    assert offenders == {
        "app/self_wired_page.py": [
            "SelfWiredPage.__init__: CustomContextMenu",
            "SelfWiredPage.__init__: TabStopTable(",
            "SelfWiredPage.__init__: customContextMenuRequested",
            "SelfWiredPage._open_menu: QMenu(",
            "SelfWiredPage._open_menu: RowMenu(",
            "SelfWiredPage._update: _resubmit_button.setEnabled",
            "SelfWiredPage._update: _run_local_action.setToolTip",
            "SelfWiredPage._update: _run_local_button.setEnabled",
            "SelfWiredPage._update: runClusterBtn.setDisabled",
            "SelfWiredPage.keyPressEvent: Key_Menu",
        ],
        "app/derived_page.py": ["build: DerivedTable(", "build: QTableWidget("],
        "app/inherited_page.py": ["InheritedPage._create_tables: TabStopTable("],
        "app/own_feedback.py": ["build: QTableWidget("],
        "app/tab_menu_page.py": ["TabMenuPage.row_menu: QMenu("],
    }
    assert stale == {}

    # An exception that is no longer needed is reported, so the list only shrinks.
    _offenders, stale = _job_table_wiring_findings(
        trees, {**exceptions, "app/plain_dialog.py": (frozenset({"<module>: QMenu("}), "")}
    )
    assert stale == {"app/plain_dialog.py": ["<module>: QMenu("]}


#: The steps of a row removal that only the shared procedure takes
#: (``docs/architecture.rst``, Row removal): the confirmation (``confirm_row_removal``
#: and its wrapper ``confirm_removal_with_jobs``), the file question
#: (``prompt_job_file_disposition`` and the procedure's ``_ask_removal_file_disposition``),
#: the procedure's clean-up (``clean_up_removed_rows``) and deleting a job's records
#: (``delete_job_records``). A use is any read of one of these names, a call, a
#: callable handed on or a keyword argument, also under an ``import … as`` alias;
#: defining or assigning one is not a use.
ROW_REMOVAL_NAMES = frozenset(
    {
        "confirm_row_removal",
        "confirm_removal_with_jobs",
        "prompt_job_file_disposition",
        "_ask_removal_file_disposition",
        "clean_up_removed_rows",
        "delete_job_records",
    }
)

#: Also uses: ``<cleanup>.execute`` (``JobFileCleanup.execute``), on a receiver whose
#: name holds ``ROW_REMOVAL_CLEANUP_WORD`` (underscores ignored), and a project's job
#: records deleted directly: ``jobs`` on a receiver whose name holds one of
#: ``ROW_REMOVAL_PROJECT_WORDS``, popped, cleared, deleted from, deleted or replaced
#: (``jobs.pop``, ``jobs.popitem``, ``jobs.clear``, ``del jobs[``, ``del jobs``,
#: ``jobs =``). A clean-up or a job mapping reached any other way (a call's result, a
#: receiver named otherwise) is not seen.
ROW_REMOVAL_CLEANUP_WORD = "cleanup"
ROW_REMOVAL_PROJECT_WORDS = ("document", "project")
ROW_REMOVAL_JOB_DELETIONS = frozenset({"pop", "popitem", "clear"})

#: The procedure itself and the pages' confirmations before they hand their rows to
#: it, as ``<class.function>: <use>`` with the reason. Each entry must still be needed.
ROW_REMOVAL_HOMES: dict[str, tuple[frozenset[str], str]] = {
    "app/workflow_controllers/base.py": (
        frozenset(
            {
                "WorkflowJobController.remove_keys: clean_up_removed_rows",
                "WorkflowJobController.clean_up_removed_rows: job_file_cleanup.execute",
                "WorkflowJobController.clean_up_removed_rows: _ask_removal_file_disposition",
                "WorkflowJobController._ask_removal_file_disposition: prompt_job_file_disposition",
            }
        ),
        "The procedure: remove_keys asks every file question and runs the clean-up through "
        "clean_up_removed_rows.",
    ),
    "app/workflow_controllers/sweep_convergence.py": (
        frozenset({"SweepConvergenceController.remove_sweep: clean_up_removed_rows"}),
        "Remove Sweep takes a whole sweep's rows through the procedure's clean-up, then "
        "drops the sweep.",
    ),
    "app/workflow_controllers/muon_relaxation.py": (
        frozenset({"MuonRelaxationController.clean_up_removed_rows: clean_up_removed_rows"}),
        "The Muon Relaxations override calls the procedure's clean-up, then refreshes the "
        "Relaxation Analysis page.",
    ),
    "services/job_file_cleanup.py": (
        frozenset(
            {
                "JobFileCleanup.execute: delete_job_records",
                "JobFileCleanup.delete_job_records: jobs.pop",
                "JobFileCleanup.settle_removal: delete_job_records",
            }
        ),
        "JobFileCleanup.execute deletes the records of each item's jobs once its files are "
        "dealt with; settle_removal deletes those of a removed row's job once its cancel is "
        "confirmed.",
    ),
    "app/main_window.py": (
        frozenset({"MainWindow._build_workflow_controller_context: prompt_job_file_disposition"}),
        "Hands the window's file question to the procedure's shared context.",
    ),
    "app/workflow_row_widget.py": (
        frozenset(
            {
                "confirm_removal_with_jobs: confirm_row_removal",
                "RowTableWidget._confirm_removal: confirm_row_removal",
                "RowTableWidget._confirm_removal: confirm_removal_with_jobs",
                "RelaxedSiteSourceTableWidget._confirm_removal: confirm_row_removal",
                "RelaxedSiteSourceTableWidget._confirm_removal: confirm_removal_with_jobs",
            }
        ),
        "The row and relaxed-site tables' confirmations before they hand their rows to the "
        "procedure: Pristine Relaxation, Muon Relaxations, UEP and Hyperfine Coupling.",
    ),
    "app/sweep_convergence_widget.py": (
        frozenset({"SweepConvergenceWidget._confirm_removal: confirm_row_removal"}),
        "The convergence sweeps' confirmation before their rows go to the procedure.",
    ),
    "app/energy_barriers_widget.py": (
        frozenset({"EnergyBarriersWidget._confirm_path_removal: confirm_removal_with_jobs"}),
        "Energy Barriers' confirmation before its paths go to the procedure.",
    ),
}

#: Other callers that stay, with the reason. Each entry must still be needed, so the
#: list can only shrink.
ROW_REMOVAL_EXCEPTIONS: dict[str, tuple[frozenset[str], str]] = {
    "services/relaxation_import_removal.py": (
        frozenset({"remove_imported_relaxations: jobs.pop"}),
        "File > Remove Imported Relaxations removes a whole import batch, refused while other "
        "work uses it, after one confirmation of its own; it is not a page's rows.",
    ),
    "app/magnetic_structure_builder.py": (
        frozenset(
            {"MagneticStructureBuilderPanel._remove_selected_components: confirm_row_removal"}
        ),
        "Removes the builder's magnetic components, which have no jobs, with the same "
        "confirmation.",
    ),
}


def _is_project_jobs(node: ast.AST) -> bool:
    """Whether ``node`` is ``<project>.jobs``, a project's job records."""

    if not (isinstance(node, ast.Attribute) and node.attr == "jobs"):
        return False
    receiver = (_simple_name(node.value) or "").lower()
    return any(word in receiver for word in ROW_REMOVAL_PROJECT_WORDS)


class _RowRemovalUses(ast.NodeVisitor):
    """Each use in one module, as ``<scope>: <use>``, ``<scope>`` the enclosing class and function.

    A name imported as another (``import … as``) is followed in the scope that imports it
    and the scopes inside it, and reported by its real name. A function's decorators,
    defaults and annotations belong to the scope it is defined in.
    """

    def __init__(self, source_lines: Sequence[str] | None = None) -> None:
        self._scope: list[str] = []
        self._aliases: list[dict[str, str]] = [{name: name for name in ROW_REMOVAL_NAMES}]
        self._source_lines = source_lines
        self.uses: set[str] = set()

    def _add(self, use: str) -> None:
        self.uses.add(f"{'.'.join(self._scope) or '<module>'}: {use}")

    def visit(self, root: ast.AST) -> None:
        ClassDef = ast.ClassDef
        FunctionDef = ast.FunctionDef
        AsyncFunctionDef = ast.AsyncFunctionDef
        ImportFrom = ast.ImportFrom
        Name = ast.Name
        Load = ast.Load
        Store = ast.Store
        Del = ast.Del
        keyword = ast.keyword
        Attribute = ast.Attribute
        Delete = ast.Delete
        AST = ast.AST
        skip_types = frozenset(
            (
                int,
                str,
                bytes,
                bool,
                float,
                type(None),
                ast.Constant,
                ast.Load,
                ast.Store,
                ast.Del,
                ast.arg,
            )
        )

        def _walk(node: ast.AST) -> None:
            node_type = type(node)
            if node_type in skip_types:
                return
            if node_type is ClassDef:
                for outer in (*node.decorator_list, *node.bases, *node.keywords):
                    _walk(outer)
                self._scope.append(node.name)
                self._aliases.append({})
                for statement in node.body:
                    _walk(statement)
                self._aliases.pop()
                self._scope.pop()
                return
            if node_type is FunctionDef or node_type is AsyncFunctionDef:
                source_lines = self._source_lines
                if source_lines is not None and node.end_lineno is not None:
                    start_line = min(
                        (d.lineno for d in node.decorator_list),
                        default=node.lineno,
                    )
                    snippet = "\n".join(source_lines[start_line - 1 : node.end_lineno])
                    if (
                        ".jobs" not in snippet
                        and ".execute" not in snippet
                        and not any(alias in snippet for frame in self._aliases for alias in frame)
                    ):
                        return
                for outer in (*node.decorator_list, node.args, node.returns):
                    if outer is not None:
                        _walk(outer)
                self._scope.append(node.name)
                self._aliases.append({})
                for statement in node.body:
                    _walk(statement)
                self._aliases.pop()
                self._scope.pop()
                return
            if node_type is ImportFrom:
                for alias in node.names:
                    if alias.asname and alias.name in ROW_REMOVAL_NAMES:
                        self._aliases[-1][alias.asname] = alias.name
                return
            if node_type is Name:
                if type(node.ctx) is Load:
                    name_id = node.id
                    for frame in reversed(self._aliases):
                        if name_id in frame:
                            self._add(frame[name_id])
                            return
                return
            if node_type is keyword:
                if node.arg in ROW_REMOVAL_NAMES:
                    self._add(node.arg)
                _walk(node.value)
                return
            if node_type is Attribute:
                ctx_type = type(node.ctx)
                attr = node.attr
                if ctx_type is Store:
                    if _is_project_jobs(node):
                        self._add("jobs =")
                elif ctx_type is Del:
                    if _is_project_jobs(node):
                        self._add("del jobs")
                elif attr in ROW_REMOVAL_NAMES:
                    self._add(attr)
                elif attr == "execute":
                    receiver = _simple_name(node.value)
                    if receiver and ROW_REMOVAL_CLEANUP_WORD in receiver.lower().replace("_", ""):
                        self._add(f"{receiver}.execute")
                elif attr in ROW_REMOVAL_JOB_DELETIONS and _is_project_jobs(node.value):
                    self._add(f"jobs.{attr}")
                _walk(node.value)
                return
            if node_type is Delete:
                targets = list(node.targets)
                while targets:
                    target = targets.pop()
                    if isinstance(target, (ast.Tuple, ast.List)):
                        targets.extend(target.elts)
                    elif isinstance(target, ast.Subscript) and _is_project_jobs(target.value):
                        self._add("del jobs[")
            for value in node.__dict__.values():
                value_type = type(value)
                if value_type in skip_types:
                    continue
                if value_type is list:
                    for item in value:
                        if type(item) not in skip_types and isinstance(item, AST):
                            _walk(item)
                elif isinstance(value, AST):
                    _walk(value)

        _walk(root)


_CLEANUP_WORD_RE = re.compile(r"clean_?up", re.IGNORECASE)
_JOBS_MUT_RE = re.compile(r"\.jobs\s*(?:\.\s*(?:pop|popitem|clear)\b|=)")
_JOBS_DEL_RE = re.compile(r"\bdel\b[^\n]*\.jobs\b")


def _row_removal_findings(
    trees: dict[str, ast.AST],
    allowed: dict[str, tuple[frozenset[str], str]],
    *,
    sources: Mapping[str, str] | None = None,
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """``(offenders, stale)``: uses not allowed, and allowances not used."""

    seen: dict[str, set[str]] = {}
    for module, tree in trees.items():
        source_text = sources.get(module) if sources is not None else None
        visitor = _RowRemovalUses(source_text.splitlines() if source_text is not None else None)
        visitor.visit(tree)
        seen[module] = visitor.uses
    offenders = {
        module: sorted(uses - allowed.get(module, (frozenset(), ""))[0])
        for module, uses in seen.items()
        if uses - allowed.get(module, (frozenset(), ""))[0]
    }
    stale = {
        module: sorted(uses - seen.get(module, set()))
        for module, (uses, _reason) in allowed.items()
        if uses - seen.get(module, set())
    }
    return offenders, stale


def test_rows_are_removed_only_through_the_shared_procedure() -> None:
    """A page removes rows with their jobs only through ``WorkflowJobController.remove_keys``.

    The confirmation, the file question, the clean-up (``clean_up_removed_rows``,
    ``JobFileCleanup.execute``) and deleting a job's records are reached only from
    the procedure, Remove Sweep and the pages' confirmations (``ROW_REMOVAL_HOMES``)
    and the callers named in ``ROW_REMOVAL_EXCEPTIONS``. A Job Dashboard dismissal
    keeps the job's records, so it uses none of them.
    """

    assert not ROW_REMOVAL_HOMES.keys() & ROW_REMOVAL_EXCEPTIONS.keys()
    trees: dict[str, ast.AST] = {}
    sources: dict[str, str] = {}
    for path in _all_source_files():
        text = _read_text(path)
        has_name = any(name in text for name in ROW_REMOVAL_NAMES)
        has_cleanup_exec = ".execute" in text and bool(_CLEANUP_WORD_RE.search(text))
        has_jobs_mut = ".jobs" in text and (
            bool(_JOBS_MUT_RE.search(text)) or ("del " in text and bool(_JOBS_DEL_RE.search(text)))
        )
        if has_name or has_cleanup_exec or has_jobs_mut:
            rel = path.relative_to(SOURCE_ROOT).as_posix()
            trees[rel] = _parse_file(path)
            sources[rel] = text
    offenders, stale = _row_removal_findings(
        trees, {**ROW_REMOVAL_HOMES, **ROW_REMOVAL_EXCEPTIONS}, sources=sources
    )
    assert not offenders, (
        "Remove rows through WorkflowJobController.remove_keys (docs/architecture.rst, Row "
        "removal), or name another caller in ROW_REMOVAL_EXCEPTIONS with the reason: "
        f"{offenders}"
    )
    assert not stale, f"Remove these from ROW_REMOVAL_HOMES or ROW_REMOVAL_EXCEPTIONS: {stale}"


_SELF_REMOVING_PAGE = """
from mufinder.app.workflow_table_utils import confirm_row_removal as ask_to_remove


class SelfRemovingPage(QWidget):
    def _remove_selected(self):
        if not confirm_row_removal(self, 2):
            return
        for item in self._items():
            choice = self._jobs.prompt_job_file_disposition(title="Remove row with files")
            self._context.job_file_cleanup.execute([item], choose_disposition=lambda i: choice)

    def _remove_quietly(self, keys):
        if ask_to_remove(self, len(keys)):
            self._controller.clean_up_removed_rows(self._controller.removal_items(keys))

    def _ask_aliased_only(self):
        return ask_to_remove(self, 2)

    def _forget(self, document, job):
        self._cleanup.delete_job_records(job.id)
        document.jobs.pop(job.id, None)
        del (document.jobs[job.id], document.runs[job.run_id])
        document.jobs.clear()
        document.jobs = {}
        del self._document.jobs
        writes.jobs.clear()

    def _wire(self, controller):
        controller.ask = self._jobs.prompt_job_file_disposition
        confirm_removal_with_jobs(self, 1, [], 0)
        self._runner.execute()
        self._clean_up.execute()
        self._slice_planes.pop(0)
        jobs = list(self._pending)
        jobs.pop()
        del jobs[0]

    def _context(self):
        return Context(prompt_job_file_disposition=self._ask)

    def _ask_locally(self):
        from mufinder.app.workflow_table_utils import confirm_row_removal as confirm

        return confirm(self, 1)

    def _confirm_twice(self, confirm):
        return confirm(self, 2)
"""

#: Synthetic modules for the rule's own test, so it does not follow the real pages.
_ROW_REMOVAL_RULE_FIXTURES = {
    "app/self_removing_page.py": _SELF_REMOVING_PAGE,
    # Defining a question, or declaring one as a field, is not a use of it.
    "app/questions.py": (
        "def confirm_row_removal(parent, count):\n"
        "    return True\n"
        "\n"
        "class Context:\n"
        "    prompt_job_file_disposition: Callable[..., str | None]"
    ),
    # An allowance covers its own scope, not a second use elsewhere in the module.
    "app/allowed_page.py": (
        "class AllowedPage(QWidget):\n"
        "    def _confirm_removal(self, rows):\n"
        "        def ask(count, confirm=confirm_row_removal):\n"
        "            return confirm(self, count)\n"
        "\n"
        "        return ask(len(rows))\n"
        "\n"
        "    def _remove_components(self, rows):\n"
        "        return confirm_row_removal(self, len(rows))"
    ),
}


def test_row_removal_rule_fails_on_a_page_that_removes_rows_itself() -> None:
    trees = {module: _parse(source) for module, source in _ROW_REMOVAL_RULE_FIXTURES.items()}
    allowed = {
        "app/allowed_page.py": (
            frozenset({"AllowedPage._confirm_removal: confirm_row_removal"}),
            "the fixture's own confirmation",
        ),
    }

    expected_offenders = {
        "app/self_removing_page.py": [
            "SelfRemovingPage._ask_aliased_only: confirm_row_removal",
            "SelfRemovingPage._ask_locally: confirm_row_removal",
            "SelfRemovingPage._context: prompt_job_file_disposition",
            "SelfRemovingPage._forget: del jobs",
            "SelfRemovingPage._forget: del jobs[",
            "SelfRemovingPage._forget: delete_job_records",
            "SelfRemovingPage._forget: jobs =",
            "SelfRemovingPage._forget: jobs.clear",
            "SelfRemovingPage._forget: jobs.pop",
            "SelfRemovingPage._remove_quietly: clean_up_removed_rows",
            "SelfRemovingPage._remove_quietly: confirm_row_removal",
            "SelfRemovingPage._remove_selected: confirm_row_removal",
            "SelfRemovingPage._remove_selected: job_file_cleanup.execute",
            "SelfRemovingPage._remove_selected: prompt_job_file_disposition",
            "SelfRemovingPage._wire: _clean_up.execute",
            "SelfRemovingPage._wire: confirm_removal_with_jobs",
            "SelfRemovingPage._wire: prompt_job_file_disposition",
        ],
        "app/allowed_page.py": ["AllowedPage._remove_components: confirm_row_removal"],
    }

    for sources_arg in (None, _ROW_REMOVAL_RULE_FIXTURES):
        offenders, stale = _row_removal_findings(trees, allowed, sources=sources_arg)
        assert offenders == expected_offenders
        assert stale == {}

    # An allowance that is no longer needed is reported.
    _offenders, stale = _row_removal_findings(
        trees,
        {**allowed, "app/questions.py": (frozenset({"<module>: jobs.pop"}), "")},
        sources=_ROW_REMOVAL_RULE_FIXTURES,
    )
    assert stale == {"app/questions.py": ["<module>: jobs.pop"]}


@dataclass(frozen=True, slots=True)
class _StaticStageSpec:
    stage: str
    definition_calc_type: str | None = None
    legacy_definition_calc_types: tuple[str, ...] = ()
    job_calc_types: tuple[str, ...] = ()
    reports_geometry_progress: bool = False

    @property
    def all_definition_calc_types(self) -> tuple[str, ...]:
        if self.definition_calc_type is None:
            return self.legacy_definition_calc_types
        return (self.definition_calc_type, *self.legacy_definition_calc_types)


@dataclass(frozen=True, slots=True)
class _StaticCalcTypeSpec:
    calc_type: str
    workflow_stage: str


@dataclass(frozen=True, slots=True)
class _StaticWorkflowRegistry:
    workflow_stages: Mapping[str, str]
    workflow_task_map: Mapping[str, str]
    stage_specs: Mapping[str, _StaticStageSpec]
    calc_type_specs: Mapping[str, _StaticCalcTypeSpec]
    domain_symbols: Mapping[str, Mapping[str, object]]


def _eval_static_domain_expr(node: ast.AST, env: Mapping[str, object]) -> object:
    """Evaluate a pure literal/constant/dataclass expression from domain metadata modules."""

    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        if node.id in env:
            return env[node.id]
        raise KeyError(node.id)
    if isinstance(node, ast.Attribute):
        owner = _eval_static_domain_expr(node.value, env)
        return getattr(owner, node.attr)
    if isinstance(node, ast.Subscript):
        container = _eval_static_domain_expr(node.value, env)
        key = _eval_static_domain_expr(node.slice, env)
        return container[key]  # type: ignore[index]
    if isinstance(node, ast.Tuple):
        items: list[object] = []
        for elt in node.elts:
            if isinstance(elt, ast.Starred):
                items.extend(_eval_static_domain_expr(elt.value, env))  # type: ignore[arg-type]
            else:
                items.append(_eval_static_domain_expr(elt, env))
        return tuple(items)
    if isinstance(node, ast.List):
        return [_eval_static_domain_expr(elt, env) for elt in node.elts]
    if isinstance(node, ast.Set):
        return {_eval_static_domain_expr(elt, env) for elt in node.elts}
    if isinstance(node, ast.Dict):
        return {
            _eval_static_domain_expr(k, env): _eval_static_domain_expr(v, env)
            for k, v in zip(node.keys, node.values, strict=True)
            if k is not None
        }
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_eval_static_domain_expr(node.operand, env)  # type: ignore[operator]
    if isinstance(node, ast.Call):
        callee = _eval_static_domain_expr(node.func, env)
        if not callable(callee):
            raise TypeError(f"Non-callable static domain expr: {ast.unparse(node)}")
        args = [_eval_static_domain_expr(arg, env) for arg in node.args]
        kwargs = {
            kw.arg: _eval_static_domain_expr(kw.value, env)
            for kw in node.keywords
            if kw.arg is not None
        }
        return callee(*args, **kwargs)
    raise ValueError(f"Unsupported static domain expression: {ast.unparse(node)}")


def _eval_module_top_level_bindings(
    tree: ast.Module, seed_env: Mapping[str, object]
) -> dict[str, object]:
    """Evaluate top-level constant assignments in ``tree`` in source order, skipping complex code."""

    env: dict[str, object] = dict(seed_env)
    for stmt in tree.body:
        targets: list[ast.Name] = []
        value: ast.expr | None = None
        if isinstance(stmt, ast.Assign):
            targets = [t for t in stmt.targets if isinstance(t, ast.Name)]
            value = stmt.value
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            targets = [stmt.target]
            value = stmt.value
        if value is None or not targets:
            continue
        try:
            evaluated = _eval_static_domain_expr(value, env)
        except (KeyError, AttributeError, TypeError, ValueError):
            continue
        for target in targets:
            env[target.id] = evaluated
    return env


@cache
def _static_workflow_registry() -> _StaticWorkflowRegistry:
    """Read workflow stages, specs, calc types and CASTEP task map purely via AST."""

    enums_tree = _parse_file(SOURCE_ROOT / "domain" / "enums.py")
    stage_cls = next(
        node
        for node in enums_tree.body
        if isinstance(node, ast.ClassDef) and node.name == "WorkflowStage"
    )
    workflow_stages: dict[str, str] = {}
    for stmt in stage_cls.body:
        if (
            isinstance(stmt, ast.Assign)
            and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str)
        ):
            for target in stmt.targets:
                if isinstance(target, ast.Name):
                    workflow_stages[target.id] = stmt.value.value
    stage_ns = SimpleNamespace(**workflow_stages)

    gui_meta_tree = _parse_file(SOURCE_ROOT / "castep_io" / "gui_metadata.py")
    gui_meta_env = _eval_module_top_level_bindings(gui_meta_tree, {})
    workflow_task_map = gui_meta_env["WORKFLOW_TASK_MAP"]
    assert isinstance(workflow_task_map, dict)

    charge_states_tree = _parse_file(SOURCE_ROOT / "domain" / "charge_states.py")
    charge_state_env = _eval_module_top_level_bindings(charge_states_tree, {"frozenset": frozenset})

    def _make_section(key: str, title: str) -> SimpleNamespace:
        return SimpleNamespace(key=key, title=title)

    def _make_stage_spec(
        *,
        stage: str,
        definition_calc_type: str | None = None,
        legacy_definition_calc_types: tuple[str, ...] = (),
        job_calc_types: tuple[str, ...] = (),
        reports_geometry_progress: bool = False,
        **_ignored: object,
    ) -> _StaticStageSpec:
        return _StaticStageSpec(
            stage=stage,
            definition_calc_type=definition_calc_type,
            legacy_definition_calc_types=tuple(legacy_definition_calc_types),
            job_calc_types=tuple(job_calc_types),
            reports_geometry_progress=bool(reports_geometry_progress),
        )

    def _make_calc_type_spec(
        *,
        calc_type: str,
        workflow_stage: str,
        **_ignored: object,
    ) -> _StaticCalcTypeSpec:
        return _StaticCalcTypeSpec(calc_type=calc_type, workflow_stage=workflow_stage)

    workflows_seed: dict[str, object] = {
        **charge_state_env,
        "WorkflowStage": stage_ns,
        "NavigatorSection": _make_section,
        "StageSpec": _make_stage_spec,
        "CalcTypeSpec": _make_calc_type_spec,
        "frozenset": frozenset,
        "tuple": tuple,
    }
    workflows_tree = _parse_file(SOURCE_ROOT / "domain" / "workflows.py")
    workflows_env = _eval_module_top_level_bindings(workflows_tree, workflows_seed)

    stage_spec_list = workflows_env["_STAGE_SPEC_LIST"]
    calc_type_spec_list = workflows_env["_CALC_TYPE_SPEC_LIST"]
    assert isinstance(stage_spec_list, tuple) and stage_spec_list
    assert isinstance(calc_type_spec_list, tuple) and calc_type_spec_list

    stage_specs = {spec.stage: spec for spec in stage_spec_list}
    calc_type_specs = {spec.calc_type: spec for spec in calc_type_spec_list}
    workflows_env["STAGE_SPECS"] = stage_specs
    workflows_env["CALC_TYPE_SPECS"] = calc_type_specs

    return _StaticWorkflowRegistry(
        workflow_stages=workflow_stages,
        workflow_task_map=workflow_task_map,
        stage_specs=stage_specs,
        calc_type_specs=calc_type_specs,
        domain_symbols={
            "mufinder.domain.enums": {"WorkflowStage": stage_ns},
            "mufinder.domain.charge_states": charge_state_env,
            "mufinder.domain.workflows": workflows_env,
        },
    )


def test_workflow_stage_registry_covers_every_stage() -> None:
    """Every ``WorkflowStage`` has a ``StageSpec`` and consistent ``CalcTypeSpec`` entries (AST-only)."""

    registry = _static_workflow_registry()
    all_stages = set(registry.workflow_stages.values())
    stage_specs = registry.stage_specs
    calc_type_specs = registry.calc_type_specs
    workflow_task_map = registry.workflow_task_map

    missing = all_stages - set(stage_specs)
    extra = set(stage_specs) - all_stages
    assert not missing, (
        f"WorkflowStage members missing from domain.workflows.STAGE_SPECS: {missing}"
    )
    assert not extra, f"Unexpected keys in domain.workflows.STAGE_SPECS: {extra}"

    for stage, spec in stage_specs.items():
        assert spec.stage == stage
        assert spec.reports_geometry_progress == (
            workflow_task_map.get(stage) == "GEOMETRYOPTIMIZATION"
        ), (
            f"STAGE_SPECS[{stage!r}].reports_geometry_progress drifted from "
            f"WORKFLOW_TASK_MAP[{stage!r}]={workflow_task_map.get(stage)!r}."
        )
        for calc_type in spec.job_calc_types:
            assert calc_type in calc_type_specs, (
                f"{stage!r} lists job_calc_type {calc_type!r} missing from CALC_TYPE_SPECS."
            )
            assert calc_type_specs[calc_type].workflow_stage == stage

    for calc_type, calc_spec in calc_type_specs.items():
        assert calc_spec.calc_type == calc_type
        assert calc_type in stage_specs[calc_spec.workflow_stage].job_calc_types, (
            f"CALC_TYPE_SPECS[{calc_type!r}] is not listed in "
            f"STAGE_SPECS[{calc_spec.workflow_stage!r}].job_calc_types."
        )


_CONTROLLER_CALC_ATTRS = frozenset(
    {"stage", "calc_types", "planned_calc_type", "job_calc_type", "definition_calc_type"}
)


def _source_path_for_dotted_module(dotted: str) -> Path | None:
    if not dotted.startswith("mufinder."):
        return None
    parts = dotted.split(".")[1:]
    candidate = SOURCE_ROOT.joinpath(*parts)
    if candidate.with_suffix(".py").is_file():
        return candidate.with_suffix(".py")
    if (candidate / "__init__.py").is_file():
        return candidate / "__init__.py"
    return None


def _resolve_static_symbol(
    dotted_module: str,
    symbol: str,
    *,
    domain_symbols: Mapping[str, Mapping[str, object]],
    trees_by_module: Mapping[str, ast.Module],
    seen: frozenset[tuple[str, str]] = frozenset(),
) -> object:
    if (dotted_module, symbol) in seen:
        raise AssertionError(f"Cyclic constant resolution for {dotted_module}.{symbol}")
    if dotted_module in domain_symbols and symbol in domain_symbols[dotted_module]:
        return domain_symbols[dotted_module][symbol]
    tree = trees_by_module.get(dotted_module)
    if tree is None:
        path = _source_path_for_dotted_module(dotted_module)
        if path is None:
            raise AssertionError(f"Cannot resolve {dotted_module}.{symbol} statically.")
        tree = _parse_file(path)
    next_seen = seen | {(dotted_module, symbol)}
    # Look for a top-level constant assignment in the module first.
    for stmt in tree.body:
        targets: list[ast.Name] = []
        value: ast.expr | None = None
        if isinstance(stmt, ast.Assign):
            targets = [t for t in stmt.targets if isinstance(t, ast.Name)]
            value = stmt.value
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            targets = [stmt.target]
            value = stmt.value
        if value is not None and any(t.id == symbol for t in targets):
            return _eval_controller_expr(
                value,
                dotted_module=dotted_module,
                tree=tree,
                domain_symbols=domain_symbols,
                trees_by_module=trees_by_module,
                seen=next_seen,
            )
    # Otherwise follow top-level ImportFrom re-exports.
    for stmt in tree.body:
        if not isinstance(stmt, ast.ImportFrom):
            continue
        resolved_mod = _resolve_import_module(
            dotted_module.removeprefix("mufinder.").replace(".", "/") + ".py",
            stmt.module,
            stmt.level,
        )
        if not resolved_mod:
            continue
        for alias in stmt.names:
            local = alias.asname or alias.name
            if local == symbol:
                return _resolve_static_symbol(
                    resolved_mod,
                    alias.name,
                    domain_symbols=domain_symbols,
                    trees_by_module=trees_by_module,
                    seen=next_seen,
                )
    raise AssertionError(f"Cannot resolve {dotted_module}.{symbol} statically.")


def _eval_controller_expr(
    node: ast.AST,
    *,
    dotted_module: str,
    tree: ast.Module,
    domain_symbols: Mapping[str, Mapping[str, object]],
    trees_by_module: Mapping[str, ast.Module],
    seen: frozenset[tuple[str, str]] = frozenset(),
) -> object:
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return _resolve_static_symbol(
            dotted_module,
            node.id,
            domain_symbols=domain_symbols,
            trees_by_module=trees_by_module,
            seen=seen,
        )
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        owner = _resolve_static_symbol(
            dotted_module,
            node.value.id,
            domain_symbols=domain_symbols,
            trees_by_module=trees_by_module,
            seen=seen,
        )
        if hasattr(owner, node.attr):
            return getattr(owner, node.attr)
        raise AssertionError(f"Cannot resolve attribute {node.value.id}.{node.attr} statically.")
    if isinstance(node, (ast.Set, ast.Tuple, ast.List)):
        return tuple(
            _eval_controller_expr(
                elt,
                dotted_module=dotted_module,
                tree=tree,
                domain_symbols=domain_symbols,
                trees_by_module=trees_by_module,
                seen=seen,
            )
            for elt in node.elts
        )
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name) and node.func.id == "frozenset":
            if not node.args:
                return frozenset()
            if len(node.args) == 1:
                items = _eval_controller_expr(
                    node.args[0],
                    dotted_module=dotted_module,
                    tree=tree,
                    domain_symbols=domain_symbols,
                    trees_by_module=trees_by_module,
                    seen=seen,
                )
                return frozenset(items)  # type: ignore[arg-type]
        if (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "values"
            and not node.args
            and not node.keywords
        ):
            mapping = _eval_controller_expr(
                node.func.value,
                dotted_module=dotted_module,
                tree=tree,
                domain_symbols=domain_symbols,
                trees_by_module=trees_by_module,
                seen=seen,
            )
            if isinstance(mapping, Mapping):
                return tuple(mapping.values())
    raise AssertionError(
        f"Unsupported static controller calc_type expression in {dotted_module}: {ast.unparse(node)}"
    )


def _extract_workflow_controller_declarations(
    trees_by_module: Mapping[str, ast.Module],
) -> list[tuple[str, dict[str, object]]]:
    """Extract ``WorkflowJobController`` subclass calc_type declarations purely via AST."""

    domain_symbols = _static_workflow_registry().domain_symbols

    definitions: list[tuple[str, set[str | None]]] = []
    class_nodes: dict[str, tuple[str, ast.Module, ast.ClassDef]] = {}
    bases_by_name: dict[str, list[str]] = {}
    for dotted, tree in trees_by_module.items():
        for node in _iter_statements(tree):
            if isinstance(node, ast.ClassDef):
                bases = [b for b in (_simple_name(base) for base in node.bases) if b]
                definitions.append((node.name, set(bases)))
                class_nodes[node.name] = (dotted, tree, node)
                bases_by_name[node.name] = bases

    subclass_names = sorted(
        _subclasses(definitions, {"WorkflowJobController"}) - {"WorkflowJobController"}
    )
    declared_per_class: dict[str, dict[str, object]] = {}
    for cls_name in ("WorkflowJobController", *subclass_names):
        entry = class_nodes.get(cls_name)
        if entry is None:
            continue
        dotted, tree, cls_node = entry
        attrs: dict[str, object] = {}
        for stmt in cls_node.body:
            targets: list[ast.Name] = []
            value: ast.expr | None = None
            if isinstance(stmt, ast.Assign):
                targets = [t for t in stmt.targets if isinstance(t, ast.Name)]
                value = stmt.value
            elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                targets = [stmt.target]
                value = stmt.value
            if value is None:
                continue
            for target in targets:
                if target.id in _CONTROLLER_CALC_ATTRS:
                    attrs[target.id] = _eval_controller_expr(
                        value,
                        dotted_module=dotted,
                        tree=tree,
                        domain_symbols=domain_symbols,
                        trees_by_module=trees_by_module,
                    )
        declared_per_class[cls_name] = attrs

    results: list[tuple[str, dict[str, object]]] = []
    for cls_name in subclass_names:
        resolved: dict[str, object] = {
            "stage": None,
            "calc_types": frozenset(),
            "planned_calc_type": "",
            "job_calc_type": "",
            "definition_calc_type": None,
        }
        # Walk MRO-like base order (BFS from subclass to base; first declaration wins).
        seen_attrs: set[str] = set()
        queue = [cls_name]
        visited: set[str] = set()
        while queue:
            current = queue.pop(0)
            if current in visited:
                continue
            visited.add(current)
            for key, val in declared_per_class.get(current, {}).items():
                if key not in seen_attrs:
                    resolved[key] = val
                    seen_attrs.add(key)
            queue.extend(bases_by_name.get(current, ()))
        results.append((cls_name, resolved))
    return results


def _validate_controller_declarations(
    declarations: Sequence[tuple[str, Mapping[str, object]]],
) -> int:
    registry = _static_workflow_registry()
    calc_type_specs = registry.calc_type_specs
    stage_specs = registry.stage_specs

    checked = 0
    for controller_name, attrs in declarations:
        stage = attrs["stage"]
        calc_types = attrs["calc_types"]
        planned = attrs["planned_calc_type"]
        job_calc_type = attrs["job_calc_type"]
        definition_calc_type = attrs["definition_calc_type"]

        has_declarations = bool(
            calc_types
            or (isinstance(planned, str) and planned)
            or (isinstance(job_calc_type, str) and job_calc_type)
            or definition_calc_type
        )
        if not has_declarations:
            continue

        checked += 1
        assert isinstance(stage, str) and stage in stage_specs, (
            f"{controller_name} declares calc_types without a registered stage ({stage!r})."
        )
        spec = stage_specs[stage]

        for calc_type in calc_types:  # type: ignore[union-attr]
            assert calc_type in calc_type_specs, (
                f"{controller_name}.calc_types contains unregistered {calc_type!r}."
            )
            assert calc_type_specs[calc_type].workflow_stage == stage
            assert calc_type in spec.job_calc_types

        if isinstance(planned, str) and planned:
            assert planned in calc_type_specs, (
                f"{controller_name}.planned_calc_type {planned!r} is unregistered."
            )
            assert calc_type_specs[planned].workflow_stage == stage

        if isinstance(job_calc_type, str) and job_calc_type:
            assert job_calc_type in calc_type_specs, (
                f"{controller_name}.job_calc_type {job_calc_type!r} is unregistered."
            )
            assert calc_type_specs[job_calc_type].workflow_stage == stage

        if definition_calc_type is not None:
            assert definition_calc_type in spec.all_definition_calc_types, (
                f"{controller_name}.definition_calc_type {definition_calc_type!r} "
                f"is not registered for {stage!r}."
            )
    return checked


def test_workflow_controller_ast_extractor_catches_unregistered_calc_types() -> None:
    """AST controller validator resolves inherited calc_types and rejects unregistered ones."""

    synthetic = {
        "mufinder.app.workflow_controllers.base": _parse(
            "class WorkflowJobController:\n"
            "    calc_types = frozenset()\n"
            "    stage = None\n"
            "    planned_calc_type = ''\n"
            "    job_calc_type = ''\n"
            "    definition_calc_type = None\n"
        ),
        "mufinder.app.workflow_controllers.bad": _parse(
            "from mufinder.domain.enums import WorkflowStage\n"
            "class BadController(WorkflowJobController):\n"
            "    stage = WorkflowStage.UEP\n"
            "    calc_types = frozenset({'castep_unregistered_magic'})\n"
        ),
    }
    declarations = _extract_workflow_controller_declarations(synthetic)
    with pytest.raises(AssertionError, match="unregistered 'castep_unregistered_magic'"):
        _validate_controller_declarations(declarations)


def test_workflow_controller_calc_types_are_registered_in_domain_workflows() -> None:
    """Every ``calc_type`` declared on a ``WorkflowJobController`` subclass is registered (AST-only)."""

    controllers_dir = SOURCE_ROOT / "app" / "workflow_controllers"
    trees_by_module = {
        _module_dotted_name(path.relative_to(SOURCE_ROOT).as_posix()): _parse_file(path)
        for path in sorted(controllers_dir.glob("*.py"))
    }
    declarations = _extract_workflow_controller_declarations(trees_by_module)
    checked = _validate_controller_declarations(declarations)
    assert checked >= 8, f"Expected at least 8 workflow job controllers, found {checked}."


JOBS_CONTROLLER_PATH = SOURCE_ROOT / "app" / "jobs_controller.py"


def _is_calc_type_constant_name(name: str) -> bool:
    return name.endswith(("_CALC_TYPE", "_CALC_TYPES")) or name == "CALC_TYPE_SPECS"


def _references_calc_type_attr(node: ast.AST) -> bool:
    return any(
        isinstance(child, ast.Attribute) and child.attr == "calc_type" for child in ast.walk(node)
    )


def _jobs_controller_calc_type_violations(source: str) -> list[str]:
    """Return violations where ``jobs_controller.py`` switches on workflow ``calc_type`` values.

    ``JobsController`` may forward an opaque ``job.calc_type`` to ``Result`` or
    ``RetrievalFlags.for_calc_type``, but must dispatch workflow-specific
    behaviour through ``WorkflowJobController`` hooks rather than importing
    ``*_CALC_TYPE`` constants, embedding ``castep_*`` literals, or comparing
    ``job.calc_type`` directly.
    """

    registered_calc_types = frozenset(_static_workflow_registry().calc_type_specs)

    tree = _parse(source)
    docstrings: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            first = node.body[0] if node.body else None
            if (
                isinstance(first, ast.Expr)
                and isinstance(first.value, ast.Constant)
                and isinstance(first.value.value, str)
            ):
                docstrings.add(id(first.value))

    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if _is_calc_type_constant_name(alias.name):
                    violations.append(f"line {node.lineno}: imports {alias.name}")
        elif isinstance(node, ast.Name) and _is_calc_type_constant_name(node.id):
            violations.append(f"line {node.lineno}: references {node.id}")
        elif isinstance(node, ast.Attribute) and _is_calc_type_constant_name(node.attr):
            violations.append(f"line {node.lineno}: references .{node.attr}")
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and id(node) not in docstrings
            and (node.value in registered_calc_types or node.value.startswith("castep_"))
        ):
            violations.append(f"line {node.lineno}: hardcoded calc_type literal {node.value!r}")
        elif isinstance(node, ast.Compare) and (
            _references_calc_type_attr(node.left)
            or any(_references_calc_type_attr(comp) for comp in node.comparators)
        ):
            violations.append(f"line {node.lineno}: compares .calc_type directly")
        elif isinstance(node, ast.Match) and _references_calc_type_attr(node.subject):
            violations.append(f"line {node.lineno}: matches on .calc_type directly")

    return sorted(set(violations))


def test_jobs_controller_calc_type_guard_catches_switches_and_allows_forwarding() -> None:
    clean = (
        '"""Docstring mentioning castep_quantum_phonon."""\n'
        "def record(job):\n"
        "    flags = RetrievalFlags.for_calc_type(job.calc_type)\n"
        "    return Result(result_type=job.calc_type, flags=flags)\n"
    )
    assert _jobs_controller_calc_type_violations(clean) == []

    offending = (
        "from mufinder.domain.workflows import QUANTUM_PHONON_CALC_TYPE\n"
        "def check(job, other):\n"
        '    if job.calc_type == "castep_nudged_elastic_band":\n'
        "        return True\n"
        "    return job.calc_type in {QUANTUM_PHONON_CALC_TYPE, other.calc_type}\n"
    )
    violations = _jobs_controller_calc_type_violations(offending)
    assert any("imports QUANTUM_PHONON_CALC_TYPE" in item for item in violations)
    assert any("castep_nudged_elastic_band" in item for item in violations)
    assert any("compares .calc_type directly" in item for item in violations)


def test_jobs_controller_does_not_branch_on_workflow_calc_types() -> None:
    """``app/jobs_controller.py`` dispatches through ``WorkflowJobController`` hooks, not ``calc_type`` switches."""

    violations = _jobs_controller_calc_type_violations(_read_text(JOBS_CONTROLLER_PATH))
    assert not violations, (
        "Hardcoded workflow calc_type switch/literal/constant found in app/jobs_controller.py. "
        "Dispatch through a WorkflowJobController hook instead:\n" + "\n".join(violations)
    )


# Top-level ``document.ui_state`` keys that production code may write.
#
# New durable scientific or workflow state belongs in typed project entities
# (``ProjectDocument`` + ``entities/<type>/<id>.json``), not ad-hoc ``ui_state``
# blobs. This set is a ratchet: adding a key fails until documented and approved,
# and retiring a key must shrink the set in the same PR.
ALLOWED_UI_STATE_KEYS: frozenset[str] = frozenset(
    {
        "active_convergence_cutoff_definition_id",
        "active_convergence_kpoint_definition_id",
        "active_muon_relaxation_definition_id",
        "active_pristine_relaxation_definition_id",
        "active_uep_definition_id",
        "convergence_examiner_state",
        "convergence_form",
        "convergence_overview_snapshots",
        "convergence_sweeps",
        "energy_barriers_form",
        "kpoint_convergence_form",
        "kpoint_examiner_state",
        "last_cluster_submission_config",
        "local_submission_cores",
        "muon_generation_form",
        "muon_relaxation_form",
        "muon_sites_dialog",
        "pristine_relaxation_form",
        "relaxation_analysis_view_states",
        "uep_analysis_states",
        "uep_form",
        "workflow_supercells",
    }
)


def _is_ui_state_expr(node: ast.AST) -> bool:
    return (isinstance(node, ast.Attribute) and node.attr == "ui_state") or (
        isinstance(node, ast.Name) and node.id == "ui_state"
    )


def _module_string_constants(tree: ast.Module) -> dict[str, str]:
    constants: dict[str, str] = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Constant):
            if isinstance(stmt.value.value, str):
                for target in stmt.targets:
                    if isinstance(target, ast.Name):
                        constants[target.id] = stmt.value.value
        elif (
            isinstance(stmt, ast.AnnAssign)
            and isinstance(stmt.target, ast.Name)
            and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str)
        ):
            constants[stmt.target.id] = stmt.value.value
    return constants


def _resolve_ui_state_key(
    node: ast.AST,
    module_constants: Mapping[str, str],
    imported_constants: Mapping[str, str],
    class_attr_values: Mapping[str, set[str]],
) -> set[str]:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return {node.value}
    if isinstance(node, ast.Name):
        value = module_constants.get(node.id) or imported_constants.get(node.id)
        return {value} if value is not None else set()
    if (
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "self"
    ):
        return set(class_attr_values.get(node.attr, ()))
    return set()


def _extract_ui_state_writes_from_tree(
    tree: ast.AST,
    rel_posix: str,
    module_constants: dict[str, str],
    imported_constants: dict[str, str],
    class_attr_values: dict[str, set[str]],
    *,
    scan_calls: bool = True,
) -> dict[str, list[str]]:
    """Extract statically known keys written to ``ui_state`` in ``tree``.

    Tracks subscript assignments (``ui_state[k] = ...``), ``ui_state.setdefault(k, ...)``,
    and ``ui_state.update({...})`` / ``ui_state.update(k=...)``. Pure removals
    (``ui_state.pop(k, ...)`` and ``del ui_state[k]``) are intentionally excluded so
    cleanup of retired keys is distinguished from writing them.
    """

    written: dict[str, list[str]] = {}
    for node in _iter_statements(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Subscript) and _is_ui_state_expr(target.value):
                    for key in _resolve_ui_state_key(
                        target.slice, module_constants, imported_constants, class_attr_values
                    ):
                        written.setdefault(key, []).append(f"{rel_posix}:{node.lineno}")
    if not scan_calls:
        return written
    calls = (
        _tree_calls(tree)
        if isinstance(tree, ast.Module) and rel_posix.startswith("app/")
        else _fast_calls(tree)
    )
    for node in calls:
        if isinstance(node.func, ast.Attribute) and _is_ui_state_expr(node.func.value):
            if node.func.attr == "setdefault" and node.args:
                for key in _resolve_ui_state_key(
                    node.args[0], module_constants, imported_constants, class_attr_values
                ):
                    written.setdefault(key, []).append(f"{rel_posix}:{node.lineno}")
            elif node.func.attr == "update":
                if node.args and isinstance(node.args[0], ast.Dict):
                    for key_node in node.args[0].keys:
                        if key_node is None:
                            continue
                        for key in _resolve_ui_state_key(
                            key_node, module_constants, imported_constants, class_attr_values
                        ):
                            written.setdefault(key, []).append(f"{rel_posix}:{node.lineno}")
                for kw in node.keywords:
                    if kw.arg:
                        written.setdefault(kw.arg, []).append(f"{rel_posix}:{node.lineno}")
    return written


def _written_ui_state_keys() -> dict[str, list[str]]:
    """Return ``{key: [relpath:lineno, ...]}`` for top-level ``ui_state`` writes outside migrations."""

    ui_state_write_re = re.compile(
        r"\bui_state\s*(?:\[[^\]]*\]\s*=(?!=)|\.\s*(?:setdefault|update)\s*\()"
    )
    ui_state_paths: list[Path] = []
    relevant_paths: set[Path] = set()
    for path in _all_source_files():
        rel_posix = path.relative_to(SOURCE_ROOT).as_posix()
        if rel_posix == "persistence/migrations.py":
            continue
        text = _read_text(path)
        if "ui_state" in text and ui_state_write_re.search(text):
            ui_state_paths.append(path)
            relevant_paths.add(path)
        elif rel_posix.startswith("app/workflow_controllers/"):
            relevant_paths.add(path)

    # Only follow 1-hop ImportFrom targets from ui_state/controller files for string constants.
    parsed: dict[Path, ast.Module] = {path: _parse_file(path) for path in relevant_paths}
    imported_modules: set[Path] = set()
    for tree in parsed.values():
        for stmt in tree.body:
            if isinstance(stmt, ast.ImportFrom) and stmt.module:
                target = _source_path_for_dotted_module(stmt.module)
                if target is not None and target not in parsed:
                    imported_modules.add(target)
    all_constants: dict[str, dict[str, str]] = {}
    for path, tree in parsed.items():
        rel = path.relative_to(SOURCE_ROOT).with_suffix("")
        dotted = "mufinder." + ".".join(rel.parts)
        all_constants[dotted] = _module_string_constants(tree)
    _top_str_assign_re = re.compile(
        r'^([A-Za-z_]\w*)\s*(?::[^=\n]+)?=\s*(["\'])(.*?)\2\s*(?:#.*)?$',
        re.MULTILINE,
    )
    for path in imported_modules:
        rel = path.relative_to(SOURCE_ROOT).with_suffix("")
        dotted = "mufinder." + ".".join(rel.parts)
        all_constants[dotted] = {
            match.group(1): match.group(3)
            for match in _top_str_assign_re.finditer(_read_text(path))
        }

    imported_by_path: dict[Path, dict[str, str]] = {}
    class_attr_values: dict[str, set[str]] = {}
    for path, tree in parsed.items():
        rel = path.relative_to(SOURCE_ROOT).with_suffix("")
        dotted = "mufinder." + ".".join(rel.parts)
        module_constants = all_constants[dotted]
        imported_constants: dict[str, str] = {}
        for stmt in tree.body:
            if isinstance(stmt, ast.ImportFrom) and stmt.module:
                source_consts = all_constants.get(stmt.module, {})
                for alias in stmt.names:
                    if alias.name in source_consts:
                        imported_constants[alias.asname or alias.name] = source_consts[alias.name]
        imported_by_path[path] = imported_constants
        for stmt in tree.body:
            if not isinstance(stmt, ast.ClassDef):
                continue
            for member in stmt.body:
                targets: list[ast.Name] = []
                value_node: ast.AST | None = None
                if isinstance(member, ast.Assign):
                    targets = [t for t in member.targets if isinstance(t, ast.Name)]
                    value_node = member.value
                elif isinstance(member, ast.AnnAssign) and isinstance(member.target, ast.Name):
                    targets = [member.target]
                    value_node = member.value
                if value_node is None:
                    continue
                resolved: str | None = None
                if isinstance(value_node, ast.Constant) and isinstance(value_node.value, str):
                    resolved = value_node.value
                elif isinstance(value_node, ast.Name):
                    resolved = module_constants.get(value_node.id) or imported_constants.get(
                        value_node.id
                    )
                if resolved:
                    for target in targets:
                        class_attr_values.setdefault(target.id, set()).add(resolved)

    written: dict[str, list[str]] = {}
    for path in ui_state_paths:
        tree = parsed[path]
        text = _read_text(path)
        rel_posix = path.relative_to(SOURCE_ROOT).as_posix()
        rel = path.relative_to(SOURCE_ROOT).with_suffix("")
        dotted = "mufinder." + ".".join(rel.parts)
        for key, locs in _extract_ui_state_writes_from_tree(
            tree,
            rel_posix,
            all_constants[dotted],
            imported_by_path[path],
            class_attr_values,
            scan_calls=("setdefault" in text or "update(" in text),
        ).items():
            written.setdefault(key, []).extend(locs)
    return written


def test_ui_state_write_scanner_handles_update_and_ignores_removals() -> None:
    """AST scanner extracts ``ui_state.update`` dict/keyword writes and ignores ``pop``/``del``."""

    sample = """
def f(document):
    document.ui_state["direct_key"] = 1
    document.ui_state.setdefault("default_key", {})
    document.ui_state.update({"dict_update_key": 2})
    document.ui_state.update(kw_update_key=3)
    document.ui_state.pop("retired_pop_key", None)
    del document.ui_state["retired_del_key"]
"""
    found = _extract_ui_state_writes_from_tree(_parse(sample), "sample.py", {}, {}, {})
    assert set(found) == {"direct_key", "default_key", "dict_update_key", "kw_update_key"}


def _retired_ui_state_keys_from_ast() -> frozenset[str]:
    """Read ``RETIRED_UI_STATE_KEYS`` from ``persistence/migrations.py`` without importing it."""

    migrations_path = SOURCE_ROOT / "persistence" / "migrations.py"
    text = _read_text(migrations_path)
    match = re.search(
        r"^RETIRED_UI_STATE_KEYS\b.*?=\s*frozenset\(\s*(\{.*?\})\s*\)",
        text,
        re.MULTILINE | re.DOTALL,
    )
    assert match is not None, "Could not locate RETIRED_UI_STATE_KEYS in persistence/migrations.py"
    keys = ast.literal_eval(match.group(1))
    assert isinstance(keys, set) and all(isinstance(k, str) for k in keys)
    return frozenset(keys)


def test_ui_state_keys_stay_within_allowed_set() -> None:
    """Every written ``ui_state`` key is pinned in ``ALLOWED_UI_STATE_KEYS`` and disjoint from retired keys."""

    retired_keys = _retired_ui_state_keys_from_ast()

    overlap = sorted(ALLOWED_UI_STATE_KEYS & retired_keys)
    assert not overlap, f"ALLOWED_UI_STATE_KEYS overlaps RETIRED_UI_STATE_KEYS: {overlap}"

    written = _written_ui_state_keys()
    unexpected = {
        key: locs for key, locs in sorted(written.items()) if key not in ALLOWED_UI_STATE_KEYS
    }
    assert not unexpected, (
        f"Unapproved ui_state key writes found: {unexpected}. "
        "Store durable workflow state in typed project entities instead of ui_state."
    )
    stale = sorted(ALLOWED_UI_STATE_KEYS - set(written))
    assert not stale, (
        f"ALLOWED_UI_STATE_KEYS lists keys no longer written by production code: {stale}. "
        "Remove them from ALLOWED_UI_STATE_KEYS so the ratchet keeps its bite."
    )


# --- Test-pyramid and repository test-policy ratchets -----------------------

TESTS_ROOT = PROJECT_ROOT / "tests"
LAYER_TEST_PACKAGES = (
    "domain",
    "castep_io",
    "persistence",
    "science",
    "workflow",
    "services",
    "app",
)

#: Total ``def test_*`` count inside ``tests/app/main_window/``. New behaviour
#: tests belong at the lowest owning layer (``science``, ``services``,
#: ``workflow``, controller or standalone widget) rather than growing full-window
#: tests; lower this pin as tests consolidate or move downward.
PINNED_MAIN_WINDOW_DIR_TESTS = 597

#: Per-file count of tests constructing or requesting ``MainWindow`` outside
#: ``tests/app/main_window/`` and ``REGISTERED_BASELINE_MODULES``. No new file
#: may appear and counts may only fall.
PINNED_OUTSIDE_MAIN_WINDOW_TESTS: dict[str, int] = {
    "tests/app/jobs_controller/test_cluster_submission_flow.py": 1,
    "tests/app/jobs_controller/test_dashboard_actions.py": 23,
    "tests/app/jobs_controller/test_job_recovery.py": 6,
    "tests/app/jobs_controller/test_local_submission_flow.py": 1,
    "tests/app/test_action_errors.py": 2,
    "tests/app/test_castep_setup_dialog.py": 2,
    "tests/app/test_cluster_job_checks.py": 29,
    "tests/app/test_comparison_tree_integration.py": 8,
    "tests/app/test_convergence_overview_widget.py": 1,
    "tests/app/test_energy_barriers_widget.py": 3,
    "tests/app/test_failure_reason_display.py": 10,
    "tests/app/test_geometry_progress_dialog.py": 6,
    "tests/app/test_host_structure_widget.py": 4,
    "tests/app/test_icons.py": 1,
    "tests/app/test_job_check_wiring.py": 6,
    "tests/app/test_job_dashboard.py": 17,
    "tests/app/test_job_dashboard_tray.py": 73,
    "tests/app/test_job_folder_removal_guards.py": 2,
    "tests/app/test_journal_findings.py": 2,
    "tests/app/test_journal_widget.py": 1,
    "tests/app/test_main_window_keyword_catalog.py": 7,
    "tests/app/test_main_window_project_defaults.py": 8,
    "tests/app/test_muon_relaxation_imported_rows.py": 11,
    "tests/app/test_muon_sites_dialog.py": 8,
    "tests/app/test_muon_sites_summary.py": 15,
    "tests/app/test_orphaned_local_job_load_path.py": 5,
    "tests/app/test_project_home.py": 1,
    "tests/app/test_relaxation_analysis_delete.py": 10,
    "tests/app/test_relaxation_import_table_integration.py": 32,
    "tests/app/test_relaxation_import_wizard.py": 43,
    "tests/app/test_start_again_cleanup_scope.py": 4,
    "tests/app/workflow_controllers/test_base.py": 1,
    "tests/app/workflow_controllers/test_sweep_tabs.py": 13,
}

#: Existing layer test files that do not mirror one ``src/mufinder/<layer>/<module>.py``
#: (or package) outside ``REGISTERED_BASELINE_MODULES``. New test modules under a
#: layer package must mirror their source module 1:1; shrink this set as legacy
#: split files consolidate.
PINNED_NON_MIRRORING_TEST_FILES: frozenset[str] = frozenset(
    {
        "tests/app/jobs_controller/test_cluster_submission_flow.py",
        "tests/app/jobs_controller/test_continue_keeps_run_inputs.py",
        "tests/app/jobs_controller/test_dashboard_actions.py",
        "tests/app/jobs_controller/test_job_recovery.py",
        "tests/app/jobs_controller/test_local_submission_flow.py",
        "tests/app/main_window/test_close_lifecycle.py",
        "tests/app/main_window/test_cluster_kpoint_hint.py",
        "tests/app/main_window/test_confirmations.py",
        "tests/app/main_window/test_convergence_actions.py",
        "tests/app/main_window/test_convergence_invalid_values.py",
        "tests/app/main_window/test_convergence_row_removal.py",
        "tests/app/main_window/test_energy_barriers_card_hessians.py",
        "tests/app/main_window/test_energy_barriers_card_relaxation.py",
        "tests/app/main_window/test_file_view_menus.py",
        "tests/app/main_window/test_generation_host_spins.py",
        "tests/app/main_window/test_help_menu.py",
        "tests/app/main_window/test_hidden_viewer_renders.py",
        "tests/app/main_window/test_hyperfine_actions.py",
        "tests/app/main_window/test_kpoint_convergence_actions.py",
        "tests/app/main_window/test_menu_bar_mnemonics.py",
        "tests/app/main_window/test_muon_relaxation_actions.py",
        "tests/app/main_window/test_planned_jobs_submission.py",
        "tests/app/main_window/test_polarisation_actions.py",
        "tests/app/main_window/test_project_actions.py",
        "tests/app/main_window/test_project_navigator_toggle.py",
        "tests/app/main_window/test_project_navigator_width.py",
        "tests/app/main_window/test_quantum_actions.py",
        "tests/app/main_window/test_relaxation_actions.py",
        "tests/app/main_window/test_relaxation_analysis_actions.py",
        "tests/app/main_window/test_relaxation_analysis_refresh.py",
        "tests/app/main_window/test_removed_row_job_record.py",
        "tests/app/main_window/test_row_table_labels.py",
        "tests/app/main_window/test_site_generation_actions.py",
        "tests/app/main_window/test_structure_actions.py",
        "tests/app/main_window/test_uep_actions.py",
        "tests/app/main_window/test_uep_analysis_integration.py",
        "tests/app/main_window/test_unchanged_configuration_on_run.py",
        "tests/app/main_window/test_unchanged_refresh_renders.py",
        "tests/app/main_window/test_welcome_page.py",
        "tests/app/test_app_package_exports.py",
        "tests/app/test_atomic_structure_viewer_controls.py",
        "tests/app/test_atomic_structure_viewer_scene.py",
        "tests/app/test_cluster_job_checks.py",
        "tests/app/test_comparison_tree_integration.py",
        "tests/app/test_failure_reason_display.py",
        "tests/app/test_fresh_start_safety.py",
        "tests/app/test_job_check_wiring.py",
        "tests/app/test_job_folder_removal_guards.py",
        "tests/app/test_journal_findings.py",
        "tests/app/test_main_window_keyword_catalog.py",
        "tests/app/test_main_window_project_defaults.py",
        "tests/app/test_muon_relaxation_imported_rows.py",
        "tests/app/test_muon_sites_summary.py",
        "tests/app/test_orphaned_local_job_load_path.py",
        "tests/app/test_plot_frame.py",
        "tests/app/test_relaxation_analysis_delete.py",
        "tests/app/test_relaxation_import_table_integration.py",
        "tests/app/test_relaxation_import_wizard.py",
        "tests/app/test_start_again_cleanup_scope.py",
        "tests/app/test_submit_keeps_other_jobs_folders.py",
        "tests/app/workflow_controllers/test_sweep_tabs.py",
        "tests/domain/test_muon_site_positions.py",
        "tests/persistence/test_codec_json_store.py",
        "tests/science/test_energy_barriers_candidates.py",
        "tests/science/test_energy_barriers_copies.py",
        "tests/science/test_energy_barriers_drift.py",
        "tests/science/test_random_site_generation_golden.py",
        "tests/science/test_symmetry_equivalents_golden.py",
        "tests/services/test_comparison_persistence.py",
        "tests/services/test_job_continuation.py",
        "tests/services/test_job_dismissal.py",
        "tests/services/test_muon_sites_summary_service.py",
        "tests/services/test_project_service_dirty_tracking.py",
        "tests/services/test_project_service_job_order.py",
        "tests/services/test_project_service_transitions.py",
        "tests/services/test_relaxation_import_scan.py",
        "tests/services/test_structure_comparison_service.py",
        "tests/services/test_submission_harness.py",
        "tests/workflow/test_energy_barriers_expansion.py",
        "tests/workflow/test_expand_precedence.py",
        "tests/workflow/test_hyperfine_expansion.py",
        "tests/workflow/test_merge_precedence.py",
    }
)

LOCAL_TEST_FACTORY_NAMES: frozenset[str] = frozenset(
    {"_host", "_cubic_host", "_structure", "_make_job"}
)

#: Test modules outside ``tests/support/`` that still define local host,
#: structure or job factory helpers instead of importing from ``tests/support/``.
PINNED_LOCAL_TEST_FACTORIES: dict[str, tuple[str, ...]] = {
    "tests/app/jobs_controller/test_continue_keeps_run_inputs.py": ("_host",),
    "tests/app/main_window/test_generation_host_spins.py": ("_host",),
    "tests/app/test_adapter_common.py": ("_structure",),
    "tests/app/test_plot_canvas_layout.py": ("_cubic_host",),
    "tests/app/test_structure_render_guard.py": ("_host",),
    "tests/app/test_transition_state_explorer_widget.py": ("_cubic_host",),
    "tests/app/workflow_controllers/test_site_generation.py": ("_cubic_host",),
    "tests/domain/test_magnetic_properties.py": ("_structure",),
    "tests/science/test_ase_bridge.py": ("_structure",),
    "tests/services/test_hyperfine_results.py": ("_structure",),
    "tests/services/test_source_candidates.py": ("_host",),
    "tests/workflow/test_expand_precedence.py": ("_structure",),
    "tests/workflow/test_merge_precedence.py": ("_structure",),
}

#: Files under ``tests/`` that still call ``time.sleep(`` directly. Prefer
#: deterministic synchronisation (events, ``pump_until``) instead of wall-clock
#: sleeps; this set may only shrink.
PINNED_TEST_SLEEP_FILES: frozenset[str] = frozenset(
    {
        "tests/app/test_cluster_connection_check.py",
        "tests/app/test_energy_barriers_widget.py",
        "tests/app/test_gui_garbage_collector.py",
        "tests/services/test_cluster_keyword_generator.py",
        "tests/services/test_perf_trace.py",
        "tests/services/test_ssh_client.py",
        "tests/support/qt.py",
    }
)

_MAIN_WINDOW_SEED_FIXTURES = frozenset({"main_window", "shown_main_window", "project_with_host"})
_MAIN_WINDOW_SEED_CALLS = frozenset({"MainWindow", "window_with_host", "open_project_with_host"})
_TEST_DEF_RE = re.compile(r"^[ \t]*(?:async[ \t]+)?def[ \t]+test_\w+\(", re.MULTILINE)


def _count_test_defs(path: Path) -> int:
    text = _read_text(path)
    if "def test_" not in text:
        return 0
    return len(_TEST_DEF_RE.findall(_read_stripped(path)))


def test_main_window_dir_test_count_does_not_grow() -> None:
    """Ratchet the ``def test_*`` count in ``tests/app/main_window/`` downward."""

    mw_dir = TESTS_ROOT / "app" / "main_window"
    actual = sum(_count_test_defs(path) for path in sorted(mw_dir.rglob("*.py")))
    assert actual <= PINNED_MAIN_WINDOW_DIR_TESTS, (
        f"tests/app/main_window/ grew from {PINNED_MAIN_WINDOW_DIR_TESTS} to {actual} tests. "
        "Test new behaviour at the lowest owning layer (science, services, workflow, controller "
        "or standalone widget) or extend an existing parametrised/subtest case."
    )
    assert actual == PINNED_MAIN_WINDOW_DIR_TESTS, (
        f"tests/app/main_window/ shrank to {actual} tests. Lower PINNED_MAIN_WINDOW_DIR_TESTS = "
        f"{actual} in tests/test_agent_harness.py so the ratchet keeps its bite."
    )


_TOP_ASSIGN_RE = re.compile(r"^([A-Za-z_]\w*)\s*(?::[^=\n]+)?=\s*(.+)$")
_DEF_HEADER_RE = re.compile(
    r"^(?P<indent>[ \t]*)(?:async[ \t]+)?def[ \t]+(?P<name>[A-Za-z_]\w*)\s*\("
)
_CALL_NAME_RE = re.compile(r"\b([A-Za-z_]\w*)\s*\(")
_PARAM_NAME_RE = re.compile(r"\b([A-Za-z_]\w*)\b")


def _extract_param_names(lines: Sequence[str], start_idx: int) -> set[str]:
    """Extract parameter names from a ``def ...(...):`` header starting at ``start_idx``."""

    buf = lines[start_idx]
    open_pos = buf.find("(")
    # Fast path for single-line signatures (the vast majority of test definitions).
    close_pos = buf.find(")", open_pos + 1)
    if close_pos != -1 and buf.count("(", open_pos + 1, close_pos) == 0:
        params_text = buf[open_pos + 1 : close_pos]
        if "[" not in params_text and "{" not in params_text and "(" not in params_text:
            names: set[str] = set()
            for raw in params_text.split(","):
                part = raw.split(":", 1)[0].split("=", 1)[0].strip().lstrip("*")
                if part and part != "/":
                    m = _PARAM_NAME_RE.match(part)
                    if m:
                        names.add(m.group(1))
            return names
    depth = 0
    chunks: list[str] = []
    idx = start_idx
    pos = open_pos
    while idx < len(lines):
        line = lines[idx]
        for ch in line[pos:]:
            if ch == "(":
                depth += 1
                if depth == 1:
                    continue
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    break
            if depth >= 1:
                chunks.append(ch)
        if depth == 0:
            break
        idx += 1
        pos = 0
    params_text = "".join(chunks)
    # Strip top-level annotations and default values by splitting on depth-0 commas.
    names = set()
    nest = 0
    current: list[str] = []
    for ch in params_text + ",":
        if ch in "([{":
            nest += 1
        elif ch in ")]}":
            nest -= 1
        if ch == "," and nest == 0:
            part = "".join(current).split(":", 1)[0].split("=", 1)[0].strip().lstrip("*")
            if part and part != "/":
                m = _PARAM_NAME_RE.match(part)
                if m:
                    names.add(m.group(1))
            current.clear()
        else:
            current.append(ch)
    return names


def _count_main_window_tests_in_stripped(stripped: str) -> int:
    """Count ``test_*`` functions using ``MainWindow`` in already-stripped Python source."""

    lines = stripped.splitlines()
    mw_callables: set[str] = set(_MAIN_WINDOW_SEED_CALLS)

    # 1. Collect module-level alias assignments (e.g. ``_win = partial(window_with_host, ...)``).
    top_assigns: list[tuple[str, set[str]]] = []
    for line in lines:
        if line and not line[0].isspace():
            match = _TOP_ASSIGN_RE.match(line)
            if match:
                top_assigns.append((match.group(1), set(_PARAM_NAME_RE.findall(match.group(2)))))
    changed = True
    while changed:
        changed = False
        for target, rhs_names in top_assigns:
            if target not in mw_callables and (rhs_names & mw_callables):
                mw_callables.add(target)
                changed = True

    # 2. Split top-level functions and class methods with their decorators, params and called names.
    def_positions: list[tuple[int, int, str, bool]] = []
    pending_fixture_indent: int | None = None
    in_class = False
    for idx, line in enumerate(lines):
        lstripped = line.lstrip(" \t")
        if not lstripped:
            continue
        indent = len(line) - len(lstripped)
        if indent == 0 and lstripped[0] != "@":
            in_class = lstripped.startswith("class ")
            if not lstripped.startswith(("def ", "async def ")):
                pending_fixture_indent = None
        if lstripped[0] == "@":
            if "fixture" in lstripped and re.match(r"@\s*(?:\w+\.)?fixture\b", lstripped):
                pending_fixture_indent = indent
            continue
        if (indent == 0 or (in_class and indent == 4)) and lstripped.startswith(
            ("def ", "async def ")
        ):
            match = _DEF_HEADER_RE.match(line)
            if match:
                is_fixture = pending_fixture_indent == indent
                def_positions.append((idx, indent, match.group("name"), is_fixture))
                pending_fixture_indent = None
        elif indent == 0:
            pending_fixture_indent = None

    num_defs = len(def_positions)
    helper_funcs: list[tuple[str, bool, set[str], set[str]]] = []
    test_defs: list[tuple[set[str], str]] = []
    for pos_idx, (start_idx, indent, name, is_fixture) in enumerate(def_positions):
        limit = def_positions[pos_idx + 1][0] if pos_idx + 1 < num_defs else len(lines)
        end_idx = limit
        for j in range(start_idx + 1, limit):
            line = lines[j]
            if not line or line.isspace():
                continue
            lstripped = line.lstrip(" \t")
            cur_indent = len(line) - len(lstripped)
            if cur_indent <= indent and lstripped[0] not in ")]}":
                end_idx = j
                break
        arg_names = _extract_param_names(lines, start_idx)
        body_text = "\n".join(lines[start_idx + 1 : end_idx])
        if name.startswith("test_"):
            test_defs.append((arg_names, body_text))
        else:
            called_names = set(_CALL_NAME_RE.findall(body_text)) if "(" in body_text else set()
            helper_funcs.append((name, is_fixture, arg_names, called_names))

    mw_fixtures: set[str] = set(_MAIN_WINDOW_SEED_FIXTURES)
    changed = True
    while changed:
        changed = False
        for name, is_fixture, arg_names, called_names in helper_funcs:
            if (arg_names & mw_fixtures) or (called_names & mw_callables):
                if is_fixture and name not in mw_fixtures:
                    mw_fixtures.add(name)
                    changed = True
                if not is_fixture and name not in mw_callables:
                    mw_callables.add(name)
                    changed = True

    count = 0
    for arg_names, body_text in test_defs:
        if arg_names & mw_fixtures:
            count += 1
        elif "(" in body_text and any(c in body_text for c in mw_callables):
            if set(_CALL_NAME_RE.findall(body_text)) & mw_callables:
                count += 1
    return count


def _count_main_window_tests_in_source(source: str) -> int:
    """Count ``test_*`` functions using ``MainWindow`` directly or via local fixtures/helpers."""

    return _count_main_window_tests_in_stripped(_strip_strings_and_comments(source))


def test_outside_main_window_test_scanner_tracks_direct_and_fixture_usage() -> None:
    sample = (
        "from functools import partial\n"
        "_win = partial(window_with_host, name='Demo')\n"
        "@pytest.fixture\n"
        "def local_window(main_window):\n"
        "    return main_window\n"
        "def test_direct(main_window):\n"
        "    pass\n"
        "def test_via_fixture(local_window):\n"
        "    pass\n"
        "def test_via_alias(tmp_path):\n"
        "    _win(tmp_path)\n"
        "def test_comment_only():\n"
        "    '''Mentions MainWindow and main_window only in a docstring.'''\n"
        "    assert True\n"
    )
    assert _count_main_window_tests_in_source(sample) == 3


def test_outside_main_window_tests_do_not_grow() -> None:
    """Ratchet ``MainWindow`` usage outside ``main_window/`` and baselines."""

    seed_tokens = (*_MAIN_WINDOW_SEED_FIXTURES, *_MAIN_WINDOW_SEED_CALLS)
    actual: dict[str, int] = {}
    for path in _all_test_files():
        if not path.name.startswith("test_"):
            continue
        rel = path.relative_to(PROJECT_ROOT).as_posix()
        if (
            rel.startswith("tests/app/main_window/")
            or rel in REGISTERED_BASELINE_MODULES
            or rel == "tests/test_agent_harness.py"
        ):
            continue
        text = _read_text(path)
        if not any(token in text for token in seed_tokens):
            continue
        stripped = _read_stripped(path)
        if not any(token in stripped for token in seed_tokens):
            continue
        count = _count_main_window_tests_in_stripped(stripped)
        if count:
            actual[rel] = count

    new_files = sorted(set(actual) - set(PINNED_OUTSIDE_MAIN_WINDOW_TESTS))
    assert not new_files, (
        f"New test file(s) outside main_window/ and baselines use MainWindow: "
        f"{new_files}. Test behaviour through standalone harnesses, controllers or lower layers."
    )
    grown = {
        rel: f"{PINNED_OUTSIDE_MAIN_WINDOW_TESTS[rel]} -> {count}"
        for rel, count in sorted(actual.items())
        if count > PINNED_OUTSIDE_MAIN_WINDOW_TESTS[rel]
    }
    assert not grown, (
        f"Outside MainWindow test counts grew: {grown}. Prefer standalone widget/controller "
        "harnesses or move full-window tests to tests/app/main_window/."
    )
    stale = {
        rel: f"pinned {pinned}, actual {actual.get(rel, 0)}"
        for rel, pinned in sorted(PINNED_OUTSIDE_MAIN_WINDOW_TESTS.items())
        if actual.get(rel, 0) < pinned
    }
    assert not stale, (
        f"Outside MainWindow test counts shrank: {stale}. Lower or remove pins in "
        "PINNED_OUTSIDE_MAIN_WINDOW_TESTS so the ratchet keeps its bite."
    )


def test_layer_test_files_mirror_source_modules_one_to_one() -> None:
    """Enforce 1:1 ``tests/<layer>/test_<module>.py`` mirroring outside baselines and pins."""

    for baseline in sorted(REGISTERED_BASELINE_MODULES):
        assert (PROJECT_ROOT / baseline).is_file(), f"Missing baseline module: {baseline}"

    actual: set[str] = set()
    for layer in LAYER_TEST_PACKAGES:
        layer_test_dir = TESTS_ROOT / layer
        layer_src_dir = SOURCE_ROOT / layer
        for path in sorted(layer_test_dir.rglob("test_*.py")):
            rel_repo = path.relative_to(PROJECT_ROOT).as_posix()
            if rel_repo in REGISTERED_BASELINE_MODULES:
                continue
            rel = path.relative_to(layer_test_dir)
            stem = rel.stem.removeprefix("test_")
            if (
                not (layer_src_dir / rel.parent / f"{stem}.py").is_file()
                and not (layer_src_dir / rel.parent / stem / "__init__.py").is_file()
            ):
                actual.add(rel_repo)

    new_files = sorted(actual - PINNED_NON_MIRRORING_TEST_FILES)
    assert not new_files, (
        f"New non-mirroring test file(s): {new_files}. Place tests in "
        "tests/<layer>/test_<source_module>.py (or register a cross-workflow baseline in "
        "REGISTERED_BASELINE_MODULES)."
    )
    stale = sorted(PINNED_NON_MIRRORING_TEST_FILES - actual)
    assert not stale, (
        f"Non-mirroring test file(s) retired or now mirrored: {stale}. Shrink "
        "PINNED_NON_MIRRORING_TEST_FILES so the ratchet keeps its bite."
    )


_LOCAL_TEST_FACTORY_FAST_RE = re.compile(
    r"def[ \t]+(?:"
    + "|".join(re.escape(name) for name in sorted(LOCAL_TEST_FACTORY_NAMES))
    + r")\s*\("
)
_LOCAL_TEST_FACTORY_RE = re.compile(
    r"^[ \t]*(?:async[ \t]+)?def[ \t]+("
    + "|".join(re.escape(name) for name in sorted(LOCAL_TEST_FACTORY_NAMES))
    + r")\s*\(",
    re.MULTILINE,
)


def test_local_test_factories_do_not_grow() -> None:
    """Ratchet local ``_host`` / ``_cubic_host`` / ``_structure`` / ``_make_job`` test helpers."""

    actual: dict[str, tuple[str, ...]] = {}
    for path in _all_test_files():
        rel = path.relative_to(PROJECT_ROOT).as_posix()
        if rel.startswith("tests/support/") or rel == "tests/test_agent_harness.py":
            continue
        text = _read_text(path)
        if not _LOCAL_TEST_FACTORY_FAST_RE.search(text):
            continue
        found = tuple(sorted(set(_LOCAL_TEST_FACTORY_RE.findall(_read_stripped(path)))))
        if found:
            actual[rel] = found

    new_or_grown = {
        rel: sorted(set(names) - set(PINNED_LOCAL_TEST_FACTORIES.get(rel, ())))
        for rel, names in sorted(actual.items())
        if set(names) - set(PINNED_LOCAL_TEST_FACTORIES.get(rel, ()))
    }
    assert not new_or_grown, (
        f"New local test factory helper(s) duplicating tests/support/: {new_or_grown}. "
        "Reuse tests/support/structures.py (host_structure) and tests/support/jobs.py (make_job)."
    )
    stale = {
        rel: sorted(set(pinned) - set(actual.get(rel, ())))
        for rel, pinned in sorted(PINNED_LOCAL_TEST_FACTORIES.items())
        if set(pinned) - set(actual.get(rel, ()))
    }
    assert not stale, (
        f"Local test factory helper(s) removed: {stale}. Shrink PINNED_LOCAL_TEST_FACTORIES "
        "so the ratchet keeps its bite."
    )


_SLOW_OR_TIMEOUT_DECORATOR_RE = re.compile(
    r"^(?P<indent>[ \t]*)@\s*(?:\w+\.)?mark\.(?:slow|timeout)\b"
)
_CLASS_DEF_RE = re.compile(r"^(?P<indent>[ \t]*)class[ \t]+(?P<name>Test\w*)\b")
_TEST_FN_DEF_RE = re.compile(r"^(?P<indent>[ \t]*)(?:async[ \t]+)?def[ \t]+(?P<name>test_\w+)\s*\(")


def _marked_slow_or_timeout_nodeids_from_stripped(stripped: str, rel_posix: str) -> set[str]:
    """Scan stripped Python source for ``@pytest.mark.slow`` / ``@pytest.mark.timeout`` targets."""

    found: set[str] = set()
    current_class: str | None = None
    pending_mark_indent: int | None = None
    for line in stripped.splitlines():
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" \t"))
        if indent == 0 and not line.startswith("@"):
            current_class = None
        if _SLOW_OR_TIMEOUT_DECORATOR_RE.match(line):
            pending_mark_indent = indent
            continue
        if line.lstrip(" \t").startswith("@"):
            continue
        cls_match = _CLASS_DEF_RE.match(line)
        if cls_match and indent == 0:
            current_class = cls_match.group("name")
            if pending_mark_indent == 0:
                found.add(f"{rel_posix}::{current_class}")
            pending_mark_indent = None
            continue
        fn_match = _TEST_FN_DEF_RE.match(line)
        if fn_match:
            if pending_mark_indent == indent:
                if indent == 0:
                    found.add(f"{rel_posix}::{fn_match.group('name')}")
                elif current_class is not None:
                    found.add(f"{rel_posix}::{current_class}::{fn_match.group('name')}")
            pending_mark_indent = None
            continue
        if pending_mark_indent is not None and indent <= pending_mark_indent:
            # Decorator argument continuation lines are indented deeper or close with ')'.
            if not line.lstrip(" \t").startswith((")", "]", "}")):
                pending_mark_indent = None
    return found


def _marked_slow_or_timeout_nodeids_from_source(source: str, rel_posix: str) -> set[str]:
    """Scan Python source for ``@pytest.mark.slow`` / ``@pytest.mark.timeout`` targets."""

    return _marked_slow_or_timeout_nodeids_from_stripped(
        _strip_strings_and_comments(source), rel_posix
    )


def test_slow_marker_scanner_finds_function_and_class_marks() -> None:
    sample = (
        "@pytest.mark.slow\n"
        "def test_top(): pass\n"
        "class TestGroup:\n"
        "    @pytest.mark.timeout(0)\n"
        "    def test_in_class(self): pass\n"
        "@pytest.mark.slow\n"
        "class TestWholeSlow:\n"
        "    def test_member(self): pass\n"
        'text = "@pytest.mark.slow\\ndef test_fake(): pass"\n'
    )
    assert _marked_slow_or_timeout_nodeids_from_source(sample, "tests/sample.py") == {
        "tests/sample.py::test_top",
        "tests/sample.py::TestGroup::test_in_class",
        "tests/sample.py::TestWholeSlow",
    }


def test_slow_and_timeout_marked_tests_are_pinned_with_reasons() -> None:
    """Every ``@pytest.mark.slow`` / ``@pytest.mark.timeout`` test is documented in ``PINNED_SLOW_TESTS``."""

    empty_reasons = sorted(k for k, v in PINNED_SLOW_TESTS.items() if not v or not v.strip())
    assert not empty_reasons, f"PINNED_SLOW_TESTS entries require a reason: {empty_reasons}"
    empty_scope_reasons = sorted(k for k, v in PINNED_SLOW_SCOPES.items() if not v or not v.strip())
    assert not empty_scope_reasons, (
        f"PINNED_SLOW_SCOPES entries require a reason: {empty_scope_reasons}"
    )

    marked: set[str] = set()
    for path in _all_test_files():
        rel = path.relative_to(PROJECT_ROOT).as_posix()
        if rel == "tests/test_agent_harness.py":
            continue
        text = _read_text(path)
        if "mark.slow" not in text and "mark.timeout" not in text:
            continue
        marked.update(_marked_slow_or_timeout_nodeids_from_stripped(_read_stripped(path), rel))

    unpinned = sorted(marked - set(PINNED_SLOW_TESTS))
    assert not unpinned, (
        f"Unpinned @pytest.mark.slow / @pytest.mark.timeout test(s): {unpinned}. "
        "Speed them up or document a reason in PINNED_SLOW_TESTS (scripts/check_test_durations.py)."
    )
    stale = sorted(set(PINNED_SLOW_TESTS) - marked)
    assert not stale, (
        f"PINNED_SLOW_TESTS lists test(s) no longer marked @pytest.mark.slow / timeout: {stale}. "
        "Remove them from PINNED_SLOW_TESTS so the ratchet keeps its bite."
    )


def _has_time_sleep_call(tree: ast.Module) -> bool:
    imported_sleep: set[str] = set()
    time_aliases: set[str] = {"time"}
    for stmt in _iter_statements(tree):
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                if alias.name == "time":
                    time_aliases.add(alias.asname or alias.name)
        elif isinstance(stmt, ast.ImportFrom) and stmt.module == "time":
            for alias in stmt.names:
                if alias.name == "sleep":
                    imported_sleep.add(alias.asname or alias.name)
    for call in _fast_calls(tree):
        if (
            isinstance(call.func, ast.Attribute)
            and call.func.attr == "sleep"
            and isinstance(call.func.value, ast.Name)
            and call.func.value.id in time_aliases
        ):
            return True
        if isinstance(call.func, ast.Name) and call.func.id in imported_sleep:
            return True
    return False


_TIME_SLEEP_CALL_RE = re.compile(r"\btime\s*\.\s*sleep\s*\(")
_TIME_IDENT_RE = re.compile(r"\btime\b")


def _source_calls_time_sleep(
    source: str, *, stripped: str | None = None, path: Path | None = None
) -> bool:
    """Return whether ``source`` invokes ``time.sleep`` directly or via an import alias."""

    if "sleep" not in source:
        return False
    cleaned = _strip_strings_and_comments(source) if stripped is None else stripped
    if "sleep" not in cleaned:
        return False
    if _TIME_SLEEP_CALL_RE.search(cleaned):
        return True
    if _TIME_IDENT_RE.search(cleaned):
        tree = _parse_file(path) if path is not None else _parse(source)
        return _has_time_sleep_call(tree)
    return False


def test_time_sleep_scanner_flags_direct_and_imported_sleep_and_ignores_strings() -> None:
    assert _source_calls_time_sleep("import time\ntime.sleep(0.01)\n") is True
    assert _source_calls_time_sleep("from time import sleep as snooze\nsnooze(0.1)\n") is True
    assert _source_calls_time_sleep("import time as clock\nclock.sleep(0.1)\n") is True
    assert _source_calls_time_sleep("import os, time as clock\nclock.sleep(0.1)\n") is True
    assert _source_calls_time_sleep('script = "import time; time.sleep(10)"\n') is False
    assert _source_calls_time_sleep("from time import sleep as snooze\n# snooze(0.1)\n") is False


def test_tests_do_not_add_new_time_sleep_calls() -> None:
    """Forbid new ``time.sleep(`` calls under ``tests/`` outside ``PINNED_TEST_SLEEP_FILES``."""

    actual: set[str] = set()
    for path in _all_test_files():
        rel = path.relative_to(PROJECT_ROOT).as_posix()
        if rel == "tests/test_agent_harness.py":
            continue
        text = _read_text(path)
        if "sleep" not in text:
            continue
        if _source_calls_time_sleep(text, stripped=_read_stripped(path), path=path):
            actual.add(rel)

    new_files = sorted(actual - PINNED_TEST_SLEEP_FILES)
    assert not new_files, (
        f"New time.sleep() call(s) in tests/: {new_files}. Synchronise deterministically with "
        "events or tests/support/qt.py:pump_until instead of wall-clock sleeps."
    )
    stale = sorted(PINNED_TEST_SLEEP_FILES - actual)
    assert not stale, (
        f"time.sleep() removed from {stale}. Shrink PINNED_TEST_SLEEP_FILES so the ratchet "
        "keeps its bite."
    )


def test_harness_module_has_no_runtime_qt_or_scientific_imports() -> None:
    """``tests/test_agent_harness.py`` stays AST/filesystem-only without Qt/scientific/mufinder imports."""

    forbidden_roots = frozenset({"PySide6", "numpy", "scipy", "ase", "mufinder"})
    tree = _parse_file(Path(__file__).resolve())
    offenders: list[str] = []
    for node in _iter_statements(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root in forbidden_roots:
                    offenders.append(f"line {node.lineno}: import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".", 1)[0]
            if root in forbidden_roots:
                offenders.append(f"line {node.lineno}: from {node.module} import ...")
    assert not offenders, (
        "tests/test_agent_harness.py must not import Qt, scientific or mufinder modules at runtime:\n"
        + "\n".join(offenders)
    )
