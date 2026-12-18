"""Repository harness checks for agent-legible development."""

from __future__ import annotations

import ast
import math
import re
import subprocess
from collections.abc import Mapping, Sequence
from functools import cache
from pathlib import Path

import pytest

from tests.support.ui_text import title_case_words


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
PINNED_MAIN_WINDOW_LINES = 2745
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


# Coverage-companion test files that exist today. Coverage gaps are closed by
# behaviour tests in the module's own test file (AGENTS.md, Tests), so this
# list may only shrink as the files are merged into their siblings.
PINNED_COVERAGE_TEST_FILES = frozenset({})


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
def _parse(source: str) -> ast.Module:
    """Share read-only trees between checks, keyed by the exact source text."""
    return ast.parse(source)


def _parse_file(path: Path) -> ast.Module:
    try:
        return _parse(path.read_text(encoding="utf-8"))
    except SyntaxError as error:
        error.filename = str(path)
        raise


def teardown_module() -> None:
    """Release the trees before this worker moves on to other tests."""
    _parse.cache_clear()


def _python_files(package: str) -> list[Path]:
    return sorted((SOURCE_ROOT / package).rglob("*.py"))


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

    source = MAIN_WINDOW_PATH.read_text(encoding="utf-8")
    return {
        name
        for name in _class_method_names(source, "MainWindow")
        if name.startswith("_on_submit_") or name.startswith("_materialize_")
    }


def _imports_figure_canvas(path: Path) -> bool:
    tree = _parse_file(path)
    return any(
        isinstance(node, ast.ImportFrom)
        and (node.module or "").startswith("matplotlib.backends.backend_qt")
        and any(alias.name == "FigureCanvasQTAgg" for alias in node.names)
        for node in ast.walk(tree)
    )


def _mufinder_import_layers(path: Path) -> set[str]:
    tree = _parse_file(path)
    layers: set[str] = set()
    for node in ast.walk(tree):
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
        for path in _python_files(package):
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
        for path in SOURCE_ROOT.rglob("*.py")
        if "defers_job_creation" in path.read_text(encoding="utf-8")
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

    source = MAIN_WINDOW_PATH.read_text(encoding="utf-8")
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
        if "subplots_adjust(" in path.read_text(encoding="utf-8")
    )
    assert not offenders, (
        f"subplots_adjust() margins found in {offenders}. Build the figure with "
        "mufinder.app.plot_canvas.create_plot_canvas instead."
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
    for path in sorted(SOURCE_ROOT.rglob("*.py")):
        module = path.relative_to(SOURCE_ROOT).as_posix()
        if module in THEME_STYLING_HOMES:
            continue
        text = path.read_text(encoding="utf-8")
        literals = set(HEX_COLOUR_LITERAL.findall(text))
        allowed = PINNED_HEX_COLOUR_LITERALS.get(module, (frozenset(), ""))[0]
        if literals - allowed:
            hex_offenders[module] = literals - allowed
        if literals:
            hex_seen[module] = literals
        if TRANSPARENT_STYLESHEET.search(text):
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
LITERAL_STYLE_CALLS = ("setContentsMargins", "setSpacing", "setPixelSize")

#: How many calls outside ``theme.py`` still pass each one a literal size. Zero is
#: "none" and not a step on a scale, so a call whose literals are all zero is not
#: counted. Pages move to the scales when they are next rebuilt: lower the count then.
PINNED_LITERAL_STYLE_CALLS: dict[str, int] = {
    "setContentsMargins": 43,
    "setSpacing": 75,
    "setPixelSize": 4,
}


def _literal_style_calls() -> dict[str, int]:
    counts = dict.fromkeys(LITERAL_STYLE_CALLS, 0)
    for path in sorted(SOURCE_ROOT.rglob("*.py")):
        if path.relative_to(SOURCE_ROOT).as_posix() == "app/theme.py":
            continue
        tree = _parse_file(path)
        for node in ast.walk(tree):
            if not (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in counts
            ):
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
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1)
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
        if path != home
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1)
        if ".setDetailedText(" in line
    )
    assert not offenders, (
        f"Message box details set directly at {offenders}. Use "
        "workflow_table_utils.set_message_box_details."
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
    for node in ast.walk(tree):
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
    tree = _parse_file(path)
    modules: set[str] = set()
    for node in ast.walk(tree):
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


def test_coverage_companion_test_files_do_not_grow() -> None:
    """Pin the ``*_coverage.py`` test files; the set may only shrink."""

    actual = {
        str(path.relative_to(PROJECT_ROOT))
        for path in (PROJECT_ROOT / "tests").rglob("*_coverage.py")
    }
    new_files = sorted(actual - PINNED_COVERAGE_TEST_FILES)
    assert not new_files, (
        f"New coverage-companion test file(s) {new_files}. Close coverage gaps with "
        "behaviour tests in the module's own test file instead."
    )
    merged_files = sorted(PINNED_COVERAGE_TEST_FILES - actual)
    assert not merged_files, f"{merged_files} no longer exist. Shrink PINNED_COVERAGE_TEST_FILES."


def _physical_constant_references() -> list[tuple[float, str]]:
    """Each physical constant MuFinder uses, with the home name to import instead."""

    from scipy.constants import angstrom, c, e, epsilon_0, h, hbar, k, mu_0, physical_constants

    def codata(name: str) -> float:
        return physical_constants[name][0]

    muon_gamma = abs(2.0 * codata("muon mag. mom.") / hbar)
    cm_inv_to_ev = h * c * 100.0 / e
    return [
        (h, "PLANCK_CONSTANT_J_S"),
        (hbar, "HBAR_J_S"),
        (c, "LIGHT_SPEED_M_S"),
        (e, "ELEMENTARY_CHARGE_C"),
        (k, "BOLTZMANN_J_K"),
        (k / e, "BOLTZMANN_J_K / ELEMENTARY_CHARGE_C"),
        (mu_0, "MU0_T_M_PER_A"),
        (epsilon_0, "VACUUM_PERMITTIVITY_F_PER_M"),
        (codata("Bohr magneton"), "BOHR_MAGNETON_J_PER_T"),
        (codata("nuclear magneton"), "NUCLEAR_MAGNETON_J_PER_T"),
        (codata("atomic mass constant"), "ATOMIC_MASS_KG"),
        (codata("Bohr radius"), "BOHR_RADIUS_ANGSTROM * METRES_PER_ANGSTROM"),
        (codata("Bohr radius") / angstrom, "BOHR_RADIUS_ANGSTROM"),
        (angstrom / codata("Bohr radius"), "1 / BOHR_RADIUS_ANGSTROM"),
        (codata("Hartree energy in eV"), "HARTREE_EV"),
        (codata("muon mass in u"), "MUON_MASS_AMU"),
        (codata("muon mass"), "MUON_MASS_KG"),
        (muon_gamma, "MUON_GAMMA_RAD_S_T"),
        (muon_gamma / (2.0 * math.pi) / 1e6, "MUON_GAMMA_OVER_2PI_MHZ_T"),
        (cm_inv_to_ev, "PLANCK_CONSTANT_J_S * LIGHT_SPEED_M_S * 100 / ELEMENTARY_CHARGE_C"),
        (1.0 / cm_inv_to_ev, "ELEMENTARY_CHARGE_C / (PLANCK_CONSTANT_J_S * LIGHT_SPEED_M_S * 100)"),
    ]


def _is_power_of_ten(value: float) -> bool:
    exponent = math.log10(abs(value))
    return math.isclose(exponent, round(exponent), abs_tol=1e-12)


def _typed_out_constants(path: Path, references: list[tuple[float, str]]) -> list[str]:
    tree = _parse_file(path)
    found: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Constant) or type(node.value) not in (int, float):
            continue
        value = float(node.value)
        # Powers of ten (1e-7, 1e-10) double as tolerances and SI prefixes.
        if value == 0.0 or _is_power_of_ten(value):
            continue
        for reference, home_name in references:
            if math.isclose(value, reference, rel_tol=CONSTANT_LITERAL_RTOL):
                found.append(f"line {node.lineno}: {node.value!r} is {home_name}")
                break
    return found


def _constant_scan_files() -> list[Path]:
    """The application source and the scripts that build its documentation data."""

    return sorted(SOURCE_ROOT.rglob("*.py")) + sorted((PROJECT_ROOT / "scripts").rglob("*.py"))


def test_physical_constants_are_not_typed_out_outside_their_home() -> None:
    """No module but ``mufinder.domain.constants`` types out a physical constant."""

    references = _physical_constant_references()
    violations: list[str] = []
    for path in _constant_scan_files():
        if path == CONSTANTS_HOME or path in CONSTANT_LITERAL_ALLOWLIST:
            continue
        rel_path = path.relative_to(PROJECT_ROOT)
        violations.extend(
            f"{rel_path} {finding}" for finding in _typed_out_constants(path, references)
        )
    assert not violations, (
        "Physical constants typed out outside mufinder.domain.constants. Import the "
        "named constant from mufinder.domain.constants (or build the expression from "
        "its constants) instead:\n" + "\n".join(violations)
    )


def _constant_source_imports(path: Path) -> list[str]:
    tree = _parse_file(path)
    found: list[str] = []
    for node in ast.walk(tree):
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
        if path != CONSTANTS_HOME and path not in CONSTANT_LITERAL_ALLOWLIST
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


def _ui_text_violations(source: str) -> list[tuple[int, str]]:
    """Return ``(line, problem)`` for each string literal that breaks the UI style.

    Every string literal counts except docstrings and einsum subscripts, so a
    message built in ``services`` or ``science`` and shown by the app is held to
    the same rules as a label in ``app``. An f-string is read whole, with each
    replacement field standing in as a word, so ``f"{noun}(s)"`` is caught.
    """

    tree = _parse(source)
    skipped: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            first = node.body[0] if node.body else None
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                skipped.add(id(first.value))
        elif isinstance(node, ast.JoinedStr):
            skipped.update(id(value) for value in node.values)
    texts: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.JoinedStr):
            texts.append(
                (
                    node.lineno,
                    "".join(
                        value.value if isinstance(value, ast.Constant) else "x"
                        for value in node.values
                    ),
                )
            )
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and id(node) not in skipped
        ):
            texts.append((node.lineno, node.value))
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


def test_ui_text_follows_the_style_page() -> None:
    """No ``(s)``, ``...``, ``->``, ``Ang``, ``dE`` or ``<=`` in any string MuFinder can show.

    The rules are ``docs/ui_text.rst``'s; ``PINNED_UI_TEXT_EXCEPTIONS`` holds the
    file text and CASTEP names that match them.
    """

    found: dict[tuple[str, str], list[int]] = {}
    for path in sorted(SOURCE_ROOT.rglob("*.py")):
        relative = path.relative_to(PROJECT_ROOT).as_posix()
        for line, problem in _ui_text_violations(path.read_text(encoding="utf-8")):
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


#: Qt calls that put text on screen, for the raw-unit check below.
UNIT_TEXT_SINKS = frozenset(
    {"QLabel", "QTableWidgetItem", "QTreeWidgetItem", "setText", "setToolTip", "addItem"}
)


def _names_a_spec(node: ast.expr) -> bool:
    """Whether ``node`` is ``spec``, ``x_spec``, ``self.spec`` or ``self._spec``."""

    name = node.id if isinstance(node, ast.Name) else getattr(node, "attr", None)
    return isinstance(name, str) and (name.lstrip("_") == "spec" or name.endswith("_spec"))


def _raw_keyword_units(source: str) -> list[int]:
    """Lines where a keyword spec's CASTEP unit token reaches the screen as written.

    ``spec.unit`` (or ``<name>_spec.unit``) inside an f-string field, or passed
    straight to a Qt text call, is the token CASTEP writes (``1/ang``); the app
    shows it through ``unit_display_text`` (``Å⁻¹``).
    """

    lines: list[int] = []
    for node in ast.walk(_parse(source)):
        candidates: list[ast.expr] = []
        if isinstance(node, ast.FormattedValue):
            candidates = [node.value]
        elif isinstance(node, ast.Call):
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
            if name in UNIT_TEXT_SINKS:
                candidates = list(node.args)
        lines.extend(
            candidate.lineno
            for candidate in candidates
            if isinstance(candidate, ast.Attribute)
            and candidate.attr == "unit"
            and _names_a_spec(candidate.value)
        )
    return lines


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
        for path in sorted((SOURCE_ROOT / "app").rglob("*.py"))
        for line in _raw_keyword_units(path.read_text(encoding="utf-8"))
    ]
    assert not violations, (
        "A keyword's unit token is shown as CASTEP writes it; pass it through "
        "mufinder.castep_io.gui_metadata.unit_display_text:\n" + "\n".join(violations)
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


def _dialog_title_sinks(trees: Sequence[ast.Module]) -> dict[str, int]:
    """Name -> title argument index of every app function that shows its ``title``.

    Starts from ``setWindowTitle`` and the Qt dialogs' own calls, and adds each
    function (a class, for its ``__init__``) that passes its ``title`` parameter
    on to a known sink, until no more are found. A title a method stores on
    ``self`` counts as passed on wherever its class passes that attribute to a
    sink. Methods are counted without ``self``.
    """

    # (name, title index, the body that passes it on, what stands for the title there)
    functions: list[tuple[str, int, ast.AST, set[str]]] = []
    for tree in trees:
        for owner in ast.walk(tree):
            if not isinstance(owner, ast.ClassDef | ast.Module):
                continue
            for node in owner.body:
                if not isinstance(node, ast.FunctionDef):
                    continue
                index = _title_parameter(node)
                if index is None:
                    continue
                if isinstance(owner, ast.Module):
                    functions.append((node.name, index, node, set()))
                    continue
                name = owner.name if node.name == "__init__" else node.name
                functions.append((name, index, node, set()))
                attributes = _title_attributes(node)
                if attributes:
                    functions.append((name, index, owner, attributes))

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
        for name, index, body, attributes in functions:
            if name in sinks:
                continue
            if any(
                isinstance(call, ast.Call) and passes_title(_title_node(call, sinks), attributes)
                for call in ast.walk(body)
            ):
                sinks[name] = index
                found = True
    return sinks


def _dialog_titles(sources: Sequence[tuple[str, str]]) -> list[tuple[str, str]]:
    """``(where, title)`` for every literal dialog title in ``(name, source)`` modules."""

    trees = [(where, _parse(source)) for where, source in sources]
    sinks = _dialog_title_sinks([tree for _where, tree in trees])
    titles: list[tuple[str, str]] = []
    for where, tree in trees:
        for call in ast.walk(tree):
            argument = _title_node(call, sinks) if isinstance(call, ast.Call) else None
            for title in _literal_title(argument) if argument is not None else ():
                titles.append((f"{where}:{call.lineno}", title))
    return titles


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

    paths = sorted((SOURCE_ROOT / "app").rglob("*.py"))
    titles = _dialog_titles(
        [(path.relative_to(SOURCE_ROOT).as_posix(), path.read_text("utf-8")) for path in paths]
    )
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


def _scoped_constant_bindings(
    trees: Sequence[tuple[str, ast.Module]],
) -> tuple[
    dict[str, dict[str, list[str]]],
    dict[str, dict[str, str]],
    dict[str, dict[str, list[str]]],
]:
    """Collect module-scoped constants, imported module aliases and per-class attributes.

    Only top-level module statements contribute to ``module_constants`` and
    ``module_aliases`` so function-local imports never leak to sibling functions.
    ``from ... import`` bindings (including relative imports and re-exports) are
    resolved to a fixed point.
    """

    dotted_to_where: dict[str, str] = {}
    module_constants: dict[str, dict[str, list[str]]] = {}
    module_aliases: dict[str, dict[str, str]] = {}
    class_attributes: dict[str, dict[str, list[str]]] = {}

    for where, tree in trees:
        dotted_to_where[_module_dotted_name(where)] = where
        module_constants[where] = _assigned_string_literals(tree.body)
        module_aliases[where] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                cls_slot = class_attributes.setdefault(node.name, {})
                for attr, vals in _assigned_string_literals(node.body).items():
                    attr_slot = cls_slot.setdefault(attr, [])
                    for text in vals:
                        if text not in attr_slot:
                            attr_slot.append(text)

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
            vals = module_constants[target_where].get(orig_name)
            if not vals:
                continue
            slot = module_constants[where].setdefault(local_name, [])
            for text in vals:
                if text not in slot:
                    slot.append(text)
                    changed = True

    return module_constants, module_aliases, class_attributes


def _ordered_class_bases(trees: Sequence[tuple[str, ast.Module]]) -> dict[str, list[str]]:
    """Map each class name to its declared base class names in declaration order."""

    bases_by_name: dict[str, list[str]] = {}
    for _where, tree in trees:
        for node in ast.walk(tree):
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
        if isinstance(target, ast.Name):
            names.add(target.id)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for elt in target.elts:
                _collect_target(elt)
        elif isinstance(target, ast.Starred):
            _collect_target(target.value)

    def _walk_scope(node: ast.AST) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(child.name)
                continue
            if isinstance(child, ast.Lambda):
                continue
            if isinstance(child, ast.Assign):
                for target in child.targets:
                    _collect_target(target)
            elif isinstance(child, ast.AnnAssign):
                _collect_target(child.target)
            elif isinstance(child, (ast.For, ast.AsyncFor)):
                _collect_target(child.target)
            elif isinstance(child, (ast.With, ast.AsyncWith)):
                for item in child.items:
                    if item.optional_vars is not None:
                        _collect_target(item.optional_vars)
            elif isinstance(child, ast.ExceptHandler) and child.name:
                names.add(child.name)
            elif isinstance(child, ast.NamedExpr):
                _collect_target(child.target)
            elif isinstance(child, (ast.Import, ast.ImportFrom)):
                for alias in child.names:
                    names.add(alias.asname or alias.name.split(".")[0])
            _walk_scope(child)

    for stmt in function.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(stmt.name)
            continue
        _walk_scope(stmt)
        if isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                _collect_target(target)
        elif isinstance(stmt, ast.AnnAssign):
            _collect_target(stmt.target)
        elif isinstance(stmt, (ast.For, ast.AsyncFor)):
            _collect_target(stmt.target)
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            for item in stmt.items:
                if item.optional_vars is not None:
                    _collect_target(item.optional_vars)
        elif isinstance(stmt, (ast.Import, ast.ImportFrom)):
            for alias in stmt.names:
                names.add(alias.asname or alias.name.split(".")[0])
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


def _ui_control_labels(sources: Sequence[tuple[str, str]]) -> list[tuple[str, str, str]]:
    """``(where, kind, label)`` for every menu entry, button and tab label in ``sources``."""

    trees = [(where, _parse(source)) for where, source in sources]
    definitions = [entry for _where, tree in trees for entry in _class_definitions(tree)]
    bases_by_name = _ordered_class_bases(trees)
    button_classes = frozenset(_subclasses(definitions, {"QPushButton", "QToolButton"}))
    menu_classes = frozenset(_subclasses(definitions, {"QMenu"}))
    action_classes = frozenset(_subclasses(definitions, {"QAction"}))
    module_constants, module_aliases, class_attributes = _scoped_constant_bindings(trees)
    labels: list[tuple[str, str, str]] = []

    class _Visitor(ast.NodeVisitor):
        def __init__(self, where: str) -> None:
            self._where = where
            self._classes: list[ast.ClassDef] = []
            self._locals: list[frozenset[str]] = [frozenset()]

        @property
        def _enclosing(self) -> ast.ClassDef | None:
            return self._classes[-1] if self._classes else None

        @property
        def _current_locals(self) -> frozenset[str]:
            return self._locals[-1]

        def _resolve(self, node: ast.AST | None) -> list[str]:
            return _resolve_control_strings(
                node,
                where=self._where,
                module_constants=module_constants,
                module_aliases=module_aliases,
                class_attributes=class_attributes,
                definitions=definitions,
                bases_by_name=bases_by_name,
                enclosing_class=self._enclosing,
                local_names=self._current_locals,
            )

        def _record(self, lineno: int, kind: str, node: ast.AST | None) -> None:
            for text in self._resolve(node):
                if text:
                    labels.append((f"{self._where}:{lineno}", kind, text))

        def _first_string_arg(
            self, call: ast.Call, indices: Sequence[int], keyword: str = "text"
        ) -> list[str]:
            for index in indices:
                arg = _positional_arg(call, index)
                if arg is not None:
                    found = self._resolve(arg)
                    if found:
                        return found
            kw_node = next((kw.value for kw in call.keywords if kw.arg == keyword), None)
            return self._resolve(kw_node)

        def visit_ClassDef(self, node: ast.ClassDef) -> None:
            for outer in (*node.decorator_list, *node.bases, *node.keywords):
                self.visit(outer)
            self._classes.append(node)
            self._locals.append(frozenset())
            for stmt in node.body:
                self.visit(stmt)
            self._locals.pop()
            self._classes.pop()

        def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
            for outer in (*node.decorator_list, node.args, node.returns):
                if outer is not None:
                    self.visit(outer)
            self._locals.append(self._current_locals | _function_local_names(node))
            for stmt in node.body:
                self.visit(stmt)
            self._locals.pop()

        visit_AsyncFunctionDef = visit_FunctionDef

        def visit_Call(self, node: ast.Call) -> None:
            name = _called_name(node)
            line = node.lineno
            # Menus and menu sub-classes.
            if name == "addMenu" or name in menu_classes:
                for text in self._first_string_arg(node, (0, 1), keyword="title"):
                    labels.append((f"{self._where}:{line}", "menu", text))
            elif (
                name == "setTitle"
                and isinstance(node.func, ast.Attribute)
                and _is_menu_receiver(node.func.value, self._enclosing, menu_classes)
                and node.args
            ):
                self._record(line, "menu", node.args[0])
            elif (
                name == "__init__"
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Call)
                and _called_name(node.func.value) == "super"
                and self._enclosing is not None
            ):
                enclosing_name = self._enclosing.name
                if enclosing_name in menu_classes:
                    for text in self._first_string_arg(node, (0,), keyword="title"):
                        labels.append((f"{self._where}:{line}", "menu", text))
                elif enclosing_name in action_classes:
                    for text in self._first_string_arg(node, (0, 1)):
                        labels.append((f"{self._where}:{line}", "menu action", text))
                elif enclosing_name in button_classes:
                    for text in self._first_string_arg(node, (0, 1)):
                        labels.append((f"{self._where}:{line}", "button", text))
            # Menu actions.
            elif name == "addAction" or name in action_classes:
                for text in self._first_string_arg(node, (0, 1)):
                    labels.append((f"{self._where}:{line}", "menu action", text))
            elif name == "RowMenuAction":
                for text in self._first_string_arg(node, (0,)):
                    labels.append((f"{self._where}:{line}", "menu action", text))
            # Buttons and their subclasses.
            elif name in button_classes:
                for text in self._first_string_arg(node, (0, 1)):
                    labels.append((f"{self._where}:{line}", "button", text))
            elif name == "addButton":
                for text in self._first_string_arg(node, (0,)):
                    labels.append((f"{self._where}:{line}", "button", text))
            elif (
                name == "setText"
                and isinstance(node.func, ast.Attribute)
                and _is_control_set_text_receiver(node.func.value)
                and node.args
            ):
                self._record(line, "button", node.args[0])
            # Tabs.
            elif name in ("addTab", "insertTab"):
                # addTab(widget, label) / addTab(widget, icon, label) / QTabBar.addTab(label);
                # insertTab(index, widget, label) / insertTab(index, widget, icon, label) /
                # QTabBar.insertTab(index, label).
                indices = (2, 1, 0) if name == "addTab" else (3, 2, 1)
                for text in self._first_string_arg(node, indices, keyword="label"):
                    labels.append((f"{self._where}:{line}", "tab", text))
            elif name in ("setTabText", "_add_lazy_tab", "add_table"):
                kw = "title" if name == "_add_lazy_tab" else "label"
                for text in self._first_string_arg(node, (1,), keyword=kw):
                    labels.append((f"{self._where}:{line}", "tab", text))
            # Confirmation buttons (accounting for bound context/deps receivers).
            elif name == "confirm_destructive":
                bound = _is_bound_receiver_call(node)
                accept_idx, reject_idx = (3, 4) if bound else (4, 5)
                self._record(line, "button", _positional_arg(node, accept_idx))
                self._record(line, "button", _positional_arg(node, reject_idx))
            elif name == "confirm_choice":
                choices_idx = 2 if _is_bound_receiver_call(node) else 3
                choices_node = _positional_arg(node, choices_idx) or next(
                    (kw.value for kw in node.keywords if kw.arg == "choices"), None
                )
                if isinstance(choices_node, (ast.List, ast.Tuple)):
                    for item in choices_node.elts:
                        if isinstance(item, (ast.List, ast.Tuple)) and len(item.elts) >= 2:
                            self._record(line, "button", item.elts[1])
            # Button-label keywords on shared helpers (e.g. _OverviewCard, KeywordCatalogGuard).
            for kw in node.keywords:
                if kw.arg in UI_BUTTON_LABEL_KEYWORDS:
                    self._record(line, "button", kw.value)
            self.generic_visit(node)

    for where, tree in trees:
        _Visitor(where).visit(tree)
    return labels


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


def test_menus_buttons_and_tabs_are_in_sentence_case() -> None:
    """Menu entries, buttons and tabs follow sentence case (``docs/ui_text.rst``)."""

    paths = sorted((SOURCE_ROOT / "app").rglob("*.py"))
    labels = _ui_control_labels(
        [(path.relative_to(SOURCE_ROOT).as_posix(), path.read_text("utf-8")) for path in paths]
    )
    breaking: dict[tuple[str, str], list[str]] = {}
    for where, kind, text in labels:
        if title_case_words(text, controls=True):
            breaking.setdefault((kind, text), []).append(where)

    assert not breaking, (
        "Menu, button or tab labels in title case; write them in sentence case "
        "(docs/ui_text.rst): "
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
        for path in sorted((SOURCE_ROOT / "app").rglob("*.py"))
        if path.name != "theme.py" and pattern.search(path.read_text(encoding="utf-8"))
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
        for path in sorted(SOURCE_ROOT.rglob("*.py"))
        if path not in homes and pattern.search(path.read_text(encoding="utf-8"))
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
        for node in ast.walk(tree)
        if isinstance(node, ast.ClassDef)
    ]


class _WiringUses(ast.NodeVisitor):
    """Each use in one module, as ``<scope>: <use>``, ``<scope>`` the enclosing class and function.

    A use is a name in ``SELF_WIRING_NAMES``, ``<Menu>(`` for a menu built or subclassed
    from one of ``menu_classes`` (``QMenu`` and its subclasses), ``<control>.<setter>`` for
    a run button's state set, and ``<Class>(`` for a table built or subclassed from one of
    ``table_classes`` (kept apart in ``tables``).
    """

    def __init__(self, table_classes: frozenset[str], menu_classes: frozenset[str]) -> None:
        self._table_classes = table_classes
        self._menu_classes = menu_classes
        self._scope: list[str] = []
        self.uses: set[str] = set()
        self.tables: set[str] = set()
        self.names: set[str] = set()

    def _add(self, found: set[str], use: str) -> None:
        found.add(f"{'.'.join(self._scope) or '<module>'}: {use}")

    def _note(self, name: str | None) -> None:
        if name is None:
            return
        self.names.add(name)
        if name in SELF_WIRING_NAMES:
            self._add(self.uses, name)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._scope.append(node.name)
        bases = {_simple_name(base) for base in node.bases}
        for base in sorted(name for name in bases & self._menu_classes if name):
            self._add(self.uses, f"{base}(")
        for base in sorted(name for name in bases & self._table_classes if name):
            self._add(self.tables, f"{base}(")
        self.generic_visit(node)
        self._scope.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self._scope.append(node.name)
        self._note(node.name)
        self.generic_visit(node)
        self._scope.pop()

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Name(self, node: ast.Name) -> None:
        self._note(node.id)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self._note(node.attr)
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        callee = _simple_name(node.func)
        if callee in self._menu_classes:
            self._add(self.uses, f"{callee}(")
        elif isinstance(node.func, ast.Attribute) and _simple_name(node.func.value) == "QMenu":
            self._add(self.uses, "QMenu(")
        if callee in self._table_classes:
            self._add(self.tables, f"{callee}(")
        if isinstance(node.func, ast.Attribute) and node.func.attr in RUN_BUTTON_SETTERS:
            receiver = _simple_name(node.func.value)
            if receiver and _is_run_button(receiver):
                self._add(self.uses, f"{receiver}.{node.func.attr}")
        self.generic_visit(node)


def _job_table_wiring_findings(
    trees: dict[str, ast.AST],
    exceptions: dict[str, tuple[frozenset[str], str]],
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """``(offenders, stale)``: uses outside the home not excused, and excuses not used.

    A table built from a table class counts only in a module that wires a job table:
    one that names a ``JOB_TABLE_ENTRY_POINTS`` helper, or defines a class derived from
    such a helper or from a class defined in such a module (a page that inherits its
    wiring). Classes are matched by their bare names across ``mufinder.app``.
    """

    definitions = {module: _class_definitions(tree) for module, tree in trees.items()}
    every_definition = [entry for entries in definitions.values() for entry in entries]
    table_classes = frozenset(_subclasses(every_definition, set(TABLE_CLASSES)))
    menu_classes = frozenset(_subclasses(every_definition, {"QMenu"}))
    found: dict[str, _WiringUses] = {}
    for module, tree in trees.items():
        found[module] = _WiringUses(table_classes, menu_classes)
        found[module].visit(tree)
    entry_modules = {
        module
        for module, uses in found.items()
        if module != JOB_TABLE_WIRING_HOME and uses.names & JOB_TABLE_ENTRY_POINTS
    }
    wiring_classes = _subclasses(
        every_definition,
        {name for module in entry_modules for name, _bases in definitions[module]}
        | JOB_TABLE_ENTRY_POINTS,
    )
    offenders: dict[str, list[str]] = {}
    seen: dict[str, set[str]] = {}
    for module, uses in found.items():
        if module == JOB_TABLE_WIRING_HOME:
            continue
        wires_a_job_table = module in entry_modules or any(
            name in wiring_classes for name, _bases in definitions[module]
        )
        seen[module] = uses.uses | uses.tables if wires_a_job_table else uses.uses
        allowed = exceptions.get(module, (frozenset(), ""))[0]
        if seen[module] - allowed:
            offenders[module] = sorted(seen[module] - allowed)
    stale = {
        module: sorted(allowed - seen.get(module, set()))
        for module, (allowed, _reason) in exceptions.items()
        if allowed - seen.get(module, set())
    }
    return offenders, stale


def _app_module_trees() -> dict[str, ast.AST]:
    return {
        path.relative_to(SOURCE_ROOT).as_posix(): _parse_file(path)
        for path in sorted((SOURCE_ROOT / "app").rglob("*.py"))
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

    def __init__(self) -> None:
        self._scope: list[str] = []
        self._aliases: list[dict[str, str]] = [{name: name for name in ROW_REMOVAL_NAMES}]
        self.uses: set[str] = set()

    def _add(self, use: str) -> None:
        self.uses.add(f"{'.'.join(self._scope) or '<module>'}: {use}")

    def _visit_body(self, name: str, body: list[ast.stmt]) -> None:
        self._scope.append(name)
        self._aliases.append({})
        for statement in body:
            self.visit(statement)
        self._aliases.pop()
        self._scope.pop()

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        for outer in (*node.decorator_list, *node.bases, *node.keywords):
            self.visit(outer)
        self._visit_body(node.name, node.body)

    def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        for outer in (*node.decorator_list, node.args, node.returns):
            if outer is not None:
                self.visit(outer)
        self._visit_body(node.name, node.body)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        for alias in node.names:
            if alias.asname and alias.name in ROW_REMOVAL_NAMES:
                self._aliases[-1][alias.asname] = alias.name

    def visit_Name(self, node: ast.Name) -> None:
        if not isinstance(node.ctx, ast.Load):
            return
        for frame in reversed(self._aliases):
            if node.id in frame:
                self._add(frame[node.id])
                return

    def visit_keyword(self, node: ast.keyword) -> None:
        if node.arg in ROW_REMOVAL_NAMES:
            self._add(node.arg)
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        receiver = _simple_name(node.value)
        if isinstance(node.ctx, ast.Store):
            if _is_project_jobs(node):
                self._add("jobs =")
        elif isinstance(node.ctx, ast.Del):
            if _is_project_jobs(node):
                self._add("del jobs")
        elif node.attr in ROW_REMOVAL_NAMES:
            self._add(node.attr)
        elif (
            node.attr == "execute"
            and receiver
            and ROW_REMOVAL_CLEANUP_WORD in receiver.lower().replace("_", "")
        ):
            self._add(f"{receiver}.execute")
        elif node.attr in ROW_REMOVAL_JOB_DELETIONS and _is_project_jobs(node.value):
            self._add(f"jobs.{node.attr}")
        self.generic_visit(node)

    def visit_Delete(self, node: ast.Delete) -> None:
        targets = list(node.targets)
        while targets:
            target = targets.pop()
            if isinstance(target, (ast.Tuple, ast.List)):
                targets.extend(target.elts)
            elif isinstance(target, ast.Subscript) and _is_project_jobs(target.value):
                self._add("del jobs[")
        self.generic_visit(node)


def _row_removal_findings(
    trees: dict[str, ast.AST],
    allowed: dict[str, tuple[frozenset[str], str]],
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """``(offenders, stale)``: uses not allowed, and allowances not used."""

    seen: dict[str, set[str]] = {}
    for module, tree in trees.items():
        visitor = _RowRemovalUses()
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
    trees = {
        path.relative_to(SOURCE_ROOT).as_posix(): _parse_file(path)
        for path in sorted(SOURCE_ROOT.rglob("*.py"))
    }
    offenders, stale = _row_removal_findings(trees, {**ROW_REMOVAL_HOMES, **ROW_REMOVAL_EXCEPTIONS})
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

    offenders, stale = _row_removal_findings(trees, allowed)

    assert offenders == {
        "app/self_removing_page.py": [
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
    assert stale == {}

    # An allowance that is no longer needed is reported.
    _offenders, stale = _row_removal_findings(
        trees, {**allowed, "app/questions.py": (frozenset({"<module>: jobs.pop"}), "")}
    )
    assert stale == {"app/questions.py": ["<module>: jobs.pop"]}


def test_workflow_stage_registry_covers_every_stage() -> None:
    """Every ``WorkflowStage`` has a ``StageSpec`` and consistent ``CalcTypeSpec`` entries."""

    from mufinder.castep_io.gui_metadata import WORKFLOW_TASK_MAP
    from mufinder.domain.enums import WorkflowStage
    from mufinder.domain.workflows import CALC_TYPE_SPECS, STAGE_SPECS, stage_spec

    missing = set(WorkflowStage) - set(STAGE_SPECS)
    extra = set(STAGE_SPECS) - set(WorkflowStage)
    assert not missing, (
        f"WorkflowStage members missing from domain.workflows.STAGE_SPECS: {missing}"
    )
    assert not extra, f"Unexpected keys in domain.workflows.STAGE_SPECS: {extra}"

    for stage, spec in STAGE_SPECS.items():
        assert spec.stage == stage
        assert spec.reports_geometry_progress == (
            WORKFLOW_TASK_MAP.get(stage.value) == "GEOMETRYOPTIMIZATION"
        ), (
            f"STAGE_SPECS[{stage!r}].reports_geometry_progress drifted from "
            f"WORKFLOW_TASK_MAP[{stage.value!r}]={WORKFLOW_TASK_MAP.get(stage.value)!r}."
        )
        for calc_type in spec.job_calc_types:
            assert calc_type in CALC_TYPE_SPECS, (
                f"{stage!r} lists job_calc_type {calc_type!r} missing from CALC_TYPE_SPECS."
            )
            assert CALC_TYPE_SPECS[calc_type].workflow_stage == stage

    for calc_type, calc_spec in CALC_TYPE_SPECS.items():
        assert calc_spec.calc_type == calc_type
        assert calc_type in stage_spec(calc_spec.workflow_stage).job_calc_types, (
            f"CALC_TYPE_SPECS[{calc_type!r}] is not listed in "
            f"STAGE_SPECS[{calc_spec.workflow_stage!r}].job_calc_types."
        )


@pytest.mark.gui
def test_workflow_controller_calc_types_are_registered_in_domain_workflows() -> None:
    """Every ``calc_type`` declared on a ``WorkflowJobController`` subclass is registered."""

    import importlib

    from mufinder.app.workflow_controllers.base import WorkflowJobController
    from mufinder.domain.workflows import CALC_TYPE_SPECS, stage_spec

    controllers_dir = SOURCE_ROOT / "app" / "workflow_controllers"
    for path in sorted(controllers_dir.glob("*.py")):
        if path.stem != "__init__":
            importlib.import_module(f"mufinder.app.workflow_controllers.{path.stem}")

    def _all_subclasses(cls: type) -> list[type]:
        found: list[type] = []
        for sub in cls.__subclasses__():
            found.append(sub)
            found.extend(_all_subclasses(sub))
        return found

    subclasses = [
        controller_cls
        for controller_cls in _all_subclasses(WorkflowJobController)
        if controller_cls.__module__.startswith("mufinder.app.")
    ]
    checked = 0
    for controller_cls in subclasses:
        stage = getattr(controller_cls, "stage", None)
        calc_types = getattr(controller_cls, "calc_types", frozenset())
        planned = getattr(controller_cls, "planned_calc_type", "")
        job_calc_type = getattr(controller_cls, "job_calc_type", "")
        definition_calc_type = getattr(controller_cls, "definition_calc_type", None)

        has_declarations = bool(
            calc_types
            or (isinstance(planned, str) and planned)
            or (isinstance(job_calc_type, str) and job_calc_type)
            or definition_calc_type
        )
        if not has_declarations:
            continue

        checked += 1
        assert stage is not None, f"{controller_cls.__name__} declares calc_types without a stage."
        spec = stage_spec(stage)

        for calc_type in calc_types:
            assert calc_type in CALC_TYPE_SPECS, (
                f"{controller_cls.__name__}.calc_types contains unregistered {calc_type!r}."
            )
            assert CALC_TYPE_SPECS[calc_type].workflow_stage == stage
            assert calc_type in spec.job_calc_types

        if isinstance(planned, str) and planned:
            assert planned in CALC_TYPE_SPECS, (
                f"{controller_cls.__name__}.planned_calc_type {planned!r} is unregistered."
            )
            assert CALC_TYPE_SPECS[planned].workflow_stage == stage

        if isinstance(job_calc_type, str) and job_calc_type:
            assert job_calc_type in CALC_TYPE_SPECS, (
                f"{controller_cls.__name__}.job_calc_type {job_calc_type!r} is unregistered."
            )
            assert CALC_TYPE_SPECS[job_calc_type].workflow_stage == stage

        if definition_calc_type is not None:
            assert definition_calc_type in spec.all_definition_calc_types, (
                f"{controller_cls.__name__}.definition_calc_type {definition_calc_type!r} "
                f"is not registered for {stage!r}."
            )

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

    from mufinder.domain.workflows import CALC_TYPE_SPECS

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

    registered_calc_types = frozenset(CALC_TYPE_SPECS)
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

    violations = _jobs_controller_calc_type_violations(
        JOBS_CONTROLLER_PATH.read_text(encoding="utf-8")
    )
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
) -> dict[str, list[str]]:
    """Extract statically known keys written to ``ui_state`` in ``tree``.

    Tracks subscript assignments (``ui_state[k] = ...``), ``ui_state.setdefault(k, ...)``,
    and ``ui_state.update({...})`` / ``ui_state.update(k=...)``. Pure removals
    (``ui_state.pop(k, ...)`` and ``del ui_state[k]``) are intentionally excluded so
    cleanup of retired keys is distinguished from writing them.
    """

    written: dict[str, list[str]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Subscript) and _is_ui_state_expr(target.value):
                    for key in _resolve_ui_state_key(
                        target.slice, module_constants, imported_constants, class_attr_values
                    ):
                        written.setdefault(key, []).append(f"{rel_posix}:{node.lineno}")
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and _is_ui_state_expr(node.func.value)
        ):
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

    parsed: dict[Path, ast.Module] = {}
    all_constants: dict[str, dict[str, str]] = {}
    imported_by_path: dict[Path, dict[str, str]] = {}
    for path in sorted(SOURCE_ROOT.rglob("*.py")):
        tree = _parse_file(path)
        parsed[path] = tree
        rel = path.relative_to(SOURCE_ROOT).with_suffix("")
        dotted = "mufinder." + ".".join(rel.parts)
        all_constants[dotted] = _module_string_constants(tree)

    class_attr_values: dict[str, set[str]] = {}
    for path, tree in parsed.items():
        rel_posix = path.relative_to(SOURCE_ROOT).as_posix()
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
        if rel_posix == "persistence/migrations.py":
            continue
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
    for path, tree in parsed.items():
        rel_posix = path.relative_to(SOURCE_ROOT).as_posix()
        if rel_posix == "persistence/migrations.py":
            continue
        rel = path.relative_to(SOURCE_ROOT).with_suffix("")
        dotted = "mufinder." + ".".join(rel.parts)
        for key, locs in _extract_ui_state_writes_from_tree(
            tree,
            rel_posix,
            all_constants[dotted],
            imported_by_path[path],
            class_attr_values,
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


def test_ui_state_keys_stay_within_allowed_set() -> None:
    """Every written ``ui_state`` key is pinned in ``ALLOWED_UI_STATE_KEYS`` and disjoint from retired keys."""

    from mufinder.persistence.migrations import RETIRED_UI_STATE_KEYS

    overlap = sorted(ALLOWED_UI_STATE_KEYS & RETIRED_UI_STATE_KEYS)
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
