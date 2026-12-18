"""The command line: ``python scripts/render_docs_screenshots.py [--example NAME] [--shard K/N] [--jobs N] [--scene-timeout S] [NAME ...]``.

With no names, no ``--example`` and no ``--shard`` every screenshot is
rendered, and the output directory's ``.stamp`` records the completed render.
``--shard K/N`` renders the K-th of N shares of the selection, the split CI's
screenshot jobs use. Several screenshots are shared out between ``--jobs``
worker processes the same way, each rendering its share as a run with names
does; one job renders them in this process. The shares come from
:func:`docs_screenshots.shards.partition`, and a worker a signal ends has its
unrendered scenes re-run once (see :mod:`docs_screenshots.workers`). Every
render process enables :mod:`faulthandler`, so a crash prints the Python
stack. Each scene, its project's build
included, must finish within ``--scene-timeout`` seconds, or the renderer
names it, dumps every thread's stack and fails (see
:mod:`docs_screenshots.watchdog`).
"""

from __future__ import annotations

import argparse
import faulthandler
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

# The render module configures Qt and VTK, so it is imported before them.
from .render import (
    DEFAULT_OUTPUT,
    IMAGE_SUFFIX,
    install_offscreen_viewers,
    isolate_settings,
    remove_scratch,
    render,
)
from .registry import EXAMPLES, SCREENSHOTS
from .shards import load_durations, parse_shard, partition, store_durations
from .stamp import publish_render, render_inputs
from .watchdog import scene_deadline
from .workers import DONE_FILE_OPTION, record_done, render_shares

from PySide6.QtWidgets import QApplication

SCRIPT = Path(__file__).resolve().parents[1] / "render_docs_screenshots.py"
DEFAULT_JOBS = min(4, os.cpu_count() or 1)
# The slowest scene takes about 15 s and a worker's first scene of a project
# also builds it; a slow CI runner takes a few times longer.
DEFAULT_SCENE_TIMEOUT_S = 300.0
# A day; a longer limit (or infinity) overflows the platform's timers.
MAX_SCENE_TIMEOUT_S = 86_400.0


def _scene_timeout(value: str) -> float:
    try:
        seconds = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number of seconds: {value!r}") from None
    if not 0 < seconds <= MAX_SCENE_TIMEOUT_S:
        raise argparse.ArgumentTypeError(
            f"must be more than 0 and at most {MAX_SCENE_TIMEOUT_S:g} seconds, not {value}"
        )
    return seconds


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render the documentation screenshots from the running application."
    )
    parser.add_argument(
        "--output", type=Path, default=DEFAULT_OUTPUT, help="directory to write the images to"
    )
    parser.add_argument("--list", action="store_true", help="print the screenshot names and exit")
    parser.add_argument(
        "--example",
        choices=sorted(EXAMPLES),
        help="render (or, with --list, list) every screenshot of one example",
    )
    parser.add_argument(
        "--shard",
        metavar="K/N",
        help="render (or, with --list, list) the K-th of N shares of equal measured duration",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=DEFAULT_JOBS,
        help=f"worker processes to share the screenshots between (default: {DEFAULT_JOBS})",
    )
    parser.add_argument(
        "--scene-timeout",
        type=_scene_timeout,
        default=DEFAULT_SCENE_TIMEOUT_S,
        metavar="SECONDS",
        help=f"fail a scene that takes longer than this (default: {DEFAULT_SCENE_TIMEOUT_S:g})",
    )
    parser.add_argument(
        "--store-durations",
        action="store_true",
        help="render in this process and record each screenshot's seconds in durations.json",
    )
    # The parent renderer gives each worker process a file to list its finished scenes in.
    parser.add_argument(DONE_FILE_OPTION, type=Path, dest="done_file", help=argparse.SUPPRESS)
    parser.add_argument(
        "names",
        nargs="*",
        metavar="NAME",
        help="screenshots to render (default: all; see --list)",
    )
    return parser


def _run(argv: list[str] | None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.example and args.names:
        parser.error("name screenshots or pass --example, not both")
    unknown = sorted(set(args.names) - set(SCREENSHOTS))
    if unknown:
        parser.error(f"unknown screenshots: {', '.join(unknown)}")
    if args.example:
        names = list(EXAMPLES[args.example].SCENES)
    else:
        names = args.names or list(SCREENSHOTS)
    if args.shard:
        try:
            shard, shards = parse_shard(args.shard)
        except ValueError as exc:
            parser.error(f"--shard: {exc}")
        names = _shares(names, shards)[shard - 1]
    if args.list:
        print("\n".join(names))
        return 0

    if args.jobs < 1:
        parser.error("--jobs must be at least 1")
    output: Path = args.output
    output.mkdir(parents=True, exist_ok=True)
    if args.example or args.names or args.shard:
        return _render_selection(names, output, args)

    # A clean directory proves that this invocation wrote exactly the registered
    # images, even when the destination still holds scenes from another branch.
    inputs = render_inputs(SCRIPT.parents[1])
    with TemporaryDirectory(dir=output) as staging:
        staged = Path(staging)
        if _render_selection(names, staged, args):
            return 1
        publish_render(inputs, staged, output, [f"{name}{IMAGE_SUFFIX}" for name in names])
    return 0


def _render_selection(names: list[str], output: Path, args: argparse.Namespace) -> int:
    jobs = 1 if args.store_durations else min(args.jobs, len(names))
    if jobs > 1:
        if not _render_in_workers(names, output, jobs, args.scene_timeout):
            return 1
    else:
        seconds = _render_here(names, output, args.scene_timeout, args.done_file)
        if args.store_durations:
            store_durations(seconds, list(SCREENSHOTS))
    return 0


def _shares(names: list[str], count: int) -> list[list[str]]:
    """``names`` in ``count`` shares, each project's scenes kept together where they fit."""

    projects = {name: id(SCREENSHOTS[name].project) for name in names}
    return partition(names, projects, load_durations(), count)


def _render_in_workers(names: list[str], output: Path, jobs: int, scene_timeout: float) -> bool:
    """Render ``names`` in ``jobs`` worker processes, one share each; ``True`` if all succeed."""

    command = [
        sys.executable,
        str(SCRIPT),
        "--jobs",
        "1",
        "--scene-timeout",
        str(scene_timeout),
        "--output",
        str(output),
    ]
    return render_shares(_shares(names, jobs), command)


def _render_here(
    names: list[str], output: Path, scene_timeout: float, done_file: Path | None = None
) -> dict[str, float]:
    """Render ``names`` in this process; the seconds each took, its project's build included.

    Each scene's name goes to ``done_file`` once its image is written.
    """

    isolate_settings()
    app = QApplication(sys.argv[:1])
    from mufinder.app.gui_garbage_collector import install_gui_garbage_collector

    # As in the application, reference cycles of Qt objects are freed on this
    # thread only, never on a worker thread the window starts.
    install_gui_garbage_collector(app)
    app.setApplicationName("MuFinder")
    app.setOrganizationName("MuFinder")
    from mufinder.app.theme import THEME_LIGHT, apply_theme

    apply_theme(app, THEME_LIGHT)
    from mufinder.app.table_keyboard import install_screen_tab_order

    # Dialogs take the Tab order they have in the application.
    install_screen_tab_order(app)
    install_offscreen_viewers()
    seconds: dict[str, float] = {}
    for name in names:
        start = time.perf_counter()
        with scene_deadline(name, scene_timeout, cleanup=remove_scratch):
            render(app, SCREENSHOTS[name], output / f"{name}{IMAGE_SUFFIX}")
        seconds[name] = time.perf_counter() - start
        record_done(done_file, name)
    return seconds


def main(argv: list[str] | None = None) -> int:
    # A crash inside Qt then prints the Python stack of every thread before
    # the process dies; worker processes run this too.
    faulthandler.enable(all_threads=True)
    try:
        return _run(argv)
    finally:
        remove_scratch()


if __name__ == "__main__":
    raise SystemExit(main())
