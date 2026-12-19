"""The documentation screenshots that ``scripts/render_docs_screenshots.py`` renders.

The screenshots are not committed, so the only check that a page can build is
that the renderer still writes every image the pages reference. The renderer
runs in subprocesses: importing ``docs_screenshots.render`` configures Qt, VTK
and the settings directories before importing them, which must not leak into
the test session. Batch the --list queries in one isolated process per worker.
Reuse a complete matching local documentation render or render each example
from scratch. Both paths check every registered image with Qt.
"""

from __future__ import annotations

from pathlib import Path
import json
import os
import re
import subprocess
import sys

import pytest
import yaml

from scripts.docs_screenshots.stamp import can_reuse_render


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DOCS_ROOT = PROJECT_ROOT / "docs"
SCRIPT = PROJECT_ROOT / "scripts" / "render_docs_screenshots.py"
EXAMPLES_ROOT = PROJECT_ROOT / "scripts" / "docs_screenshots" / "examples"
DURATIONS = PROJECT_ROOT / "scripts" / "docs_screenshots" / "durations.json"
CI_WORKFLOW = PROJECT_ROOT / ".github" / "workflows" / "ci.yml"
IMAGE_SUFFIX = ".webp"

# Listing imports Qt and the application but opens no window.
LIST_TIMEOUT_S = 60
# Building an example's projects, the largest of which drives a MainWindow
# through every results workflow, then one window per scene.
PROJECT_BUILD_TIMEOUT_S = 60
SCENE_TIMEOUT_S = 30

_SCREENSHOT_REFERENCE = re.compile(r"_generated/screenshots/([\w.-]+)" + re.escape(IMAGE_SUFFIX))


def _referenced_screenshots() -> set[str]:
    return {
        name
        for path in DOCS_ROOT.rglob("*.rst")
        if "_build" not in path.relative_to(DOCS_ROOT).parts
        for name in _SCREENSHOT_REFERENCE.findall(path.read_text(encoding="utf-8"))
    }


def _examples() -> list[str]:
    return sorted(path.stem for path in EXAMPLES_ROOT.glob("*.py") if path.stem != "__init__")


@pytest.fixture(scope="module")
def listings() -> dict[str, list[str]]:
    count = _ci_screenshot_shards()
    queries = {
        "all": [],
        **{example: ["--example", example] for example in _examples()},
        **{str(i): ["--shard", f"{i}/{count}"] for i in range(1, count + 1)},
    }
    completed = subprocess.run(
        [sys.executable, "-m", "tests.support.screenshot_lists"],
        input=json.dumps(queries),
        capture_output=True,
        text=True,
        timeout=LIST_TIMEOUT_S,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    return json.loads(completed.stdout)


@pytest.mark.slow
def test_the_pages_reference_exactly_the_screenshots_the_registry_renders(listings) -> None:
    referenced = _referenced_screenshots()
    rendered = set(listings["all"])

    assert referenced, "no page references a generated screenshot"
    assert referenced <= rendered, (
        f"the pages reference screenshots the registry does not render: {sorted(referenced - rendered)}"
    )
    assert rendered <= referenced, (
        f"the registry renders screenshots no page uses: {sorted(rendered - referenced)}"
    )


def test_every_example_module_is_registered(listings) -> None:
    per_example = [name for example in _examples() for name in listings[example]]

    assert sorted(per_example) == sorted(listings["all"]), (
        "an example module is missing from the registry"
    )


def test_the_recorded_durations_cover_exactly_the_registry(listings) -> None:
    recorded = json.loads(DURATIONS.read_text(encoding="utf-8"))

    assert list(recorded) == listings["all"], (
        "durations.json is out of step with the registry; record the new screenshots with "
        "python scripts/render_docs_screenshots.py --store-durations NAME ..."
    )


def _ci_screenshot_shards() -> int:
    """The ``docs-screenshots`` matrix size, checked against the ``SHARDS`` its render step passes."""

    job = yaml.safe_load(CI_WORKFLOW.read_text(encoding="utf-8"))["jobs"]["docs-screenshots"]
    shards = job["strategy"]["matrix"]["shard"]
    assert shards == list(range(1, len(shards) + 1)), (
        "the docs-screenshots matrix must number its shards 1..N"
    )
    render = next(
        step["run"] for step in job["steps"] if "screenshots-shard" in step.get("run", "")
    )
    assert f"SHARDS={len(shards)}" in render, (
        "the render step's SHARDS differs from the matrix size"
    )
    return len(shards)


def test_the_ci_shards_render_every_screenshot_exactly_once(listings) -> None:
    count = _ci_screenshot_shards()
    shards = [listings[str(shard)] for shard in range(1, count + 1)]

    assert all(shards), "a CI shard renders no screenshot"
    assert sorted(name for shard in shards for name in shard) == sorted(listings["all"])


def test_a_shard_out_of_range_is_refused() -> None:
    completed = subprocess.run(
        [sys.executable, str(SCRIPT), "--list", "--shard", "5/4"],
        capture_output=True,
        text=True,
        timeout=LIST_TIMEOUT_S,
        check=False,
    )

    assert completed.returncode == 2
    assert "--shard: shard 5 is not between 1 and 4" in completed.stderr


@pytest.fixture(scope="module")
def local_render(listings) -> Path | None:
    output = DOCS_ROOT / "_generated" / "screenshots"
    filenames = [f"{name}{IMAGE_SUFFIX}" for name in listings["all"]]
    return output if can_reuse_render(PROJECT_ROOT, output, filenames) else None


@pytest.mark.gui
@pytest.mark.screenshots
@pytest.mark.timeout(0)  # The subprocess timeout below scales with the scene count.
@pytest.mark.parametrize("example", _examples())
def test_the_renderer_renders_every_scene_of_an_example(
    example: str, tmp_path: Path, listings, local_render
) -> None:
    from PySide6.QtGui import QImage

    names = listings[example]
    if local_render is None:
        _render_example(example, names, tmp_path)
    for name in names:
        image = QImage(str((local_render or tmp_path) / f"{name}{IMAGE_SUFFIX}"))
        assert not image.isNull(), name
        assert min(image.width(), image.height()) >= 64, name


def _render_example(example: str, names: list[str], tmp_path: Path) -> None:
    timeout = PROJECT_BUILD_TIMEOUT_S + SCENE_TIMEOUT_S * len(names)
    cmd = [sys.executable, str(SCRIPT), "--output", str(tmp_path), "--example", example]
    if os.environ.get("PYTEST_XDIST_WORKER"):
        cmd.extend(["--jobs", "1"])

    completed = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert sorted(path.name for path in tmp_path.iterdir()) == sorted(
        f"{name}{IMAGE_SUFFIX}" for name in names
    )
