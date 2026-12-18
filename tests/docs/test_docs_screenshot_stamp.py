"""A test may reuse only a complete render with the same inputs and images."""

from pathlib import Path

import pytest

from scripts.docs_screenshots.stamp import (
    STAMP_NAME,
    can_reuse_render,
    publish_render,
    render_inputs,
)


@pytest.fixture
def render_dirs(tmp_path: Path) -> tuple[Path, Path]:
    staged, output = tmp_path / "staged", tmp_path / "output"
    staged.mkdir()
    output.mkdir()
    return staged, output


@pytest.mark.parametrize("change", ["input", "removed", "image", "missing", "registry", "stamp"])
def test_reuse_needs_matching_inputs_and_outputs(tmp_path, render_dirs, change):
    staged, output = render_dirs
    source = tmp_path / "src" / "mufinder" / "page.py"
    source.parent.mkdir(parents=True)
    source.write_text("original")
    names = ["page.webp"]
    (staged / "page.webp").write_bytes(b"new")
    (output / "other.webp").write_bytes(b"unrelated")
    assert not can_reuse_render(tmp_path, output, names)

    publish_render(render_inputs(tmp_path), staged, output, names)

    assert can_reuse_render(tmp_path, output, names)
    assert (output / "other.webp").read_bytes() == b"unrelated"
    if change == "input":
        source.write_text("modified")
    elif change == "removed":
        source.unlink()
    elif change == "image":
        (output / "page.webp").write_bytes(b"bad")
    elif change == "missing":
        (output / "page.webp").unlink()
    elif change == "registry":
        names.append("other.webp")
    else:
        (output / STAMP_NAME).write_bytes(b"")
    assert not can_reuse_render(tmp_path, output, names)


@pytest.mark.parametrize("actual", [[], ["page.webp", "extra.webp"]])
def test_a_mismatched_render_cannot_replace_a_good_one(tmp_path, render_dirs, actual):
    staged, output = render_dirs
    (output / "page.webp").write_bytes(b"old")
    for name in actual:
        (staged / name).write_bytes(b"new")

    with pytest.raises(RuntimeError, match="Unexpected screenshot output"):
        publish_render(render_inputs(tmp_path), staged, output, ["page.webp"])

    assert not (output / STAMP_NAME).exists()
    assert (output / "page.webp").read_bytes() == b"old"
