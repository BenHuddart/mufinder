"""Identify a complete local render without importing Qt or changing settings."""

from __future__ import annotations

import hashlib
from pathlib import Path
import sys

STAMP_NAME = ".stamp"


def render_inputs(root: Path) -> bytes:
    """Include file names so a removed input invalidates the render too."""
    digest = hashlib.sha256(sys.version.encode())
    for source in (
        "scripts/docs_screenshots",
        "src/mufinder",
        "tests/fixtures",
        "scripts/render_docs_screenshots.py",
        "uv.lock",
    ):
        path = root / source
        for item in sorted(path.rglob("*")) if path.is_dir() else [path]:
            if "__pycache__" in item.parts or item.suffix == ".pyc" or not item.is_file():
                continue
            digest.update(item.relative_to(root).as_posix().encode())
            digest.update(hashlib.sha256(item.read_bytes()).digest())
    return digest.digest()


def render_stamp(inputs: bytes, output: Path, filenames: list[str]) -> str:
    """Bind the render's inputs to the exact set of images and their contents."""
    digest = hashlib.sha256(inputs)
    for name in sorted(filenames):
        digest.update(name.encode())
        digest.update(hashlib.sha256((output / name).read_bytes()).digest())
    return digest.hexdigest()


def publish_render(inputs: bytes, staged: Path, output: Path, filenames: list[str]) -> None:
    """Check a fresh render before replacing any files. Leave unrelated files alone."""
    actual = sorted(p.name for p in staged.iterdir())
    if actual != sorted(filenames):
        raise RuntimeError(f"Unexpected screenshot output: {sorted(set(actual) ^ set(filenames))}")
    stamp = render_stamp(inputs, staged, filenames)
    for name in filenames:
        (staged / name).replace(output / name)
    (output / STAMP_NAME).write_text(stamp, encoding="ascii")


def can_reuse_render(root: Path, output: Path, filenames: list[str]) -> bool:
    """A timestamp alone (as used by CI for Sphinx) is no proof of a local render."""
    try:
        stamp = (output / STAMP_NAME).read_bytes()
        if not stamp:
            return False
        return stamp == render_stamp(render_inputs(root), output, filenames).encode()
    except OSError:
        return False
