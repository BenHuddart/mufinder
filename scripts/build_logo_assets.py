"""Render the approved MuFinder SVGs for Qt and the desktop installers."""

from io import BytesIO
from pathlib import Path
import struct

from PIL import Image
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QImage, QPainter
from PySide6.QtSvg import QSvgRenderer

ROOT = Path(__file__).resolve().parents[1]
ICON_SIZES = (16, 20, 24, 32, 40, 48, 64, 96, 128, 256)


def render_logo(size: int, *, macos: bool = False) -> Image.Image:
    """Choose the drawing at the destination size before antialiasing."""
    suffix = "_tiny" if size < 32 else "_small" if size < 64 else ""
    source = ROOT / "branding" / f"mufinder_logo{suffix}.svg"
    svg = QSvgRenderer(str(source))
    if not svg.isValid():
        raise ValueError(f"Cannot load logo from {source}")
    side = max(1024, size)
    image = QImage(side, side, QImage.Format.Format_RGBA8888)
    image.fill(Qt.GlobalColor.transparent)
    with QPainter(image) as painter:
        bounds = QRectF(0, 0, side, side)
        if macos:
            tile = QSvgRenderer(str(ROOT / "branding" / "macos_tile.svg"))
            if not tile.isValid():
                raise ValueError("Cannot load macOS icon background")
            tile.render(painter, bounds)
            inset = side * 0.14
            bounds.adjust(inset, inset, -inset, -inset)
        svg.render(painter, bounds)
    frame = Image.frombytes("RGBA", (side, side), bytes(image.constBits()))
    return frame.resize((size, size), Image.Resampling.LANCZOS)


def _icns_chunk(tag: bytes, payload: bytes) -> bytes:
    return struct.pack(">4sI", tag, len(payload) + 8) + payload


def _mac_icon() -> bytes:
    # PNG-backed ICNS entries. Pillow's default ICNS writer omits the 16 px
    # and 32 px standard-resolution entries. Include both and their @2x peers.
    tags = {
        16: (b"icp4",),
        32: (b"icp5", b"ic11"),
        64: (b"icp6", b"ic12"),
        128: (b"ic07",),
        256: (b"ic08", b"ic13"),
        512: (b"ic09", b"ic14"),
        1024: (b"ic10",),
    }
    chunks = []
    for size, types in tags.items():
        stream = BytesIO()
        render_logo(size, macos=True).save(stream, format="PNG")
        chunks.extend(_icns_chunk(tag, stream.getvalue()) for tag in types)
    return _icns_chunk(b"icns", b"".join(chunks))


def build_assets(output: Path) -> None:
    (output / "mufinder_logo.icns").write_bytes(_mac_icon())
    master = render_logo(1024)
    master.save(output / "mufinder_logo.png")
    master.save(
        output / "mufinder_logo.ico",
        sizes=[(size, size) for size in ICON_SIZES],
        append_images=[render_logo(size) for size in ICON_SIZES],
    )


if __name__ == "__main__":
    build_assets(ROOT / "src" / "mufinder" / "assets")
