"""Exporting a Photo mode page: each format's size, background, text and failures."""

from __future__ import annotations

from dataclasses import replace
import re

from PIL import Image
import pytest
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QDialog, QFileDialog, QMessageBox, QPushButton

from mufinder.app import photo_export
from mufinder.app.export_dialogs import PDF_FORMAT, PNG_FORMAT, SVG_FORMAT, TIFF_FORMAT
from mufinder.app.photo_canvas import PhotoCanvas
from mufinder.app.photo_export import (
    FigureExport,
    PhotoExportDialog,
    export_figure,
    write_figure,
)
from mufinder.domain.photos import DrawnLabel, DrawnNotes, PhotoCamera, PhotoDrawing
from tests.support.photo_fakes import FakePhotoRenderer, photo_atom

_FE = photo_atom("Fe", (2.0, 2.0, 2.0))
_SCENE = PhotoDrawing((_FE,), (), ((4.0, 0.0, 0.0), (0.0, 4.0, 0.0), (0.0, 0.0, 4.0)))
_LABEL = DrawnLabel("Sites", (0.5, 0.5), None, 8.0, False, None, False)


@pytest.fixture
def canvas(qapp):
    canvas = PhotoCanvas(
        FakePhotoRenderer(),
        _SCENE,
        PhotoCamera((0.0, 0.0, 1.0), (0.0, 1.0, 0.0), (0.0, 0.0, 0.0), 1.0),
        (86.0, 70.0),
    )
    canvas.set_notes(DrawnNotes(labels={1: _LABEL}))
    yield canvas
    canvas.close()


@pytest.mark.parametrize("fmt", [PNG_FORMAT, TIFF_FORMAT])
@pytest.mark.parametrize("dpi", [300, 600])
def test_an_image_has_its_resolution_and_a_clear_or_white_page(canvas, tmp_path, fmt, dpi) -> None:
    path = tmp_path / f"figure{fmt.suffix}"
    write_figure(canvas, path, FigureExport(fmt, dpi))
    with Image.open(path) as image:
        assert image.size == (round(86 * dpi / 25.4), round(70 * dpi / 25.4))
        assert image.info["dpi"] == pytest.approx((dpi, dpi), abs=0.1)
        corner = (image.width - 5, 5)
        assert image.convert("RGBA").getpixel(corner)[3] == 0

    write_figure(canvas, path, FigureExport(fmt, dpi, white=True))
    with Image.open(path) as image:
        assert image.convert("RGBA").getpixel(corner) == (255, 255, 255, 255)


def test_a_tiff_has_the_colours_of_a_png(canvas, tmp_path) -> None:
    pictures = []
    for fmt in (PNG_FORMAT, TIFF_FORMAT):
        path = tmp_path / f"figure{fmt.suffix}"
        write_figure(canvas, path, FigureExport(fmt, 300))
        with Image.open(path) as image:
            pictures.append(image.convert("RGBA").tobytes())
    assert pictures[0] == pictures[1]
    assert len(set(pictures[0])) > 1


def test_an_svg_has_the_page_s_size_and_text_that_stays_text(canvas, tmp_path) -> None:
    path = tmp_path / "figure.svg"
    write_figure(canvas, path, FigureExport(SVG_FORMAT))
    svg = path.read_text(encoding="utf-8")
    assert 'width="86mm" height="70mm"' in svg
    assert 'viewBox="0 0 86 70"' in svg
    assert re.search(r">\s*Sites\s*</text>", svg)
    # The structure and the axes are the only images, and there is no paper.
    assert svg.count("<image") == 2
    assert "#ffffff" not in svg
    write_figure(canvas, path, FigureExport(SVG_FORMAT, white=True))
    assert "#ffffff" in path.read_text(encoding="utf-8")


def test_a_pdf_has_the_page_s_size_and_its_font(canvas, tmp_path) -> None:
    path = tmp_path / "figure.pdf"
    write_figure(canvas, path, FigureExport(PDF_FORMAT))
    pdf = path.read_bytes()
    assert pdf.startswith(b"%PDF")
    box = re.search(rb"/MediaBox \[0 0 ([\d.]+) ([\d.]+)\]", pdf)
    assert box is not None
    # PDF pages are whole points, of 0.35 mm.
    assert [float(side) * 25.4 / 72 for side in box.groups()] == pytest.approx([86, 70], abs=0.36)
    assert b"/FontFile" in pdf
    # A transparent structure has a mask of its own.
    assert re.search(rb"/S?Mask \d+ 0 R", pdf)


def test_a_page_too_large_for_memory_is_refused_before_it_is_drawn(canvas, tmp_path) -> None:
    canvas.set_page_mm(400.0, 400.0)
    drawn = len(canvas._renderer.scene_images)
    with pytest.raises(ValueError, match="1200 dpi.*Choose a lower resolution"):
        write_figure(canvas, tmp_path / "figure.png", FigureExport(PNG_FORMAT, 1200))
    assert len(canvas._renderer.scene_images) == drawn


def test_the_dialog_describes_the_file_and_keeps_the_last_choice(qapp) -> None:
    dialog = PhotoExportDialog((400.0, 400.0), FigureExport(TIFF_FORMAT, 1200, white=True))
    assert dialog.choice() == FigureExport(TIFF_FORMAT, 1200, white=True)
    assert "too large" in dialog._about.text()
    assert not dialog.export.isEnabled()
    dialog.resolution.setCurrentIndex(0)
    assert "4,724 × 4,724 pixels" in dialog._about.text()
    assert dialog.export.isEnabled()
    dialog.format.setCurrentIndex(dialog.format.findData(SVG_FORMAT))
    assert "edited" in dialog._about.text()
    dialog.close()


@pytest.fixture
def answers(monkeypatch, tmp_path):
    """The export dialog accepted as it opens, and a file name given."""

    said: list[tuple[str, str]] = []
    monkeypatch.setattr(
        PhotoExportDialog, "exec", lambda _self: QDialog.DialogCode.Accepted, raising=False
    )
    monkeypatch.setattr(
        QFileDialog, "getSaveFileName", lambda *_args: (str(tmp_path / "sites"), "")
    )
    for kind in ("information", "warning"):
        monkeypatch.setattr(
            QMessageBox, kind, lambda *args, kind=kind: said.append((kind, args[2]))
        )
    return said


def test_an_export_is_written_where_asked_and_says_so(canvas, answers, tmp_path) -> None:
    choice = FigureExport(PNG_FORMAT, 300)
    assert export_figure(canvas, canvas, choice) == choice
    assert (tmp_path / "sites.png").exists()
    assert answers == [("information", f"Saved to:\n{tmp_path / 'sites.png'}")]


@pytest.mark.parametrize("fmt", [PDF_FORMAT, SVG_FORMAT, PNG_FORMAT, TIFF_FORMAT])
def test_an_export_that_cannot_be_written_says_so(canvas, answers, tmp_path, fmt) -> None:
    (tmp_path / f"sites{fmt.suffix}").mkdir()
    export_figure(canvas, canvas, FigureExport(fmt, 300))
    ((kind, text),) = answers
    assert kind == "warning" and f"sites{fmt.suffix}" in text


@pytest.mark.parametrize("fmt", [PDF_FORMAT, PNG_FORMAT])
def test_a_cancelled_export_writes_and_says_nothing(
    canvas, answers, tmp_path, monkeypatch, fmt
) -> None:
    monkeypatch.setattr(photo_export.QProgressDialog, "wasCanceled", lambda _self: True)
    export_figure(canvas, canvas, FigureExport(fmt, 300))
    assert list(tmp_path.iterdir()) == []
    assert answers == []


def test_leaving_the_dialog_or_the_file_name_exports_nothing(
    canvas, answers, tmp_path, monkeypatch
) -> None:
    last = FigureExport(PNG_FORMAT, 300)
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_args: ("", ""))
    export_figure(canvas, canvas, last)
    monkeypatch.setattr(PhotoExportDialog, "exec", lambda _self: QDialog.DialogCode.Rejected)
    monkeypatch.setattr(PhotoExportDialog, "choice", lambda _self: replace(last, dpi=1200))
    assert export_figure(canvas, canvas, last) == last
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("fmt", [PDF_FORMAT, SVG_FORMAT, PNG_FORMAT, TIFF_FORMAT])
def test_a_disk_that_fills_up_is_told_of_and_keeps_the_earlier_file(
    canvas, answers, tmp_path, monkeypatch, fmt
) -> None:
    path = tmp_path / f"sites{fmt.suffix}"
    path.write_bytes(b"before")

    class _FullDisk(photo_export.QSaveFile):
        def write(self, data) -> int:
            # Qt says how much was written, and gives no error.
            return super().write(data.first(data.size() // 2))

    monkeypatch.setattr(photo_export, "QSaveFile", _FullDisk)
    export_figure(canvas, canvas, FigureExport(fmt, 300))
    ((kind, _text),) = answers
    assert kind == "warning"
    assert path.read_bytes() == b"before"
    assert list(tmp_path.iterdir()) == [path]


def test_a_figure_drawn_in_pieces_can_be_cancelled_from_the_first(
    canvas, answers, monkeypatch, tmp_path
) -> None:
    drawn = []

    def draw(_canvas, _path, _choice, progress) -> None:
        for done in range(3):
            if done == 1:
                (dialog,) = canvas.findChildren(photo_export.QProgressDialog)
                assert dialog.isVisible()
                (cancel,) = dialog.findChildren(QPushButton)
                # As a click arrives: it waits for the application to look at its events.
                QTimer.singleShot(0, cancel.click)
            progress(done, 2)
            drawn.append(done)

    monkeypatch.setattr(photo_export, "write_figure", draw)
    canvas.show()
    export_figure(canvas, canvas, FigureExport(PNG_FORMAT, 300))
    assert drawn == [0]
    assert answers == []
