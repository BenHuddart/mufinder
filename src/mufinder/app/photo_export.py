"""Exports a Photo mode figure: which format and resolution, and writing the file.

PNG and TIFF are images of the whole page. PDF and SVG hold the structure and the axes as
images at the resolution chosen, and everything else as vectors, with text as text.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

from PIL import Image
from PySide6.QtCore import QBuffer, QIODevice, QMarginsF, QRectF, QSaveFile, QSize, QSizeF, Qt
from PySide6.QtGui import QColor, QImage, QPageSize, QPainter, QPdfWriter
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QProgressDialog,
    QVBoxLayout,
    QWidget,
)

from mufinder.app.export_dialogs import (
    PDF_FORMAT,
    PNG_FORMAT,
    SVG_FORMAT,
    TIFF_FORMAT,
    ExportFormat,
    ask_save_path,
    report_export_saved,
    write_export,
)
from mufinder.app.photo_canvas import PhotoCanvas
from mufinder.app.photo_notes import MM_PER_INCH
from mufinder.app.theme import PAPER_COLOURS, SPACING, page_margins, style_hint_text

FIGURE_FORMATS = (PDF_FORMAT, SVG_FORMAT, PNG_FORMAT, TIFF_FORMAT)
_VECTOR = (PDF_FORMAT, SVG_FORMAT)
_RESOLUTIONS_DPI = (300, 600, 1200)
#: The largest image drawn, in pixels: 200 million take 800 MB of memory.
MOST_PIXELS = 200_000_000
#: The units of an SVG page, in each mm.
_SVG_UNITS = 100
#: What an export tells of its progress: images done, and how many there are.
Progress = Callable[[int, int], None]


class ExportCancelled(Exception):
    """The user cancelled an export while it was drawn. Nothing was written."""


@dataclass(frozen=True, slots=True)
class FigureExport:
    """How a figure is exported."""

    fmt: ExportFormat = PDF_FORMAT
    dpi: int = 600
    white: bool = False


def image_size(page_mm: tuple[float, float], dpi: float) -> tuple[int, int]:
    """The pixels of a page at a resolution."""

    width, height = (max(round(side * dpi / MM_PER_INCH), 1) for side in page_mm)
    return width, height


def write_figure(
    canvas: PhotoCanvas, path: Path, export: FigureExport, progress: Progress | None = None
) -> None:
    """Draw the page of ``canvas`` and save it. ``progress`` may raise to give up before that."""

    width, height = image_size(canvas.page_mm(), export.dpi)
    if width * height > MOST_PIXELS:
        raise ValueError(
            f"at {export.dpi} dpi it is {width:,} × {height:,} pixels, which is more than fit "
            "in memory. Choose a lower resolution or a smaller page"
        )
    paper = QColor(PAPER_COLOURS.paper) if export.white else None
    # Drawn first, so that nothing is written if this is cancelled or fails.
    if export.fmt in _VECTOR:
        image = canvas.structure_image(export.dpi / MM_PER_INCH, progress)
    else:
        image = canvas.figure_image(export.dpi, paper=paper, progress=progress)
    # Made in memory first: Qt's writers do not tell of a disk that fills up part of the way.
    made = QBuffer()
    made.open(QIODevice.OpenModeFlag.ReadWrite)
    if export.fmt in _VECTOR:
        written = _write_vectors(canvas, made, path.stem, export, image, paper)
    elif export.fmt is TIFF_FORMAT:
        written = made.write(_tiff(image, export.dpi)) > 0
    else:
        written = image.save(made, "PNG")
    if not written:
        raise OSError("the figure could not be made")
    # An earlier file is replaced only once all of the new one is on the disk.
    file = QSaveFile(str(path))
    if not file.open(QIODevice.OpenModeFlag.WriteOnly):
        raise OSError(file.errorString())
    whole = file.write(made.data()) == made.size() and file.flush()
    if not whole:
        file.cancelWriting()
        file.commit()
        raise OSError("not all of the file could be written. The disk may be full")
    if not file.commit():
        raise OSError(file.errorString())


def _write_vectors(
    canvas: PhotoCanvas,
    file: QIODevice,
    title: str,
    export: FigureExport,
    structure: QImage,
    paper: QColor | None,
) -> bool:
    """Write a PDF or SVG into ``file``. Whether it could be painted."""

    if export.fmt is PDF_FORMAT:
        device, per_mm = _pdf(file, title, canvas.page_mm()), _PDF_DPI / MM_PER_INCH
    else:
        device, per_mm = _svg(file, title, canvas.page_mm()), 1.0
    painter = QPainter()
    if not painter.begin(device):
        return False
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
    painter.setRenderHint(QPainter.RenderHint.LosslessImageRendering)
    painter.scale(per_mm, per_mm)
    page = QRectF(0.0, 0.0, *canvas.page_mm())
    if paper is not None:
        painter.fillRect(page, paper)
    painter.drawImage(page, structure)
    canvas.paint_over_structure(painter, export.dpi / MM_PER_INCH)
    return painter.end()


def _tiff(image: QImage, dpi: int) -> bytes:
    """``image`` as a TIFF file.

    Qt's own writer needs a system library that some Linux computers do not have.
    """

    pixels = image.convertToFormat(QImage.Format.Format_RGBA8888)
    size = (pixels.width(), pixels.height())
    picture = Image.frombuffer(
        "RGBA", size, pixels.constBits(), "raw", "RGBA", pixels.bytesPerLine(), 1
    )
    file = BytesIO()
    # Its compression loses nothing, and every reader knows it.
    picture.save(file, "TIFF", compression="tiff_lzw", dpi=(dpi, dpi))
    return file.getvalue()


_PDF_DPI = 1200


def _pdf(file: QIODevice, title: str, page_mm: tuple[float, float]) -> QPdfWriter:
    writer = QPdfWriter(file)
    writer.setCreator("MuFinder")
    writer.setTitle(title)
    writer.setResolution(_PDF_DPI)
    writer.setPageSize(
        QPageSize(
            QSizeF(*page_mm),
            QPageSize.Unit.Millimeter,
            "Figure",
            QPageSize.SizeMatchPolicy.ExactMatch,
        )
    )
    writer.setPageMargins(QMarginsF())
    return writer


def _svg(file: QIODevice, title: str, page_mm: tuple[float, float]):
    from PySide6.QtSvg import QSvgGenerator

    generator = QSvgGenerator()
    generator.setOutputDevice(file)
    generator.setTitle(title)
    generator.setDescription("Made with MuFinder")
    generator.setResolution(round(_SVG_UNITS * MM_PER_INCH))
    width, height = page_mm
    generator.setSize(QSize(round(width * _SVG_UNITS), round(height * _SVG_UNITS)))
    generator.setViewBox(QRectF(0.0, 0.0, width, height))
    return generator


class PhotoExportDialog(QDialog):
    """Asks how to export the page of a figure."""

    def __init__(
        self, page_mm: tuple[float, float], last: FigureExport, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Export figure")
        self._page_mm = page_mm
        self.format = QComboBox()
        self.format.setAccessibleName("Format")
        for fmt in FIGURE_FORMATS:
            self.format.addItem(f"{fmt.name} ({fmt.suffix})", fmt)
        self.format.setCurrentIndex(FIGURE_FORMATS.index(last.fmt))
        self.resolution = QComboBox()
        self.resolution.setAccessibleName("Resolution")
        for dpi in _RESOLUTIONS_DPI:
            self.resolution.addItem(f"{dpi} dpi", dpi)
        self.resolution.setCurrentIndex(_RESOLUTIONS_DPI.index(last.dpi))
        self.white = QCheckBox("White background")
        self.white.setToolTip("Fill the page with white, for a journal that takes no transparency.")
        self.white.setChecked(last.white)
        self._about = QLabel()
        self._about.setWordWrap(True)
        style_hint_text(self._about)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        self.export = buttons.addButton("Export…", QDialogButtonBox.ButtonRole.AcceptRole)
        self.export.setDefault(True)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        form = QFormLayout()
        form.setHorizontalSpacing(SPACING.md)
        form.setVerticalSpacing(SPACING.sm)
        form.addRow("Format", self.format)
        form.addRow("Resolution", self.resolution)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(page_margins())
        layout.setSpacing(SPACING.md)
        layout.addLayout(form)
        layout.addWidget(self.white)
        layout.addWidget(self._about)
        layout.addWidget(buttons)
        for box in (self.format, self.resolution):
            box.currentIndexChanged.connect(self._describe)
        self._describe()

    def choice(self) -> FigureExport:
        return FigureExport(
            self.format.currentData(), self.resolution.currentData(), self.white.isChecked()
        )

    def _describe(self, *_args: object) -> None:
        chosen = self.choice()
        width, height = image_size(self._page_mm, chosen.dpi)
        size = f"{self._page_mm[0]:g} × {self._page_mm[1]:g} mm, {width:,} × {height:,} pixels."
        too_large = width * height > MOST_PIXELS
        if too_large:
            about = f"{size} That is too large: choose a lower resolution."
        elif chosen.fmt is PDF_FORMAT:
            about = f"{size} The text and legend stay sharp at any size, with their font included."
        elif chosen.fmt is SVG_FORMAT:
            about = (
                f"{size} The text and legend stay sharp at any size and can be edited. Another "
                "computer needs the same font to show them alike."
            )
        else:
            about = size
        self._about.setText(about)
        self.export.setEnabled(not too_large)


def export_figure(
    parent: QWidget, canvas: PhotoCanvas, last: FigureExport, name: str = "figure"
) -> FigureExport:
    """Ask how and where to export the page, write it, and return the choice for next time."""

    dialog = PhotoExportDialog(canvas.page_mm(), last, parent)
    accepted = dialog.exec() == QDialog.DialogCode.Accepted
    choice = dialog.choice()
    dialog.deleteLater()
    if not accepted:
        return last
    path = ask_save_path(
        parent,
        f"Export figure as {choice.fmt.name}",
        name + choice.fmt.suffix,
        (choice.fmt,),
    )
    if path is None:
        return choice
    waiting = QProgressDialog("Drawing the figure…", "Cancel", 0, 0, parent)
    waiting.setWindowTitle("Export figure")
    waiting.setWindowModality(Qt.WindowModality.WindowModal)
    waiting.setAutoClose(False)
    waiting.setAutoReset(False)

    def progress(done: int, of: int) -> None:
        waiting.setMaximum(of)
        # From the first piece on. A figure drawn in one tells of no progress and shows none.
        waiting.show()
        waiting.setValue(done)
        # Lets Cancel be pressed; ``setValue`` may leave that until some seconds have passed.
        QApplication.processEvents()
        if waiting.wasCanceled():
            raise ExportCancelled

    try:
        written = write_export(
            parent, path, lambda target: write_figure(canvas, target, choice, progress)
        )
    except ExportCancelled:
        return choice
    finally:
        waiting.close()
        waiting.deleteLater()
    if written:
        report_export_saved(parent, path)
    return choice
