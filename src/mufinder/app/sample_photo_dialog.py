"""Outline a plate-like sample in a photograph for its demagnetizing tensor."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import QEvent, QPointF, QRectF, QSize, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from mufinder.app.theme import (
    RADIUS,
    SPACING,
    current_palette,
    form_spacing,
    page_margins,
    scaled_to_text,
    style_hint_text,
    style_section_subtitle,
    style_section_title,
    style_slider,
    type_scale,
)
from mufinder.domain.text import grid_text, plural
from mufinder.science.demagnetization import (
    DemagnetizationError,
    DemagnetizingSample,
    PlatePhoto,
    VoxelMask,
    plate_outline_mask,
    sample_fourier_box,
)
from mufinder.science.sample_image import (
    PlateSegmentation,
    SampleImageError,
    in_plane_to_image,
    otsu_threshold,
    segment_plate_image,
)

# Photos are segmented at this size at most; the saved outline is smaller still.
PHOTO_WORKING_EDGE = 1024
PHOTO_FILE_FILTER = "Images (*.png *.jpg *.jpeg *.tif *.tiff *.bmp);;All files (*)"
_PREVIEW_SIZE = (440, 330)
#: How long a preview waits after the last edit before it redraws, in milliseconds.
PREVIEW_DEBOUNCE_MS = 150


class _RelativeLengthSpinBox(QDoubleSpinBox):
    """Spin box for relative sample lengths with a compact minimum width."""

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt API naming.
        hint = super().minimumSizeHint()
        return QSize(min(hint.width(), scaled_to_text(108)), hint.height())


def load_greyscale_image(path: str | Path, *, max_edge: int = PHOTO_WORKING_EDGE) -> np.ndarray:
    """Return an image file as a 2-D ``uint8`` grey-level array, rows top to bottom.

    Images larger than ``max_edge`` on their longer side are scaled down
    smoothly first. Raises :class:`ValueError` for a file Qt cannot read.
    """

    image = QImage(str(path))
    if image.isNull():
        raise ValueError(f"could not read an image from {path}")
    if max(image.width(), image.height()) > max_edge:
        image = image.scaled(
            max_edge,
            max_edge,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
    grey = image.convertToFormat(QImage.Format.Format_Grayscale8)
    width, height, stride = grey.width(), grey.height(), grey.bytesPerLine()
    buffer = np.frombuffer(grey.constBits(), dtype=np.uint8, count=stride * height)
    return buffer.reshape(height, stride)[:, :width].copy()


def demag_length_input(
    value: float, *, step: float = 0.25, parent: QWidget | None = None
) -> QDoubleSpinBox:
    """Return a spin box for a relative sample length; only ratios of lengths matter.

    Give the ``parent`` it is laid out in: a spin box made without one joins the
    Tab order where the layout adopts it, after the controls made with a parent.
    """

    spinbox = _RelativeLengthSpinBox(parent)
    spinbox.setRange(0.0001, 1_000_000.0)
    spinbox.setDecimals(4)
    spinbox.setSingleStep(step)
    spinbox.setValue(float(value))
    return spinbox


def narrow_outline_warning(sample: DemagnetizingSample) -> str:
    """Return a warning for a plate outline too few voxels across to trust, or an empty string."""

    error = sample.plate_narrow_outline_error()
    if error is None:
        return ""
    cells = sample.plate_cells_across()
    return (
        f"The outline is only {plural(cells, 'voxel')} across, so a factor can be off by up to "
        f"about {error:g}. A Rectangular prism is exact for a rectangular sample."
    )


def _grey_qimage(grey: np.ndarray) -> QImage:
    data = np.ascontiguousarray(grey, dtype=np.uint8)
    height, width = data.shape
    return QImage(data.data, width, height, width, QImage.Format.Format_Grayscale8).copy()


def _overlay_qimage(mask: np.ndarray, color: QColor) -> QImage:
    """Return the outline as an RGBA image: a translucent fill with an opaque edge."""

    from scipy import ndimage

    edge = mask & ~ndimage.binary_erosion(mask, border_value=0)
    edge = ndimage.binary_dilation(edge, iterations=max(1, max(mask.shape) // 300))
    rgba = np.zeros((*mask.shape, 4), dtype=np.uint8)
    rgba[..., 0], rgba[..., 1], rgba[..., 2] = color.red(), color.green(), color.blue()
    rgba[..., 3] = np.where(edge, 255, np.where(mask, 70, 0)).astype(np.uint8)
    height, width = mask.shape
    return QImage(rgba.data, width, height, 4 * width, QImage.Format.Format_RGBA8888).copy()


def _draw_axis_indicators(pixmap: QPixmap) -> None:
    """Draw subtle ``a`` (right) and ``b`` (up) axis arrows in the bottom-left corner."""

    arrow_len = float(scaled_to_text(22))
    head_len = float(scaled_to_text(6))
    head_half = float(scaled_to_text(3))
    pad = float(SPACING.sm)
    label_span = float(scaled_to_text(13))
    origin_inset = float(SPACING.xs)
    badge_w = pad + origin_inset + arrow_len + label_span + pad
    badge_h = pad + label_span + arrow_len + origin_inset + pad
    margin = float(SPACING.sm)
    if pixmap.width() < badge_w + 2.0 * margin or pixmap.height() < badge_h + 2.0 * margin:
        return

    palette = current_palette()
    badge = QRectF(margin, float(pixmap.height()) - margin - badge_h, badge_w, badge_h)
    origin = QPointF(badge.left() + pad + origin_inset, badge.bottom() - pad - origin_inset)

    painter = QPainter(pixmap)
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        bg = QColor(palette.bg_surface)
        bg.setAlpha(215)
        border = QColor(palette.border)
        border.setAlpha(190)
        painter.setBrush(bg)
        painter.setPen(QPen(border, 1.0))
        painter.drawRoundedRect(badge, float(RADIUS.control), float(RADIUS.control))

        font = QFont(painter.font())
        font.setPixelSize(type_scale().caption)
        font.setBold(True)
        painter.setFont(font)

        # Horizontal right arrow: a (width).
        a_color = QColor(palette.accent)
        a_tip = QPointF(origin.x() + arrow_len, origin.y())
        painter.setPen(
            QPen(
                a_color,
                2.0,
                Qt.PenStyle.SolidLine,
                Qt.PenCapStyle.RoundCap,
                Qt.PenJoinStyle.RoundJoin,
            )
        )
        painter.drawLine(origin, QPointF(a_tip.x() - head_len * 0.6, a_tip.y()))
        painter.setBrush(a_color)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawPolygon(
            QPolygonF(
                [
                    a_tip,
                    QPointF(a_tip.x() - head_len, a_tip.y() - head_half),
                    QPointF(a_tip.x() - head_len, a_tip.y() + head_half),
                ]
            )
        )
        painter.setPen(a_color)
        a_rect = QRectF(a_tip.x() + 3.0, origin.y() - label_span * 0.55, label_span, label_span)
        painter.drawText(a_rect, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, "a")

        # Vertical up arrow: b (height).
        b_color = QColor(palette.success)
        b_tip = QPointF(origin.x(), origin.y() - arrow_len)
        painter.setPen(
            QPen(
                b_color,
                2.0,
                Qt.PenStyle.SolidLine,
                Qt.PenCapStyle.RoundCap,
                Qt.PenJoinStyle.RoundJoin,
            )
        )
        painter.drawLine(origin, QPointF(b_tip.x(), b_tip.y() + head_len * 0.6))
        painter.setBrush(b_color)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawPolygon(
            QPolygonF(
                [
                    b_tip,
                    QPointF(b_tip.x() - head_half, b_tip.y() + head_len),
                    QPointF(b_tip.x() + head_half, b_tip.y() + head_len),
                ]
            )
        )
        painter.setPen(b_color)
        b_rect = QRectF(
            origin.x() - label_span * 0.5, b_tip.y() - label_span - 1.0, label_span, label_span
        )
        painter.drawText(b_rect, Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignBottom, "b")

        # Subtle origin dot.
        painter.setBrush(QColor(palette.text_primary))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(origin, 2.0, 2.0)
    finally:
        painter.end()


class SamplePhotoDialog(QDialog):
    """Pick a photograph, segment the sample's outline and set the plate's size.

    The outline is drawn over the photo. The threshold starts at the Otsu
    level; ``Invert`` swaps sample and background and ``Fill holes`` fills
    background enclosed by the sample. A seed whose photo is no longer on disk
    keeps its saved outline, which is shown instead and cannot be re-segmented.
    """

    def __init__(
        self, sample: DemagnetizingSample | None = None, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Plate from photo")
        seed = sample if sample is not None and sample.shape == "image_plate" else None
        photo = seed.photo if seed is not None and seed.photo is not None else PlatePhoto()
        self._grey: np.ndarray | None = None
        self._segmentation: PlateSegmentation | None = None
        # The outline as the sample stores it: fitted once when it changes, not
        # on every edit of a size field.
        self._saved_outline = None if seed is None else seed.plate_mask
        self._outline_mask: VoxelMask | None = self._saved_outline
        self._threshold: float | None = photo.threshold
        self._updating = False
        self._last_render: tuple[np.ndarray, np.ndarray | None] | None = None
        self._style_signature = self._style_signature_for_current_palette()
        # Dragging the threshold re-segments at once; the image redraws once the drag pauses.
        self._pending_render: tuple[np.ndarray, np.ndarray | None] | None = None
        self._render_timer = QTimer(self)
        self._render_timer.setSingleShot(True)
        self._render_timer.setInterval(PREVIEW_DEBOUNCE_MS)
        self._render_timer.timeout.connect(self._draw_pending_render)

        self._path = QLineEdit(self)
        self._path.setReadOnly(True)
        self._path.setPlaceholderText("No photo chosen")
        self._path.setAccessibleName("Photo path")
        self._choose_button = QPushButton("Choose…", self)
        self._choose_button.clicked.connect(self._choose_photo)

        self._threshold_slider = QSlider(Qt.Orientation.Horizontal, self)
        style_slider(self._threshold_slider)
        self._threshold_slider.setRange(0, 255)
        self._threshold_slider.setAccessibleName("Threshold")
        self._threshold_value = QLabel("", self)
        self._threshold_value.setMinimumWidth(scaled_to_text(80))
        self._auto_button = QPushButton("Auto", self)
        self._auto_button.setToolTip("Reset the threshold to the Otsu level of the photo.")
        self._auto_button.clicked.connect(self._use_auto_threshold)
        self._invert = QCheckBox("Invert", self)
        self._invert.setToolTip("Swap sample and background.")
        self._invert.setChecked(photo.invert)
        self._fill_holes = QCheckBox("Fill holes", self)
        self._fill_holes.setToolTip(
            "Count background enclosed by the sample, such as glare, as sample."
        )
        self._fill_holes.setChecked(photo.fill_holes)

        defaults = seed or DemagnetizingSample(shape="image_plate")
        self._width = demag_length_input(defaults.plate_size[0], step=0.1, parent=self)
        self._width.setAccessibleName("Width (along a)")
        self._height = demag_length_input(defaults.plate_size[1], step=0.1, parent=self)
        self._height.setAccessibleName("Height (along b)")
        self._match_button = QPushButton("Match photo", self)
        self._match_button.setToolTip(
            "Set the height from the width and the outline's aspect ratio in the photo."
        )
        self._match_button.clicked.connect(self._match_photo_aspect)
        self._thickness = demag_length_input(defaults.plate_thickness, step=0.1, parent=self)
        self._thickness.setAccessibleName("Thickness (along c)")

        self._relative_hint = QLabel("Relative lengths; only ratios affect N.", self)
        self._relative_hint.setWordWrap(True)
        style_hint_text(self._relative_hint)

        self._image = QLabel(self)
        self._image.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._image.setMinimumSize(*_PREVIEW_SIZE)
        self._image.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._image.setText("Choose a photo of the sample on a plain background.")
        style_hint_text(self._image)

        self._status = QLabel("", self)
        self._status.setWordWrap(True)
        style_hint_text(self._status)
        self._box_status = QLabel("", self)
        self._box_status.setWordWrap(True)
        style_hint_text(self._box_status)

        title = QLabel("Plate from photo", self)
        style_section_title(title)
        subtitle = QLabel(
            "Outline the sample in a photo taken along its normal, then give the size of the "
            "outline's bounding box and the plate's thickness.",
            self,
        )
        subtitle.setWordWrap(True)
        style_section_subtitle(subtitle)

        threshold_cell = QHBoxLayout()
        threshold_cell.setContentsMargins(0, 0, 0, 0)
        threshold_cell.setSpacing(form_spacing())
        threshold_cell.addWidget(self._threshold_slider, 1)
        threshold_cell.addWidget(self._threshold_value)

        switches = QHBoxLayout()
        switches.setContentsMargins(0, 0, 0, 0)
        switches.setSpacing(form_spacing())
        switches.addWidget(self._invert)
        switches.addWidget(self._fill_holes)
        switches.addStretch(1)

        controls_grid = QGridLayout()
        controls_grid.setContentsMargins(0, 0, 0, 0)
        controls_grid.setSpacing(form_spacing())
        controls_grid.setColumnStretch(1, 1)

        photo_label = QLabel("Photo", self)
        photo_label.setBuddy(self._path)
        controls_grid.addWidget(photo_label, 0, 0)
        controls_grid.addWidget(self._path, 0, 1)
        controls_grid.addWidget(self._choose_button, 0, 2)

        threshold_label = QLabel("Threshold", self)
        threshold_label.setBuddy(self._threshold_slider)
        controls_grid.addWidget(threshold_label, 1, 0)
        controls_grid.addLayout(threshold_cell, 1, 1)
        controls_grid.addWidget(self._auto_button, 1, 2)

        controls_grid.addLayout(switches, 2, 1, 1, 2)

        width_label = QLabel("Width (along a)", self)
        width_label.setBuddy(self._width)
        controls_grid.addWidget(width_label, 3, 0)
        controls_grid.addWidget(self._width, 3, 1)

        height_label = QLabel("Height (along b)", self)
        height_label.setBuddy(self._height)
        controls_grid.addWidget(height_label, 4, 0)
        controls_grid.addWidget(self._height, 4, 1)
        controls_grid.addWidget(self._match_button, 4, 2)

        thickness_label = QLabel("Thickness (along c)", self)
        thickness_label.setBuddy(self._thickness)
        controls_grid.addWidget(thickness_label, 5, 0)
        controls_grid.addWidget(self._thickness, 5, 1)

        controls_grid.addWidget(self._relative_hint, 6, 1, 1, 2)

        left = QVBoxLayout()
        left.setContentsMargins(0, 0, 0, 0)
        left.setSpacing(form_spacing())
        left.addWidget(title)
        left.addWidget(subtitle)
        left.addLayout(controls_grid)
        left.addWidget(self._status)
        left.addWidget(self._box_status)
        left.addStretch(1)

        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(SPACING.md)
        body.addLayout(left, 0)
        body.addWidget(self._image, 1)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, self
        )
        self._use_button = buttons.button(QDialogButtonBox.StandardButton.Ok)
        self._use_button.setText("Use outline")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(page_margins())
        layout.setSpacing(form_spacing())
        layout.addLayout(body, 1)
        layout.addWidget(buttons)

        for spinbox in (self._width, self._height, self._thickness):
            spinbox.valueChanged.connect(self._check_box)
        self._threshold_slider.valueChanged.connect(self._on_threshold_moved)
        self._invert.toggled.connect(self._resegment)
        self._fill_holes.toggled.connect(self._resegment)

        if photo.path and Path(photo.path).is_file():
            self.load_photo(photo.path, keep_settings=True)
        else:
            self._show_saved_outline(photo.path)

    @staticmethod
    def _style_signature_for_current_palette() -> tuple[str, ...]:
        palette = current_palette()
        return (
            palette.bg_surface,
            palette.border,
            palette.accent,
            palette.success,
            palette.text_primary,
        )

    def changeEvent(self, event: QEvent) -> None:  # noqa: N802 - Qt API naming.
        super().changeEvent(event)
        if event.type() not in {
            QEvent.Type.StyleChange,
            QEvent.Type.PaletteChange,
            QEvent.Type.ApplicationPaletteChange,
        }:
            return
        signature = self._style_signature_for_current_palette()
        if signature == self._style_signature:
            return
        self._style_signature = signature
        if self._last_render is not None:
            self._render(*self._last_render)

    def done(self, result: int) -> None:
        """Close the dialog; an outline still waiting for the drag to pause is not drawn."""

        self._render_timer.stop()
        self._pending_render = None
        self._last_render = None
        super().done(result)

    def selected_sample(self) -> DemagnetizingSample:
        """Return the plate as an ``image_plate`` sample along its own axes.

        Raises :class:`DemagnetizationError` when there is no outline.
        """

        if self._outline_mask is None:
            raise DemagnetizationError("choose a photo with the sample in it")
        return DemagnetizingSample(
            shape="image_plate",
            plate_mask=self._outline_mask,
            plate_size=(float(self._width.value()), float(self._height.value())),
            plate_thickness=float(self._thickness.value()),
            photo=PlatePhoto(
                path=self._path.text(),
                threshold=self._threshold,
                invert=self._invert.isChecked(),
                fill_holes=self._fill_holes.isChecked(),
            ),
        )

    def load_photo(self, path: str | Path, *, keep_settings: bool = False) -> bool:
        """Load and segment a photo; report a file Qt cannot read in the status line.

        Without ``keep_settings`` the threshold returns to the Otsu level and
        the height is matched to the outline.
        """

        try:
            grey = load_greyscale_image(path)
        except ValueError as exc:
            self._status.setText(str(exc).capitalize() + ".")
            return False
        self._grey = grey
        self._saved_outline = None
        for widget in self._segmenting_widgets():
            widget.setEnabled(True)
        self._path.setText(str(path))
        if not keep_settings:
            self._threshold = None
            self._invert.setChecked(False)
        self._resegment()
        # A newly loaded photo is drawn at once.
        self._draw_pending_render()
        if not keep_settings and self._segmentation is not None:
            self._match_photo_aspect()
        return True

    def _choose_photo(self) -> None:
        start = str(Path(self._path.text()).parent) if self._path.text() else ""
        path, _selected = QFileDialog.getOpenFileName(
            self, "Choose sample photo", start, PHOTO_FILE_FILTER
        )
        if path:
            self.load_photo(path)

    def _use_auto_threshold(self) -> None:
        self._threshold = None
        self._resegment()

    def _on_threshold_moved(self, value: int) -> None:
        if self._updating:
            return
        self._threshold = float(value)
        self._resegment()

    def _match_photo_aspect(self) -> None:
        if self._segmentation is None:
            return
        self._height.setValue(float(self._width.value()) * self._segmentation.aspect_ratio)

    def _resegment(self, *_args: object) -> None:
        if self._grey is None:
            return
        self._segmentation = None
        self._outline_mask = None
        try:
            level = otsu_threshold(self._grey) if self._threshold is None else self._threshold
            self._set_slider(level)
            self._segmentation = segment_plate_image(
                self._grey,
                threshold=level,
                invert=self._invert.isChecked(),
                fill_holes=self._fill_holes.isChecked(),
            )
        except SampleImageError as exc:
            self._status.setText(f"No outline: {exc}.")
            self._schedule_render(self._grey, None)
            self._check_box()
            return
        self._outline_mask = plate_outline_mask(self._segmentation.in_plane_mask())
        r0, r1, c0, c1 = self._segmentation.bounds
        source = "Otsu threshold" if self._threshold is None else "threshold"
        polarity = "bright" if self._segmentation.sample_is_bright else "dark"
        self._status.setText(
            f"The outline is {grid_text((c1 - c0, r1 - r0))} pixels, a {polarity} sample at the {source}."
        )
        self._schedule_render(self._grey, self._segmentation.mask)
        self._check_box()

    def _segmenting_widgets(self) -> tuple[QWidget, ...]:
        return (
            self._threshold_slider,
            self._auto_button,
            self._invert,
            self._fill_holes,
            self._match_button,
        )

    def _show_saved_outline(self, missing_path: str) -> None:
        for widget in self._segmenting_widgets():
            widget.setEnabled(False)
        if self._saved_outline is None:
            self._check_box()
            return
        self._path.setText(missing_path)
        image_mask = in_plane_to_image(self._saved_outline.array())
        self._render(np.where(image_mask, 90, 225).astype(np.uint8), image_mask)
        where = f"The photo {missing_path} is not available" if missing_path else "No photo"
        self._status.setText(
            f"{where}; the saved outline is shown and kept. Choose a photo to outline it again."
        )
        self._check_box()

    def _check_box(self, *_args: object) -> None:
        """Report a plate that cannot be calculated or is coarse; ``Use outline`` needs one that can."""

        has_outline = self._outline_mask is not None
        for spinbox in (self._width, self._height, self._thickness):
            spinbox.setEnabled(has_outline)
        self._match_button.setEnabled(self._segmentation is not None)
        if not has_outline:
            self._box_status.setText("")
            self._use_button.setEnabled(False)
            return
        sample = self.selected_sample()
        try:
            sample_fourier_box(sample)
        except DemagnetizationError as exc:
            self._box_status.setText(f"Cannot calculate: {exc}.")
            self._use_button.setEnabled(False)
            return
        self._box_status.setText(narrow_outline_warning(sample))
        self._use_button.setEnabled(True)

    def _set_slider(self, level: float) -> None:
        self._updating = True
        try:
            self._threshold_slider.setValue(int(round(level)))
        finally:
            self._updating = False
        self._threshold_value.setText(
            f"{level:.1f}" + (" (auto)" if self._threshold is None else "")
        )

    def _schedule_render(self, grey: np.ndarray, mask: np.ndarray | None) -> None:
        """Draw ``grey`` and ``mask`` once no edit has come for ``PREVIEW_DEBOUNCE_MS``."""

        self._pending_render = (grey, mask)
        self._render_timer.start()

    def _draw_pending_render(self) -> None:
        self._render_timer.stop()
        if self._pending_render is not None:
            grey, mask = self._pending_render
            self._pending_render = None
            self._render(grey, mask)

    def _render(self, grey: np.ndarray, mask: np.ndarray | None) -> None:
        self._last_render = (grey, mask)
        pixmap = QPixmap.fromImage(_grey_qimage(grey).convertToFormat(QImage.Format.Format_RGB32))
        if mask is not None:
            painter = QPainter(pixmap)
            painter.drawImage(0, 0, _overlay_qimage(mask, QColor(current_palette().accent)))
            painter.end()
        scaled = pixmap.scaled(
            *_PREVIEW_SIZE,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        _draw_axis_indicators(scaled)
        self._image.setPixmap(scaled)
