"""Tests for outlining a photographed plate for its demagnetizing tensor."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import QEvent
from PySide6.QtGui import QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QLabel, QSlider

import mufinder.app.sample_photo_dialog as photo_module
from mufinder.app import theme as theme_module
from mufinder.app.sample_photo_dialog import SamplePhotoDialog, load_greyscale_image
from mufinder.science.demagnetization import (
    DemagnetizationError,
    DemagnetizingSample,
    PlatePhoto,
    demagnetizing_factors_rectangular_prism,
    demagnetizing_tensor,
)


def _write_png(path: Path, grey: np.ndarray) -> Path:
    data = np.ascontiguousarray(grey, dtype=np.uint8)
    height, width = data.shape
    image = QImage(data.data, width, height, width, QImage.Format.Format_Grayscale8).copy()
    assert image.save(str(path))
    return path


def _plate_photo(tmp_path: Path, *, name: str = "plate.png", hole: bool = False) -> Path:
    """A dark 60 x 30 pixel rectangle centred on a 100 x 80 light background."""

    grey = np.full((80, 100), 220, dtype=np.uint8)
    grey[25:55, 20:80] = 40
    if hole:
        grey[35:45, 45:55] = 220
    return _write_png(tmp_path / name, grey)


def test_load_greyscale_image_reads_rows_top_to_bottom(qapp, tmp_path) -> None:
    grey = np.zeros((4, 6), dtype=np.uint8)
    grey[0, 5] = 255
    path = _write_png(tmp_path / "corner.png", grey)

    np.testing.assert_array_equal(load_greyscale_image(path), grey)


def test_load_greyscale_image_scales_large_photos_down(qapp, tmp_path) -> None:
    path = _write_png(tmp_path / "big.png", np.full((300, 600), 128, dtype=np.uint8))

    assert load_greyscale_image(path, max_edge=200).shape == (100, 200)


def test_load_greyscale_image_rejects_unreadable_files(qapp, tmp_path) -> None:
    path = tmp_path / "notes.png"
    path.write_text("not an image")

    with pytest.raises(ValueError, match="could not read an image"):
        load_greyscale_image(path)


def test_photo_dialog_segments_a_dark_plate_and_matches_its_aspect(qapp, tmp_path) -> None:
    dialog = SamplePhotoDialog()
    assert not dialog._use_button.isEnabled()

    assert dialog.load_photo(_plate_photo(tmp_path))
    dialog._width.setValue(6.0)
    dialog._match_photo_aspect()
    dialog._thickness.setValue(0.1)

    assert dialog._use_button.isEnabled()
    assert "60 x 30 pixels, a dark sample at the Otsu threshold" in dialog._status.text()
    assert "(auto)" in dialog._threshold_value.text()
    assert dialog._height.value() == pytest.approx(3.0)
    assert dialog._image.pixmap() is not None
    sample = dialog.selected_sample()
    assert sample.shape == "image_plate"
    assert sample.plate_mask is not None and sample.plate_mask.shape == (60, 30)
    assert sample.plate_mask.array().all()
    assert sample.plate_size == pytest.approx((6.0, 3.0))
    assert sample.photo == PlatePhoto(path=str(tmp_path / "plate.png"))
    assert demagnetizing_tensor(sample)[2, 2] > 0.9
    dialog.close()


def test_photo_dialog_names_the_controls_without_a_form_label(qapp) -> None:
    dialog = SamplePhotoDialog()

    assert dialog._path.accessibleName() == "Photo path"
    assert dialog._threshold_slider.accessibleName() == "Threshold"
    assert dialog._height.accessibleName() == "Height (along b)"
    dialog.close()


def test_photo_dialog_threshold_uses_the_themed_slider(qapp) -> None:
    dialog = SamplePhotoDialog()

    (threshold,) = [
        slider for slider in dialog.findChildren(QSlider) if slider.accessibleName() == "Threshold"
    ]
    assert threshold.objectName() == "mufinderSlider"
    # No dialog-local stylesheet overrides the application's themed slider.
    assert dialog.styleSheet() == ""
    assert threshold.styleSheet() == ""
    dialog.close()


def test_photo_dialog_offers_no_resolution_settings(qapp) -> None:
    dialog = SamplePhotoDialog()

    labels = {label.text() for label in dialog.findChildren(QLabel)}

    assert not labels & {"Fourier grid", "Voxels through thickness", "Padding", "Smoothing"}
    assert {"Width (along a)", "Height (along b)", "Thickness (along c)"} <= labels
    dialog.close()


def test_photo_dialog_gives_a_thin_plate_within_half_a_percent_of_aharoni(qapp, tmp_path) -> None:
    grey = np.full((300, 300), 220, dtype=np.uint8)
    grey[50:250, 50:250] = 40
    dialog = SamplePhotoDialog()
    assert dialog.load_photo(_write_png(tmp_path / "square.png", grey))
    dialog._width.setValue(5.0)
    dialog._match_photo_aspect()
    dialog._thickness.setValue(0.1)

    tensor = demagnetizing_tensor(dialog.selected_sample())

    assert tensor[2, 2] == pytest.approx(
        demagnetizing_factors_rectangular_prism((5.0, 5.0, 0.1))[2], rel=0.005
    )
    assert np.trace(tensor) == pytest.approx(1.0, abs=1e-12)
    dialog.close()


def test_photo_dialog_opens_a_plate_saved_with_the_retired_settings(qapp, tmp_path) -> None:
    path = _plate_photo(tmp_path)
    plate = DemagnetizingSample.image_plate(
        np.ones((60, 30), dtype=bool), (6.0, 3.0), 0.2, photo=PlatePhoto(path=str(path))
    )
    saved = {
        **plate.to_json(),
        "fourier_grid": 128,
        "thickness_voxels": 3,
        "padding": 3.0,
        "smoothing": 1.0,
    }

    dialog = SamplePhotoDialog(DemagnetizingSample.from_json(saved))

    assert dialog._thickness.value() == pytest.approx(0.2)
    assert dialog.selected_sample() == plate
    assert dialog._use_button.isEnabled()
    dialog.close()


def test_photo_dialog_threshold_invert_and_holes_change_the_outline(qapp, tmp_path) -> None:
    dialog = SamplePhotoDialog()
    dialog.load_photo(_plate_photo(tmp_path, hole=True))
    filled = dialog.selected_sample().plate_mask

    dialog._fill_holes.setChecked(False)
    holed = dialog.selected_sample().plate_mask
    assert holed is not None and filled is not None
    assert holed.count == filled.count - 100

    dialog._threshold_slider.setValue(10)
    # Nothing is darker than 10, so the centre is light and the whole frame is taken.
    assert "No outline" in dialog._status.text()
    assert not dialog._use_button.isEnabled()
    with pytest.raises(DemagnetizationError, match="choose a photo"):
        dialog.selected_sample()

    dialog._use_auto_threshold()
    dialog._invert.setChecked(True)
    inverted = dialog.selected_sample()
    assert inverted.photo is not None and inverted.photo.invert
    assert inverted.photo.threshold is None
    # The background frame is the outline now, spanning the whole photo.
    assert "100 x 80 pixels, a bright sample" in dialog._status.text()
    dialog.close()


def test_photo_dialog_records_a_moved_threshold(qapp, tmp_path) -> None:
    dialog = SamplePhotoDialog()
    dialog.load_photo(_plate_photo(tmp_path))

    dialog._threshold_slider.setValue(150)

    photo = dialog.selected_sample().photo
    assert photo is not None and photo.threshold == 150.0
    assert "(auto)" not in dialog._threshold_value.text()
    dialog.close()


def test_photo_dialog_reopens_a_saved_plate_with_its_settings(qapp, tmp_path) -> None:
    path = _plate_photo(tmp_path)
    seed = DemagnetizingSample.image_plate(
        np.ones((60, 30), dtype=bool),
        (6.0, 3.0),
        0.2,
        photo=PlatePhoto(path=str(path), threshold=150.0, invert=False, fill_holes=False),
    )

    dialog = SamplePhotoDialog(seed)

    assert dialog._threshold_slider.value() == 150
    assert not dialog._fill_holes.isChecked()
    assert (dialog._width.value(), dialog._height.value()) == pytest.approx((6.0, 3.0))
    assert dialog.selected_sample() == seed
    dialog.close()


def test_photo_dialog_keeps_the_saved_outline_when_the_photo_is_gone(qapp, tmp_path) -> None:
    outline = np.zeros((20, 10), dtype=bool)
    outline[2:18, 1:9] = True
    seed = DemagnetizingSample.image_plate(
        outline, (4.0, 2.0), 0.1, photo=PlatePhoto(path=str(tmp_path / "moved.png"))
    )

    dialog = SamplePhotoDialog(seed)

    assert "is not available; the saved outline is shown and kept" in dialog._status.text()
    assert not dialog._threshold_slider.isEnabled()
    assert not dialog._invert.isEnabled()
    assert dialog._use_button.isEnabled()
    assert dialog.selected_sample().plate_mask == seed.plate_mask
    dialog.close()


def test_photo_dialog_reports_an_unreadable_photo_and_keeps_the_outline(qapp, tmp_path) -> None:
    dialog = SamplePhotoDialog()
    dialog.load_photo(_plate_photo(tmp_path))
    before = dialog.selected_sample()
    broken = tmp_path / "broken.png"
    broken.write_text("not an image")

    assert not dialog.load_photo(broken)

    assert "Could not read an image" in dialog._status.text()
    assert dialog.selected_sample() == before
    dialog.close()


def test_photo_dialog_choose_loads_the_picked_file(qapp, tmp_path, monkeypatch) -> None:
    path = _plate_photo(tmp_path, name="picked.png")
    monkeypatch.setattr(
        photo_module.QFileDialog,
        "getOpenFileName",
        staticmethod(lambda *args, **kwargs: (str(path), "")),
    )
    dialog = SamplePhotoDialog()

    dialog._choose_photo()

    assert dialog._path.text() == str(path)
    assert dialog._use_button.isEnabled()
    dialog.close()


def test_photo_dialog_choose_cancelled_changes_nothing(qapp, monkeypatch) -> None:
    monkeypatch.setattr(
        photo_module.QFileDialog,
        "getOpenFileName",
        staticmethod(lambda *args, **kwargs: ("", "")),
    )
    dialog = SamplePhotoDialog()

    dialog._choose_photo()

    assert dialog._path.text() == ""
    assert not dialog._use_button.isEnabled()
    dialog.close()


def test_photo_dialog_refuses_a_plate_too_thin_naming_the_infinite_plate(qapp, tmp_path) -> None:
    dialog = SamplePhotoDialog()
    dialog.load_photo(_plate_photo(tmp_path))
    dialog._width.setValue(6.0)
    dialog._match_photo_aspect()
    dialog._thickness.setValue(0.1)

    assert dialog._box_status.text() == ""
    assert dialog._use_button.isEnabled()

    dialog._thickness.setValue(0.0001)

    assert dialog._box_status.text().startswith("Cannot calculate: the plate is too thin")
    assert "Infinite plate" in dialog._box_status.text()
    assert not dialog._use_button.isEnabled()

    # A rod from an end-on photo is not refused.
    dialog._thickness.setValue(500.0)
    assert dialog._use_button.isEnabled()
    dialog.close()


def test_photo_dialog_warns_when_the_outline_is_few_voxels_across(qapp, tmp_path) -> None:
    dialog = SamplePhotoDialog()
    dialog.load_photo(_plate_photo(tmp_path))
    dialog._width.setValue(1.0)
    dialog._height.setValue(0.03)
    dialog._thickness.setValue(0.003)
    assert dialog._box_status.text() == ""

    dialog._height.setValue(0.02)

    assert dialog._box_status.text().startswith("The outline is only 5 voxels across")
    assert "off by up to about 0.02" in dialog._box_status.text()
    # It is a warning: the plate can still be used.
    assert dialog._use_button.isEnabled()

    dialog._height.setValue(0.004)
    assert dialog._box_status.text().startswith("The outline is only 1 voxel across")
    assert "off by up to about 0.06" in dialog._box_status.text()
    dialog.close()


def test_photo_dialog_without_an_outline_reports_no_box(qapp) -> None:
    dialog = SamplePhotoDialog()

    assert dialog._box_status.text() == ""
    assert not dialog._use_button.isEnabled()
    dialog.close()


def test_choosing_a_photo_after_a_missing_one_reenables_segmentation(qapp, tmp_path) -> None:
    seed = DemagnetizingSample.image_plate(
        np.ones((20, 10), dtype=bool),
        (4.0, 2.0),
        0.1,
        photo=PlatePhoto(path=str(tmp_path / "moved.png")),
    )
    dialog = SamplePhotoDialog(seed)
    assert not dialog._threshold_slider.isEnabled()

    dialog.load_photo(_plate_photo(tmp_path))

    for widget in (
        dialog._threshold_slider,
        dialog._auto_button,
        dialog._invert,
        dialog._fill_holes,
        dialog._match_button,
    ):
        assert widget.isEnabled()
    dialog.close()


def test_dragging_the_threshold_redraws_the_photo_once_the_drag_pauses(
    qapp, tmp_path, monkeypatch
) -> None:
    dialog = SamplePhotoDialog()
    assert dialog.load_photo(_plate_photo(tmp_path))
    drawn: list[object] = []
    monkeypatch.setattr(dialog, "_render", lambda _grey, mask: drawn.append(mask))

    for level in (60, 90, 120):
        dialog._threshold_slider.setValue(level)

    # Each step re-segments at once; the image waits for the drag to pause.
    assert "threshold" in dialog._status.text()
    assert drawn == []
    QTest.qWait(photo_module.PREVIEW_DEBOUNCE_MS + 100)
    assert len(drawn) == 1
    dialog.close()


def test_the_photo_dialog_draws_no_outline_after_it_is_closed(qapp, tmp_path, monkeypatch) -> None:
    dialog = SamplePhotoDialog()
    assert dialog.load_photo(_plate_photo(tmp_path))
    drawn: list[object] = []
    monkeypatch.setattr(dialog, "_render", lambda _grey, mask: drawn.append(mask))
    dialog._threshold_slider.setValue(90)

    dialog.reject()
    QTest.qWait(2 * photo_module.PREVIEW_DEBOUNCE_MS)

    assert drawn == []


def test_photo_dialog_omits_arb_suffix_aligns_sizes_and_disables_until_outline(
    qapp, tmp_path
) -> None:
    dialog = SamplePhotoDialog()
    dialog.show()
    qapp.processEvents()
    try:
        # No "arb." suffix and concise relative-length hint shown.
        for box in (dialog._width, dialog._height, dialog._thickness):
            assert box.suffix() == ""
            assert not box.isEnabled()
        assert "Relative lengths; only ratios affect N." in {
            label.text() for label in dialog.findChildren(QLabel)
        }

        # Loading a photo enables size inputs and aligns Width/Height/Thickness cleanly.
        assert dialog.load_photo(_plate_photo(tmp_path))
        qapp.processEvents()
        for box in (dialog._width, dialog._height, dialog._thickness):
            assert box.isEnabled()
        assert dialog._width.geometry().x() == dialog._height.geometry().x()
        assert dialog._height.geometry().x() == dialog._thickness.geometry().x()
        assert dialog._width.geometry().width() == dialog._height.geometry().width()
        assert dialog._height.geometry().width() == dialog._thickness.geometry().width()
        assert dialog._match_button.geometry().x() > dialog._height.geometry().right()

        # Losing the outline via an extreme threshold disables size inputs again.
        dialog._threshold_slider.setValue(10)
        for box in (dialog._width, dialog._height, dialog._thickness):
            assert not box.isEnabled()
        assert not dialog._match_button.isEnabled()

        # Restoring automatic threshold re-enables them.
        dialog._use_auto_threshold()
        for box in (dialog._width, dialog._height, dialog._thickness):
            assert box.isEnabled()
        assert dialog._match_button.isEnabled()
    finally:
        dialog.close()


def test_photo_dialog_keeps_sizes_enabled_for_saved_outline_without_photo_file(
    qapp, tmp_path
) -> None:
    outline = np.zeros((20, 10), dtype=bool)
    outline[2:18, 1:9] = True
    seed = DemagnetizingSample.image_plate(
        outline, (4.0, 2.0), 0.1, photo=PlatePhoto(path=str(tmp_path / "missing.png"))
    )
    dialog = SamplePhotoDialog(seed)
    try:
        for box in (dialog._width, dialog._height, dialog._thickness):
            assert box.isEnabled()
        assert not dialog._match_button.isEnabled()
    finally:
        dialog.close()


def test_photo_dialog_draws_corner_axis_indicators_and_updates_on_theme_change(
    restore_app_theme, tmp_path
) -> None:
    # A uniform bright border makes the bottom-left corner axis indicator unmistakable.
    path = _plate_photo(tmp_path)
    theme_module.apply_theme(restore_app_theme, theme_module.THEME_LIGHT)
    dialog = SamplePhotoDialog()
    try:
        assert dialog.load_photo(path)
        light_img = dialog._image.pixmap().toImage().convertToFormat(QImage.Format.Format_RGBA8888)
        h, w = light_img.height(), light_img.width()
        light_arr = np.frombuffer(light_img.constBits(), dtype=np.uint8, count=h * w * 4).reshape(
            h, w, 4
        )
        # Bottom-left corner contains coloured pixels from the a (accent) and b (success) arrows,
        # unlike the uniform greyscale background in the top-left corner.
        bl_patch = light_arr[h - 60 :, :60, :3]
        tl_patch = light_arr[:60, :60, :3]
        assert int(np.max(np.ptp(tl_patch, axis=2))) == 0
        assert int(np.max(np.ptp(bl_patch, axis=2))) > 40

        theme_module.apply_theme(restore_app_theme, theme_module.THEME_DARK)
        dialog.changeEvent(QEvent(QEvent.Type.ApplicationPaletteChange))
        dark_img = dialog._image.pixmap().toImage().convertToFormat(QImage.Format.Format_RGBA8888)
        dark_arr = np.frombuffer(dark_img.constBits(), dtype=np.uint8, count=h * w * 4).reshape(
            h, w, 4
        )
        assert not np.array_equal(dark_arr[h - 60 :, :60, :3], bl_patch)
    finally:
        dialog.close()
