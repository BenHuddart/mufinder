"""Tests for the clustering dendrogram's navigation toolbar."""

from __future__ import annotations

from mufinder.app.cluster_dendrogram import ClusterDendrogramToolbar
from mufinder.app.plot_canvas import create_plot_canvas
from mufinder.app.theme import SPACING


def test_toolbar_checks_the_tool_in_use_and_keeps_its_buttons_apart(qapp) -> None:
    figure, canvas = create_plot_canvas(figsize=(5.0, 3.0))
    figure.add_subplot(111)
    toolbar = ClusterDendrogramToolbar(canvas)
    toolbar.show()
    qapp.processEvents()
    reset, pan, zoom = toolbar._home_button, toolbar._pan_button, toolbar._zoom_button

    pan.click()
    assert (pan.isChecked(), zoom.isChecked()) == (True, False)
    zoom.click()
    assert (pan.isChecked(), zoom.isChecked()) == (False, True)

    assert not reset.isCheckable()
    assert pan.x() - (reset.x() + reset.width()) == SPACING.sm
    toolbar.close()
    canvas.close()
