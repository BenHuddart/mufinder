"""Every navigator page opens with the shared header, titled as its navigator entry.

The baseline walks the navigator's rows with a project open: each page a row
opens starts with one :class:`~mufinder.app.page_layout.PageHeader` whose title
is the row's name, at the same place on every page (the page margins from the
page area's top-left corner), with its subtitle the same distance under it.
Project Home (the project's name over its summary) and a comparison table's
page (its editable name) are left out on purpose; a saved analysis workspace's
row opens a tab of the Analysis page, whose title stays ``Analysis``.
"""

from __future__ import annotations

from PySide6.QtCore import QPoint, Qt

from mufinder.app.page_layout import PageHeader
from mufinder.app.project_navigator import RowKind
from mufinder.app.theme import page_margins

#: Rows whose page is not a workflow page with a title of its own.
NOT_A_TITLED_PAGE = ("project_home",)


def _position(widget, area) -> QPoint:
    return widget.mapTo(area.window(), QPoint(0, 0)) - area.mapTo(area.window(), QPoint(0, 0))


def test_every_navigator_page_has_the_shared_header_titled_as_its_row(
    restore_app_theme, project_with_host, qapp
) -> None:
    window, _service, _document = project_with_host
    window.resize(1280, 900)
    window.show()
    qapp.processEvents()
    area = window._page_area
    margins = page_margins()
    seen: dict[str, tuple[str, QPoint, int]] = {}
    try:
        for row in window._project_navigator.rows():
            # A workspace or comparison row opens a part of its stage's page.
            if row.route in NOT_A_TITLED_PAGE or row.kind in (RowKind.HEADING, RowKind.WORKSPACE):
                continue
            window._set_active_route(row.route)
            qapp.processEvents()
            page = window._main_stack.currentWidget()
            headers = [header for header in page.findChildren(PageHeader) if header.isVisible()]
            assert len(headers) == 1, row.route
            header = headers[0]
            gap = (
                header.subtitle_label.y() - header.title_label.geometry().bottom()
                if header.subtitle_label.isVisible()
                else -1
            )
            # The title's text sits at the top of its label, however tall the header is.
            assert header.title_label.alignment() & Qt.AlignmentFlag.AlignTop, row.route
            # The page's content starts right under the header: it takes no spare height.
            needed = (
                header.heightForWidth(header.width())
                if header.hasHeightForWidth()
                else header.sizeHint().height()
            )
            assert header.height() == needed, row.route
            seen[row.route] = (header.title_label.text(), _position(header.title_label, area), gap)
            assert header.title_label.text() == row.label, row.route
    finally:
        window.hide()

    assert set(seen) >= {
        "host_structure",
        "convergence",
        "convergence_cutoff",
        "convergence_kpoint",
        "pristine_relaxation",
        "uep",
        "muon_sites",
        "muon_candidates",
        "muon_relaxations",
        "muon_analysis",
        "hyperfine_coupling",
        "magnetic_fields",
        "quantum_corrections",
        "energy_barriers",
        "provenance_log",
    }
    places = {route: position for route, (_title, position, _gap) in seen.items()}
    assert set(places.values()) == {QPoint(margins.left(), margins.top())}, {
        r: p for r, p in places.items() if p != QPoint(margins.left(), margins.top())
    }
    gaps = {route: gap for route, (_title, _position, gap) in seen.items() if gap >= 0}
    assert len(set(gaps.values())) == 1, gaps


def test_a_header_grows_to_show_a_subtitle_that_wraps(qapp) -> None:
    from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

    page = QWidget()
    layout = QVBoxLayout(page)
    layout.setContentsMargins(page_margins())
    header = PageHeader("Title", "A subtitle long enough to wrap onto several lines " * 4)
    layout.addWidget(header)
    layout.addWidget(QLabel("Content"), 1)
    page.resize(260, 600)
    page.show()
    qapp.processEvents()

    subtitle = header.subtitle_label
    assert subtitle.height() >= subtitle.heightForWidth(subtitle.width())
    # The spare height goes to the page's content, not between the title and subtitle.
    assert subtitle.y() == header.title_label.geometry().bottom() + 1
    page.close()
