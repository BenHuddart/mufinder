"""Project pages without background job dispatch, built on first use.

Refresh and teardown use the optional references. Only an explicit request for
a page or its controller should build it. Read the current document at that
point, even when several projects have opened since startup.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TypeVar
from uuid import UUID

from PySide6.QtWidgets import QTabWidget, QWidget

from mufinder.app.host_structure_widget import HostStructureWidget
from mufinder.app.magnetic_field_widget import MagneticFieldWidget
from mufinder.app.magnetic_fields_controller import MagneticFieldsController, MagneticFieldsDeps
from mufinder.app.muon_generation_widget import MuonGenerationWidget
from mufinder.app.muon_sites_summary_widget import MuonSitesSummaryWidget
from mufinder.app.page_layout import PageStack
from mufinder.app.table_keyboard import set_screen_tab_order
from mufinder.app.polarisation_controller import (
    MagneticFieldsPage,
    PolarisationController,
    PolarisationControllerDeps,
)
from mufinder.app.workflow_controllers import (
    SiteGenerationController,
    SiteGenerationDeps,
    WorkflowControllerContext,
)
from mufinder.domain.models import Structure
from mufinder.services.generation_runs import generation_run_groups, generation_site_rows
from mufinder.services.project_service import ProjectDocument
from mufinder.services.uep_results import uep_cluster_source_rows


_Page = TypeVar("_Page", bound=QWidget)


@dataclass
class ProjectPages:
    stack: PageStack
    context: WorkflowControllerContext
    parent: QWidget
    refresh_generation_table: Callable[[], None]
    refresh_journal: Callable[[], None]
    shutting_down: Callable[[], bool]
    uep_job_ids: Callable[[], set[UUID]]
    before_magnetic: QWidget
    dashboard_start: Callable[[], QWidget]
    refresh_navigator: Callable[[], None]
    show_page: Callable[[str], bool]

    host: HostStructureWidget | None = field(init=False, default=None)
    generation: MuonGenerationWidget | None = field(init=False, default=None)
    generation_controller: SiteGenerationController | None = field(init=False, default=None)
    _generation_hosts: list[UUID | None] = field(init=False, default_factory=list)
    summary: MuonSitesSummaryWidget | None = field(init=False, default=None)
    magnetic: MagneticFieldsPage | None = field(init=False, default=None)

    def add_page(self, factory: Callable[[QWidget], _Page], *, before: QWidget) -> _Page:
        """Keep late-built pages ahead of the dashboard in both directions of Tab."""
        page = self.stack.add_page(factory, before=before)
        dashboard = self.dashboard_start()
        set_screen_tab_order(page, followed_by=dashboard)
        # Qt treats the tab bar as one stop. Controls created before they
        # were put into a tab must move with it too.
        for tabs in page.findChildren(QTabWidget):
            for index in range(tabs.count()):
                set_screen_tab_order(tabs.widget(index), followed_by=dashboard)
        return page

    def restore_generation_form(self, document: ProjectDocument) -> None:
        if self.generation is None:
            self._generation_hosts = [document.project.host_structure_id]
        else:
            self.generation.set_form_state(document.ui_state.get("muon_generation_form", {}))

    def refresh_generation(self) -> None:
        if self.generation is not None:
            self.populate_generation(self.generation)
        elif self._generation_hosts:
            document = self.context.document()
            if (
                document is not None
                and document.project.host_structure_id != self._generation_hosts[-1]
            ):
                self._generation_hosts.append(document.project.host_structure_id)

    def bind_generation(self, view: MuonGenerationWidget) -> None:
        # Restore before connecting form edits. Visiting a page must never mark
        # the project dirty or settle unrelated unsaved changes.
        view.set_active_host(self.active_host())
        document = self.context.document()
        if document is not None:
            # Restore against the host at open. Each subsequent switch can
            # change the chosen element, even if we return to the first host.
            for index, host_id in enumerate(self._generation_hosts):
                view.set_host_structure(document.structures.get(host_id) if host_id else None)
                if index == 0:
                    view.set_form_state(document.ui_state.get("muon_generation_form", {}))
            self._generation_hosts.clear()
        self.populate_generation(view)
        generation = SiteGenerationController(
            self.context,
            SiteGenerationDeps(
                dialog_parent=lambda: self.parent,
                refresh_generation_table=self.refresh_generation_table,
                refresh_journal_view=self.refresh_journal,
                shutting_down=self.shutting_down,
            ),
            view,
        )
        view.generate_requested.connect(generation.generate)
        view.cancel_generation_requested.connect(generation.cancel_generation)
        view.cluster_positions_requested.connect(generation.cluster_positions)
        view.delete_candidates_requested.connect(generation.delete_sites)
        view.form_state_changed.connect(generation.store_form_state)
        self.generation_controller = generation
        self.generation = view

    def blocks_host_change(self) -> bool:
        return (
            self.generation_controller is not None
            and self.generation_controller.blocks_host_change()
        )

    def populate_generation(self, view: MuonGenerationWidget) -> None:
        document = self.context.document()
        if document is None:
            view.set_sites([])
            view.set_host_structure(None)
            view.set_uep_cluster_sources([])
            return

        host = (
            document.structures.get(document.project.host_structure_id)
            if document.project.host_structure_id is not None
            else None
        )
        view.set_host_structure(host)
        candidates = [
            site
            for site in document.sites.values()
            if site.status in {"generated", "candidate", "staged"}
        ]
        groups = generation_run_groups(document, candidates)
        rows = generation_site_rows(groups, candidates)
        view.set_sites(
            rows,
            groups=[
                {
                    "key": group.key,
                    "title": group.title,
                    "description": group.description,
                    "site_ids": [str(site_id) for site_id in group.site_ids],
                }
                for group in groups
            ],
        )
        view.set_uep_cluster_sources(uep_cluster_source_rows(document, self.uep_job_ids()))

    def active_host(self) -> Structure | None:
        document = self.context.document()
        if document is None:
            return None
        return self.context.project_service.active_host_structure(document)

    def populate_host(self, view: HostStructureWidget, *, force: bool) -> None:
        document = self.context.document()
        if document is None:
            view.set_structure(None)
            view.set_promotable_hosts([], None)
            return

        host = self.context.project_service.active_host_structure(document)
        promotable = self.context.project_service.list_promotable_host_structures(document)
        view.set_promotable_hosts(promotable, host and host.id)
        source = self.context.project_service.host_structure_source(document, host, promotable)
        view.set_structure(host, source=source, force=force)

    def magnetic_page(self) -> MagneticFieldsPage:
        if self.magnetic is not None:
            return self.magnetic
        view = self.add_page(MagneticFieldWidget, before=self.before_magnetic)
        shared_mf_deps = dict(
            document=self.context.document,
            dialog_parent=lambda: self.parent,
            persist_document=self.context.persist_ui_state,
            refresh_navigator=self.refresh_navigator,
            refresh_journal=self.refresh_journal,
            show_status=self.context.status_message,
            shutting_down=self.shutting_down,
        )
        polarisation = PolarisationController(
            PolarisationControllerDeps(
                **shared_mf_deps,
                show_polarisation_tab=view.show_polarisation_tab,
                show_local_fields_tab=view.show_local_fields_tab,
            ),
            view.polarisation_tab,
            parent=self.parent,
        )
        fields = MagneticFieldsController(
            MagneticFieldsDeps(
                **shared_mf_deps,
                refresh_polarisation=polarisation.refresh_view,
                show_page=self.show_page,
                open_polarisation_for_owners=polarisation.open_new_simulation,
            ),
            view,
            parent=self.parent,
        )
        self.magnetic = MagneticFieldsPage(view, fields, polarisation)
        self.refresh_magnetic()
        return self.magnetic

    def refresh_magnetic(self) -> None:
        if self.magnetic is not None:
            self.magnetic.refresh()
