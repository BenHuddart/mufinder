"""Workflow and project pages built on first use.

Refresh, project-switch, and teardown paths read the optional widget references
on :class:`ProjectPages` so unvisited pages stay unbuilt. Only an explicit
request for a page (route navigation, interactive action, or direct view access)
builds and wires it, restoring the current project's state before connecting
form-edit signals so visiting a page never marks a clean project dirty.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from typing import Any, Generic, TypeVar, overload
from uuid import UUID

from PySide6.QtWidgets import QTabWidget, QWidget

from mufinder.app.convergence_overview_widget import ConvergenceOverviewWidget
from mufinder.app.convergence_widget import CutoffConvergenceWidget
from mufinder.app.host_structure_widget import HostStructureWidget
from mufinder.app.hyperfine_coupling_widget import HyperfineCouplingWidget
from mufinder.app.kpoint_convergence_widget import KPointConvergenceWidget
from mufinder.app.magnetic_field_widget import MagneticFieldWidget
from mufinder.app.magnetic_fields_controller import MagneticFieldsController, MagneticFieldsDeps
from mufinder.app.muon_generation_widget import MuonGenerationWidget
from mufinder.app.muon_relaxation_widget import MuonRelaxationWidget
from mufinder.app.muon_sites_summary_widget import MuonSitesSummaryWidget
from mufinder.app.page_layout import PageStack
from mufinder.app.page_registry import PageRegistry
from mufinder.app.photo_album_controller import (
    PhotoAlbumController,
    PhotoAlbumDeps,
    page_route_of,
)
from mufinder.app.photo_album_page import PhotoAlbumPage
from mufinder.app.polarisation_controller import (
    MagneticFieldsPage,
    PolarisationController,
    PolarisationControllerDeps,
    register_lazy_magnetic_fields_routes,
)
from mufinder.app.project_navigator import ProjectNavigator
from mufinder.app.project_defaults_widget import ProjectDefaultsStrip, ProjectDefaultsSummary
from mufinder.app.quantum_corrections_widget import QuantumCorrectionsWidget
from mufinder.app.relaxation_widget import PristineRelaxationWidget
from mufinder.app.table_keyboard import set_screen_tab_order
from mufinder.app.uep_widget import UEPWidget
from mufinder.app.workflow_controllers import (
    ConvergenceCutoffController,
    ConvergenceKpointController,
    HyperfineCouplingController,
    MuonRelaxationController,
    PristineRelaxationController,
    QuantumCorrectionsController,
    SiteGenerationController,
    SiteGenerationDeps,
    UepController,
    WorkflowControllerContext,
    WorkflowJobController,
)
from mufinder.domain.models import Structure
from mufinder.services.generation_runs import generation_run_groups, generation_site_rows
from mufinder.services.project_service import ProjectDocument
from mufinder.services.uep_results import uep_cluster_source_rows


_Page = TypeVar("_Page", bound=QWidget)
_SlotT = TypeVar("_SlotT")

#: Canonical order of pages in the main stack after the Home page.
_PAGE_ORDER: tuple[str, ...] = (
    "host",
    "convergence_overview",
    "cutoff",
    "kpoint",
    "pristine_relaxation",
    "uep",
    "generation",
    "muon_relaxation",
    "relaxation_analysis",
    "comparison_tables",
    "summary",
    "hyperfine_coupling",
    "magnetic",
    "quantum_corrections",
    "energy_barriers",
    "journal",
)


class PageSlot(Generic[_SlotT]):
    """Non-data descriptor forwarding a lazy page or controller attribute to ``owner._pages``."""

    def __init__(self, method_name: str) -> None:
        self._method_name = method_name

    @overload
    def __get__(self, instance: None, owner: type[object]) -> PageSlot[_SlotT]: ...

    @overload
    def __get__(self, instance: object, owner: type[object]) -> _SlotT: ...

    def __get__(self, instance: object | None, owner: type[object]) -> Any:
        if instance is None:
            return self
        return getattr(instance._pages, self._method_name)()  # type: ignore[attr-defined]


@dataclass
class ProjectPages:
    stack: PageStack
    context: WorkflowControllerContext
    parent: QWidget
    relaxation_analysis: QWidget
    comparison_tables: QWidget
    journal: QWidget
    energy_barriers_getter: Callable[[], QWidget | None]
    refresh_generation_table: Callable[[], None]
    refresh_journal: Callable[[], None]
    shutting_down: Callable[[], bool]
    uep_job_ids: Callable[[], set[UUID]]
    dashboard_start: Callable[[], QWidget]
    refresh_navigator: Callable[[], None]
    show_page: Callable[[str], bool]
    open_route: Callable[[str], None]
    connect_workflow_row_actions: Callable[[QWidget, WorkflowJobController], None]
    bind_defaults_strip: Callable[[ProjectDefaultsStrip], ProjectDefaultsSummary]
    refresh_workflow_defaults: Callable[[QWidget | None], None]
    refresh_convergence_overview: Callable[[], None]
    refresh_muon_sites_summary: Callable[[], None]
    cutoff_controller: Callable[[], ConvergenceCutoffController]
    kpoint_controller: Callable[[], ConvergenceKpointController]
    pristine_relaxation_controller: Callable[[], PristineRelaxationController]
    uep_controller: Callable[[], UepController]
    muon_relaxation_controller: Callable[[], MuonRelaxationController]
    hyperfine_coupling_controller: Callable[[], HyperfineCouplingController]
    quantum_corrections_controller: Callable[[], QuantumCorrectionsController]
    on_load_structure_requested: Callable[[], None]
    on_host_magnetic_configuration_changed: Callable[[dict[str, object]], None]
    on_host_supercell_editor_requested: Callable[[], None]
    on_active_host_change_requested: Callable[[str], None]
    on_pristine_supercell_edit_requested: Callable[[object], None]
    on_uep_supercell_edit_requested: Callable[[object], None]
    on_muon_supercell_edit_requested: Callable[[object], None]
    on_generate_comparison_table: Callable[[], None]
    on_continue_pristine_relaxation: Callable[[object], None]
    on_continue_muon_relaxation: Callable[[object], None]
    on_create_analysis_workspace: Callable[[object], None]
    on_open_pinned_analysis: Callable[[object], None]
    on_focus_pinned_site: Callable[[object, object], None]
    on_unpin_analysis: Callable[[object], None]

    host: HostStructureWidget | None = field(init=False, default=None)
    convergence_overview: ConvergenceOverviewWidget | None = field(init=False, default=None)
    cutoff: CutoffConvergenceWidget | None = field(init=False, default=None)
    kpoint: KPointConvergenceWidget | None = field(init=False, default=None)
    pristine_relaxation: PristineRelaxationWidget | None = field(init=False, default=None)
    uep: UEPWidget | None = field(init=False, default=None)
    generation: MuonGenerationWidget | None = field(init=False, default=None)
    generation_controller: SiteGenerationController | None = field(init=False, default=None)
    _generation_hosts: list[UUID | None] = field(init=False, default_factory=list)
    muon_relaxation: MuonRelaxationWidget | None = field(init=False, default=None)
    summary: MuonSitesSummaryWidget | None = field(init=False, default=None)
    hyperfine_coupling: HyperfineCouplingWidget | None = field(init=False, default=None)
    magnetic: MagneticFieldsPage | None = field(init=False, default=None)
    quantum_corrections: QuantumCorrectionsWidget | None = field(init=False, default=None)
    photo_album: PhotoAlbumController = field(init=False)

    def __post_init__(self) -> None:
        self.photo_album = self._build_photo_album()

    def _slot_widget(self, slot: str) -> QWidget | None:
        if slot == "magnetic":
            return self.magnetic.view if self.magnetic is not None else None
        if slot == "energy_barriers":
            return self.energy_barriers_getter()
        return getattr(self, slot)

    def _next_existing_page(self, slot: str) -> QWidget:
        index = _PAGE_ORDER.index(slot)
        for later in _PAGE_ORDER[index + 1 :]:
            widget = self._slot_widget(later)
            if widget is not None:
                return widget
        return self.journal

    def order_before_dashboard(self, page: QWidget) -> None:
        """Keep late-built pages ahead of the dashboard in both directions of Tab."""

        dashboard = self.dashboard_start()
        set_screen_tab_order(page, followed_by=dashboard)
        # Qt treats the tab bar as one stop. Controls created before they
        # were put into a tab must move with it too.
        for tabs in page.findChildren(QTabWidget):
            for index in range(tabs.count()):
                set_screen_tab_order(tabs.widget(index), followed_by=dashboard)

    def add_page(self, factory: Callable[[QWidget], _Page], *, before: QWidget) -> _Page:
        """Build a page before ``before`` and order it ahead of the dashboard."""

        page = self.stack.add_page(factory, before=before)
        self.order_before_dashboard(page)
        return page

    def add_ordered_page(self, slot: str, factory: Callable[[QWidget], _Page]) -> _Page:
        """Build ``slot`` in canonical stack order and ahead of the dashboard."""

        return self.add_page(factory, before=self._next_existing_page(slot))

    def built_defaults_strips(self) -> tuple[ProjectDefaultsStrip, ...]:
        """Return the ``ProjectDefaultsStrip`` of every workflow page built so far."""

        views = (
            self.cutoff,
            self.kpoint,
            self.pristine_relaxation,
            self.uep,
            self.muon_relaxation,
        )
        return tuple(view.project_defaults_strip for view in views if view is not None)

    def host_view(self) -> HostStructureWidget:
        if self.host is not None:
            return self.host
        view = self.add_ordered_page("host", HostStructureWidget)
        view.load_requested.connect(self.on_load_structure_requested)
        view.magnetic_configuration_changed.connect(self.on_host_magnetic_configuration_changed)
        view.supercell_editor_requested.connect(self.on_host_supercell_editor_requested)
        view.active_host_change_requested.connect(self.on_active_host_change_requested)
        self.host = view
        self.populate_host(view, force=True)
        return view

    def convergence_overview_view(self) -> ConvergenceOverviewWidget:
        if self.convergence_overview is not None:
            return self.convergence_overview
        view = self.add_ordered_page("convergence_overview", ConvergenceOverviewWidget)
        view.open_cutoff_requested.connect(lambda: self.open_route("convergence_cutoff"))
        view.open_kpoint_requested.connect(lambda: self.open_route("convergence_kpoint"))
        self.convergence_overview = view
        self.refresh_convergence_overview()
        return view

    def cutoff_view(self) -> CutoffConvergenceWidget:
        if self.cutoff is not None:
            return self.cutoff
        view = self.add_ordered_page("cutoff", CutoffConvergenceWidget)
        self.cutoff = view
        summary = self.bind_defaults_strip(view.project_defaults_strip)
        view.set_xc_functional_default(summary.xc_functional)
        controller = self.cutoff_controller()
        if self.context.document() is not None:
            controller.restore_view()
        controller.refresh_simulation_cell()
        controller.refresh_view()
        self.order_before_dashboard(view)
        controller.connect_page(shutting_down=self.shutting_down)
        self.connect_workflow_row_actions(view, controller)
        return view

    def kpoint_view(self) -> KPointConvergenceWidget:
        if self.kpoint is not None:
            return self.kpoint
        view = self.add_ordered_page("kpoint", KPointConvergenceWidget)
        self.kpoint = view
        summary = self.bind_defaults_strip(view.project_defaults_strip)
        view.set_xc_functional_default(summary.xc_functional)
        view.set_cutoff_default(summary.cutoff_energy)
        controller = self.kpoint_controller()
        if self.context.document() is not None:
            controller.restore_view()
        controller.refresh_simulation_cell()
        controller.refresh_view()
        self.order_before_dashboard(view)
        controller.connect_page(shutting_down=self.shutting_down)
        self.connect_workflow_row_actions(view, controller)
        return view

    def pristine_relaxation_view(self) -> PristineRelaxationWidget:
        if self.pristine_relaxation is not None:
            return self.pristine_relaxation
        view = self.add_ordered_page("pristine_relaxation", PristineRelaxationWidget)
        self.pristine_relaxation = view
        self.bind_defaults_strip(view.project_defaults_strip)
        controller = self.pristine_relaxation_controller()
        view.set_row_remover(controller)
        view.set_continuable_predicate(controller.row_is_continuable)
        view.set_relaxed_structure_export_provider(controller.relaxed_structure_export)
        document = self.context.document()
        # Restore before connecting form edits so visiting a clean project never dirties it.
        with view.batch_updates():
            self.refresh_workflow_defaults(view)
            if document is not None:
                view.set_form_state(document.ui_state.get("pristine_relaxation_form", {}))
            controller.refresh_view()
        view.row_supercell_edit_requested.connect(self.on_pristine_supercell_edit_requested)
        view.configure_requested.connect(controller.configure)
        view.form_state_changed.connect(controller.store_form_state)
        view.submit_local_requested.connect(
            lambda values: controller.submit(values, target="local")
        )
        view.submit_cluster_requested.connect(
            lambda values: controller.submit(values, target="cluster")
        )
        view.generate_comparison_requested.connect(self.on_generate_comparison_table)
        self.connect_workflow_row_actions(view, controller)
        view.continue_relaxation_requested.connect(self.on_continue_pristine_relaxation)
        return view

    def uep_view(self) -> UEPWidget:
        if self.uep is not None:
            return self.uep
        view = self.add_ordered_page("uep", UEPWidget)
        self.uep = view
        self.bind_defaults_strip(view.project_defaults_strip)
        controller = self.uep_controller()
        view.set_row_remover(controller)
        document = self.context.document()
        # Restore before connecting form edits so visiting a clean project never dirties it.
        with view.batch_updates():
            if document is not None:
                view.set_form_state(document.ui_state.get("uep_form", {}))
            controller.sync_to_source_structures()
        view.row_supercell_edit_requested.connect(self.on_uep_supercell_edit_requested)
        view.configure_requested.connect(controller.configure)
        view.form_state_changed.connect(controller.store_form_state)
        view.source_structure_selection_requested.connect(controller.select_source_structure)
        view.wizard_requested.connect(controller.open_analysis)
        view.submit_local_requested.connect(
            lambda values: controller.submit(values, target="local")
        )
        view.submit_cluster_requested.connect(
            lambda values: controller.submit(values, target="cluster")
        )
        self.connect_workflow_row_actions(view, controller)
        return view

    def generation_view(self) -> MuonGenerationWidget:
        if self.generation is not None:
            return self.generation
        view = self.add_ordered_page("generation", MuonGenerationWidget)
        self.bind_generation(view)
        view.create_jobs_requested.connect(self.muon_relaxation_controller().stage_sites)
        return view

    def site_generation_controller(self) -> SiteGenerationController:
        if self.generation_controller is None:
            _ = self.generation_view()
        assert self.generation_controller is not None
        return self.generation_controller

    def muon_relaxation_view(self) -> MuonRelaxationWidget:
        if self.muon_relaxation is not None:
            return self.muon_relaxation
        view = self.add_ordered_page("muon_relaxation", MuonRelaxationWidget)
        self.muon_relaxation = view
        self.bind_defaults_strip(view.project_defaults_strip)
        controller = self.muon_relaxation_controller()
        view.set_row_remover(controller)
        view.set_continuable_predicate(controller.row_is_continuable)
        view.set_relaxed_structure_export_provider(controller.relaxed_structure_export)
        document = self.context.document()
        # Restore before connecting form edits so visiting a clean project never dirties it.
        with view.batch_updates():
            self.refresh_workflow_defaults(view)
            if document is not None:
                view.set_form_state(document.ui_state.get("muon_relaxation_form", {}))
            controller.refresh_view()
        view.row_supercell_edit_requested.connect(self.on_muon_supercell_edit_requested)
        view.configure_requested.connect(controller.configure)
        view.form_state_changed.connect(controller.store_form_state)
        view.submit_local_requested.connect(
            lambda values: controller.submit(values, target="local")
        )
        view.submit_cluster_requested.connect(
            lambda values: controller.submit(values, target="cluster")
        )
        self.connect_workflow_row_actions(view, controller)
        view.continue_relaxation_requested.connect(self.on_continue_muon_relaxation)
        view.analysis_workspace_requested.connect(self.on_create_analysis_workspace)
        return view

    def summary_view(self) -> MuonSitesSummaryWidget:
        if self.summary is not None:
            return self.summary
        view = self.add_ordered_page("summary", MuonSitesSummaryWidget)
        view.open_analysis_requested.connect(self.on_open_pinned_analysis)
        view.open_route_requested.connect(self.open_route)
        view.focus_site_requested.connect(self.on_focus_pinned_site)
        view.unpin_requested.connect(self.on_unpin_analysis)
        self.summary = view
        self.refresh_muon_sites_summary()
        return view

    def hyperfine_coupling_view(self) -> HyperfineCouplingWidget:
        if self.hyperfine_coupling is not None:
            return self.hyperfine_coupling
        view = self.add_ordered_page("hyperfine_coupling", HyperfineCouplingWidget)
        self.hyperfine_coupling = view
        controller = self.hyperfine_coupling_controller()
        view.add_sites_requested.connect(controller.add_sites)
        view.set_row_remover(controller)
        view.configure_requested.connect(controller.configure_sources)
        view.submit_local_requested.connect(
            lambda values: controller.submit(values, target="local")
        )
        view.submit_cluster_requested.connect(
            lambda values: controller.submit(values, target="cluster")
        )
        self.connect_workflow_row_actions(view, controller)
        view.use_in_magnetic_fields_requested.connect(controller.use_in_magnetic_fields)
        controller.refresh_view()
        return view

    def quantum_corrections_view(self) -> QuantumCorrectionsWidget:
        if self.quantum_corrections is not None:
            return self.quantum_corrections
        view = self.add_ordered_page("quantum_corrections", QuantumCorrectionsWidget)
        self.quantum_corrections = view
        controller = self.quantum_corrections_controller()
        view.submit_local_requested.connect(
            lambda values: controller.submit(values, target="local")
        )
        view.submit_cluster_requested.connect(
            lambda values: controller.submit(values, target="cluster")
        )
        view.add_sites_requested.connect(controller.add_sites)
        view.set_row_remover(controller)
        self.connect_workflow_row_actions(view, controller)
        view.configure_requested.connect(controller.configure_sources)
        view.analysis_requested.connect(controller.open_analysis)
        controller.refresh_view()
        return view

    def magnetic_view(self) -> MagneticFieldWidget:
        return self.magnetic_page().view

    def magnetic_fields_controller(self) -> MagneticFieldsController:
        return self.magnetic_page().fields

    def polarisation_controller(self) -> PolarisationController:
        return self.magnetic_page().polarisation

    @contextmanager
    def batch_row_tables(self) -> Iterator[None]:
        """Hold ``batch_updates`` open on every built row-table page."""

        with ExitStack() as stack:
            for view in (self.pristine_relaxation, self.uep, self.muon_relaxation):
                if view is not None:
                    stack.enter_context(view.batch_updates())
            yield

    def restore_convergence_views(self) -> None:
        """Restore both convergence sweeps and keep built sweep pages ordered before the dashboard."""

        for controller, view in (
            (self.cutoff_controller(), self.cutoff),
            (self.kpoint_controller(), self.kpoint),
        ):
            controller.restore_view()
            controller.refresh_simulation_cell()
            controller.refresh_view()
            if view is not None:
                self.order_before_dashboard(view)

    def restore_built_workflow_forms(self, document: ProjectDocument) -> None:
        """Restore form state and defaults on already-built workflow pages for ``document``."""

        self.photo_album.refresh()

        if self.pristine_relaxation is not None:
            self.pristine_relaxation.set_runtime_states({})
            self.refresh_workflow_defaults(self.pristine_relaxation)
            self.pristine_relaxation.set_form_state(
                document.ui_state.get("pristine_relaxation_form", {})
            )
        if self.uep is not None:
            self.uep.set_runtime_states({})
            self.uep.set_form_state(document.ui_state.get("uep_form", {}))
        self.uep_controller().sync_to_source_structures(refresh_rows=False)
        self.restore_generation_form(document)
        if self.muon_relaxation is not None:
            self.muon_relaxation.set_runtime_states({})
            self.refresh_workflow_defaults(self.muon_relaxation)
            self.muon_relaxation.set_form_state(document.ui_state.get("muon_relaxation_form", {}))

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
        view = self.add_ordered_page("magnetic", MagneticFieldWidget)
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

    def _build_photo_album(self) -> PhotoAlbumController:
        def page_of(viewer: QWidget) -> tuple[str, str]:
            navigator = self.parent.findChild(ProjectNavigator)
            # A window can stay open while the user looks at another page.
            route = page_route_of(viewer) or (navigator and navigator.active_route())
            row = navigator.row(route) if route else None
            return (row.label, route) if row is not None and route else ("", "")

        return PhotoAlbumController(
            PhotoAlbumDeps(
                document=self.context.document,
                window=self.parent,
                save_photo=lambda document, photo_id: self.context.project_service.save_photo(
                    document, photo_id
                ),
                show_status=self.context.status_message,
                page_of=page_of,
                show_page=self.show_page,
                # After the journal, as in the navigator.
                build_page=self._add_photo_album_page,
            )
        )

    def _add_photo_album_page(self) -> PhotoAlbumPage:
        page = self.stack.add_page(PhotoAlbumPage)
        self.order_before_dashboard(page)
        return page

    def register_routes(self, registry: PageRegistry) -> None:
        """Register the pages whose controllers are built here."""

        register_lazy_magnetic_fields_routes(registry, self.magnetic_page)
        self.photo_album.register(registry)

    def refresh_magnetic(self) -> None:
        if self.magnetic is not None:
            self.magnetic.refresh()
