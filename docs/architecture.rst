Architecture
============

MuFinder is organized around a small set of package layers. The layers are
designed to keep scientific calculations, project state, execution services,
and PySide widgets understandable to both humans and coding agents.

Package layers
--------------

``mufinder.domain``
   Dataclasses, enums, timestamps, durable domain records, the static
   workflow-stage and ``calc_type`` registry (``mufinder.domain.workflows``),
   and the physical constants every layer uses. This layer must not import
   outer MuFinder packages.

``mufinder.castep_io``
   CASTEP parsing, writing, schema metadata, presets, and validation. It owns
   CASTEP syntax details and should not depend on UI, persistence, services,
   workflow orchestration, or scientific algorithms.

``mufinder.persistence``
   JSON storage and codec helpers. Persistence may serialize domain objects but
   must not reach into UI, CASTEP I/O, services, workflow expansion, or science
   modules. ``ProjectStore.write_json`` is the one way a project JSON file is
   written: to a synced sibling temporary file that then replaces the target, so a
   failed write never damages the earlier file. Saved projects carry a schema version (``PROJECT_SCHEMA_VERSION``
   in ``mufinder.domain.models``, currently 11); ``mufinder.persistence.migrations``
   upgrades the raw payloads of a project saved at an older version when it is
   loaded, one version-keyed step at a time, and drops top-level ``ui_state``
   keys that nothing reads any more at every version
   (``RETIRED_UI_STATE_KEYS``). See :doc:`/compatibility_policy` for each step
   and each retired key.

``mufinder.science``
   Numerical and crystallographic algorithms, including site generation,
   structural comparison, UEP analysis, magnetic structures, magnetic fields,
   and demagnetizing tensors. Science code may use domain records and CASTEP
   parsing helpers where those are part of scientific inputs, but it must remain
   UI-free and service-free, and it must not import ``persistence`` or
   ``workflow``.

``mufinder.workflow``
   Pure workflow expansion and rendering contracts. This layer turns resolved
   workflow state into ``JobSpec`` objects and rendered input files without
   owning project mutation, runner state, or widgets. It may use ``domain``,
   ``castep_io``, and ``persistence`` codec helpers, but not ``science``,
   ``services``, or ``app``. Each workflow is exposed
   as a keyword-only ``expand_*`` function returning ``list[JobSpec]`` that
   layers ``InputTemplate`` parameters in ``MERGE_PRECEDENCE_ORDER``; see
   ``mufinder.workflow.base`` for the contract. Every ``expand_*`` function
   accepts the full five-layer template stack — ``global_defaults``,
   ``workflow_defaults``, ``structure_defaults``, the per-job patch (sweep)
   layer, and ``user_overrides`` — and threads each into
   :func:`~mufinder.workflow.merge.resolve_job`. Function-based workflows
   compose their per-job patch layer with
   :func:`~mufinder.workflow.merge.compose_patch`, whose rule is
   ``patch = compose_patch(workflow_base_template, config_overrides)``: the
   workflow-computed base template (e.g. ``task``/``continuation``) is passed
   first and the per-config ``cell_overrides``/``param_overrides`` last, so the
   base template sits in the patch layer *above* ``workflow_defaults`` and
   ``structure_defaults`` while per-config overrides still win over the base.

``mufinder.services``
   Project-level state management, local and remote execution, journals,
   scheduling, and service orchestration. Services own lifecycle transitions and
   persistence-facing workflows, but they must not import PySide widgets. The
   local and cluster job runners share a structural contract, ``JobRunner``
   (``mufinder.services.runner_protocol``), which documents the runner signal
   surface, the deliberately-different submit error contracts, and the rule that
   runners never mutate ``Job`` objects; see :doc:`/job_lifecycle` for the full
   state-authority contract.

``mufinder.app``
   PySide widgets, dialogs, theme helpers, and main-window wiring. UI code may
   depend on lower layers but should delegate reusable planning, execution, and
   calculation logic back to services, workflow, or science modules.

Dependency directions
---------------------

The intended direction is inward from UI to services/workflow/science and then
to domain/data helpers. Lower layers must not import higher layers.

Allowed examples:

- ``mufinder.app`` calling ``mufinder.services`` or ``mufinder.science``
- ``mufinder.services`` mutating project state and invoking science helpers
- ``mufinder.workflow`` consuming ``mufinder.domain`` and ``mufinder.castep_io``
- ``mufinder.science`` consuming ``mufinder.domain`` records

Disallowed examples:

- ``mufinder.science`` importing ``mufinder.app`` widgets
- ``mufinder.workflow`` importing ``mufinder.services`` runners
- ``mufinder.services`` importing ``mufinder.app`` dialogs
- ``mufinder.domain`` importing any outer MuFinder package

These boundaries are enforced by ``tests/test_agent_harness.py``
(``FORBIDDEN_LAYER_IMPORTS``), which also forbids ``PySide6.QtWidgets`` and
``PySide6.QtGui`` imports in every layer package except ``mufinder.app``
(``PySide6.QtCore`` is allowed for signals, threads and settings). If a future
feature genuinely requires a new dependency direction, update this document and
the structural test in the same change.

A few top-level modules sit outside the seven layers and are not checked by
the structural test: ``mufinder.main`` (application entry point),
``mufinder.settings`` (the application settings store),
``mufinder.branding`` (Qt icons), ``mufinder.assets`` / ``mufinder.data``
(packaged resources, including the starter ``keyword_catalog.yaml`` and the
shell script templates in ``mufinder/assets/shell/``),
``mufinder._version``, ``mufinder._lazy_exports`` (the module ``__getattr__`` and
``__dir__`` through which the exports of ``app``, ``science`` and ``services``, and the
constants ``domain`` exports, import their module on first use; standard library only), ``mufinder.native_threads`` (the startup cap on the
BLAS and OpenMP thread pools; standard library only, so the entry point imports
it before NumPy and the local runner reads which variables it set; see
:doc:`/quality_and_automation`, Native thread pools), ``mufinder.castep_setup`` (saved CASTEP setup and
keyword-catalog management, used by the app), and ``mufinder.cluster_setup``
(the built-in cluster presets and the ``QSettings`` persistence of cluster
configurations, used by the app; it also holds the one split of ``ClusterConfig``
fields into cluster properties and user settings, ``CLUSTER_PROPERTY_FIELDS`` and
``USER_SETTING_FIELDS``, with ``builtin_profile_differences`` and
``with_builtin_cluster_properties``, which compare a saved built-in profile with its
preset and update it). ``castep_setup`` and ``cluster_setup``
depend on ``PySide6.QtCore`` but not on widgets, so no layer package imports
them; the ``ClusterConfig`` record that services consume lives in
``mufinder.domain.cluster``. Keep new code out of this top level unless it is
genuinely cross-cutting configuration.

Refactoring policy
------------------

When duplicated UI code starts to encode workflow, execution, or styling
policy, move the reusable part into the appropriate shared layer:

- workflow-row planning belongs in ``mufinder.app.workflow_submission`` or a
  lower non-UI service once it does not depend on widgets
- any other cross-workflow UI concern belongs in the module listed under
  Shared workflow infrastructure below
- job lifecycle transitions belong in ``mufinder.services``
- physical constants and unit conversions belong in
  ``mufinder.domain.constants``, taken from ``scipy.constants`` with their units
  in their names; a module that needs one imports it from there
- scientific calculation behavior belongs in ``mufinder.science``; within it,
  lattice maths (fractional/Cartesian conversion, periodic distances,
  periodic deduplication) belongs in ``mufinder.science.lattice``, symmetry
  plumbing (spglib cells, the symmetry tolerance, cached symmetry operations,
  orbits) in
  ``mufinder.science.spglib_compat``, which operations of a collinear magnet
  relate muon states of equal energy for a charge state in
  ``mufinder.science.spin_symmetry``, conversion to ASE ``Atoms`` in
  ``mufinder.science.ase_bridge``, the UEP field in ``mufinder.science.uep``,
  symmetry-orbit distance grouping of its optimized minima into sites in
  ``mufinder.science.uep_clustering``, hierarchical and k-means clustering of
  relaxed sites in ``mufinder.science.feature_clustering``, pairing a relaxed muon supercell with
  its pristine host for finite-cell distortion corrections in
  ``mufinder.science.muon_distortion``, the hyperfine sign convention, unit
  conversions and spin density at the muon in ``mufinder.science.hyperfine``
  (which takes the contact-shell mean from ``mufinder.science.magnetic_fields``),
  the Magnetic Structure Builder's q-basis rows, propagation and moment
  directions in ``mufinder.science.magnetic_structure``, the step curves of
  a field distribution in ``mufinder.science.field_histograms``
  and every ``muesr`` import in
  ``mufinder.science._muesr_compat``
- reading CASTEP text belongs in ``mufinder.castep_io``, including the
  formatted charge and spin density, pseudopotential reports and cell charge
  (``mufinder.castep_io.charge_density``) and the ``.magres`` hyperfine tensors
  (``mufinder.castep_io.magres``); the keyword schema keeps
  catalog discovery, loading and the lookup API in
  ``mufinder.castep_io.schema`` and the bundled starter-catalog translation in
  ``mufinder.castep_io.starter_catalog``; a parser that a caller can stop
  part-way through a large output reads and searches it in pieces through
  ``mufinder.castep_io.stoppable_read``, asking a plain ``should_stop``
  callable between them
- reading the magnetic metadata persisted on a structure (per-atom spins,
  moment-derived spins, the propagation vector) belongs in
  ``mufinder.domain.magnetic_properties``, so the workflow bridge, services,
  science modules and app pages interpret those properties the same way; a page
  reads a structure's spins through ``structure_atomic_spins`` and its
  propagation vector through ``propagation_vector_from_structure`` (or the
  ``ProjectService`` methods that delegate to them), never its own parser
- reusable PySide styling belongs in ``mufinder.app.theme``
- shared adapter logic that turns GUI value dicts into workflow templates
  belongs in ``mufinder.app.adapter_common``
- persisted compatibility behavior belongs in ``mufinder.persistence`` or the
  owning service, with a ledger entry in :doc:`/compatibility_policy`; a
  rewrite of saved-project payloads is a step in
  ``mufinder.persistence.migrations`` behind a schema version bump

The preferred outcome is code that future agents can navigate by package name,
not by remembering where a previous implementation happened to grow.

Workflow adapters
-----------------

The per-workflow adapters in ``mufinder.app`` (``convergence_adapter``,
``relaxation_adapter``, ``uep_adapter``) translate GUI configuration objects
into workflow-layer ``expand_*`` calls. Their shared machinery lives in
``mufinder.app.adapter_common``:

- :func:`~mufinder.app.adapter_common.build_input_template` parses a GUI value
  dict into an :class:`~mufinder.workflow.types.InputTemplate`. Each adapter
  passes its own ``context_label`` (for the unsupported-keyword error), its own
  ``forbidden`` map (canonical keyword → exact validation message, covering
  sweep-list, structure-controlled, and row-controlled keywords), and its own
  ``kpoints_list_reset`` sentinel (``()`` for convergence to clear an inherited
  list layer, ``None`` for relaxation/UEP to inherit).
  :func:`~mufinder.app.adapter_common.build_workflow_settings_template` is the
  same parser with the settings the quantum-corrections, hyperfine-coupling and
  energy-barriers rows use: the structure-controlled cell keywords are refused,
  as are the parameters a workflow names in ``workflow_controlled`` because it
  sets them on every job, and a scalar k-point grid or spacing clears an
  inherited list.
- :func:`~mufinder.app.adapter_common.rescale_kpoint_grid` rescales a project
  k-point grid to an equivalent reciprocal-space density for supercell rows.
  Convergence sweeps a fixed structure and never rescales.
- :class:`~mufinder.app.adapter_common.AdapterExpansion` is the uniform return
  shape for every adapter's public ``expand_*`` function: ``jobs`` plus
  ``kpoint_adjustments``, one
  :class:`~mufinder.app.adapter_common.KpointAdjustment` per row whose grid
  was rescaled. :func:`~mufinder.app.adapter_common.kpoint_adjustment_status`
  words them for the status bar, where ``main_window`` adds the rows being
  submitted to the submission's message.
- The supercell adapters (pristine relaxation, muon relaxation, UEP) share one
  expansion prologue. :func:`~mufinder.app.adapter_common.seed_workflow_defaults`
  layers the project exchange-correlation functional and cut-off energy over
  the workflow defaults, and each supercell adapter seeds the cutoff per row
  through :func:`~mufinder.app.adapter_common.inherited_project_cutoff`, so a
  row that sets ``basis_precision`` does not also inherit the cutoff. For the
  relaxation adapters (whose rows carry stored diffs), rows with neither an
  inherited or explicit ``cut_off_energy`` nor a row-level ``basis_precision``
  receive ``BASIS_PRECISION : FINE`` (UEP rows carry ``FINE`` through
  ``UEPWidget``'s effective parameters).
  :func:`~mufinder.app.adapter_common.kpoint_reference_lattice` picks the
  lattice the project grid was converged on (the recorded reference, else the
  host cell). Per row, :func:`~mufinder.app.adapter_common.require_row_label`
  and :func:`~mufinder.app.adapter_common.claim_unique_name` reject empty and
  duplicate rows, :func:`~mufinder.app.adapter_common.structure_for_row` builds
  the row's supercell structure when its matrix is non-identity,
  :func:`~mufinder.app.adapter_common.template_from_values` parses row values
  into a template, and :func:`~mufinder.app.adapter_common.prepare_row` converts
  the row structure, drops or forces the workflow-controlled values, builds the
  row template and rescales the project grid unless the row pins its own
  k-points, recording a ``KpointAdjustment`` when the grid changed.
- :func:`~mufinder.app.adapter_common.coerce_supercell_matrix`,
  :func:`~mufinder.app.adapter_common.is_identity_supercell`,
  :func:`~mufinder.app.adapter_common.is_diagonal_scaling` and
  :func:`~mufinder.app.adapter_common.supercell_label` are the one parser,
  identity test, diagonal-scaling test and label (``2×2×2``) for a 3×3
  supercell matrix, used by the adapters, the workflow widgets, the Supercell
  Editor and the Suggest Supercell dialog alike.
- :func:`~mufinder.app.adapter_common.project_convergence_parameter_values`
  turns the project defaults (functional, cut-off energy in eV, k-point grid
  rescaled to a target cell) into GUI parameter values, the lowest layer of an
  energy-barrier path's configuration.

``adapter_common`` must remain free of PySide imports; it depends only on
``workflow``, ``castep_io``, ``science``, and ``domain``.

Calculation job generation
--------------------------

Every CASTEP job MuFinder runs is generated the same way:

- Workflow expansion produces resolved ``JobSpec`` objects, the canonical
  description of a job. The CASTEP rendering adapter renders only resolved
  ``JobSpec`` objects, so workflow logic never writes CASTEP syntax.
- Structure bridging, from a domain ``Structure`` to a ``StructureSpec``, is
  separate from CASTEP rendering.
- Parameters are layered as ``InputTemplate`` objects in one explicit
  precedence order: global defaults, workflow defaults, structure-derived
  values, sweep-generated overrides, explicit user overrides (see
  ``mufinder.workflow`` under Package layers). A higher-precedence layer
  clears any lower-layer keyword or block that is mutually exclusive with one
  it sets (such as ``basis_precision`` against ``cut_off_energy``, or
  ``kpoint_mp_grid``, ``kpoint_mp_spacing`` and ``kpoints_list``).
- Per-job variation is modelled with ``JobPatch``, which carries structure,
  cell and param overrides.
- ``mufinder.workflow`` has one keyword-only ``expand_*`` function per
  workflow: convergence sweeps over ``CUT_OFF_ENERGY`` and
  ``KPOINT_MP_GRID``, muon-site sweeps over initial fractional muon positions,
  pristine and muon relaxation jobs, quantum-correction phonon jobs, hyperfine magres jobs, and
  nudged-elastic-band energy-barrier jobs.
- Job names are deterministic and filesystem-safe, and each resolved job has
  its own output directory.
- Local output writing (``mufinder.workflow.output``) writes each job's
  ``.cell`` and ``.param`` files plus a ``manifest.json`` for reproducibility
  and debugging.
- ``.cell`` files carry inline ``SPIN=...`` tokens on ``POSITIONS_FRAC`` rows
  when, and only when, spin polarization is enabled.

Shared workflow infrastructure
------------------------------

The workflow pages are built from one set of shared helpers. Each
cross-workflow concern has exactly one home; a workflow extends the helper there
rather than carrying a private copy (``AGENTS.md``, Reuse before you write).
The table below is the complete inventory of those homes, grouped by layer from
``app`` inwards; read it before adding a helper, and add a row in the same
change that creates a home. ``tests/test_agent_harness.py`` checks that every
``mufinder.*`` path in this section names a module or package under
``src/mufinder``.
``tests/test_agent_harness.py`` pins, for every private method that two or more
workflow widget modules define, how many define it. The modules are the job
workflow pages and the Magnetic Fields page and dialog modules. A module counts
once per name, however many of its classes define it. The only pinned names are
three that the Magnetic Fields page and dialogs share in name alone
(``_build_layout``, ``_load_component``, ``_refresh_preview``). No other private
method may be defined by two of these modules, and a pinned count may only fall.

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Module
     - Owns
   * - ``mufinder.app.action_errors``
     - Reporting unexpected exceptions from user-triggered actions
       (``report_unexpected_action_error``, ``run_guarded_action``,
       ``guard_action``, ``action_label_from_text``) and the application-level
       ``sys.excepthook`` fallback (``UnexpectedErrorHook``,
       ``install_unexpected_error_hook``). Logs the full traceback and shows a
       resizable warning box naming the action that failed while keeping the
       application usable, guarded against re-entrancy and off-GUI-thread
       dialog creation, and ignoring ``BlockingCallCancelled``. Shared row
       menus, delete shortcuts, workflow-table buttons, workflow controller
       submissions and removals, and the Job Dashboard dispatch through it;
       ``mufinder.main`` installs the fallback hook for ``app.exec()`` and
       uninstalls it when the event loop ends.
   * - ``mufinder.app.cluster_ui_utils``
     - The one warning box with details (``show_detailed_warning``, through
       ``set_message_box_details``): a short summary in MuFinder's words, the
       things to check as bullets, and the raw error or a long list collapsed
       under ``Details``, never leading the message. ``WarningText`` carries
       those three parts; ``format_cluster_connection_error`` builds one for
       each kind of SSH connection failure (host key not trusted or changed,
       authentication, not answering as SSH, no session), keeping a host key's
       fingerprints and advice in the summary and checks, and
       ``connection_failures_warning`` combines several clusters' failures:
       one line each on screen, and each cluster's full summary, checks and
       raw error under ``Details`` (``cluster_not_set_up_warning`` marks a
       cluster with no profile).
       Also the cluster credential prompts and the host-key trust question.
   * - ``mufinder.app.eliding_label``
     - The single-line label that elides instead of widening its parent
       (``ElidingLabel``, at the end or, for a path, in the middle), the
       combo box whose current text elides instead
       of clipping (``ElidingComboBox``), and the break points that let a
       word-wrapped label wrap a word too long for its line (``breakable``)
   * - ``mufinder.app.page_layout``
     - The navigator's ``PageStack`` and the layout shared by its pages.
       The main window attaches the empty stack to the window before
       ``PageStack.add_page`` builds each page with the stack as its parent;
       ``PageStack`` also accepts a ``minimum_page_size`` floor (scaled to text
       size) so the window keeps a stable minimum size before lazy workflow
       pages are constructed. A page built on first use is inserted before the
       next existing page in canonical stack order so stack order is independent
       of visit order. Energy Barriers goes before the Journal.

       The header every stage page and the Journal open with (``PageHeader``): the
       page's title over the line saying what it is for, with an optional
       widget on the right (the project-defaults strip, the Journal's
       controls), its text at the top however tall the page makes it. A page
       lays its content out with ``page_margins()`` and puts the header first,
       so every title sits at the same place. The title is the page's navigator
       entry: a stage page reads it from the stage catalogue (``stage_spec``,
       ``stage_info``, ``stage_group``) rather than typing it again, and
       ``tests/app/test_page_header_baseline.py`` checks the title and place
       of each. Project Home, titled with the project's name, and a comparison
       table, titled by its editable name, keep their own layouts. A page that
       runs jobs puts its run buttons, and its job-name prefix when it has one,
       in ``run_jobs_box``: one ``Run jobs`` box at the bottom of the page.
       Energy Barriers is the exception (``RUN_BOX_EXCEPTIONS`` in the same
       test): its run buttons end the ``Hops`` row, because a box under the
       table would take height from the hop viewer whenever the Job Dashboard
       lists jobs. The same test checks each job page.
   * - ``mufinder.app.workflow_table_utils``
     - Workflow row tables (``create_workflow_table``,
       ``create_tree_table`` for rows grouped under others, with the same
       stripes, row height and lines between cells,
       ``set_workflow_table_item``, ``fill_workflow_table`` for a table of
       display text, ``reapply_status_column_colors`` for refreshing status-cell
       foregrounds on theme changes, ``set_header_tooltips``, ``table_natural_width`` for the
       width that shows every column (``shortened`` counts a stretched, eliding column at a
       given width), ``balance_table_columns`` for the one rule of table columns (see Table
       columns), ``align_number_columns`` for right-aligned columns of numbers,
       ``distribute_spare_column_width`` for expanding designated flex columns
       proportionally across spare viewport width while keeping non-flex columns
       content-sized, enforcing each flex column's base or content floor so
       narrow viewports scroll horizontally without clipping (``maximum_floors``
       caps a column's floor, so a longer cell elides; ``cache_floors`` measures a
       column again only when its data changes, rows come or go, or the font or
       style changes), and preserving
       user-dragged interactive column widths (``table_natural_width`` counting
       managed columns at their floor),
       ``fit_table_height_to_rows`` for a table
       made with ``prefer_maximum_height`` that is as tall as its rows;
       ``accessible_name`` names a
       table, ``blank_row_name`` and ``row_display_name`` name a row with no
       label ``row N`` (1-based), and ``name_row_control`` names a row's own
       controls after the row), the shared row menu on a right-click, the Menu key and
       Shift+F10 (``standard_row_actions``, ``bind_row_context_menu``,
       ``KeyboardRowMenu``; ``asks_for_context_menu`` is the one test of a
       keyboard menu request, ``KEYBOARD_MENU_ECHO`` the one rule for a key
       that arrives twice and ``select_only_row`` the one way a menu
       selects its row, all three shared with the Job Dashboard; a
       ``RowMenuAction`` may carry a tooltip and a submenu), the one run
       rule (``run_blocked_reason_for_rows``: a row runs when its status is
       ready, then the page's own ``run_blocked_reason`` judges it; while no
       row can run, both Run entries and the run buttons are disabled with
       the reason as tooltip, and the Job Dashboard's ``Resubmit…``, in its
       menu and on its row buttons, uses it too; a page passes ``status_for_row`` and ``run_blocked_reason`` to
       ``standard_row_actions`` and to ``wire_job_table`` or, for a source
       table, ``SelectionFeedback``),
       the supercell column and its k-point suggestions (``SupercellColumn``),
       confirmations with action-named buttons (``confirm_destructive`` for a
       delete, remove, cancel or dismiss; ``confirm_choice`` for a
       question with other or more answers; no Yes/No buttons; the sentences
       for a removal's cancelled or kept jobs, ``cancelled_jobs_text`` and
       ``kept_jobs_text``), single-line text prompts with action-named default
       buttons (``prompt_text``, replacing ``QInputDialog.getText``), stable
       minimum width for dynamic accept buttons (``reserve_button_width``), a
       message box's details
       (``set_message_box_details``, the only caller of ``setDetailedText``: a
       ``Show details…`` / ``Hide details`` toggle that is never the default,
       so Enter presses the box's default and Space opens the details, which
       wrap and scroll in a bounded area; a resizable box keeps its size grip
       clear of its buttons and preserves a user-chosen width through toggles,
       and every box stays inside the screen's available area with long text
       scrolling so the buttons remain reachable), selection feedback
       (``SelectionFeedback``, ``selected_table_rows``), wiring a job table
       into its page (``wire_job_table`` binds the row menu, the selection
       feedback for the page's shared count label and run and remove buttons,
       with an "is this the table on show" test, and the selection refresh,
       run after the feedback or, with ``selection_changed_first``, before it;
       the ``JobTableWiring`` it returns unwires all of it, so a table can join
       or leave a page while it is open), the tabs of a page that shows one job
       table per tab (``JobTableTabs``: ``add_table``, the table on show from
       ``active_table`` and the ``on_show`` test ``wire_job_table`` takes;
       ``max_tab_chars`` caps the width of tabs the user names, cutting a long
       label short and scrolling the bar rather than shrinking short ones; Muon
       Relaxations has one tab per charge state), delete/backspace binding
       (``bind_delete_shortcuts``) and the locked-row rule
       (``workflow_row_is_locked``: rows with no job yet and ``cancelled``
       rows are editable, every other status locks the row), and energies and
       numbers in a results table (``format_energy_mev``, ``NO_VALUE_TEXT``,
       ``format_table_number``, ``format_vector_components``: rounding noise
       and ``-0`` show as ``0``). It is the only home of a job table's
       wiring: a page builds the table with ``create_workflow_table`` and
       wires it through ``wire_job_table`` or, for a source table,
       ``bind_row_context_menu`` and ``SelectionFeedback``, and opens no menu
       on a table, reads no menu key and sets no run button's state itself. The
       Job Dashboard keeps its own menu and table, sharing
       ``asks_for_context_menu``, ``KEYBOARD_MENU_ECHO`` and the run rule; the
       harness names it, each menu that is not on a job table and each run
       button that runs no job table's rows in ``JOB_TABLE_WIRING_EXCEPTIONS``.
       For asset tables, ``selected_table_asset_id`` reads the selected UUID
       and ``restore_asset_selection`` selects its row or clears the selection
       if the row is missing. The dialogs handle signals and discard prompts.
   * - ``mufinder.app.export_dialogs``
     - Exporting a file from a results view: the save dialog with a suggested
       name and per-format filters that guarantees an offered extension
       (``ask_save_path``), the one write path every export takes, which
       creates a missing folder before writing and reports a failure
       (``write_export``), the saved and failed messages
       (``report_export_saved``, ``report_export_failed``; the one place an
       export failure is worded, by ``export_failure_text``: the file named
       once, a plain reason, no error number), one menu entry
       per export format (``add_format_actions``), the DAT and text formats a
       plotted curve's data exports to (``DATA_TEXT_FORMATS``), the other
       offered formats (``CSV_FORMAT``, ``TEXT_FORMAT``, ``MARKDOWN_FORMAT``,
       ``XSF_FORMAT``), and the relaxed-structure
       flows built on them (``export_relaxed_structure`` for one file,
       ``export_relaxed_structures_to_folder`` for one file per structure in a
       chosen folder) and the host-with-muon-sites CIF flow every muon-site
       CIF export uses (``export_muon_sites_cif``). The job-folder row-menu entries every workflow table
       shows (``JobFilesMenu``: ``Open containing folder`` through
       ``open_containing_folder`` and ``Export inputs/outputs…`` through
       ``export_job_files_to_folder``), fed by the controller's
       ``job_files_exports``.
   * - ``mufinder.app.file_dialogs``
     - File and folder dialogs that open where the last one for the same
       purpose closed (``RememberedFileDialogs``): a folder remembered per
       context, such as ``open_project`` or ``load_structure``, and once for
       every dialog, in the application settings.
   * - ``mufinder.app.recent_projects``
     - The recently opened projects in the application settings, newest first
       (``RecentProjects``, which emits ``changed``), and the File menu's
       ``Open recent`` submenu built from them (``RecentProjectsMenu``).
   * - ``mufinder.app.home_page``
     - The page shown when no workflow page is (``HomePage``): the welcome
       page's cards and its five newest recent projects with no project open,
       the project home (``ProjectHomeWidget``) with one. It asks the main
       window for a new, existing or recent project, for a stage's page and
       for the Site catalogue at a site.
   * - ``mufinder.app.project_navigator``
     - The navigator panel (``ProjectNavigator``): the project's name,
       elided, over a flat list view with one delegate. ``navigator_rows``
       builds its rows (``NavigatorRow``) from the stage catalogue:
       ``Project Home``, ``Journal`` and ``Photo album``, each phase of ``STAGE_PHASES`` as a
       heading that cannot be selected and that the arrow keys step over, a
       group's stages one step in under the group's row, and each stage's saved
       workspaces and comparison tables one step in under it. Stage and group
       rows carry the seal of their status from ``stage_statuses``
       (``workflow_stage_icon``), joined by a rail within a phase; the colours
       and sizes are ``navigator_colours`` and ``NAVIGATOR_METRICS`` in
       ``mufinder.app.theme``. The ``Host Structure`` row has a second, muted
       line (``NavigatorRow.detail``, ``navigator_detail_font``) naming the
       active host from ``active_host_entry`` in
       ``mufinder.services.project_service``, without its date; the full entry
       is in its tooltip and accessible text. ``refresh`` takes the project and its
       ``ProjectSummary`` and keeps the current row by route. The user's choice
       of row emits its route (``route_selected``, or ``home_requested`` for
       ``Project Home``); the main window resolves routes through
       ``mufinder.app.page_registry``, shows the
       page and sets the current row with ``set_current_route``, which emits
       nothing. Workspace rows have a context menu that asks for their
       deletion. ``Site catalogue…``, fixed below the list and enabled with a
       project open, emits ``site_catalogue_requested``.
   * - ``mufinder.app.muon_sites_dialog``
     - The Site catalogue (``MuonSitesDialog``, a ``StructureViewerDialog``)
       and its opener (``SiteCatalogueController``). The dialog lays out what
       ``mufinder.services.stopping_sites`` returns: the rows
       (``site_browser_rows``), the filter and its stored state, the choices,
       sort keys, count text, use links and the survey layer it hands its
       ``CellSurveyWidget``; renames and notes go through
       ``rename_stopping_site`` and ``set_site_notes``, and reclassification
       through ``mufinder.services.site_reclassification``. For unrelaxed UEP sites
       the facts panel shows ``UNRELAXED_SITE_NOTE`` above the facts card (plus
       any coordinate-frame warning on an unverified generated UEP site) and
       omits ``Relaxed with``. In select mode
       (``choose_sites`` with a ``SiteSelectionRequest``) it chooses sites
       for a page instead: a leading check column, the pinned sites the page
       can use and does not list yet ticked (``preselected_sites``),
       ``Can be used here`` hiding the rest or greying them with the reason
       (``site_selection_reason``, respecting ``allow_unrelaxed`` and
       ``allow_already_selected``), an accept button that counts the chosen
       sites, and no rename, notes, links or stored filter; it returns the
       chosen source keys (``SiteChoice``). The dialog builds the table, facts
       panel and link list before installing the event filters for Space in
       select mode and for fitting links when the panel resizes. It is modal and records
       what it changed (``changed``) and the page a ``Used in`` link asked for
       (``requested_route``). The controller owns ``View > Site catalogue…``
       (Ctrl+L), opens the dialog from it, the navigator's button and the
       project home's ``Muon sites found`` table through ``run_guarded_action``,
       persists the project's ``ui_state`` when the dialog changed something,
       and then shows the requested page and selects the row
       (``select_rows_for_keys``), or says on the status bar that the row is
       gone. While open, the dialog compares ``stopping_sites_state`` once a
       second and reloads its rows when a record changed, keeping the filters
       and selection; it stores the filters only when the user changed them,
       so a visit that changes nothing saves nothing. A hidden
       ``QOpenGLWidget`` in the survey lets Qt choose the dialog's surface
       before ``exec()``, so adding the OpenGL interactor does not recreate
       the window and end the modal loop. The survey's viewer is
       built after the dialog's first paint
       (``CellSurveyWidget.viewer_created``) and the dialog then resets its Tab
       order.
   * - ``mufinder.app.host_switch``
     - The question asked before the active host changes
       (``confirm_host_switch``, through ``confirm_choice``), only when
       ``ProjectService.host_work`` (``HostWork``) finds a job, site or saved
       supercell of the current host; the new host is named by ``host_entry``.
       The main window asks it after the site-generation controller's
       ``blocks_host_change`` refusal.
   * - ``mufinder.app.navigator_panel``
     - The splitter between the navigator and the page area
       (``NavigatorPanel``) and the navigator's width: the width a new window
       opens at, read from its ``QSettings`` key, and the width the user drags
       the handle to, saved when the window closes. A window too narrow for the
       saved width squeezes the navigator without changing what is saved. It
       is the one place that decides whether the navigator shows: with a project
       open (``set_project_open``) and ``View > Project navigator``
       (``toggle_action``, Ctrl+B) checked. Each project starts with the
       action checked. Hiding the navigator while it has
       focus moves focus to the page; showing it focuses its list. The main
       window builds it and wires it; it holds no other logic for the panel.
   * - ``mufinder.app.project_pages``
     - ``ProjectPages`` and ``PageSlot`` own the workflow and project pages built
       on first use (Host Structure, Convergence Testing overview and sweeps,
       Pristine Relaxation, UEP, Muon Generation, Muon Relaxations, Muon Sites,
       Hyperfine Coupling, Magnetic Fields and Quantum Corrections). Each page
       inserts into ``PageStack`` in canonical order ahead of the Job Dashboard
       in Tab order and restores the current document's state before connecting
       form-edit signals, so visiting a clean project never marks it dirty.
       Muon Generation applies the saved form to the host at project open, then
       applies any host switches in order so the selected element and spacing
       follow the host. Both Magnetic Fields tabs share a page. Workflow job
       controllers stay registered from startup with ``LazyView`` handles, so
       background job completion, recovery, project switches, dashboard
       refreshes and shutdown update or close only built pages without
       constructing unvisited ones.
   * - ``mufinder.app.page_registry``
     - The declarative navigator route-to-page registry (``PageRegistry``,
       ``PageEntry``): maps static routes (route strings or ``WorkflowStage``
       values resolved through ``stage_spec`` in ``mufinder.domain.workflows``),
       optional sub-tab aliases with a ``navigator_route`` (such as
       ``magnetic_fields:polarisation`` and legacy ``polarisation`` targeting
       ``magnetic_fields``), and dynamic child-workspace route resolvers
       (relaxation-analysis workspaces, comparison tables) to eager or lazy page
       widgets and optional ``on_show`` callbacks. ``resolve`` / ``activate``
       drive navigator selection with a fallback page for unknown routes,
       ``navigator_route_for`` resolves a route to its highlighted navigator
       item, and ``widget_for`` looks up static stage widgets without running
       ``on_show`` (for Job Dashboard open-in-stage row selection).
   * - ``mufinder.app.decimal_input``
     - Typed decimal fields (``DecimalLineEdit``): a validated range, decimals
       and notation (``standard_notation`` refuses exponents), and an optional
       ``caption`` shown faintly inside the field before the text, set up in one
       call, with the typed text kept as given for forms that read the text and
       a ``QDoubleSpinBox``-like value API for those that do not. A page's
       vector row (``VectorInput``) is three of them named ``<name> x`` to
       ``<name> z``, where an empty box reads as zero, a component that is not
       a number is refused by name and a malformed saved vector shows zeros;
       the Magnetic Fields dialogs use it.
   * - ``mufinder.app.fact_card``
     - A rounded card of facts (``FactCard``): groups of captioned values,
       each a small muted caption over its value (``set_groups``). The groups
       share one line, a hairline between each two, when they fit; spare width
       widens the gaps evenly up to twice their size, and a long value is
       shortened in the middle, down to a minimum, before the line breaks.
       Otherwise each group takes a line of its own, wrapping fact by fact,
       with no hairlines. Values can be selected, and each value's accessible
       description is its caption and value. A message alone
       (``set_message``) is shown without the card's frame. The Host
       Structure page shows the host's facts in two groups.
   * - ``mufinder.app.icons``
     - Every icon in the app. A page asks for a role (``icon("remove")``,
       ``disclosure_icon(expanded)``, ``job_state_icon(word)``), never a file;
       the module maps each role to a Lucide outline SVG bundled in
       ``mufinder/assets/icons`` and tints it from the theme palette when it
       paints: the text colour, the muted text colour for quiet help, a job
       state's colour for the dashboard summary, the theme's ``warning`` and
       ``danger`` colours for the warning and error icons, and
       ``text_disabled`` for a disabled control. Row removal, the Job
       Dashboard's dismiss and a line edit's clear button share the × icon.
       An icon shown on its own, not on a button (the Journal card's chevron),
       is an ``IconLabel``. The stage seals (``workflow_stage_icon``) are the
       only glyphs drawn in code. No page takes an icon from the desktop theme
       or ``QStyle``: the base style in ``mufinder.app.theme`` answers Qt's own
       requests, every message box's and a line edit's clear button, with the
       family's icons.
   * - ``mufinder.app.help_bubble``
     - The help icon that explains a control in place (``help_button``): a
       small muted glyph at body-text height, flat until hover
       (``style_inline_help_button`` in ``mufinder.app.theme``), its text as a
       tooltip on hover and in a selectable bubble (``HelpBubble``)
       on click, Space or Enter, closed by Escape or a click elsewhere; in a
       dialog with a default button Enter presses that button instead. It is
       a tab stop with an accessible name saying what it explains. Help that
       needs a dialog keeps its own buttons.
   * - ``mufinder.app.wrapping_layout``
     - The row layout that wraps its items onto further lines when the width
       runs out (``WrappingRowLayout``), with the widest item as its minimum
       width. The structure viewer's toolbar and the
       Host Structure page's propagation-vector row use it.
   * - ``mufinder.app.structure_meshes``
     - The meshes a 3D structure view draws: atom spheres and their detail by
       atom count, bond tubes, spin arrows, line-overlay segments and arrowheads,
       diamonds and the cell outline. One call to a builder makes one mesh of
       every object it is given. The caller supplies any colours, to the builder
       or to the actor that draws the mesh, so no builder reads the theme or a
       widget.
   * - ``mufinder.domain.photos``, ``mufinder.science.photo_scene``,
       ``mufinder.app.photo_renderer``, ``mufinder.app.photo_canvas``,
       ``mufinder.app.photo_mode_dialog``, ``mufinder.app.photo_style_panel``,
       ``mufinder.app.photo_lighting_controls``, ``mufinder.science.photo_lighting``,
       ``mufinder.app.photo_spin_panel``, ``mufinder.app.photo_surface_panel``,
       ``mufinder.app.photo_polyhedra_panel``, ``mufinder.science.photo_polyhedra``,
       ``mufinder.science.photo_spins``, ``mufinder.science.photo_surfaces``,
       ``mufinder.services.photo_editing``, ``mufinder.science.photo_contents``,
       ``mufinder.domain.figure_text``, ``mufinder.science.photo_labels``,
       ``mufinder.app.photo_notes``, ``mufinder.app.photo_text_panel``,
       ``mufinder.app.photo_export``, ``mufinder.persistence.photo_codec``,
       ``mufinder.services.photos``, ``mufinder.app.photo_album_page``,
       ``mufinder.app.photo_album_controller``
     - Photo mode. ``PhotoScene`` is a figure's own copy of the atoms, markers and
       cell (``AtomicStructureViewer.photo_scene`` makes it), ``PhotoCamera`` the
       view of it on a page measured in mm. ``PhotoEdits`` holds every style and what
       is hidden, ``PhotoEditor`` changes it in steps that can be undone, and
       ``photo_scene.drawing`` makes the ``PhotoDrawing`` of a scene and its edits,
       bonds included; ``photo_contents`` finds the atoms within the boundary, the
       molecules completed across it and what bonds. A page whose viewer shows where the
       atoms were before a relaxation gives that point overlay an ``UndistortedAtoms``,
       and ``photo_scene.undistorted_atoms`` makes the figure's translucent layer of it.
       ``photo_scene`` also has the
       camera's arithmetic, its rotation angles (``at_angles``, ``view_angles``) and picking.
       ``PhotoNotes`` in the edits is the figure's text: ``figure_text.text_runs`` reads its
       markup, ``photo_labels.drawn_notes`` settles what the legend and labels say, and
       ``photo_notes`` paints them as vectors, in mm.
       ``photo_spins`` makes the arrows of the atoms' moments, and ``photo_polyhedra`` the
       faces and edges of coordination polyhedra. ``photo_lighting`` turns the figure's
       ``PhotoLighting`` into lamps, surface finish and the contact shades of atoms and bonds,
       for ``PhotoRenderer`` and the legend; ``PhotoLightingControls`` sets it. ``photo_surfaces`` holds and
       checks isosurface meshes: a viewer hands over those that ``set_isosurfaces`` was given a
       ``name`` for.
       ``PhotoStylePanel``, ``PhotoTextPanel``, ``PhotoPolyhedraPanel``, ``PhotoSpinPanel`` and
       ``PhotoSurfacePanel`` are
       the controls for the edits. ``PhotoRenderer`` draws
       the drawing off screen to a transparent image of any size; ``PhotoCanvas``
       lays the image and the axis triad out on the page, for the screen and for
       export, and holds the selection; ``photo_export`` writes the page as PDF, SVG, PNG or
       TIFF; ``PhotoModeDialog`` is the window. Figures use ``PAPER_COLOURS`` in both themes.
       ``PhotoFigure`` is all of that for one figure, and ``photo_codec`` writes it into a
       ``Photo``, a record of the document. ``PhotoAlbumController`` keeps photos and runs
       the ``Photo album`` page; a structure viewer finds it with ``album_of``, from any
       page or dialog of the project window. ``ProjectService.save_photo`` writes one photo
       and nothing else, once a project that opening upgraded has been saved whole.
       A window that stays open beside other pages names its page in
       ``PAGE_ROUTE_PROPERTY``. ``PhotoScene.sources`` are the records the atoms were copied
       from: a viewer's page names them with ``sources`` in ``set_structure`` and
       ``set_point_overlays``, ``services.photo_sources`` links, checks and updates them, and
       ``science.photo_update`` matches the atoms. Thumbnails and the points of isosurfaces are
       files in ``photos/<id>/``, which only ``services.photos`` writes and deletes.
   * - ``mufinder.app.viewer_dialog``
     - Dialogs that show a 3D structure viewer (``StructureViewerDialog``):
       each viewer registered with ``hold_viewer`` is shut down once, when the
       dialog finishes or closes. ``release_viewer_dialog`` and
       ``consume_viewer_dialog`` shut down any remaining viewers and schedule
       deferred Qt deletion (``deleteLater``) after a modal caller has consumed
       the dialog's result, tolerating already-destroyed Qt dialogs and test
       doubles without those methods.
   * - ``mufinder.app.structure_render_guard``
     - Deciding whether a page's 3D viewer needs a structure again, by content
       rather than identity: the geometry fingerprint, the snapshot of the
       properties the viewer draws (spins, atom colours, periodicity), and
       ``ViewerStructureCheck``, which tells a page whether the geometry, the
       spins alone or other viewer properties changed since its viewer was
       last given a structure (Generation, the Project Home cell survey, the
       relaxation clustering dialog and the magnetic structure builder).
       Host Structure folds ``viewer_structure_fingerprint`` into its own
       check, which also covers the atom table and the facts card.
   * - ``mufinder.app.result_notes``
     - Notes shown beside magnetic results on more than one page: the hidden
       note on results calculated at an unrelaxed UEP site
       (``unrelaxed_results_note``) and the hidden note on stored results
       calculated with an older method (``older_method_results_note``).
   * - ``mufinder.app.magnetic_field_widget``
     - The Magnetic Fields page (``MagneticFieldWidget``), presenting a shared
       header with launchers for the magnetic structure and sample managers
       above a two-tab workspace: ``Local fields`` (a unified 8-column
       ``Field calculations`` table with ``Label``, ``Site``,
       ``Magnetic structure``, ``Sample``, ``Status``, ``|B| (T)``,
       ``Parameters`` and per-row remove, row selection and context actions,
       ``Simulate polarisation…`` hand-off, and a bottom ``Run calculations``
       card) and ``Polarisation`` (an embedded ``PolarisationTabWidget``). The
       page delegates ``Local fields`` orchestration to
       ``mufinder.app.magnetic_fields_controller``, ``Polarisation``
       orchestration to ``mufinder.app.polarisation_controller``, and opens its
       dialogs from their own modules: the Magnetic Structure Builder editor
       panel (``mufinder.app.magnetic_structure_builder``, providing
       ``MagneticStructureBuilderPanel`` embedded inside
       ``MagneticStructureManagerDialog``), with its texture dialog
       (``mufinder.app.magnetic_texture_dialog``); the row-configuration,
       contact-shell, manual-site and hyperfine-picker dialogs
       (``mufinder.app.magnetic_field_configure_dialog``); the non-modal row
       results window (``mufinder.app.magnetic_field_results_dialog``); the
       field-distribution plot (``mufinder.app.magnetic_field_distribution_dialog``);
       the 3D sample preview canvas and shared demagnetizing-sample helpers
       (``mufinder.app.demagnetizing_dialogs``, beside
       ``mufinder.app.sample_photo_dialog``); and the dipolar-tensor and
       nuclear-width dialogs (``mufinder.app.magnetic_analysis_dialogs``). The
       standalone project-asset dialogs for Magnetic Fields live in
       ``mufinder.app.magnetic_structure_manager_dialog``
       (``MagneticStructureManagerDialog``) and
       ``mufinder.app.sample_editor_dialog`` (``SampleEditorDialog``). The
       dialogs never import the page. Its calculations run off the GUI thread
       through ``mufinder.services.magnetic_field_calculation`` and
       ``mufinder.app.blocking_call``.
   * - ``mufinder.app.magnetic_fields_controller``
     - Orchestration controller (``MagneticFieldsController``,
       ``MagneticFieldsDeps``) for the ``Local fields`` tab of Magnetic Fields:
       row CRUD (``Add sites…`` through the Site catalogue,
       ``Add manual site…``, inline label rename, multi-row magnetic-structure
       and sample assignment, single/multi-row ``Configure…``, duplicate and
       confirmed removal), project-asset manager launchers, off-GUI-thread batch
       calculations with confirmed cancellation, non-modal
       ``MagneticFieldResultsDialog`` lifecycle (reuse, live refresh, and close
       on row removal, host switch or project close), ``Dipolar tensor…`` and
       ``Nuclear widths…`` secondary analyses, failure inspection and
       ``Simulate polarisation…`` hand-off to ``PolarisationController``.
   * - ``mufinder.app.polarisation_tab_widget``
     - The ``Polarisation`` tab widget (``PolarisationTabWidget``) embedded in
       ``MagneticFieldWidget``: presents the 7-column
       ``Polarisation simulations`` table (``Label``, ``Sources``,
       ``Experiment``, ``Relaxation``, ``Status``, ``Parameters`` and per-row
       delete) with inline label editing, theme-aware status colouring,
       double-click to open plots, row context actions, Delete/Backspace
       shortcuts, an action bar (``New simulation…``, ``Duplicate``,
       ``Open plot``, ``Export data…``, ``Delete selected`` and
       ``Recalculate``), and two empty states (no completed local fields, with a
       ``Go to Local fields`` button, and completed fields with no simulations).
   * - ``mufinder.app.polarisation_controller``
     - Orchestration controller (``PolarisationController``,
       ``PolarisationControllerDeps``, ``register_magnetic_fields_routes``) for
       the ``Polarisation`` tab of Magnetic Fields: creating simulations from
       ``New simulation…`` or ``Simulate polarisation…`` via
       ``PolarisationConfigureDialog``, editing in place or saving as new,
       instant duplication, inline renaming, off-GUI-thread single and batch
       computation/recalculation with cooperative cancellation, confirmed
       deletion, CSV/Markdown export through ``mufinder.app.export_dialogs``,
       and per-simulation non-modal ``PolarisationResultsDialog`` lifecycle
       (auto-open on creation, reuse, live refresh, and close on deletion, host
       switch or project close).
   * - ``mufinder.app.magnetic_field_configure_dialog``
     - Magnetic Fields row-configuration dialogs: the contact-shell override
       dialog (``ContactShellDialog``), the manual muon-site entry dialog
       (``ManualMuonSiteDialog``), the Hyperfine Coupling result picker
       (``HyperfineResultPickerDialog``), and the single-row / ``<mixed>``
       multi-row parameter dialog (``MagneticFieldConfigureDialog``), which
       builds :class:`~mufinder.services.magnetic_field_rows.MagneticFieldRowPatch`
       updates applied through ``mufinder.services.magnetic_field_rows``.
   * - ``mufinder.app.magnetic_field_results_dialog``
     - Non-modal Magnetic Fields row results window
       (``MagneticFieldResultsDialog``) displaying commensurate grouped and
       per-image tables, term-by-term breakdowns, incommensurate ``p(|B|)``
       distributions via ``mufinder.app.magnetic_field_distribution_dialog``,
       CSV/Markdown and plot exports, and secondary launchers for dipolar
       tensors and nuclear widths.
   * - ``mufinder.app.polarisation_configure_dialog``
     - Three-stage modal configuration dialog (``PolarisationConfigureDialog``)
       for creating and editing polarisation simulations across clickable
       numbered stages (``1. Field sources``, ``2. Experiment``,
       ``3. Relaxation and window``) with ``← Back`` / ``Next →`` stepping,
       a persistent single-line live summary footer, bounded inline source-weight
       percentage shares and provenance/legacy warnings, progressive lab-frame
       experiment and orientation controls (with immediate Stage 2 auto-switch
       feedback), fast host nuclear-isotope validation with lazy Stage 3
       per-source nuclear width previews (``nuclear_sigma_summary``), mutually
       exclusive dynamics with live grain-field isotropy warnings via
       ``sources_grain_isotropy_warning``, and dirty-draft dismissal confirmation.
   * - ``mufinder.app.polarisation_results_dialog``
     - Non-modal Polarisation results window (``PolarisationResultsDialog``)
       displaying a ``FactCard`` header (sources with normalised weights,
       experiment, relaxation, and recorded automatic numerics), conditional
       status/warning banners, an embedded ``PlotFrame`` with ``P(t)`` (smart
       ~20-period initial zoom and checkable ``Full window`` toggle) and
       Fourier spectrum (with secondary ``B`` axis) restyled in place across
       theme changes, ``Configure…`` and ``Recalculate`` signals, and
       ``Export data…`` through ``polarisation_export_table``.
   * - ``mufinder.app.magnetic_component_dialogs``
     - The unified magnetic component dialog (``MagneticComponentDialog``), the
       per-atom phase dialog (``AtomPhaseDialog``), the propagation-vector basis
       dialog (``QBasisDialog``), and what the Magnetic Fields dialogs share:
       the eliding atom-target selector (``AtomTargetCombo``,
       ``atom_target_label``, ``resolve_atom_target``), the component table
       (``MagneticComponentTable``), the q-basis table helpers
       (``create_q_basis_table``, ``fill_q_basis_table``,
       ``configure_editable_q_basis_table``, ``apply_q_basis_table_edit``,
       ``parse_q_vector_text``, ``q_vector_text``), the direction and decimal inputs
       (``direction_inputs``, ``direction_group``, ``decimal_value``,
       ``unit_direction``, ``set_direction_inputs``) and the labels and tooltips
       of atom selectors, components and moments (``selector_label``,
       ``selector_tooltip``, ``component_kind_label``, ``component_q_label``,
       ``component_moment_label``, ``component_moment_tooltip``).
   * - ``mufinder.app.relaxation_analysis_widget``
     - The Relaxation Analysis page (``RelaxationAnalysisWidget``), its job
       picker (``RelaxationAnalysisJobDialog``) and the out-of-date grouping
       note helper (``grouping_out_of_date_note``). The page opens its two
       analysis dialogs from their own modules: the clustering dialog
       (``mufinder.app.relaxation_clustering_dialog``, holding
       ``RelaxationClusteringDialog``, the worker thread for tolerance scans,
       connected-component graph packing and shared Wyckoff/energy table
       formatters) and the host-ion displacement dialog
       (``mufinder.app.displacement_analysis_dialog``, holding
       ``DisplacementAnalysisDialog``). Neither dialog imports the page; both
       workspace state construction and display naming live in
       ``mufinder.services.analysis_workspaces``.
   * - ``mufinder.app.selection_snapshot``
     - Targeting for in-row controls (``SelectionSnapshotPushButton``,
       ``SelectionSnapshotToolButton``, ``resolve_target_keys``): which rows an
       in-row button acts on when its row is, or is not, part of a multi-row
       selection, and the three-way prompt, which names each choice that does
       more than the action (``consequence``). ``RowControlsCell`` holds several
       controls in one cell, and ``RowControlsTable``, a ``TabStopTable``, moves
       Up and Down between rows' controls and passes focus on when a row leaves.
   * - ``mufinder.app.table_keyboard``
     - The keyboard path through a table (``TabStopTable``): one Tab stop
       however many rows it has. Tab goes from the table through the current
       row's cell controls and on out of it, Shift+Tab comes back the same way,
       and the arrow keys move between cells. Every table in ``mufinder.app``
       is a ``TabStopTable`` or a subclass, directly or through
       ``create_workflow_table``; a plain ``QTableWidget`` walks its cells on
       Tab and never leaves. The Tab order every dialog gets from its layouts
       (``set_screen_tab_order``, applied by ``install_screen_tab_order``), the
       screen reading it is tested against (``screen_tab_order``), ``is_tab_stop``,
       the chosen option as an exclusive group's one stop
       (``keep_tab_on_chosen_option``) and the one exception marker
       (``keep_own_tab_order``); see Keyboard
       baseline. No dialog sets its own Tab order.
   * - ``mufinder.app.blocking_call``
     - Running a blocking call off the GUI thread with the caller's
       synchronous semantics (``run_blocking_call``): user input is held back,
       a busy dialog appears once the call takes noticeably long, and a
       cancellable call raises ``BlockingCallCancelled`` and sets the caller's
       ``cancel_event``, which a calculation polls as its ``should_cancel`` to
       stop early; a cancelled call's result or error is dropped. Filesystem retries,
       keyring password lookups, polarisation simulations, the Magnetic
       Fields calculations and the file copies of a relaxation import use it. ``wait_for_event`` waits the same way, up
       to a time limit, for work already running on another thread; closing
       the window waits for the cluster worker with it.
   * - ``mufinder.app.pyvista_import``
     - Importing PyVista, pyvistaqt and VTK on a worker thread
       (``start_pyvista_import``), which ``mufinder.main`` starts once the main
       window shows, so the first 3D view does not freeze it. The thread only
       imports modules; widgets and OpenGL contexts are made on the GUI thread,
       where a timer notices the import ending. Structure viewers and the cell
       survey build no render window while it runs (``pyvista_import_running``):
       they are called back when it ends, whether it succeeded or failed
       (``call_after_pyvista_import``, used through ``wait_to_build_interactor``
       in ``mufinder.app.atomic_structure_viewer``). The demagnetising sample
       preview and Photo mode do not wait this way: opened during the import,
       they block the GUI thread until it ends.
       A failed import is reported by the first 3D view, which imports PyVista
       again.
   * - ``mufinder.app.self_test``
     - Checking that a packaged application is complete (``run_self_test``,
       behind ``mufinder --self-test``). It loads the third-party modules
       MuFinder imports only once a feature is used (``LAZY_MODULES``) and every
       VTK module in the bundle, reads ASE and spglib data, and draws a structure.
   * - ``mufinder.app.gui_garbage_collector``
     - Freeing reference cycles on the GUI thread only
       (``GuiGarbageCollector``, ``install_gui_garbage_collector``). Automatic
       collection is off; a GUI-thread timer collects once a generation's
       threshold is passed. A cycle freed on a worker thread can run
       ``QObject::~QObject`` there and deadlock against the GUI thread over
       the GIL and Qt's object locks. ``mufinder.main`` starts it with the
       application, the screenshot renderer with its own and the test
       session's ``qapp`` fixture with the shared one; worker threads never
       call ``gc.collect()`` or hold the only reference to a Qt object.
   * - ``mufinder.app.text_editing``
     - Model-to-form text refreshes (``refresh_line_edit``) preserve focus,
       cursor, selection and pending typing. A successful ``editingFinished``
       clears the pending flag for fields that commit on leaving; fields
       committed by an action use ``commit_on_finish=False`` and acknowledge
       the saved text on their next refresh. Invalid intermediate text remains
       protected after focus leaves. Explicit loads and resets force replacement.
       ``DecimalLineEdit.refresh_value`` and ``VectorInput.set_value`` with
       ``preserve_edits`` use this same helper. The Host Structure page,
       Relaxation Analysis workspace names and Energy Barriers maximum path
       length use it on dashboard refreshes.
       The paste shortcut in editable text widgets
       (``TextEditingShortcutFilter``, ``install_text_editing_shortcuts``):
       V with Control or Meta pastes into the focused line edit, text edit,
       plain text edit or editable combo box unless it is read-only or
       disabled. The filter follows ``QApplication.focusChanged`` onto the
       focused text widget and its completer popup, when it has one, and is never installed on
       the application, so other events stay out of Python. ``mufinder.main`` installs it with the application.
   * - ``mufinder.app.workflow_row_widget``
     - The label-keyed row-table widget base that pristine relaxation, muon
       relaxation and UEP subclass (``RowTableWidget``, and
       ``RelaxationRowTableWidget`` for the two geometry relaxations; see Row
       table widgets), and the source-keyed table base that quantum
       corrections, hyperfine coupling and energy barriers subclass
       (``SourceTableWidget``, with ``source_row_is_configurable`` and
       ``reapply_source_row_colors`` hooks, and ``RelaxedSiteSourceTableWidget``
       for the two whose sources are relaxed muon sites; see Source table
       widgets). Also
       the confirmation of a removal through a controller (``RowRemover``),
       which counts the jobs it cancels (``confirm_removal_with_jobs``), for
       the row tables, the relaxed-site source tables and the Energy Barriers
       path table.
   * - ``mufinder.app.sweep_convergence_widget``
     - The sweep-keyed widget base that the cutoff and k-point convergence
       widgets subclass (``SweepConvergenceWidget``; see Sweep convergence
       widgets), parametrised by a ``SweepKeyCodec`` from
       ``mufinder.app.convergence_types``, which also builds a sweep's shared
       parameters and override groups (``shared_sweep_params``,
       ``group_sweep_overrides``).
   * - ``mufinder.app.workflow_parameters``
     - Parameter specs per workflow stage
       (``build_workflow_parameter_surface``,
       ``geometry_relaxation_parameter_specs``, ``clone_spec_for_workflow``,
       ``with_parameter_defaults``, ``without_unset_optional_bools``),
       the shared-row ordering, schema and project defaults
       (``workflow_default_params``, ``drop_default_conflicts``,
       ``drop_explicit_conflicts``, ``seed_xc_functional_default``,
       ``seed_cutoff_energy_default``),
       sanitising and restoring persisted parameter values
       (``sanitize_parameter_mapping``, ``restore_structured_value``), the
       values rows edited together share or differ on
       (``shared_parameter_values``, ``mixed_parameter_names``, which
       compares through ``differing_parameter_names`` in
       ``mufinder.castep_io.gui_metadata``) and the
       species-keyword options of a structure (``structure_species_options``,
       ``merge_species_options``).
   * - ``mufinder.app.workflow_config_codecs``
     - The persistence codecs for each workflow's stored
       ``CalculationDefinition.parameters["configuration"]``
       (``serialize_*_config`` and ``deserialize_*_config`` for UEP, pristine
       relaxation, muon relaxation and convergence),
       ``normalized_supercell_matrix``, the pristine, muon and UEP row
       signatures (``pristine_relaxation_row_signature``,
       ``muon_relaxation_row_signature``, ``uep_row_signature``,
       ``normalized_parameter_values``), the
       muon row key ``"{charge prefix}:{label}"``
       (``muon_relaxation_row_key``, encoded by ``charge_qualified_row_key``
       in ``mufinder.domain.charge_states``, the one
       encoder every reader of a muon row uses) and the keys a stored relaxation row
       answers to (``stored_row_keys``), and the per-row
       ``configuration["row_settings"]`` entries of the source-keyed workflows
       (``workflow_row_configuration``, ``workflow_row_configuration_exists``,
       ``num_farms_from_extras``, ``row_settings_payload``,
       ``batch_row_payload``, ``store_workflow_row_configuration``), with the
       most farms a row can ask for (``MAX_FARM_COUNT``), which
       ``num_farms_from_extras`` holds a saved count to and both Farms spin
       boxes take through ``label_farm_count``. The stored entry itself is
       read by ``row_settings_entry`` in ``mufinder.services.project_document``, and
       ``MAX_FARM_COUNT`` and ``num_farms_from_extras`` live there too, so a
       service reads a row's farms by the same rule; this module re-exports
       them. It sits
       in ``app`` because the configuration dataclasses and
       ``restore_structured_value`` do.
   * - ``mufinder.app.workflow_dialogs``
     - The row parameter dialog (``run_row_parameter_dialog``, driven by a
       ``RowParameterRequest`` and returning a ``RowParameterResult``), the
       source tables' Configure dialog runner (``run_source_configure_dialog``,
       driven by a ``SourceConfigureRequest`` and returning a
       ``SourceConfigureResult``), the line every parameter dialog opened from
       a job table starts with, naming its rows (``included_rows_text``), the
       workflow configure dialogs and the label of their farm-count control
       (``FARM_COUNT_LABEL``, ``label_farm_count``).
   * - ``mufinder.app.param_dialog``
     - The CASTEP parameter dialog the configure dialogs build on
       (``ParameterDialog``).
   * - ``mufinder.app.adapter_common``
     - GUI value dict to ``InputTemplate``, k-point rescaling for supercell
       rows, the adapters' shared expansion prologue, supercell-matrix parsing
       and labels, and the ``AdapterExpansion`` return shape (see Workflow
       adapters).
   * - ``mufinder.app.workflow_submission``
     - Row submission planning, ``effective_row_status``, the submittable
       row statuses (which are also the configurable ones,
       ``CONFIGURABLE_WORKFLOW_ROW_STATUSES``) and the job states Resubmit
       accepts (``RESUBMITTABLE_JOB_STATES``).
   * - ``mufinder.app.jobs_controller``
     - Carrying out job actions (``JobsController``): local and cluster
       submission with their dialogs, the cluster connection and the waits on
       the cluster worker, resubmission (through the job's workflow row),
       the continue-or-start-again question, Continue relaxation,
       cancel, inspect, ``Check now`` and dismiss; the local and cluster runner
       signals, the check of every active job, and the status bar's cluster
       widgets (``ClusterQueueStatus``). Every change of job state goes
       through ``JobExecutionController`` or ``ProjectService``; what it needs
       from the window comes through ``JobsControllerDeps``, and workflow-specific
       queries (task farming, continuation, artifact validation, result building)
       dispatch through the registered ``WorkflowJobController`` hooks rather
       than branching on workflow ``calc_type`` strings.
   * - ``mufinder.app.job_dashboard``
     - The Job Dashboard tray's contents (``JobDashboard``): the jobs table,
       its status and runtime cells, each row's three action slots, the
       context menu, ``Show dismissed``, the Delete and Backspace keys, and
       the Cancel and Dismiss confirmations. It decides which action applies to
       which job and emits the confirmed action; it changes no job itself. It
       owns the state filter (``set_state_filter``): a job the filter leaves out
       has no row (``jobs_in_states``). It emits the listed jobs' counts by
       state, the filtered states included at 0 (``job_status_counts`` in
       ``mufinder.services.job_monitoring``), the filter as it changes and the
       height its rows need, for the tray. ``ClusterQueueStatus`` holds the status
       bar's cluster widgets.
   * - ``mufinder.app.job_dashboard_tray``
     - The Job Dashboard tray (``JobDashboardTray``): the bottom-only dock, its
       header strip (``JobDashboardHeader``: the collapse toggle, the job
       summary, the selection hint and ``Show dismissed``), the summary's count
       toggles and ``Show all`` (``JobSummary``), which ask the dashboard for a
       state filter and expand a collapsed tray on a tick, the collapsed and
       expanded states with Ctrl+J (keeping a user-dragged height across folds,
       unfolds and emptying/reopening, and distinguishing app-initiated page
       reveals from user folds), starting each project at strip height, fitting the
       expanded tray to its rows under a share of the window's height, and
       ``ClippablePageArea``, the page stack's frame that lets the page be
       clipped while the tray needs its room without changing the window's
       minimum size. The main window builds it and wires it; it holds no
       other logic for the tray.
   * - ``mufinder.app.seasonal_decorations``
     - The release season's decorations (``SeasonalDecorations``) and their
       ``View`` submenu: ``SnowBank``, one cached pixmap along the dashboard
       dock's top edge, and ``SnowFlurry``, which redraws only around its flakes,
       because falling snow makes Qt redraw every widget under it. The flurry
       starts once the window has settled after a project opens and PyVista is
       imported, so building the first 3D viewer does not use it up or stall it,
       and ends after ``FLURRY_SECONDS``.
       Both lie over the window outside its layouts and let the mouse through,
       also when a 3D viewer has turned them into native views.
       Neither covers a 3D view that VTK draws straight to the screen
       (``screen_painted_region`` in ``mufinder.app.atomic_structure_viewer``),
       where Qt can blend nothing. The season is ``mufinder.release_season``,
       stamped in each version-bump commit unless it is ``none``, never the
       user's clock.
   * - ``mufinder.app.settings_values``
     - Reading application settings that ``QSettings`` may hand back as text:
       ``read_bool_setting``, used wherever a saved flag is read.
   * - ``mufinder.app.workflow_controllers.base``
     - The submit, materialize, result and refresh cycle (see Workflow
       controllers), uniform lifecycle and routing hooks (``route``,
       ``refresh_view``, ``clear_runtime_state``, ``close_dialogs``,
       ``task_farming_for_job``, ``row_task_farming``, ``row_is_continuable``,
       ``continue_job``), controller lookup helpers (``owning_controller``,
       ``controller_for_stage``), ``dedupe_jobs`` for the jobs a
       ``materialize`` or ``jobs_for_keys`` returns, the save after a
       ``materialize``
       (``save_materialized``), storing a page's configuration on Run, which
       registers a definition only when it differs from the active one
       (``store_configuration``), the planned jobs of a workflow that creates its
       jobs only once a submission is accepted (``PlannedJob``,
       ``plan_new_job``, ``accept_submission``, ``planned_job_entry``; see
       Jobs created on acceptance), the active-host guard on a submission's
       structures and sites (``confirm_active_host``), the one-line reason a
       source Configure dialog opens read-only
       (``locked_configuration_reason``), derived-structure upsert,
       row-parameter mirroring, and the procedure for removing a page's rows
       with their jobs and files (``remove_keys``; see Row removal), which
       the convergence sweeps, the relaxation pages, UEP, Hyperfine Coupling,
       Quantum Corrections and Energy Barriers use:
       a page supplies the facts through its hooks, never its own procedure.
   * - ``mufinder.app.workflow_controllers.labelled_rows``
     - The row-removal hooks of a page whose rows are labels on a row table
       (``LabelledRowController``): one clean-up item per job folder of a
       row, dropping the rows from the definitions, the saved form and the
       table, and the save afterwards; and a renamed row's jobs moving to its
       new key (``rename_row``). Pristine Relaxation, Muon Relaxations and UEP
       use it.
   * - ``mufinder.app.workflow_controllers.completed_row_edits``
     - Running a completed row again with other parameters
       (``CompletedRowEditsController``): the Configure route
       (``configure_sources``), Configure on a completed row whose job's
       inputs are there, the one question before a change replaces a result,
       the ``edited`` status derived from the row's stored parameters against
       its job's ``.cell`` and ``.param``, the completed jobs an ``edited`` row
       starts again and the ``Nothing to run`` notice; also the row a job is
       bound to through the workflow's job mappings
       (``definition_and_key_for_job``). It knows nothing of what a row stands
       for: a workflow says which keys name rows and how a message names one,
       its row's job, the inputs a row writes now, the keywords it fixes, its
       dialog and the words its messages use. Quantum Corrections and
       Hyperfine Coupling use it through ``RelaxedSiteSourceController``;
       Energy Barriers uses it for its paths.
   * - ``mufinder.app.workflow_controllers.relaxed_site_sources``
     - Rows that are relaxed muon sites (``RelaxedSiteSourceController``,
       subclassing ``CompletedRowEditsController``): listing the page's rows,
       the sites chosen for it and those it has a job for, a chosen site that
       went stale before it ran greyed with the reason (``listed_rows``, the
       one listing method, over ``stopping_sites.relaxed_site_rows``);
       choosing sites in the Site catalogue's select mode (``add_sites``,
       through ``muon_sites_dialog.choose_sites``) and taking chosen sites
       with no job off the page (``remove_sources``, through
       ``source_candidates.remove_selected_sources``, then reconciling the
       stopping sites; the removal question names each site that leaves the
       Site catalogue, from ``stopping_sites.keys_leaving_catalogue``, the
       rule the reconcile prunes by); row removal with jobs and read-only
       historical/orphaned ``result:<id>`` result rows through the shared
       ``WorkflowJobController.remove_keys`` contract (``jobs_for_keys``,
       ``key_for_job``, ``keys_leaving_catalogue_for_removal``,
       ``removal_items``, ``rows_kept_partly`` and ``drop_removed_rows``),
       parameterised by narrow subclass hooks (``supports_orphan_result_rows``,
       ``orphan_labels_from_definition``, ``result_for_id``,
       ``newest_results``, ``removal_jobs_for_key`` defaulting to
       ``[row_job]``, ``drop_job_mappings_for_keys`` and
       ``orphan_result_fallback_label``); the
       definition's "Configured …" record, held from ``add_sites`` and rebuilt
       from the definition at the first accepted run
       (``ProjectService.row_configure_record``); storing the sources on the workflow's definition
       (``ensure_definition``, which writes an existing definition's
       ``sources`` and ``selected_sources`` in ``store_sources``, the one
       storing method); naming a row's site by its stopping-site record
       (``site_title``, ``site_names``); the row states, what a row would write
       and the active-host check of the sites a
       submission runs (``pre_submit_check``: sites on more than one host,
       found by ``ProjectService.hosts_of_relaxed_sites``, are refused with
       one notice and no host switch). Quantum Corrections and Hyperfine Coupling use it; a
       workflow names its page title, the prompt it chooses sites with, its
       row's job, how a row's job config is built and expanded, and how its
       definition is registered and which stored sources it reads back
       (``stored_source_keys``).
   * - ``mufinder.app.convergence_pages``
     - ``bind_sweep_page`` builds the matching controller for a cutoff or
       k-point page. The controller connects the form, row, simulation cell
       and sweep tab signals. The window supplies dialogs, dashboard callbacks
       and the shared job menu actions.
   * - ``mufinder.app.workflow_controllers.sweep_convergence``
     - The cycle the two convergence sweeps share
       (``SweepConvergenceController``), including storing a configured
       sweep, examining a sweep, adopting its result as the project default
       and choosing its simulation cell.
   * - ``mufinder.app.workflow_controllers.relaxation``
     - The shared relaxation controller base (``RelaxationController``,
       subclassing ``LabelledRowController``) and its shared window callbacks
       (``RelaxationDeps``): resolving the workflow host (``source_structure``),
       opting into ``WorkflowJobController.scope_folder_sharing_to_input_structures``
       to isolate folders by ``input_structure_ids``, configuring a definition
       against the source structure while preserving ``ACTIVE`` rows across
       rebuilds (``configure``), keeping the page's form in ``ui_state``
       (``store_form_state``, ``form_config``), projecting row states while
       preserving ``ACTIVE`` jobs across form/definition divergence and
       populating recorded ``ran_parameters``, ``ran_supercell_matrix`` and
       ``ran_added_advanced`` on locked rows from stat-cached, job-attributed
       rendered ``.cell``/``.param`` inputs with independent per-file fallbacks
       (``build_states``), resolving a job's
       active row key (``active_row_key_for_job``), editing one row's CASTEP
       parameters in place with widget form mirroring
       (``update_row_parameters``), checkpoint continuation preview and
       execution (``row_is_continuable`` with opt-in imported-job refusal via
       ``refuse_imported_continuation``, ``continue_relaxation_dialog_seed``,
       ``row_settings``, ``render_row_inputs``, ``continue_job``; with
       ``as_shown`` the last two take the row as the page would run it,
       ``shown_row``, so an edit not run since is compared and stored, resolved
       as ``configure`` resolves it), post-change
       hooks (``_after_rows_changed``, used by Muon Relaxations to invalidate
       Relaxation Analysis), and converged ``-out.cell`` artifact validation
       (``validate_artifacts``). ``PristineRelaxationController`` and
       ``MuonRelaxationController`` subclass it.
   * - ``mufinder.app.workflow_controllers.muon_relaxation``
     - The muon-relaxation cycle (``MuonRelaxationController``, subclassing
       ``RelaxationController``) and the Relaxations page's rows outside it:
       staging generated sites as rows in the chosen charge states
       (``stage_sites``), binding active dashboard jobs to unmapped rows
       (``sync_active_dashboard_jobs``), the definition and row a job belongs
       to (``definition_and_row_for_job``), and the row-removal steps of its
       own (``site_ids_for_removed_rows``, ``unstage_unlisted_sites``). Returning a site no row lists to
       ``generated`` is ``unstage_sites`` in
       ``mufinder.services.site_generation_service``.
   * - ``mufinder.app.workflow_controllers.analysis_workspaces``
     - The relaxation analysis workspaces and the Muon Sites summary pins
       (``AnalysisWorkspacesController``): creating a workspace from the
       Relaxations page's rows (``create_workspace``), storing the Relaxation
       Analysis page's edits (``store_workspaces``), deleting a workspace
       (``delete_workspace``) from the page or the navigator, adding
       relaxations to one (``add_relaxations``), recording an applied grouping
       (``record_grouping``), pinning a workspace to the summary and unpinning
       it (``pin_to_summary``, ``unpin``) and opening the analysis a pin came
       from (``open_pinned_analysis``, ``focus_pinned_site``). It asks the
       questions and keeps the pages in step; the project state changes are
       in ``mufinder.services.analysis_workspaces``.
   * - ``mufinder.app.workflow_controllers.site_generation``
     - The Generation page's starts (``SiteGenerationController``):
       generating them (``generate``), on a worker thread for random and
       element-attached starts, with its progress, cancellation
       (``cancel_generation``), failure and the discarding of a run started
       in a project that is no longer open; stopping a run while the window
       closes (``stop_for_close``); refusing a host change while a run
       computes (``blocks_host_change``); removing starts
       (``delete_sites``); Cluster Positions (``cluster_positions``); and
       keeping the page's form in ``ui_state`` (``store_form_state``). The
       project state changes are in
       ``mufinder.services.site_generation_service``, reached through
       ``ProjectService``.
   * - ``mufinder.app.workflow_controllers.uep``
     - The UEP source-job cycle (``UepController``), the UEP page around it
       and the analysis windows: the source-structure choice and live refresh
       (``refresh_source_structures``, ``select_source_structure``,
       ``selected_source_structure``, ``sync_to_source_structures``), keeping
       the page's form in ``ui_state`` (``store_form_state``), Configure
       (``configure``), the
       row-removal hooks (``LabelledRowController``'s; see Row removal) and
       the jobs the active rows are bound to (``active_job_ids``); opening the
       analysis window of a completed source job or raising the one already
       open (``open_analysis``), keeping its layout and view and its search
       (``analysis_state_changed``, ``search_changed``), flushing and
       closing the open windows (``flush_analysis_dialogs``,
       ``close_analysis_dialogs``) and closing those of jobs a row removal
       took (``close_analysis_dialogs_for``). The project state changes are in
       ``mufinder.services.uep_sources`` and ``mufinder.services.uep_results``.
   * - ``mufinder.app.workflow_controllers.imported_relaxations``
     - ``File > Import CASTEP relaxations…`` and ``File > Remove imported
       relaxations…`` (``ImportedRelaxationsController``): the folder scan on a
       worker thread, the review, the commit and the removal of one import
       batch, and attaching imported rows to the muon-relaxation definition
       through the Muon Relaxation page. The commit copies the files through
       ``run_blocking_call`` (``stage_relaxation_import``) and builds the
       entities on the GUI thread afterwards (``build_relaxation_import``). The
       entities and files are built and
       removed in ``mufinder.services.relaxation_import_commit`` and
       ``mufinder.services.relaxation_import_removal``, which also lists the
       import batches (``import_batches``).
   * - ``mufinder.app.project_defaults_widget``
     - The project-defaults strip in every workflow header (see Project
       defaults surface).
   * - ``mufinder.app.theme``
     - Reusable styling, palettes and status brushes. Sizes come from the type,
       spacing and radius scales, and layouts from ``page_margins``,
       ``card_margins`` and ``form_spacing`` (see :doc:`/branding`). Scroll
       areas come from ``controls_scroll_area`` and ``reading_scroll_area``
       (see Cross-platform appearance). Tables,
       trees, lists and tab panes have a rounded frame, whose padding keeps
       their square content inside its corners (see :doc:`/branding`), so a
       view needs no call of its own. A table attached to a title strip takes
       square top corners with ``use_square_top_table_corners``.
       Matplotlib axes and legends take the palette through
       ``style_plot_axes`` and ``style_plot_legend``.
       Dialogs and widgets take their coloured rules from sections of the
       application stylesheet, so they follow a theme change while open. Painted widgets take their colours from
       here (``texture_preview_colors`` for the magnetic texture preview).
       Long-lived item views and modeless dialogs that set explicit foreground
       brushes (``status_brush``, ``muted_text_brush``,
       ``current_palette().success`` / ``danger``) handle
       ``is_theme_change_event`` in ``changeEvent`` to re-apply those brushes
       across every table or tab without rebuilding rows or losing selection
       and expansion state; ``RowTableWidget``, ``SourceTableWidget``,
       ``SweepConvergenceWidget``, ``JobDashboard``,
       ``RelaxationAnalysisWidget``, ``MagneticFieldWidget``,
       ``PolarisationTabWidget``, ``GeometryProgressDialog`` and
       ``QuantumPhononAnalysisDialog`` follow this contract. Embedded and
       modeless Matplotlib plot owners (``ConvergenceOverviewWidget`` /
       ``_PinnedPlotWidget``, ``PolarisationResultsDialog``,
       ``EnergyBarriersWidget`` / ``_BandProfilePlot``,
       ``GeometryProgressDialog`` and ``UepAnalysisDialog``) also handle
       ``is_theme_change_event`` in ``changeEvent``, tracking the drawn palette
       so repeated Qt events from one ``apply_theme`` call redraw or restyle
       each figure, palette-derived stylesheet and overlay once without
       disrupting popped-out ``PlotFrame`` windows. Every
       plot but the UEP wizard's own, which the harness allow-lists, takes its
       series colours from ``plot_series_colours``: named roles
       for quantities and marker lines (energy, force, stress, threshold,
       reference, ...) and an ordered categorical list for sites and clusters,
       each at least 3:1 against the plot backgrounds of its theme (4.5:1 for
       energy, force and stress, which also colour their axis's labels). Colours
       drawn over a 3D structure are ``STRUCTURE_OVERLAY_COLOURS``. Labels,
       checkboxes and radio buttons are transparent through one rule of the
       application stylesheet and need no stylesheet of their own; a container
       drawn over another surface uses ``style_transparent_surface``. A
       horizontal ``QSlider`` takes the themed accent groove and round handle
       through ``style_slider``.
   * - ``mufinder.app.plot_canvas``
     - Embedded matplotlib plots (``create_plot_canvas``, ``PlotFrame``,
       ``add_hover_annotation``, ``nearest_point_on_screen``; see Plot canvas policy).
   * - ``mufinder.app.cluster_dendrogram``
     - The hierarchical clustering dendrogram of the relaxation clustering dialog
       (``draw_cluster_dendrogram``), its links coloured by
       ``cluster_color_map`` from the node clusters that
       ``dendrogram_node_clusters`` in ``mufinder.science.feature_clustering`` works
       out, and its navigation toolbar (``ClusterDendrogramToolbar``).
   * - ``mufinder.app.convergence_plot``
     - The convergence plot the examiner dialog and the pinned overview cards
       both draw (``draw_convergence_plot``) from a sweep's saved ``plot_data``
       (``ConvergencePlotData``), including the k-point count and spacing axes
       (``spacing_axis_ticks``); the pinned overview cards recolour it in place
       on theme switches through ``restyle_convergence_plot``. Its panels plot
       each point's distance from the
       finest point as ``reference_offsets`` in ``mufinder.science.convergence_analysis``
       gives it, the numbers the criterion compares.
   * - ``mufinder.domain.routes``
     - The navigator route of a comparison table, which the Journal's link and
       the comparison controller both name (``comparison_route``), and of a saved
       relaxation analysis workspace, which the navigator and the main window
       both name (``relaxation_analysis_workspace_route`` and
       ``relaxation_analysis_workspace_id_from_route``)
   * - ``mufinder.services.job_execution_controller``
     - Job state transitions: submission, start, completion, failure, cancellation
       and retrieval (``JobExecutionController``; see :doc:`/job_lifecycle`);
       returning ended jobs to ``defined`` when they run again
       (``reset_ended_jobs`` to start again, ``continue_ended_jobs`` to
       continue), and an edited completed Quantum Corrections job, without
       its result (``reset_completed_jobs``);
       the cores per job a project's next local run offers
       (``remembered_local_cores``, ``remember_local_cores``); and the
       settings its next cluster submission offers, a
       ``ClusterSubmissionConfig`` from ``mufinder.domain.cluster``
       (``remembered_cluster_submission``, ``remember_cluster_submission``).
   * - ``mufinder.services.job_monitoring``
     - How a job reads on the dashboard and how it may run again: its status
       word (``job_status_word``), the dashboard's counts by that word
       (``job_status_counts``) and the jobs in chosen states
       (``jobs_in_states``), staleness marker (``job_staleness``) and
       where it runs (``job_where_text``) with its scheduler job ID
       (``job_scheduler_id_text``); the scheduler's ``[D-]H:M:S``
       elapsed time a running cluster job's runtime counts on from
       (``parse_scheduler_elapsed_seconds``); and whether a job was imported
       (``job_is_imported``) or resumes from its checkpoint when run again
       (``job_resumes_from_checkpoint``). A workflow row's status word
       (``row_status_word``, which ``workflow_submission.effective_row_status``
       returns) and the words of a queued or running job
       (``ACTIVE_JOB_STATUS_WORDS``) live here too. ``OwnerDisposition`` is the
       shared vocabulary of the owner queries a page that only reads another
       page's calculation asks (``missing``, ``staged``, ``active``,
       ``usable``, ``stale``, ``ended``, ``different_scope``, ``ineligible``),
       and ``owner_disposition_for_job`` the disposition a job's state gives.
   * - ``mufinder.services.job_paths``
     - ``stored_output_directory`` writes project-relative calculation folders
       with forward slashes and preserves native external absolute paths.
       ``OutputDirectories`` checks each distinct spelling once per snapshot.
       On POSIX an unmarked relative path with backslashes can mean either a
       literal name or nested folders. Exactly one must exist as a directory
       and neither route may cross a link. The missing spelling stays
       reserved so that a write cannot introduce ambiguity. A disputed path reserves both
       candidate trees against reuse, input writes and deletion, including
       imported relaxations and jobs allowed to share a row. An unusable
       mapped path blocks label and folder fallbacks. Missing metadata still
       allows legacy lookup.
       Where a job's files live: ``definition_output_directory``,
       ``job_output_directory`` (the definition mappings that claim a job, then
       the ``files/`` fallbacks), ``job_seed_name``, ``job_output_files``, and
       the guard on a job's folder: ``job_directory_refusal`` (a link anywhere
       below ``files/``, found by ``job_directory_link``, a saved name whose
       trailing space disappears on resolution, or a place outside the
       job folders), ``job_directory_foreign`` (a muon relaxation's folder not in
       its workflow and charge folder) and ``job_directory_on_disk``, and
       ``free_job_seed``, the name a job takes when the one it would have had is in use.
       When a saved job folder loses a trailing space on resolution, the job
       still claims the resolved folder during submission and cleanup. Removing
       either job alone keeps that shared folder. Distinct folders retain
       separate ownership.
       ``folder_seed_owners`` maps each folder and seed (``normalized_dir_key``)
       to the newest job that wrote its inputs, so a reader of a job's
       ``.cell`` and ``.param`` (the relaxation controllers' recorded
       parameters, the Site catalogue's ``Relaxed with``, the Energy Barriers
       comparisons) knows whether they are still that job's. ``JobInputOwners``
       answers that for one read of the project with a single lookup; a table
       rebuild shares one between its rows. ``conflicting_relaxation_outputs`` maps each
       multiply claimed ``.castep`` output among latest runs to the jobs
       excluded from relaxation analysis, the Muon Sites summary empty-card
       route and downstream relaxed-site eligibility
       (``eligible_quantum_source_candidates``), accepting an optional
       precomputed ``latest_runs`` mapping. Raw output claims always compete.
       On POSIX a Windows project-relative claim can also compete with a
       native claim for the same output when both jobs resolve to the same
       existing relaxation folder, charge and seed. A literal backslash file,
       a link or an ambiguous directory prevents that additional match.
   * - ``mufinder.services.result_files``
     - The file a completed result's ``data`` refers to: the ``.phonon`` file
       under ``phonon_file`` and the NEB band under ``transition_state_file``.
       ``stored_result_file`` writes the reference (project-relative with
       forward slashes, or the external path), for ``magres_file`` too, and
       ``resolve_result_file`` is the one reader, for the phonon analysis
       window, ``Energy Barriers`` and promoting an NEB peak.
       A reference left by a moved project resolves only to a file of the same
       name among the result's own ``output_files``; anything else raises
       ``ResultFileNotFoundError`` with the reason.
       ``record_located_phonon_file`` stores a file the user picked, after
       ``phonon_matches_result`` has compared its Gamma frequencies.
   * - ``mufinder.services.job_file_cleanup``
     - Cleaning up jobs' files and records when rows are removed, and a job's
       output when it starts again
       (``JobFileCleanup``): ``plan_item`` turns jobs into a
       ``JobCleanupItem`` with its directory, archive root and any ownership
       refusal (``directory_ownership_refusals``: a directory outside the
       project's job folders, not named after the seed, or used by another
       job); ``execute`` first asks a ``choose_disposition`` callable about
       every item with files (``_ask_dispositions``: an *Apply to All* answer
       covers later items, an item whose folder goes with an earlier one's
       takes its answer, and Cancel at any question leaves the whole plan
       untouched), then deletes or archives each item's files as answered,
       calls an optional ``before_going`` hook with the items going ahead
       (without ``stop_on_error``, once with every item going ahead that has
       no folder or whose folder was answered for or kept, after every
       question and check and before any item changes; any other item, and
       every item with ``stop_on_error``, alone at its turn), deletes
       the records (``delete_job_records``), takes the muon relaxations among
       them out of the analysis workspaces holding them
       (``analysis_workspaces.release_and_reconcile_relaxations``) and reconciles the
       stopping sites once,
       and returns a ``JobCleanupOutcome`` naming each folder deleted, archived
       or kept. A link is refused and its item stays; any other folder that is not
       the item's alone or not its own is not offered, so its records go and the
       folder stays. ``mufinder.domain.text`` words the result for every route:
       ``folder_outcome_status`` counts for the status bar, ``kept_folders_message``
       says why with names for Details. It never shows a dialog: the
       window asks and reports. ``clear_directory_contents`` empties a
       directory but keeps its inputs, for a job that starts again. ``folder_used_by_another_job`` is the one check that a job uses a folder,
       the same folder or one holding or inside it, for a removal and a submission
       alike. Every workflow controller reaches it as
       ``WorkflowControllerContext.job_file_cleanup``: ``WorkflowJobController.plan_new_job``
       gives a new job a free name when another job uses or claims its folder
       (``snapshot_folder_ownership``, including bound jobs whose folder is absent on
       disk), and
       ``collect_row_writes`` rewrites an existing job only where
       ``job_may_write_folder`` allows, leaving the files alone otherwise. A
       submission refuses a job left that way before anything changes
       (``jobs_in_another_jobs_folder``). A row's earlier jobs, unless still running, and
       its ``directory_companions`` do not count (``folder_sharers``).
   * - ``mufinder.services.job_progress``
     - The geometry-optimisation progress of running jobs: which jobs report it
       (``job_reports_geometry_progress``), where their ``.castep`` is
       (``castep_output_names``, ``remote_castep_candidates``), following a
       growing output locally or over SFTP so each read fetches only what CASTEP
       appended, at most ``REMOTE_READ_CHUNK_BYTES`` per cluster read
       (``GeometryProgressReader``, whose ``has_backlog`` says when more is
       waiting), and when to read it
       (``JobProgressMonitor``: a slow periodic refresh while the dashboard is
       visible, rate-limited on-demand reads, local files on a background thread
       and cluster files through the cluster runner's SSH worker). Parsing the
       convergence tables is ``mufinder.castep_io.geometry_progress``.
   * - ``mufinder.services.job_results``
     - ``latest_runs_by_job`` scans the runs once, skipping those without a job.
       It keeps the first run with the highest ``run_index`` for each job,
       even if that run has no result. The module also reads scalars from
       the latest run (``total_energy_for_job``, ``max_force_for_job``,
       ``max_stress_for_job`` and their payload extractors) and finds the
       structure a job's completion derived (``find_job_derived_structure``).
   * - ``mufinder.services.relaxed_structure_spins``
     - The ``SPIN=`` values a relaxation leaves on its relaxed structure:
       reading them from a parsed cell (``relaxed_cell_spins``), storing them
       on the structure at completion (``apply_relaxed_cell_spins``) and
       recovering them from a job's ``-out.cell`` or input ``.cell``
       (``relaxation_run_spins``), which ``ProjectService.load_project`` uses
       to backfill a project stored below schema 6
       (``backfill_relaxed_structure_spins``).
   * - ``mufinder.services.host_structure_facts``
     - The facts the Host Structure page states about a structure
       (``structure_facts``; ``StructureFacts.groups`` gives two groups of
       caption and value pairs, the structure's and the cell's): the formula of the whole
       cell (``cell_formula`` in ``mufinder.science.ase_bridge``), the atom
       count, the space group (``detect_space_group`` in
       ``mufinder.science.symmetry_analysis``, left out when spglib cannot
       classify the structure) and the lattice lengths, angles and volume
       (``lattice_metrics`` in ``mufinder.science.structure_metrics``). The
       space-group search is the costly part; a page asks again only when the
       geometry changes. ``supercell_facts`` gives the Supercell Editor's
       facts about the cell it previews: the atom count, the image distance
       (``shortest_translation_length`` in ``mufinder.science.lattice``, which
       the Suggest Supercell dialog uses too) and the cell lengths.
   * - ``mufinder.services.structure_export``
     - A relaxation's relaxed structure ready to export
       (``relaxed_structure_export_for_job``,
       ``relaxed_structure_export_for_structure``): the structure, a default
       file name, the provenance header (project, job, charge state, final
       energy) and, when there is none, the reason shown to the user. The file
       is written by ``mufinder.science.structure_io`` (``export_structure``).
   * - ``mufinder.services.tabular_export``
     - Numeric data exports as CSV or whitespace-separated ``.dat`` text
       (``write_table_export``, ``render_table_export``, ``TableFormat``):
       a header of ``#`` lines with the title, the project name and source
       jobs (``ExportProvenance``, built by ``export_provenance`` from the
       project document), the time written and free notes, then one or more
       ``TableSection`` blocks of ``TableColumn`` values, each under a
       ``# Columns:`` and a ``# Units:`` line, with twelve significant digits
       or, for an export marked ``full_precision``, digits that read back as
       the same double. The field distribution, polarisation and NEB
       reaction-profile exports write through it; the Journal and comparison-table
       exports stay plain files for spreadsheets and text readers.
   * - ``mufinder.services.job_file_export``
     - A job's standard CASTEP input and output files in its folder, without
       checkpoints (``job_files_export``), or why there are none; where each
       goes in a chosen folder, one sub-folder per job seed
       (``plan_job_file_copy``); and the copy itself (``copy_job_files``).
   * - ``mufinder.services.quantum_results``
     - Readings from a stored quantum-phonon result payload: the ``w1``
       witness as ``P - 3``, recomputed from the stored mode participations
       for a payload without ``w1_definition`` (``w1_from_result_data``), and
       each selected mode's zero-point width (``mode_widths_from_result_data``;
       see :doc:`/user_guide/quantum_corrections`).
   * - ``mufinder.services.job_artifacts``
     - Job output paths and parsed secondary outputs.
   * - ``mufinder.services.definition_mappings``
     - Keeping a workflow's definitions consistent: copying job bindings from
       equivalent definitions (``sync_equivalent_mappings``, with the two
       binding priority orders), whether a definition already stores a
       configuration in its persisted form and context
       (``definition_stores_configuration``), dropping rows and their bindings
       (``remove_labels_from_definition``, ``remove_definition_if_no_rows``),
       moving a renamed row and its bindings to its new key
       (``rename_row_in_definition``), the sweep and source-row equivalents
       (recording removed sweep keys under ``REMOVED_SWEEP_KEYS``), the
       convergence sweep context
       checks (``sweep_definition_has_context``, which tells a sweep's Run
       whether its cell changed, and ``sweep_definition_context_matches``,
       which the load step uses to carry over older builds' bindings),
       and dropping generated paths from the Energy Barriers form state
       (``remove_generated_sources``; see Definition mappings and row
       removal).
   * - ``mufinder.services.keychain``
     - Eligibility, platform-specific setup instructions and read-only lookup
       of the Physics and Glamdring passwords. The setup dialog and credential
       warnings use the same instructions. Only a connection request reads
       the store, through ``run_blocking_call``.
   * - ``mufinder.services.cluster_security``
     - ``same_credential_target`` compares the profile, both SSH endpoints,
       accounts, authentication methods and password store preference for
       credential and connection reuse. The cluster controller mirrors the
       connected profile on the GUI thread without its SSH credentials.
   * - ``mufinder.services.cluster_submission_planner``
     - The decisions of a cluster submission: connection reuse, each job's
       remote target (start again, continuation, resubmission or a fresh
       directory), the
       overwrite prompts to ask as data and their *delete or keep all* resolution,
       the protected-directory rule, and the ``ClusterJobSubmission`` items
       with the failed, skipped and missing jobs
       (``plan_cluster_submission``). The window keeps the dialog, the
       prompts and the message boxes.
   * - ``mufinder.services.cluster_queues``
     - Checks on what a cluster submission asks of a queue: queue (partition)
       names that are safe to write into a job script
       (``is_valid_queue_name``), SLURM walltime parsing
       (``parse_walltime_seconds``) and the walltime-format and
       queue-maximum check that the setup and submission dialogs share
       (``walltime_issue``), and the rules a profile's queue list must meet
       before it is saved (``queue_issues``), and the equal process
       placement an ``addqueue`` submission may request
       (``ProcessPlacement``, ``equal_placements``, ``placement_issue``),
       checked against the profile's ``node_groups``. Whether a request fits
       those nodes at all, on SLURM and ``addqueue`` alike, is here too: the
       cores every node runs (``capacity_issue``), the processes a node holds
       at a memory per process (``processes_a_node_holds``), the memory check
       with or without a placement (``memory_issue``), the most memory per
       process a layout fits (``max_memory_per_process_gb``) and the rules a
       node list must meet before it is saved (``node_group_issues``). The
       setup dialog only translates its table cells to and from
       ``ClusterQueue`` and ``ClusterNodeGroup`` records, and the submission
       dialog only shows each check's block under its field and disables its submit button
       while there is one. Resolving a queue's overrides onto its profile is
       ``ClusterConfig.for_queue`` in ``mufinder.domain.cluster``.
   * - ``mufinder.services.kpoint_parallelism``
     - The k-points of a job's initial SCF, worked out from the ``.cell`` and
       ``.param`` text it will be written with (``initial_scf_kpoints``, cached
       on the two texts, with the reason when there is no count), and the
       process counts estimated to balance the k-points and task farms
       (``is_balanced``, ``balanced_process_counts``), with the words for how
       each divides (``core_split_text``). The irreducible count of
       a Monkhorst-Pack grid under a set of rotations and time reversal is
       ``irreducible_kpoint_count`` in ``mufinder.science.kpoint_grids``. The
       cluster submission dialog shows them, from the inputs the window passes
       for each job: a planned or rewritten row job's spec
       (``planned_job_spec``), otherwise the inputs in the job's folder.
   * - ``mufinder.services.cluster_retrieval``
     - Retrieving a finished cluster job's output over SSH: which remote files
       to download (task-farm names, per-rank error files, scheduler logs),
       ordering them against the uploaded ``{seed}.param`` so a continuation
       never takes the previous run's output, and classifying the parsed
       result as completed, stopped at walltime or failed, with retry-eligible
       failures marked (``retrieve_job_outputs``, ``RetrievalResult``,
       ``retrieve_error_files``). ``ClusterJobRunner`` keeps the signals, the
       tracked-job state and the missing-entry attempt counter.
   * - ``mufinder.services.script_template``
     - A SLURM job's ``run.sh``: the ``{{name}}`` variable catalogue
       (``TEMPLATE_VARIABLES``, ``template_variable``), finding, checking
       and filling the variables of template text stored in a profile
       (``find_template_variables``, ``validate_template_text``,
       ``fill_template_text``, ``render_template_text``,
       ``submission_template_problems`` for the submission planner's check
       before any clean-up), the values a job
       gives them (``template_variable_values``), the ``$name`` template
       files and built-ins with their spliced ``#SBATCH`` partition and memory
       lines, and ``render_job_script``, which picks between the two. It also
       holds what the template editor (``app/template_editor_dialog.py``)
       shows: the built-ins written as template text
       (``builtin_template_text``), the marked spans of a line
       (``template_line_spans``, ``is_comment_line``), the line-for-line
       preview and its values (``preview_template_lines``,
       ``preview_template_values``, ``omitted_line_reason``), and the
       warnings with the edits their buttons make (``template_text_advice``,
       ``TemplateEdit``, placed by the same rule as a spliced directive).
       ``submission_template_notes`` gives the submission dialog's warnings,
       one about the queue (a template that sets its own partition, or text
       that does not use the chosen queue) and one about the memory request
       (``SubmissionTemplateNotes``); ``template_sends_memory_request`` and
       ``mem_per_cpu_request_gb`` give the per-CPU memory the script sends,
       which the node-memory check uses. The
       setup dialog, the editor, the submission dialog's hints and keyword
       generation call these rather than reading a template themselves.
   * - ``mufinder.services.script_template_detect``
     - Finding the hard-coded values in a pasted or loaded SLURM job script
       that should become ``{{name}}`` variables
       (``detect_template_variables``): the values of the ``#SBATCH`` job
       name, task, node, tasks-per-node, time, partition and
       ``--mem-per-cpu`` options, the process count, CASTEP binary and seed
       name of each line that runs CASTEP, ``cd`` to an absolute path, and
       ``$name`` variables of the older template form. Each
       ``TemplateSuggestion`` carries its span, the variable, a reason, the
       line before and after, and whether it starts ticked. A seed name found
       elsewhere on a command line, a partition or memory value sharing its
       ``#SBATCH`` line with another option, an ``#SBATCH`` line after the
       first command (``sbatch_header_length``), run-line values or ``cd``
       paths that differ between lines, and a ``$name`` in single quotes,
       after a backslash or in a trailing comment start unticked.
       Here-document bodies are skipped. Comment lines other than
       ``#SBATCH``, existing ``{{…}}`` and other shell variables are left
       alone. Lines are counted as ``template_text_lines`` counts them.
       ``apply_suggestions`` applies the ticked ones; applying all of them
       leaves nothing for a second detection to find. The template editor's
       ``Detect variables…`` shows the suggestions in the review list of
       ``app/detect_variables_dialog.py`` and applies the ticked ones as
       ``TemplateEdit`` changes, one undo step.
   * - ``mufinder.services.shell_templates``
     - Shell scripts MuFinder sends to a cluster, kept as templates in
       ``mufinder/assets/shell/`` and rendered by ``render_shell_template``:
       the ``${tpl_name}`` placeholder convention (every other ``$`` is the
       shell's), ``##`` documentation lines, and dropping a line whose lone
       placeholder is empty. Callers compute and shell-quote the values; the
       templates stay plain shell, checked with ``bash -n`` by the tests.
   * - ``mufinder.services.source_candidates``
     - Read-only source queries over the project document: the relaxed muon
       sites eligible for quantum corrections
       (``eligible_quantum_source_candidates`` and
       ``eligible_phonon_source_candidates``, excluding jobs disqualified by
       ``conflicting_relaxation_outputs`` and never falling back to an
       unrelaxed transition state when a completed relaxation conflicts, via
       ``conflicted_relaxation_jobs_by_site_charge``), one per charge state a site was
       relaxed in (``site_charge_state_relaxation_jobs``,
       ``quantum_source_key``), their relative energies with and without the
       muon ZPE,
       labels, seed names and stored ``sources`` entries, the sites chosen
       for a relaxed-site page (``selected_source_keys``), taking chosen
       sources off it with the inputs only they used
       (``remove_selected_sources``), its rows
       (``relaxed_site_row_keys``, ``relaxed_site_job_keys``), read-only
       ``result:<id>`` result-row keys, bidirectional result-to-run lookups
       and provenance-backed orphan site/charge labels
       (``RESULT_ROW_PREFIX``, ``result_row_key``, ``run_for_result``,
       ``newest_results_for_calc_type``, ``orphan_result_site_label``,
       ``orphan_result_charge_label``), and
       the settings a follow-on row inherits from its source relaxation's
       input files (``source_relaxation_parameter_values``); the generated
       diffusion paths, their labels, stored form and preview supercell, the
       Energy Barriers form state they live in and the NEB results for energy
       barriers; and the completed pristine and muon relaxations offered to
       comparison and relaxation analysis, with what makes two relaxations'
       energies comparable (``relaxation_calculation_key``,
       ``mixes_calculations``, ``compare_relaxation_comparability``, which
       settles differently stored ``spin_polarized`` values from the runs' own
       inputs through ``established_spin_polarization``), the
       displacement-analysis reference options and default selection
       (``pristine_displacement_reference_options``,
       ``default_displacement_reference_id``), and the newest completed
       pristine relaxation (``newest_completed_structure_id``).
   * - ``mufinder.services.zpe_ranking``
     - The one zero-point-corrected ranking of a project's relaxed sites
       (``zpe_ranking``), read by the Quantum Corrections table, the Journal's ZPE
       comparison and the project survey: each site's result, the newest of its row's
       job in the current definition while that job is completed; which relaxation it
       read (``phonon_zpe_source_state``); and ``Δ(E + ZPE)``
       (``quantum_source_corrected_relative_energies``), which requires at least two
       comparable results in a ``(charge_state, composition)`` group, leaves out a ZPE
       not tied to the current relaxation and keeps a non-positive muon mode from
       setting the zero.
   * - ``mufinder.services.structure_comparison``
     - Building a saved comparison table from completed pristine relaxations
       (``build_comparison_table``, ``comparison_inputs``): the values-only
       ``ComparisonTable.result_data`` (``comparison_result_data``) and the
       rows of the parameters that differ between the jobs
       (``parameter_difference_rows``).
   * - ``mufinder.services.site_relaxations``
     - Recording a completed muon relaxation on its source site
       (``record_site_relaxation``): the charge state a site is first relaxed in
       is recorded on the site and owns its link and its bare site-id source
       key, and only a relaxation in that charge state links the site, even
       after that relaxation starts again. Its owner query,
       ``site_relaxation_line``, answers for another page where
       ``Muon Sites > Relaxations`` stands on relaxing one site in one charge
       state, as a frozen ``SiteRelaxationLine`` (an ``OwnerDisposition``, the
       deciding row's charge-qualified key, its job and status word, the cell a
       usable relaxation relaxed in, and every row the page keeps for the site
       in its form and in every definition, ``site_relaxation_rows``, with the
       settings each was staged with). The page has no rule for an earlier
       geometry or another scope, so it never answers ``stale`` or
       ``different_scope``. ``relaxation_row_differences`` names the settings
       (``COMPARED_RELAXATION_SETTINGS``: the cell, then the cut-off energy,
       basis precision and k-points) a row was staged with that another
       relaxation did not use, comparing a parameter only where both name it,
       and a cut-off or spacing by magnitude and unit
       (``relaxation_quantity``). ``integer_supercell_matrix`` and
       ``relaxed_supercell_label`` read the cell a relaxation ran in.
   * - ``mufinder.services.muon_hessians``
     - The owner query for a site's muon Hessian in ``Quantum Corrections``:
       ``muon_hessian_line`` answers, for one source key and the role the
       reader takes the site for (``saddle`` or ``endpoint``), a frozen
       ``MuonHessianLine`` (an ``OwnerDisposition``, the job and its status
       word, and a completed result's scope, verdict, whether it confirms the
       site's current geometry, and ZPE). It binds as the page does
       (``find_phonon_job_for_source_key``: the newest binding decides, the
       ``job_ids_by_label`` alias included, and a running legacy singlepoint is
       the row's active job), calls a result ``stale`` by the page's own ZPE
       rule (``phonon_result_source_state``), and ``different_scope`` when it
       is not in the scope asked for. ``recorded_relaxation_muon_force`` reads
       the pre-constraint muon force a relaxation recorded.
   * - ``mufinder.services.study_findings``
     - Findings, the provenance records of results that conclude a study:
       ``input_fingerprint``, and ``record_finding``, which skips a repeat of the
       latest finding about the same subject on the same local day. Each finding is built by the service that holds its result:
       ``muon_sites_summary`` for grouped sites, ``magnetic_field_results`` for
       fields, ``polarisation_simulations`` for simulations, this module for UEP
       minima, and ``mufinder.services.job_findings`` for pristine relaxations,
       zero-point energies, hyperfine couplings and barriers, which
       ``JobExecutionController`` records as a job completes. A pristine
       relaxation's numbers come from ``relaxed_cell_change`` in
       ``mufinder.services.structure_comparison``, the comparison a comparison
       table stores.
   * - ``mufinder.services.journal``
     - The Journal: the day-grouped cards built from provenance records
       (``build_journal``, ``recent_entries``, ``entry_details``), the findings
       among them (``JournalEntry.is_finding``, set in ``findings``, and
       ``findings_only``) and their
       plain-text and Markdown export (``render_journal_text``,
       ``render_journal_markdown``, ``export_journal``). Callers import from the
       package. Its modules: ``model`` (``JournalEntry``, ``JournalDocument`` and
       peers), ``formatting`` (page and day labels, parameter readers and the
       entry every builder starts from; an entry names its page as the
       navigator does, through ``stage_page_name``), ``jobs`` (job cards and the folding of
       job outcomes into their submission's batch card), ``findings`` (a card
       per finding, with its table), ``configuration`` (imports, workflow
       configurations, adopted defaults, comparison tables and the configuration
       detail lines), ``sites`` (muon-site generation, staging, classification
       and transition states), ``builder`` (the action-to-builder tables and
       ``build_journal``) and ``export``. A new provenance action gets its entry
       builder in the module of its kind and a row in the ``builder`` tables;
       an unmapped action renders nothing. A record names its rows as their
       page shows them when it is written: job records carry ``row_label``
       (a site's catalogue name for Quantum Corrections and Hyperfine Coupling,
       a path's hop name for Energy Barriers), a ``configure_*`` record of those
       three workflows carries ``shown_source_names`` by source key, a
       ``uep_minima_found`` record its UEP row, and each job of a
       ``submit_jobs`` record its ``calc_type``, which titles the batch. An older record without them is
       read with the labels it holds.
   * - ``mufinder.services.muon_sites_summary``
     - The pinned Muon Sites summary stored in ``Project.muon_sites_summary``
       (``project.json``): each charge state's pin names its analysis
       (``workspace_id``, ``workspace_name``, ``host_structure_id``,
       ``grouping``) and holds no sites; the pinned sites are the analysis's
       ``StoppingSite`` records (``mufinder.services.stopping_sites``), so the
       summary follows the analysis's current grouping. The module builds,
       stores and validates the pins (``build_muon_sites_summary_snapshot``,
       ``store_muon_sites_summary_snapshot``,
       ``validated_muon_sites_summary_snapshot``, which adds the records as
       ``sites``, ``muon_sites_summary_snapshots``), ranks a grouping's distinct
       sites (``ranked_distinct_sites``), reads the pinned records as
       ``PinnedMuonSite`` (``pinned_muon_sites``), resolves pinned sites to
       eligible relaxed sources (``pinned_source_selection``,
       ``pinned_sites_by_representative``) and every charge state's pinned sites
       in display order (``all_pinned_muon_sites``). Energy Barriers
       (``mufinder.services.energy_barrier_names``) and the Journal's writers
       (``relaxed_site_names``) name relaxed sites directly from their
       ``StoppingSite`` records (``stopping_sites.site_record_names``), falling
       back to the site's own label.
       The snapshot keeps how the sites were grouped (``relaxed_site_grouping``:
       method, tolerances, symmetry tolerance and space group), which the
       summary card and its CIF export state; the module also builds the
       provenance records of a new analysis workspace and of an applied grouping
       (``analysis_workspace_created_record``, ``relaxed_sites_grouped_record``),
       reads the relaxations a workspace groups (``workspace_job_ids``),
       chooses each unpinned charge state's empty-card next step
       (``muon_sites_summary_empty_states``, ``muon_sites_summary_empty_state``)
       by checking for a usable converged equilibrium relaxation under the same
       eligibility rules as ``completed_muon_relaxation_sources`` (excluding
       ``conflicting_relaxation_outputs`` ownership conflicts,
       ``superseded_site_id`` rows and transition-state sites for that charge
       state, and checking ``muon_final_fractional_position_host_frame`` before
       ``muon_final_fractional_position_host`` and relaxed-structure fallback),
       and removes a pin (``unpin_muon_sites``).
   * - ``mufinder.services.stopping_sites``
     - The project's distinct muon stopping sites, stored as durable
       ``StoppingSite`` entities in ``ProjectDocument.stopping_sites``
       (``entities/stopping_sites/*.json``): one record per cluster of every
       grouped analysis workspace, one per eligible relaxed site in no
       cluster (including one added to a grouped workspace after its grouping
       was applied), and one per unrelaxed UEP minimum (origin
       ``STOPPING_SITE_UEP_ORIGIN``, blank ``charge_state``, ``pinned = False``)
       from every grouped UEP batch search and any orphaned or shifted
       generated UEP cluster site. ``reconcile_stopping_sites`` is the one code
       path that builds and updates them, and drops a summary pin whose
       analysis is gone or holds no grouping; when an analysis's grouping is
       cleared it captures pruned custom-annotated cluster records onto
       ``RelaxationAnalysisWorkspace.preserved_site_annotations`` while at
       least one member relaxation remains eligible in the workspace (and
       ``reconcile_after_magnetic_field_change`` captures custom-annotated
       cluster orphans dropped when their last Magnetic Fields row leaves an
       ungrouped workspace; kept stale cluster records whose workspace was
       regrouped or deleted carry ``grouping["superseded"] = True`` and are
       never archived), restoring custom names and notes by representative job
       or nearest-image distance within the grouping tolerance when clustering
       is re-applied and clearing the list once grouped. Within one analysis, a
       record follows its relaxation through ungrouping and regrouping by every
       route (storing a grouping cleared, regrouping, removing, restarting or
       continuing a member relaxation, deleting the analysis, reclassifying a
       sibling's site as a transition state): a cluster no grouping keeps
       becomes the record of its representative relaxation when that relaxation
       is listed ungrouped, and a cluster takes the record its representative
       relaxation had while ungrouped (the remembered site's record first), so
       the id and the rows that use it stay. A remembered entry's id is used
       when the relaxation has no record, and also when no record has it and
       rows still name it (the id is unassigned but referenced), so those
       rows come back; the relaxation's current record then takes that id,
       keeping its own name and notes. When several analyses' clusters stand
       for one relaxation that becomes ungrouped, its record is a live one
       before a stale one, then one rows name, then a reclassified sibling with
       a custom name or notes, then the first in tab order. A record that rows name and that leaves the live records
       while another live record now stands for its relaxation hands that
       record its id, when no row names the live record's own id
       (``_hand_on_named_ids``). One relaxation has one record while
       ungrouped, which the first analysis in tab order to group it takes. When
       analyses share relaxations a record another analysis still groups can
       be replaced, and a row on it detached: a known limit. Custom names and
       notes stay with the analysis that gave them (its remembered annotations)
       and do not travel with the record, except for the siblings whose
       grouping ``set_stopping_site_kind`` clears, which keep theirs (their
       remembered entries in the cleared analysis are then dropped), and a
       custom name or notes given to an ungrouped record, which stay when an
       analysis groups it. A re-applied grouping fills in a remembered custom
       name and remembered notes separately, each only where the record has
       none of its own. The reconcile builds the records it matches on copies,
       so a reconcile that fails leaves their ids, names, notes and groupings
       as they were (``rank`` may already be updated). It runs when a project
       loads,
       when workspaces are stored, when a pin is stored or removed, when
       relaxations are imported or an import is removed, when UEP batch
       searches are stored or forgotten (``uep_results``), when UEP cluster
       sites are added or removed, when a muon relaxation or UEP job
       completes, is continued, is reset or is removed
       (``reconcile_after_relaxation_change``, ``job_execution_controller``,
       ``relaxation``, ``job_file_cleanup`` and ``relaxation_import_removal``;
       a removed, restarted or continued muon relaxation first leaves every
       analysis workspace holding it, its grouping and summary pin cleared,
       through ``analysis_workspaces.release_and_reconcile_relaxations`` /
       ``release_removed_relaxations``, and a kept stale cluster record whose
       representative relaxation is gone or no longer completed keeps
       ``STALE_RELAXATION_REASON`` even after its analysis is regrouped), and
       when a
       Magnetic Fields row changes or is deleted while stale orphan sites exist
       (``reconcile_after_magnetic_field_change``). Custom-annotated ungrouped
       single-relaxation records whose relaxation is disqualified by
       ``conflicting_relaxation_outputs`` stay preserved as stale
       (``STALE_OUTPUT_CONFLICT_REASON``) across reconciles and Magnetic Fields
       removals until the conflict clears, while live clusters and relaxed
       transition-state records with a conflicted representative keep their
       identity (and ``pinned`` for clusters) and carry
       ``STALE_REPRESENTATIVE_OUTPUT_CONFLICT_REASON``. Downstream use is read from
       the stored rows, including ``document.magnetic_field_rows`` for Magnetic
       Fields (linking directly to ``magnetic_fields`` with
       ``row_key=str(row.id)``).
       The module also reads the records (``stopping_sites``,
       ``stopping_site_by_key``, ``pinned_stopping_sites``,
       ``pinned_sites_state``, ``stopping_sites_state``), renames them and stores notes
       (``rename_stopping_site``, ``set_site_notes``) and finds the downstream
       rows that use one (``site_usage``; each ``SiteUse`` names the page route
       and row key a link opens). For the Site catalogue it builds the browsing
       rows (``site_browser_rows``, ``SiteBrowserRow``, with grouped facts,
       Wyckoff multiplicity and nearest host atoms for UEP rows),
       reads the representative relaxation's settings lazily
       (``site_relaxed_with_text``), filters, sorts and counts the rows
       (``SiteCatalogueFilter``, ``site_catalogue_choices``,
       ``site_catalogue_sort_key``, ``site_catalogue_count_text``), names the
       links (``site_use_link_text``), builds the survey layer
       (``site_catalogue_survey_layer``) and keeps the filter in
       ``ui_state["muon_sites_dialog"]`` (``site_catalogue_filter``,
       ``store_site_catalogue_filter``), dropping a stored value that names
       nothing listed. For the catalogue's select mode it holds the request
       (``SiteSelectionRequest``, with ``allow_unrelaxed`` and
       ``allow_already_selected``), why a page cannot use a site
       (``site_selection_reason``, ``relaxed_site_selection_reason``,
       ``stale_site_reason``, ``NEEDS_RELAXED_STRUCTURE_REASON``), the
       sites that start chosen (``preselected_sites``, keeping sites already in
       ``on_page`` unticked) and their source keys
       (``chosen_source_keys``). For Quantum Corrections and Hyperfine
       Coupling it lists a page's rows (``relaxed_site_rows``,
       ``RelaxedSiteRow``) and names them by their records
       (``site_record_names``, ``stopping_sites_by_key``); a page's rows are
       its ``selected_sources`` and the sites it has a job for
       (``source_candidates.relaxed_site_row_keys``), which are also its uses.
   * - ``mufinder.services.site_reclassification``
     - Reclassifying a catalogued site between stopping sites and transition
       states, for every page that offers it: whether a record can change now,
       to what, and why not (``site_reclassification_offer``,
       ``SiteReclassificationOffer``), and what the confirmation says it
       changes (``site_reclassification_impact``). The impact is read by making
       the change on a copy of the project
       (``stopping_sites.simulated_stopping_site_kind_change``, which writes
       nothing to disk) and comparing:
       the site's name, the sibling sites it ungroups (the same records, with
       their notes, custom names and rows), any record removed, other records
       renamed, and
       the downstream rows that read stale, no longer read stale, change status
       or lose their site, compared in both directions,
       each by its page's own projection (``relaxed_site_rows`` for Hyperfine
       Coupling, ``magnetic_field_row_status_detail`` for Magnetic Fields, the
       saddle link's ``resolve_energy_barrier_saddle_link``), an Energy
       Barriers hop by the rule its row reads
       (``energy_barrier_hops.energy_barrier_hop_stale_reason``, which keeps a
       hop with a job in the active NEB definition or a finished band). The
       workspaces, groupings and pins come from the dry run
       (``stopping_sites.preview_stopping_site_kind_change``), whose
       ``SiteKindChangePreview`` also lists the hops with the site as an
       endpoint. The Site catalogue's ``Mark as transition
       state`` / ``Mark as stopping site`` and the Energy Barriers
       ``Reclassify site as transition state…`` both ask through it, then change
       the site with ``stopping_sites.set_stopping_site_kind``.
   * - ``mufinder.services.energy_barrier_names``
     - How the Energy Barriers page names its generated paths
       (``energy_barrier_hop_names``): the endpoints' site names joined by an
       arrow, the charge state where the page lists more than one, and the hop
       direction where it tells same-named paths apart. The Energy Barriers
       controller titles its rows with it and the Site catalogue names its links
       to those rows with it (``site_browser_rows``).
   * - ``mufinder.services.energy_barrier_hops``
     - What the project's records say about one Energy Barriers hop, read-only.
       A path's live saddle link across the stores that hold it
       (``resolve_energy_barrier_saddle_link``), the seed a NEB job was
       submitted with (``energy_barrier_job_seed_provenance``,
       ``energy_barrier_band_seed_provenance``), the transition states an
       active NEB job of any definition links to or was seeded from, which
       nothing may reclassify or remove until it ends
       (``transition_states_held_by_active_nebs``), each finished band under its
       path's key (``completed_energy_barrier_bands_by_key``), and a saved
       transition state's readouts (``saved_transition_state_readout``:
       relaxation status and its Muon Sites row and job, pre-constraint muon
       force and tolerance, Hessian verdict, ZPE and its Quantum Corrections
       job, read through ``site_relaxation_line`` and ``muon_hessian_line``),
       and what such a transition state allows
       (``saved_transition_state_actions``). Its own owner query,
       ``energy_barrier_neb_line``, says where the hop's NEB band stands across
       every NEB definition (the active definition's binding, else the newest
       other one's, else the band found under the hop's key). The Hops
       table's rules live here so the table, its menu and the step card agree:
       a hop's status word and whether its saddle or seed may change
       (``energy_barrier_hop_row_state``, ``HopRowState``), its farms and
       whether it is configured (``energy_barrier_row_farms``) and whether a
       band's peak can be saved (``band_has_strict_interior_peak``).
       ``transition_state_catalogue_matches`` adds the catalogued sites of
       the hop's host and charge state that its symmetry swaps the ends at
       as candidates (``catalogue_site_candidates`` in
       ``mufinder.science.energy_barriers``, judged by discovery's own site
       judge inside discovery's own corridor, kept with the discovery) and
       notes which catalogued sites lie at its transition-state candidates
       (``catalogue_site_matches``, under the hop's operations and the 0.1 Å
       site-image tolerance) with each site's readouts
       (``CatalogueSiteReadout``, including why a stopping site could not be
       reclassified now, from ``site_reclassification_offer``); a match
       changes no verdict, link or site.
       ``energy_barrier_hop_projection`` gathers them for one path key
       into a frozen ``EnergyBarrierHopProjection``: the hop's name, length,
       charge state and endpoint runs, stale and result-only state, the live
       link (``HopSaddleLink``) apart from the submitted seed
       (``HopSubmittedSeed``), the linked saddle's readouts, the direct-saddle
       and NEB energies as two ``HopBarrierEnergies`` from
       ``evaluate_path_barriers``, the NEB job and band key, and each owner's
       line: the saddle's relaxation and Hessian, the initial and final
       endpoints' Hessians (one line for a hop between two images of one
       site), the NEB line, the row state, farms and peak promotion. Its
       direct-saddle energies are always against the hop's own initial
       endpoint run, never the page's endpoint picker; when the runs are not
       comparable, or an endpoint was relaxed again so its energy is no longer
       from the hop's run, the values are empty and the caveats say why. A
       submitted seed recorded without its mode or site never reads as
       differing from the live link, and a result-only band reads its length,
       charge state, endpoint runs and saddle link from the path its job was
       submitted for. The Energy
       Barriers controller's saddle-link, seed and saved-transition-state
       lookups and its ``hop_projection`` method use it.
   * - ``mufinder.services.analysis_workspaces``
     - The relaxation analysis workspaces stored as durable
       ``RelaxationAnalysisWorkspace`` entities in
       ``ProjectDocument.analysis_workspaces``
       (``entities/analysis_workspaces/*.json``), with display-only view state
       (``show_shifted_positions``, ``viewer_state``, ``displacement_state``)
       kept in ``ui_state["relaxation_analysis_view_states"]``:
       building a schema-versioned default workspace dict
       (``default_workspace_state``, ``WORKSPACE_SCHEMA_VERSION``) and reading
       its display name (``workspace_name``); lightweight presence, count and
       ordered label queries (``has_analysis_workspaces``,
       ``analysis_workspace_count``, ``analysis_workspace_labels``);
       assembling and splitting the list in tab ``position`` order (``analysis_workspaces``, which returns copies without exposing internal ``preserved_site_annotations`` to view state,
       ``set_analysis_workspaces``, which carries over ``preserved_site_annotations`` across edits on the same host and charge state and clears them if either changes, ``find_analysis_workspace``), adding a
       workspace with its Journal record (``add_analysis_workspace``), deleting
       one together with its view state and the summary pins taken from it
       (``delete_analysis_workspace``, ``pinned_charge_states``), taking
       relaxations out of one workspace with its grouping and summary pin
       cleared (``remove_relaxations_from_workspace``, behind ``Remove from
       analysis``) and, through that same function, taking removed, restarted
       or continued relaxation jobs out of every workspace holding them
       (``release_removed_relaxations``, ``release_and_reconcile_relaxation_ids``
       and ``release_and_reconcile_relaxations``, used by ``job_file_cleanup``,
       ``job_execution_controller``, ``relaxation`` and
       ``relaxation_import_removal``) with the warning
       sentence naming each cleared grouped analysis and any unpinned summary
       (``relaxation_removal_note``, used by
       ``WorkflowJobController.removal_note``, ``ImportedRelaxationsController``
       and ``JobsController`` for ``Start again`` and ``Continue relaxation…``),
       the question
       asked before a grouping is applied to a pinned analysis
       (``apply_grouping_confirmation``), the host it
       was made for (``workspace_host``), recording an applied grouping as a
       finding (``record_grouping_applied``) and pinning a workspace to the Muon
       Sites summary, refused with a ``PinRefusal`` when it has no grouping, was
       made for another host or has a charge state the summary has no panel for
       (``pin_analysis_workspace``).
   * - ``mufinder.services.analysis_grouping``
     - The grouping a relaxation analysis workspace stores: the ``clustering``
       mapping ``Apply clustering`` writes, with its grouping record
       (``grouped_clustering_state``); keeping that grouping, without
       regrouping, when relaxations join (``extend_grouping_with_new_sites``);
       and whether it is out of date (``ungrouped_site_count``).
   * - ``mufinder.services.convergence_defaults``
     - The pinned cutoff and k-point plots on the Convergence Testing
       overview: building a snapshot from the examiner's saved plot data when
       a default is adopted (``build_cutoff_overview_snapshot``,
       ``build_kpoint_overview_snapshot``), storing or removing it
       (``store_convergence_overview_snapshot``), and showing it only while it
       belongs to the active host and still matches the project default
       (``validated_cutoff_overview_snapshot``,
       ``validated_kpoint_overview_snapshot``), with the k-point spacings
       recomputed on the cell the sweep ran on (``kpoint_snapshot_cell``,
       ``recompute_snapshot_spacings``) and that cell's lattice vectors added
       for the plot's spacing axis. A k-point snapshot stores the
       examined grids as ``Grid: a x b x c`` point labels, which
       ``kpoint_grids_from_labels`` reads back. A snapshot names the sweep
       it was adopted from (``sweep_name``, read by
       ``overview_snapshot_sweep_name``), which the overview card shows. The
       spacing series itself is ``distinct_grid_spacings`` in
       ``mufinder.science.kpoint_grids``, which the examiner also uses.
   * - ``mufinder.services.convergence_sweeps``
     - The sweeps each convergence stage lists. A sweep is one cutoff or
       k-point convergence definition, named by its configuration's
       ``name_prefix``; ``ui_state["convergence_sweeps"]`` lists each stage's
       sweeps by definition id (``convergence_sweep_ids``), and the stage's
       ``active_convergence_*_definition_id`` key names the sweep on show.
       The sweep pages show one tab per listed sweep and keep the list current
       as they register, rename and remove sweeps (``add_convergence_sweep``,
       ``rename_convergence_sweep``, ``delete_convergence_sweep``, which returns
       the sweep to show instead, ``drop_convergence_sweep``). A typed name is
       checked by ``sweep_name_problem`` and a new sweep starts as
       ``next_sweep_name`` (``Sweep 2``, ...); a sweep the page registers itself
       is made unique by ``unique_sweep_name`` (ignoring case, on the text and
       on the file-safe job name; ``sweep_names``).
       ``update_convergence_sweep`` writes a sweep's configuration in place,
       and moves a sweep with no job to another cell.
       ``differing_sweep_parameters`` names, by upper-case keyword, the
       parameters a sweep's rows ran with differently, the swept parameter
       left out; a keyword a row leaves out counts as its metadata default
       (``keyword_default_gui_value`` in ``mufinder.castep_io.gui_metadata``).
       The examiner lists them for its completed rows.
       ``settle_convergence_sweeps`` runs when a project loads. For each row
       the sweep on show binds no job for, it adds the job an equivalent
       definition binds (the same cell, folder and row parameters; the same
       prefix first, then any prefix), worked out on a copy of the definition
       with ``sync_equivalent_mappings`` and kept only when the project holds
       the job; a binding the sweep has is never removed or replaced, a value
       recorded in ``removed_sweep_keys`` never gains a carried binding, and the
       other sweeps of a kept list are not copied from. It then keeps a stored
       list that still names the sweep on show, and otherwise derives one (the
       sweep on show, then each older definition that shows a completed or
       in-flight job no earlier sweep shows, oldest first), and numbers a
       listed sweep whose name the sweep on show or an earlier one has
       (`` 2``, `` 3``), except a definition written before job mappings. It
       works everything out before it writes, a failure is logged by
       ``load_project`` and changes nothing, and a second run changes
       nothing.
       Also the label lookups of a definition written before job mappings
       (``cutoff_job_by_label``, ``kpoint_job_by_label``, both through
       ``newest_job_labelled``), which the sweep controllers call.
   * - ``mufinder.services.project_summary``
     - The workflow-stage catalogue the navigator and the project home are built
       from (``WORKFLOW_STAGES``, ``STAGE_GROUPS``: titles and completion goals,
       the groups and their titles taken from ``NAVIGATOR_SECTIONS``;
       ``job_stage_title`` names the page a batch of jobs came from), the
       phases (``STAGE_PHASES`` of ``StagePhase``: Prepare, Find sites and
       Interpret, each holding consecutive top-level stage and group keys in
       workflow order; ``stage_phase``), each
       stage's completion rule (``COMPLETION_CHECKS`` and the ``*_complete``
       functions; a group's rule is that every stage in it is complete), the
       muon-relaxation row and job lookups those rules share
       (``muon_relaxation_row_jobs``, ``muon_relaxation_job_for_row``) and the
       project summary the project home shows (``summarize_project``: each
       stage's status and facts, the host line, the stage of the latest
       activity as ``LastStage``, the muon-site progress and the later
       workflows' results, ``OTHER_RESULT_STAGES``; see
       :doc:`/user_guide/project_home`). ``stage_statuses`` turns one summary
       into the ``StageStatus`` of every stage and group key, with each stage's
       status taken unchanged from the summary; ``group_status`` calls a group
       complete when every stage in it is complete, in progress when any of its
       stages has started, and otherwise not started.
   * - ``mufinder.services.magnetic_field_rows``
     - Durable Magnetic Fields calculation rows
       (``ProjectDocument.magnetic_field_rows``, persisted under
       ``entities/magnetic_field_rows/<id>.json``): host-scoped CRUD
       (``list_magnetic_field_rows``, ``add_row_from_stopping_site``,
       ``add_manual_row``, ``duplicate_row``, ``update_row``,
       ``remove_rows``, ``reorder_rows``, ``unique_row_label``), the strict
       relaxed-structure invariant (``row_has_relaxed_structure``,
       ``row_relaxed_structure_id``, ``row_relaxed_structure``: true only for a
       structural-relaxation ``StoppingSite`` whose derived relaxed
       ``Structure`` exists in the project; UEP and manual rows enforce
       ``include_distortion = False``), deterministic input fingerprinting
       (``magnetic_field_row_fingerprint``), row status projection
       (``magnetic_field_row_status``, ``magnetic_field_row_status_detail``:
       ``incomplete``, ``ready``, ``completed``, ``edited``, ``stale``,
       ``failed``), row-owned ``Result`` storage
       (``magnetic_field_row_owner``, ``store_row_field_result``,
       ``store_row_dipolar_tensor_result``,
       ``store_row_nuclear_relaxation_result``,
       ``record_row_calculation_error``), calculation request preparation
       (``row_muon_site_option``, ``row_field_options``,
       ``prepare_magnetic_field_calculation_for_row``), and load-time
       finalization of migrated schema 10 entities
       (``finalize_migrated_magnetic_field_entities``).
   * - ``mufinder.services.magnetic_samples``
     - Durable, host-scoped saved demagnetizing sample geometries
       (``ProjectDocument.magnetic_samples``, persisted under
       ``entities/magnetic_samples/<id>.json``): host-scoped CRUD
       (``list_samples``, ``create_sample``, ``update_sample``,
       ``rename_sample``, ``duplicate_sample``, ``delete_sample``,
       ``unique_sample_name``), canonical ``DemagnetizingSample`` validation
       and orientation resolution (``canonical_sample_payload``,
       ``demagnetizing_sample``), and row usage tracking
       (``rows_using_sample``, ``sample_usage_count``).
   * - ``mufinder.services.magnetic_structures``
     - Durable, host-scoped saved magnetic structures
       (``ProjectDocument.magnetic_structures``, persisted under
       ``entities/magnetic_structures/<id>.json``): host-scoped CRUD
       (``list_magnetic_structures``, ``create_magnetic_structure``,
       ``update_magnetic_structure``, ``rename_magnetic_structure``,
       ``duplicate_magnetic_structure``, ``delete_magnetic_structure``,
       ``unique_magnetic_structure_name``), building a saved structure from
       host spins or MCIF metadata
       (``build_magnetic_structure_from_host_spins``), canonical
       ``MagneticStructureModel`` encoding/decoding
       (``canonical_magnetic_structure_model``, ``magnetic_structure_model``),
       and row usage tracking (``rows_using_magnetic_structure``,
       ``magnetic_structure_usage_count``).
   * - ``mufinder.services.magnetic_field_calculation``
     - The Magnetic Fields page's field, dipolar-tensor and nuclear-relaxation
       calculations, each in two steps for a worker thread: a ``prepare_…``
       function copies what it needs out of the page and the project, and a
       ``run_prepared_…`` function calculates without them
       (``run_prepared_magnetic_field_calculation`` chooses the commensurate,
       approximant or distribution calculation and words its status line);
       ``run_magnetic_field_calculation``, ``run_dipolar_tensor_calculation``
       and ``run_nuclear_relaxation_calculation`` run in one call. It also
       refuses a field that is not a finite number (``NonFiniteFieldError``,
       ``non_finite_field_label``), counts the sites a calculation covers
       (``equivalent_site_count``) and words a cancelled calculation's status
       (``cancelled_status``).
   * - ``mufinder.services.magnetic_field_results``
     - Each Magnetic Fields row's latest field, dipolar-tensor,
       nuclear-relaxation and muon-polarisation results as ``Result`` records
       with no calculation run, keyed by owner
       (``store_magnetic_field_results``, ``attach_magnetic_field_results``,
       ``remove_magnetic_field_results``, ``magnetic_field_results``,
       ``store_polarisation_result``, ``polarisation_result``; see
       :doc:`/user_guide/magnetic_fields`), and the note shown beside results
       computed at an unrelaxed UEP site (``UNRELAXED_RESULTS_NOTE``), the
       note beside a list of UEP sites (``UNRELAXED_SITE_NOTE``) and the
       status-line suffix for results there (``UNRELAXED_ESTIMATE_SUFFIX``).
       It also holds the calculation-method version of field, dipolar-tensor
       and nuclear-relaxation numbers (``CALCULATION_METHOD_VERSION``, with the
       rule for when to raise it), the test for a stored result that predates
       it (``uses_older_method``) and the note shown then
       (``OLDER_METHOD_RESULTS_NOTE``).
   * - ``mufinder.services.magnetic_field_settings``
     - The Magnetic Fields page's calculation settings as one value
       (``MagneticFieldCalculationSettings``), which the Calculation Settings
       dialog edits and the page reads: their ranges, their saved form keys
       (``with_state``, ``state_items``), the page's settings summary and the
       ``MagneticFieldOptions`` fields they fill (``option_values``).
   * - ``mufinder.services.magnetic_field_sites``
     - The muon sites the Magnetic Fields page offers, by source
       (``muon_site_options``, ``uep_cluster_muon_site_options``,
       ``relaxation_cluster_muon_site_options``, ``MagneticMuonSiteOption``),
       the site a fresh page starts at (``default_muon_site``), host-cell
       restoration and load-time repair of saved UEP selections
       (``uep_site_in_host_cell``, ``repair_saved_uep_site_selections``), the
       relaxed structure a site's distortion correction uses
       (``distortion_structure``) and the source names
       (``RELAXATION_SITE_SOURCE``, ``CUSTOM_SITE_SOURCE``,
       ``site_source_label``). It reads the stored UEP searches through
       ``uep_results`` and the relaxation-analysis workspaces through the
       ``ui_state`` keys of ``project_summary``.
   * - ``mufinder.services.polarisation_simulations``
     - Active-host stored field results as enriched ``FieldSource`` records
       (``field_sources``), running a weighted selection of them with
       cooperative cancellation (``run_polarisation_simulation``, or in two
       steps for a worker thread: ``prepare_polarisation_simulation`` reads the
       project and ``run_prepared_polarisation_simulation`` simulates without
       it), host-scoped ``muon_polarisation`` records
       (``store_polarisation_simulation``, ``polarisation_simulations``,
       ``polarisation_simulation_summaries``, ``rename_polarisation_simulation``,
       ``remove_polarisation_simulation``), staleness and source-readiness
       checks (``stale_sources``, ``removed_sources``,
       ``out_of_date_sources``), shared weighted-source expansion and
       grain-isotropy
       helpers (``flatten_weighted_field_results``,
       ``sources_grain_isotropy_warning``), and UI-free presentation/export
       helpers (``default_simulation_title``, ``duplicate_simulation_title``,
       ``format_experiment_summary``, ``format_relaxation_summary``,
       ``recommended_initial_time_limit_us``, ``polarisation_export_table``).
   * - ``mufinder.services.project_survey``
     - The muon sites found so far, in the active host's cell, for the project
       home's cell survey: the pinned sites in the order of the project home's
       table (``pinned_sites_layer``) and the most refined positions found
       (``discovered_sites_layer``).
   * - ``mufinder.services.project_document``
     - The in-memory project aggregate (``ProjectDocument``), the active host
       (``active_host_structure``), the ancestor lookup that walks back from a
       relaxed host to its unrelaxed parent (``pristine_host_structure``) and
       the read-only definition and job lookups (``definitions_for_stage``,
       ``active_definition``, ``job_for_mapping_key``; see Workflow
       controllers), the stored ``configuration["row_settings"]`` entry of a
       source-keyed row (``row_settings_entry``) and its farm count
       (``num_farms_from_extras``, ``MAX_FARM_COUNT``), and the label of the workflow row that owns a job
       (``job_row_label``), which job provenance records carry for the Journal.
       ``mufinder.services.project_service`` re-exports all but
       ``job_row_label``. The mappings a definition binds jobs through
       (``DEFINITION_JOB_MAPPINGS``, ``definition_job_ids``) are imported from
       ``mufinder.services.project_document`` itself.
   * - ``mufinder.services.supercell_assets``
     - Saved supercell assets built from a host (create, rename, regenerate,
       delete, the frozen rule and its references across both sweep definitions
       and row-based calculation definitions), each workflow's simulation-cell
       selection (``ui_state["workflow_supercells"]`` for convergence sweeps
       and per-row ``supercell_matrix`` forms for Pristine Relaxation, UEP and
       Muon Relaxations), unified matrix display labels
       (``supercell_display_label``), resolution to a structure
       (``resolve_workflow_structure``), and per-atom spins for a structure
       (``structure_atomic_spins``). ``ProjectService`` delegates to it under
       the same method names.
   * - ``mufinder.services.site_generation_service``
     - Candidate muon-site generation for each method (manual, random by
       separation or count, attached to an element, UEP sites),
       clustering generated sites near an anchor, removing and staging
       generated sites, returning staged sites no relaxation row lists to
       ``generated`` (``unstage_sites``), and the generated-site statuses.
       Each entry point changes the document in memory and returns its
       provenance records in a ``SiteGenerationOutcome``; ``ProjectService``
       appends them. ``unstage_sites`` is the exception: it records nothing
       and returns whether a site changed. Random and
       element-attached generation also split into three steps for a worker
       thread: ``prepare_candidate_sites`` copies the active host and the site
       labels on the GUI thread, ``compute_candidate_sites`` computes the sites
       from that copy alone and stops with ``SiteGenerationCancelled`` when
       cancelled, and ``apply_candidate_sites`` adds them on the GUI thread,
       refusing them if the active host or its geometry changed and
       renumbering a label another site took meanwhile. The site-generation
       controller's ``MuonGenerationThread`` runs only the middle step. The
       placement maths is ``mufinder.science.site_generation``. Every
       generation records a
       ``GenerationRun`` (inputs, seed, host space group, outcome) that its
       sites point to through ``source_generation_batch_id``; a random run
       given no seed draws one in ``prepare_candidate_sites``. Clustering near an
       anchor adds the starts' positions before the move to their run.
       ``uep_generation_selection`` converts UEP group representatives to the host
       cell for both the picker and generation; ``uep_site_coordinate_warning``
       flags saved starts with no verified coordinate frame.
   * - ``mufinder.services.uep_results``
     - The UEP batch searches a project holds, one ``uep_batch_search`` result
       per source job with its settings, optimisations, grouping and log:
       storing a finished, regrouped or discarded search
       (``store_uep_batch_search``, which also records the minima as a finding
       and reconciles stopping sites), reading them (``uep_batch_searches``,
       ``uep_batch_search``), shared UEP site-label, source-job and
       periodic-position helpers (``UEP_CLUSTER_SITE_METHODS``,
       ``UEP_POSITION_TOLERANCE``, ``normalize_uep_site_label``,
       ``uep_source_job_id``, ``uep_positions_close``), the
       Generation page's UEP rows (``uep_cluster_source_rows``) and regrouping a
       stored search with a retired or missing grouping when a project loads
       (``regroup_saved_uep_searches``). It also reads and keeps the analysis
       window's layout and view of each source job in ``ui_state``
       (``uep_analysis_state``, ``store_uep_analysis_state``).
   * - ``mufinder.services.uep_sources``
     - The structures a UEP source job can run on, the active host and then
       its completed, converged pristine relaxations
       (``uep_source_structures``), the UEP page's choice among them in its
       form state (``selected_uep_source_structure``,
       ``select_uep_source_structure``, ``normalize_uep_source_selection``)
       and the active UEP definition for a given source structure
       (``uep_definition_for_structure``, delegating to
       ``project_document.active_definition`` with ``input_structure_id`` and
       returning ``None`` when that structure has no UEP definition yet). A
       choice counts only while it names one of those structures; otherwise
       the page uses the active host and ``normalize_uep_source_selection``
       drops the stale id from ``ui_state["uep_form"]`` before saving.
       Storing the page's form
       (``store_uep_form_state``) never stores a structure the page does not
       offer: a report from a picker not yet filled for the project, as when a
       saved form is restored on opening, keeps a stored choice that is still
       offered and otherwise stores none.
   * - ``mufinder.services.uep_grouping``
     - The structure a UEP source job was configured on
       (``uep_source_structure_id``), plus the shared source-cell convention and
       Cartesian-to-host conversion (``uep_search_lattice``,
       ``uep_result_host_position``) used by Generation and Magnetic Fields.
   * - ``mufinder.services.generation_runs``
     - The words for a generation run: its one-line summary
       (``run_summary_line``, also the Journal's line with the seed,
       ``run_journal_line``), its methods-section sentence
       (``run_methods_sentence``), the grouping of generated starts by run for
       the Generation page (``generation_run_groups``), with starts made before
       runs were recorded grouped as "Earlier starts" from their ``properties``,
       and the Generation table's site rows built in group order
       (``generation_site_rows``).
   * - ``mufinder.workflow.naming``
     - Job names (``job_name``), normalised CASTEP seed-label comparison
       (``normalized_seed_label``, ``labels_share_seed_name``) and the remote
       naming of a cluster submission: the workflow directory fragment and
       remote path sanitising.
   * - ``mufinder.workflow.energy_barriers``
     - Besides NEB expansion, the merge and per-pair replacement of serialized
       diffusion-path sources and the removal of stored placeholder
       transition-state parameters.
   * - ``mufinder.science.lattice``
     - Lattice algebra: scalar and broadcast fractional/Cartesian conversion,
       reciprocal-lattice-unit to Cartesian wavevectors
       (``reciprocal_to_cartesian``), lattice inversion, lattice reduction
       (``reduced_lattice``), the length of a lattice's shortest translation, which
       is how far a point is from its own nearest periodic image
       (``shortest_translation_length``, measured in the reduced basis; the
       Supercell Editor and Suggest Supercell both use it), nearest-image
       displacements and distances
       (``nearest_image_distance``, ``nearest_image_distance_matrix``,
       ``nearest_image_delta_matrix``, ``nearest_image_deltas``), which
       every distance that decides something uses, a batch of tolerance tests
       decided exactly as the scalar distance decides them
       (``nearest_image_within``), the per-component minimum-image fold
       (``minimum_image_distance``, ``minimum_image_distance_matrix``), which is
       exact only below about 0.4 of the shortest lattice vector, and periodic
       deduplication (``deduplicate_periodic_positions``).
   * - ``mufinder.science.demagnetization``
     - Demagnetizing tensors of a sample: the shapes (``DemagnetizingSample``),
       the closed forms for ellipsoids and rectangular prisms, the Fourier
       method for voxel shapes (``voxel_demagnetizing_tensor``) and the sample
       orientation from crystal
       directions. Segmenting a photographed plate into an outline is
       ``mufinder.science.sample_image``; loading the image file is the app's.
   * - ``mufinder.science.spglib_compat``
     - spglib access: the one symmetry tolerance every symmetry caller uses
       (``SYMMETRY_TOLERANCE_ANG``), the ``(lattice, positions, numbers)`` cell
       (``spglib_cell``, reading labelled species such as ``Co:1`` as their
       element), the reason a host's symmetry cannot be detected
       (``symmetry_detection_warning``), cached symmetry operations
       (``symmetry_operations``) and symmetry orbits (``symmetry_orbit``), with
       deduplication tolerances passed by each caller. Relaxation constraints
       and energy barriers use ``point_stabiliser_operations`` to keep operations
       whose nearest image of a point lies at or within the supplied tolerance
       in angstroms. The operations retain their order and original translations.
   * - ``mufinder.science.spin_symmetry``
     - The spin-aware symmetry policy: which crystal operations a muon in a
       given charge state may use in a host with collinear spins
       (``spin_symmetry``, returning a ``SpinSymmetry`` with its operations,
       ``SpinSymmetryPolicy`` and label), the charge-state rule
       (``spin_policy_for_charge_state``), when spins are usable
       (``usable_collinear_spins``) and the spin-match tolerance. Energy
       Barriers reaches it only through ``hop_symmetry_operations`` in
       ``mufinder.science.energy_barriers`` (and the private helper behind it),
       so hop listing, stored-hop matching, NEB
       endpoint alignment, transition-state candidates, saddle seeds, mode
       rotation, the Quantum Corrections principal axes, magnetic
       counterparts (``magnetic_counterparts``), the viewer's symmetry copies of a
       hop (``hop_symmetry_copies``, reached through
       ``energy_barrier_hop_copies`` in ``mufinder.services.source_candidates``)
       and catalogue matches and
       candidates (``catalogue_site_matches``, ``catalogue_site_candidates``)
       use one set; ``tests/science/test_spin_symmetry.py`` fails if a caller filters
       operations by spin itself. Those operations are the pristine host's. In
       Energy Barriers, ``cell_host_drift`` in the same module, over
       ``rigid_host_drift_median_supercell_fractional`` in
       ``mufinder.science.muon_distortion`` (the geometric median of the paired
       host displacements, which follows a rigid translation exactly and turns
       with the cell), is
       the one frame rule they are applied under: each relaxed cell's rigid host
       drift is taken out before an operation acts on its muon, and a hop's positions,
       its transition-state candidates, its preview supercell
       (``energy_barrier_path_preview_structure``), its symmetry copies, and both NEB endpoints and the
       intermediate image are in the hop's initial endpoint cell's frame, the
       pristine host moved by that cell's drift. A saved transition state and a
       magnetic counterpart are in the pristine frame, where a new relaxation starts.
       ``evaluate_path_barriers`` in ``mufinder.services.source_candidates`` matches
       band endpoints and the band peak to the relaxations they stand for as given
       or, failing that, with each structure's drift taken out.
       The Quantum Corrections principal axes (``site_image_rotation``) apply the
       operations to the raw relaxed and phonon muon positions.
   * - ``mufinder.science.ase_bridge``
     - Structure to ASE ``Atoms`` (``structure_to_ase_atoms`` with
       ``skip_muon``, ``sanitize_symbols`` and ``record_species_labels``),
       the muon-label and element-symbol rules, and the reduced formula and
       formula units per cell (``reduced_formula``).
   * - ``mufinder.science.muon_distortion``
     - Pairing a relaxed muon supercell with its pristine host
       (``map_muon_distortion``): supercell detection, the finite correction
       cell, muon-site matching and one-to-one atom mapping, and carrying the
       pairing to a symmetry-equivalent site
       (``equivalent_site_distortion``). The nuclear-relaxation and
       dipolar-field distortion corrections both use it. Two rigid host drift
       measures share that pairing: the gated centroid
       (``rigid_host_drift_supercell_fractional``) for the distortion readouts,
       and the geometric median (``geometric_median``,
       ``rigid_host_drift_median_supercell_fractional``) for Energy Barriers.
   * - ``mufinder.science.relaxation_analysis``
     - Grouping relaxed muon sites into distinct sites: symmetry-aware
       nearest-image distances (``symmetry_distance_matrix``), connected
       components within a tolerance (``cluster_connected_components``, the
       one connected-components grouping of relaxed sites), and the
       hierarchical and k-means methods over energy and asymmetric-unit
       position with each feature's span floored at a physical scale
       (``cluster_soprano_style``, ``floored_feature_scaling``,
       ``distinct_feature_count``, over ``mufinder.science.feature_clustering``);
       also anchoring and displacement analysis.
   * - ``mufinder.science.uep_clustering``
     - Grouping the minima of a UEP batch search into distinct sites by
       symmetry-orbit distance and classical-energy limit
       (``group_uep_minima``, over ``cluster_connected_components``). The
       minima's distances are measured once (``measure_uep_minima``), so
       regrouping at another tolerance is cheap.
   * - ``mufinder.science.nuclear_relaxation``
     - Nuclear dipolar second moments: isotope data, one vectorised lattice sum
       to ``NUCLEAR_SUM_RADIUS_A`` plus the analytic continuum tail, for each
       mode (``calculate_nuclear_relaxation``), the moment tensors and ZF
       Cartesian field covariance (``calculate_nuclear_width_tensors``,
       ``NuclearWidthTensors``, ``zf_covariance_us2``), symmetry-rotated tensor
       mapping (``rotate_nuclear_width_tensors``), and the bounded symmetry-orbit
       LRU cache and polycrystal summary (``cached_nuclear_width_tensors``,
       ``nuclear_sigma_summary``).
   * - ``mufinder.science.polarisation``
     - Muon-spin polarisation from field results: the precession kernel, exact
       3D Gaussian nuclear dipolar field convolution for ZF/LF and secular Van
       Vleck TF broadening, the ``|B|`` histogram evaluation, site weighting,
       grouped-result expansion (``expand_grouped_field_results``), shared
       stored applied-field helpers (``stored_applied_field_T``,
       ``stored_applied_magnitudes_T``, ``strip_applied_field``), cooperative
       cancellation (``PolarisationCancelledError``), powder averages
       (``calculate_polarisation``, ``calculate_lf_polarisation``,
       ``calculate_tf_polarisation``) and spectra (``calculate_spectrum``).
   * - ``mufinder.science.polarisation_simulation``
     - One polarisation simulation in the laboratory frame: geometry, scalar
       applied field along the beam (``resolve_applied_field_T``,
       ``summarize_stored_applied_magnitudes_T``), crystal orientation from
       lattice directions (``crystal_rotation_from_beam``,
       ``crystal_rotation_from_directions``), sample, nuclear field inclusion,
       single mutually exclusive dynamics model, grain-field isotropy check
       (``grain_field_isotropy_warning``), automatic time-grid sizing
       (``automatic_time_points``), adaptive powder Fibonacci-sphere quadrature
       (``ADAPTIVE_SPHERE_POINTS_STEPS``), fixed exact dynamics and ×4
       zero-padded baseline-subtracted spectra, and legacy spectrum replay
       (``PolarisationSettings``, ``simulate_polarisation``,
       ``PolarisationSimulation``).
   * - ``mufinder.science.dynamics``
     - Strong-collision dynamic polarisation from a static trace
       (``calculate_dynamic_polarisation``, ``DynamicPolarisationResult``), by
       the exact discrete recursion (with cooperative cancellation via
       ``should_stop``) or the damped FFT.
   * - ``mufinder.science.relaxation_functions``
     - Reference relaxation functions (Kubo–Toyabe in zero and longitudinal
       field, dynamic Lorentzian, Keren, Abragam) and their descriptions
       (``RELAXATION_FUNCTIONS``, ``RelaxationFunction``).
   * - ``mufinder.science._muesr_compat``
     - The ``muesr`` import boundary (``muesr_imports``): NumPy alias
       restoration, a temporary ``cgi`` stand-in on Python 3.13+ and the
       ``cgi`` deprecation-warning filter. Import ``muesr`` modules only inside
       it.
   * - ``mufinder.castep_io``
     - CASTEP syntax: cell and param parsing and writing, keyword metadata
       (``schema``) and validation (``validators``); see
       :doc:`/castep_keyword_catalog`.
   * - ``mufinder.castep_io.gui_metadata``
     - How the app shows a CASTEP unit (``unit_display_text``: ``1/ang`` as
       ``Å⁻¹``, ``eV/ang`` as ``eV/Å``, ``cm-1`` as ``cm⁻¹``; see
       :doc:`/ui_text`), for the parameter editors and their Info, block
       summaries, the geometry table, comparison tables, the Journal and the
       site browser alike; and whether a keyword's label already names its
       unit (``keyword_unit_in_label``). Display only: files, parsed values and
       saved calculation parameters keep CASTEP's token; a comparison table
       saves its parameter differences as displayed.
   * - ``mufinder.castep_io.continuation``
     - The changes MuFinder permits on continuation by task
       (``RELAXATION_CONTINUATION_SETTINGS``, ``PHONON_CONTINUATION_SETTINGS``).
       ``settings_kept_from_checkpoint`` compares the original and proposed
       inputs and names changes that require a fresh run. Every route that
       continues a job uses it (see :ref:`continuation-changes`).
   * - ``mufinder.persistence.project_codec``
     - Decoding each persisted project entity into its domain record
       (``*_from_dict``, ``ENTITY_DECODERS``, ``jobs_in_creation_order``) and
       the read-side repairs for older projects; encoding is ``to_jsonable``
       in ``mufinder.persistence.codec``.
   * - ``mufinder.persistence.codec``
     - Encoding to JSON (``to_jsonable``), the strict readers of record fields
       (``parse_uuid``, ``parse_datetime``) and the lenient readers of loosely
       typed saved state such as ``ui_state`` entries, which give ``None``
       instead of raising (``uuid_or_none``, ``int_or_none``,
       ``float_triplet_or_none``; ``uuid_list`` reads a list or a single value
       as UUIDs and skips what is not one, as the site ids a page's signal
       carries), and ``float_triplet``, which reads three floats and raises
       ``TypeError`` or ``ValueError`` otherwise.
   * - ``mufinder.persistence.migration_save``
     - The schema-advancing save journal: plan validation, durable commit and
       direct replay before loading or retrying a save.
   * - ``mufinder.domain.constants``
     - Every physical constant and unit conversion (``HBAR_J_S``,
       ``MU0_T_M_PER_A``, ``BOHR_MAGNETON_J_PER_T``, ``BOHR_RADIUS_ANGSTROM``,
       ``MUON_MASS_AMU``, ``MUON_GAMMA_RAD_S_T``, ``MUON_GAMMA_RAD_US_T`` and the rest), each taken from
       ``scipy.constants`` (CODATA 2022) or an exact SI definition, with its units
       in its name. The only module that imports ``scipy.constants`` or
       ``ase.units``. Derived, workflow-specific factors stay in their science
       module, built from these constants.
   * - ``mufinder.domain.magnetic_properties``
     - Spins and propagation vectors read from ``Structure.properties``
       (``atomic_spins_from_structure``,
       ``atomic_spins_from_magnetic_moments``,
       ``propagation_vector_from_structure``, ``has_nonzero_spins``).
   * - ``mufinder.domain.text``
     - Helpers for text shown to the user, for every layer that builds it:
       ``plural`` writes a count that agrees with its number (``1 job``,
       ``3 jobs``; see :doc:`/ui_text`), ``natural_sort_key`` orders
       labels with their numbers compared as numbers (``site_2`` before
       ``site_10``), and ``execution_target_text`` names where a job runs
       (``this computer``, or the cluster's name). The name of each muon
       generation method, which the ``Generate sites`` picker and the Journal
       both show, is ``GENERATION_METHOD_LABELS`` in
       ``mufinder.domain.models``.
   * - ``mufinder.domain.workflows``
     - The immutable static-metadata registries for every
       :class:`~mufinder.domain.enums.WorkflowStage` (``STAGE_SPECS``,
       ``StageSpec``, ``stage_spec``, ``stage_spec_for_route``), the navigator's
       sections (``NAVIGATOR_SECTIONS`` of ``NavigatorSection``; a stage's
       ``section``, from which the navigator builds its groups) and a page's
       name as the navigator shows it, after its section, which the Journal
       uses (``stage_page_name``: ``Convergence Testing > Cutoff Energy``), or
       without it, which the supercell editor uses (``with_section=False``:
       ``Cutoff Energy``), and every job
       ``calc_type`` (``CALC_TYPE_SPECS``, ``CalcTypeSpec``,
       ``calc_type_spec``), including legacy read-only calc types. Owns the
       canonical ``*_CALC_TYPE`` and definition job-mapping constants
       (``DEFINITION_JOB_MAPPINGS``, ``SWEEP_JOB_MAPPING_KEYS``,
       ``ROW_JOB_MAPPING_KEYS``, ``LABELLED_ROW_STAGES``,
       ``ENCODED_ROW_KEY_STAGES``, ``CONFIGURE_ACTIONS``,
       ``STANDARD_JOB_OUTPUT_SUFFIXES``) that ``project_document``,
       ``project_summary``, ``journal``, ``job_paths``, ``job_artifacts``,
       ``job_monitoring`` and ``job_progress`` read; ``mufinder.workflow.*``
       re-exports its public ``calc_type`` constants from here. Enforced
       complete by ``tests/test_agent_harness.py``.

Table columns
~~~~~~~~~~~~~

One rule sizes the columns of every workflow job table, the Host Structure atom
table, the Muon Sites table and the project home's site table, applied by
``balance_table_columns`` (``mufinder.app.workflow_table_utils``). A table
declares at most its main column, and which columns hold numbers; it sets no
widths of its own. A main column is a label that can grow long (a job label, a
hop's name); a table whose labels stay short, such as a convergence sweep's
values, has none.

- No column is narrower than its contents (header and cells, cell widgets
  included) while the viewport has room. A column of text claims at most
  ``TEXT_COLUMN_MAXIMUM_FLOOR`` (240 px at the designed text size); a longer
  cell is shortened with ``…`` and, unless it has a tooltip of its own, its
  tooltip gives it whole.
- The spare width goes to the columns of text. The main column takes half, and
  the others share the other half in proportion to their contents, each growing
  by at most half its contents; what that leaves goes to the main column too.
  So short values (a status, a count, a flag) stay near their contents. A table
  with no main column shares the spare width in proportion to the contents.
  Columns of cell widgets (buttons, boxes) keep their contents' width.
- A viewport narrower than the contents scrolls sideways by pixels, unless the
  columns of text can give up enough of their cell padding
  (``PADDED_CELL_HORIZONTAL_PADDING`` each, taken from them evenly) and, when
  that is not enough, columns of numbers their trailing gap, to fit with every
  text whole. The width is
  taken as it will be once the rows' vertical scroll bar has come or gone, and
  a table being shown is sized after the layout has given it its size, so
  adding rows sizes the columns once.
- Every column can be dragged; a dragged width is kept and takes no spare width.
- Each column is measured once and again only when its cells change, rows come
  or go, its cell widgets change size, or the table's font or style changes;
  a resize measures nothing. Every row is measured, not a sample.
- A column of single numbers is right-aligned, cells, header and cell editor
  (``align_number_columns``): energies, lengths, counts, runtimes, coordinates,
  and a spin typed beside the coordinates. Its text is shown with
  ``NUMBER_TRAILING_GAP`` after it, two no-break spaces (about 6 px at the
  designed text size), so it keeps clear of the next column; Qt measures, draws
  and elides them with the text. ``WorkflowTableHeader``, the header
  ``create_workflow_table`` gives every table, shows a right-aligned label the
  same way, on every line of the label. Labels, job IDs, grids such as ``4×4×4``, triples of numbers and a
  sweep's typed values stay left-aligned.
  Only how the cells are drawn changes, so sorting, copying and exporting do not.

``test_columns_fit_their_contents_and_share_the_spare_width`` in
``tests/app/test_job_table_baseline.py`` measures the rule on every table in
``JOB_TABLES``. The Job Dashboard is its one exception: it shares its spare
width by the weights of the layout approved from a mock-up, through
``distribute_spare_column_width``, and right-aligns ``Runtime`` and ``Cores``.

Widget contract
~~~~~~~~~~~~~~~

A workflow widget that stages jobs follows one shape, so ``MainWindow`` and the
controllers treat every workflow alike:

- **Signals.** ``form_state_changed``, ``configure_requested``,
  ``submit_local_requested``, ``submit_cluster_requested``, ``cancel_requested``,
  ``inspect_failed_requested`` and ``remove_requested`` (the convergence sweeps name it
  ``remove_cutoff_requested`` / ``remove_grid_requested``). The submit
  signals carry the selected keys, or every key when nothing is selected, and
  the run buttons' labels say which.
- **Methods.** ``collect_state`` / ``set_form_state`` round-trip the persisted
  form state, and ``set_form_state`` suppresses ``form_state_changed`` while it
  restores; ``set_runtime_states``, ``set_parameter_species_options``,
  ``set_supercell_options``, and ``set_project_defaults`` or
  ``set_xc_functional_default`` push project state into the widget.
- **Persisted form state.** ``ui_state["<workflow>_form"]`` holds a job-name
  prefix and a row list. Each row stores its label, its supercell matrix as a
  3×3 list, its parameter values as the diff from the implicit defaults (a UEP
  row stores the dialog's values with its pinned task and density flag), and
  its sorted ``added_advanced`` names. The two convergence sweeps keep their
  own key-list shape instead (see Sweep convergence widgets).
- **Rows.** The row id lives in the label item's ``UserRole``; per-row controls
  are ``SelectionSnapshot`` buttons that resolve their targets through the shared
  targeting rule; a delete-shortcut handler returns early while the table is
  editing a cell; a row whose job is active or completed is locked by
  ``workflow_row_is_locked`` and its parameter dialog opens read-only. A
  failed, stopped or cancelled row is editable, since running it again
  rebuilds its inputs, and the row menu's Run entries follow
  ``READY_WORKFLOW_ROW_STATUSES``, the submit filter.
- **Supercells.** A widget with a supercell column (pristine relaxation, muon
  relaxation, UEP) delegates it to one ``SupercellColumn``. The column holds the
  project supercell options, each row's matrix and the project k-point
  reference; it builds every row's combo (``Unit cell``, the project options,
  the row's own matrix when it is not an option, ``Manage supercells…``),
  applies a choice to the targeted rows through the shared targeting rule, and
  derives the row's suggested k-point grid, the grid's equivalent spacing for
  the parameter dialog, and the grid-adjustment message. The widget supplies
  only its hooks: normalise row parameters, refresh rows, emit state, the
  manager request and which rows may change (locked and read-only rows may
  not).
- **Row parameter dialog.** Configure and inspect go through
  ``run_row_parameter_dialog``. The widget supplies the targeted rows' effective
  parameters and advanced names, the dialog seed, its locked values and
  sanitiser; the launcher titles the dialog ``Configure …`` or ``Inspect …``,
  applies the k-point sampling preference, marks parameters that differ
  between the rows as mixed, sanitises what the dialog returns and resolves it
  per row, keeping each row's own value for a mixed parameter left untouched.
  It returns ``None`` on cancel and for a read-only inspection; the widget
  only stores the per-row result. The launcher passes the seed, advanced names
  and mixed names to the ``ParameterDialog`` constructor, so the rows are built
  once per open, and deletes the dialog once it closes.
- **Parameters.** Specs exclude ``task``; defaults are seeded from the schema
  and the project defaults; effective parameters carry at most one of
  ``kpoint_mp_grid``, ``kpoint_mp_spacing`` or ``kpoints_list``; every restore passes through the
  shared sanitiser (``sanitize_parameter_mapping``); the shared rows come first (see Workflow parameter surface
  policy).
- **Layout.** A ``PageHeader`` with the title, subtitle and project-defaults strip;
  a controls row (``Add…``, a count label, ``Remove selected``,
  ``Configure selected parameters…``); and the ``run_jobs_box`` under the table,
  with the job-name prefix and the two run buttons.
- **Accessible names.** Every control a page shows has a name a screen reader
  can announce: its own text, a ``QLabel`` buddy (``setBuddy`` where a visible
  label already says it; a form-layout row label is one) or
  ``setAccessibleName``. A control is named where it is built, in the words
  the page already shows, in Title Case. A table takes the title of the group
  that holds it (``create_workflow_table`` takes ``accessible_name``, and
  ``RowTableWidget`` names its tables after the table group). Every control in
  a table row says which row it acts on through ``name_row_control``
  (``Remove <label>``, ``Configure <label>``, ``Supercell for <label>``) and is
  renamed when rows are added, removed, reordered or edited; a row whose label
  is blank is named ``row N`` (1-based, through ``blank_row_name`` /
  ``row_display_name``, with its charge state on Muon Relaxations, matching the
  parameter dialog's row line); a source row is named by its first cell
  (``source_row_label``). A parameter editor is named after its keyword. The
  accessible-name census in :doc:`/quality_and_automation` enforces it.

The quantum-corrections and energy-barriers widgets list project sources
rather than staged rows, so they follow the run, Configure and row-menu parts
of this contract through ``SourceTableWidget`` (see Source table widgets) and
have no form state, supercell column or Add button.

Row table widgets
~~~~~~~~~~~~~~~~~

Pristine relaxation, muon relaxation and UEP subclass one base,
``mufinder.app.workflow_row_widget.RowTableWidget``, which implements the widget
contract above once for a table of labelled job rows. A row is keyed by its
row id; it is submitted and tracked under its *submission key*, the
label (muon relaxation qualifies it with the charge state, and keeps one table
per charge state).

The base owns the table and the shared cells (label, supercell, status,
Configure, remove), job-name length checks (``job_name_length_problem`` in
``mufinder.workflow.naming`` caps a row's normalised CASTEP seed name — prefix
plus label — at ``MAX_JOB_NAME_LENGTH`` characters, refusing an overlong label
when typed, showing an inline warning under ``Job name prefix`` when the prefix
or any editable row exceeds the limit, and refusing submission before planning
for the rows being submitted; ``compact_job_name`` deterministically compacts
overlong generated Energy Barriers NEB, Hyperfine Coupling and Quantum
Corrections seeds to ``MAX_JOB_NAME_LENGTH`` (while preserving unrecorded
inferred directories of existing quantum jobs), and ``compact_suffixed_job_name``
keeps collision-suffixed (``free_job_seed``) and fresh ``_phonon`` seeds within
``MAX_JOB_NAME_LENGTH``;
``WorkflowJobController.plan_new_job`` and ``plan_move`` enforce
``validate_job_folder_name`` with suffix headroom ``MAX_JOB_FOLDER_NAME_LENGTH``
and ``WorkflowJobController.submit`` and ``accept_submission`` turn
``JobNameTooLongError``, ``ENAMETOOLONG`` or Windows error 206 into a clear
warning), unique labels (a label edit another row of the same table
already has, or that normalises to the same CASTEP seed name via
``mufinder.workflow.naming.labels_share_seed_name``, is refused and the old
label put back, with the focus on that cell once the box closes
(``selection_snapshot.focus_table_cell``), and ``Add job`` counts on past any
label or normalised seed name in use; a label colliding with a submission key an
existing job still holds in the same scope is refused and skipped the same way,
by the row remover's ``colliding_bound_label``
(``LabelledRowController.colliding_bound_label``, across every row definition,
per charge-state tab on Muon Relaxations, while still refusing exact reuse of a
bare legacy binding across charge states), since a row given that key would take
the job's state or collide with its seed name; a renamed row takes its jobs to
its new key through the remover's ``rename_row``
(``LabelledRowController.rename_row``, which rebinds the key and relabels the
row in every row definition that binds it, through
``definition_mappings.rename_row_in_definition``, exempting only the specific
bindings that move with that rename so a row can change its own label's
punctuation or whitespace when no other bound label collides), and a row whose
rename would take jobs is not left blank; a loaded form may hold a repeat, and
a removal of one of its rows without the other, a read-only row counting as
left, is refused, while a locked row of a repeat may be renamed when renaming
it would take none of the jobs (the remover's ``row_takes_jobs``: another row
of its label has the settings they ran with, and keeps the label and the
jobs)), row lookup, the selection and the row menu, the delete shortcuts,
per-row remove targeting (a row's Configure opens that row alone), removal with
its confirmation (with a row remover, ``set_row_remover``, the page's
controller, the confirmation's count of jobs to cancel is the remover's
``cancelled_job_count``, and the rows stay in the table while the remover runs
and only those it drops through ``remove_rows_for_keys`` go, so Cancel at a
file question leaves the table exactly as it was, rows never configured
included; without one, ``remove_requested`` announces the rows and they go),
the parameter dialog, runtime refresh, the locked-row rule and the shared
recorded-runtime hooks (``_locked_runtime_for_row``,
``_display_supercell_matrix``, ``_added_advanced_for_row``,
``_row_uses_recorded_settings``, ``_effective_params_for_row`` and
``ownership_config_for_rows`` via ``build_config_for_rows``, with
``_SYNCS_LOCKED_DRAFT_SUPERCELL`` opting UEP into updating a locked row's
shared draft matrix during ``sync_supercell_matrices`` while locked relaxation
rows keep their matrix frozen in place), config
validation (empty and duplicate labels, normalised seed-name collisions on
non-read-only rows where at least one row is unlocked or collides with a hidden
bound job, then each row's parameters) and submission, the form-state plumbing (``_restoring_form`` clears the rows,
re-normalises them afterwards and emits the restored state once) and the page
layout. ``RelaxationRowTableWidget`` adds the geometry-relaxation parameter
surface, project-default seeding, row values stored as the diff from the
row's implicit defaults (skipping locked and read-only rows during
re-normalisation so default or lattice changes never mutate them), and the "Continue relaxation…" row action
(``set_continuable_predicate``, ``continue_relaxation_dialog_seed``, and
``row_values_to_store``, which previews the values an edit would store so the
Continue dialog renders what accepting writes).

A subclass declares its columns, workflow stage, pinned parameters, dialog
wording and empty-row status as class attributes and implements three public
hooks, as a controller implements its hooks: ``create_row_cells`` and
``refresh_row_cells`` for its own columns, and ``build_config_for_rows`` for
its run and ownership configurations from the validated rows. It keeps its own ``collect_state`` and
``set_form_state``, built from the base's row helpers, and calls
``_build_layout`` (with its title, extra header widgets, table view and run-row
extras) and ``_connect_signals`` at the end of ``__init__``. A behaviour only
one workflow has is an override of a private base method with a default:
muon relaxation's read-only imported rows (``_row_is_read_only``,
``_configurable_row_ids``, ``_removable_row_ids``), its muonium spin default
(``_row_default_overrides``) and its charge-state tables and keys; UEP's
parameter surface and k-point rule. Never copy a base method into a
subclass to change it; add the hook.

Source table widgets
~~~~~~~~~~~~~~~~~~~~

Quantum corrections, hyperfine coupling and energy barriers subclass one base,
``mufinder.app.workflow_row_widget.SourceTableWidget``. Their rows are not
staged by the user: each row is a source read from the project through
``mufinder.services.source_candidates`` (a relaxed muon site, a diffusion
path), shown in the order the widget's ``set_sources`` receives, and
submitted, configured and tracked under the row's source key. The source
rows are frozen dataclasses carrying at least ``key`` and ``status``, and
``configured`` when the table has a Configure column.

The base owns the key lookups (``selected_source_keys``, the key at a row,
the keys at a set of rows), the run targeting (the selection, else every
row), Configure Selected, the source table's row menu (Run, Cancel, Inspect,
Configure, an optional Remove, then the widget's extra entries), the table fill with the per-status colour of the Status cell and
any per-row Configure button, which opens its own row alone, and the
action-state refresh that enables Configure Selected from the selection.

A subclass declares its status and Configure columns (``None`` for a table
whose rows are configured from the selection, as in energy barriers), the
workflow named on the Configure button and the names of its configure and run
signals as class attributes, so each widget keeps its own signal names. It
implements three public hooks: ``source_row_values`` (the text of the leading
columns), ``create_source_row_cells`` (its own cells) and
``refresh_source_actions`` (its own actions for the selected rows). Quantum
corrections and hyperfine coupling share ``RelaxedSiteSourceTableWidget`` on
top of it, which adds ``Add sites…``, the empty-table text, a read-only site
label, a greyed stale row and confirmed row removal (full row-and-job removal
through ``set_row_remover`` and ``confirm_removal_with_jobs`` with a per-row
remove control, as well as unsubmitted-only removal when
``_ALLOWS_JOB_REMOVAL`` is false). Both quantum corrections and hyperfine
coupling show one Convergence/Relaxation-style table with inline results,
per-row Configure and remove controls, and a bottom ``Run jobs`` group
(quantum corrections adds ``Open analysis`` and hyperfine coupling adds
``Use in Magnetic Fields``); energy barriers adds the endpoint pair that
generates paths, path removal and the NEB inspector, and its view is created
lazily (see Construction).

Sweep convergence widgets
~~~~~~~~~~~~~~~~~~~~~~~~~

The cutoff and k-point convergence widgets subclass one base,
``mufinder.app.sweep_convergence_widget.SweepConvergenceWidget``. A row is keyed
by its sweep value, typed into the key column (a cutoff energy in eV, or a
Monkhorst-Pack grid), and is submitted, tracked and removed under that key.
The sweep's ``SweepKeyCodec`` (``CUTOFF_KEY_CODEC``, ``KPOINT_GRID_CODEC`` in
``mufinder.app.convergence_types``) parses and formats the key column, names a
key in dialogs and warnings, normalises keys from signals, runtime states and
persisted state, gives the key's JSON form, and gives the order rows are kept
in (a cutoff by its value; a grid by its number of k-points, then the grid).

Add and the generator put every row in that order, through a stable sort of
the table, so the selection, the current cell and each row's Configure and
remove buttons move with their rows, and of two rows with the same value the
first (the one that shows the job) stays first. An in-place edit leaves its
row where it is until the next Add or generator run that adds a key. The generator only adds the
keys not listed yet; its dialog says how many it adds and how many are listed
already through the shared ``GeneratorCountLabel``. Add starts from
``next_key`` of the highest listed key.

The base owns the simulation-cell picker, the table (key, status, total
energy, max force, Configure, remove), the selection and row menu, the delete
shortcuts, per-row remove targeting (a row's Configure opens that row alone), removal with its
confirmation (a row whose key does not parse, or that repeats a value an
earlier row holds, is dropped in place without touching any job; the others
are emitted on the widget's removal signal and removed through
``remove_keys``, which removes the first row holding each value), per-row
buttons that find their row when clicked, so they act on the row they sit in
after its value is edited, the parameter dialog, runtime refresh with the locked-row
rule and the Examine button (enabled by two completed rows with energy and
force), config validation (unparseable, empty and duplicate keys, then each
row's parameters) and submission, and the form-state round trip. Run builds the
sweep's ``ConvergenceConfig`` from each row's effective parameters through
``shared_sweep_params`` (the values every row shares, with the workflow's task)
and ``group_sweep_overrides`` (the rows that differ from those in the same way,
grouped), both in ``mufinder.app.convergence_types``. The
persisted form state keeps each sweep's own field names:
``ui_state["convergence_form"]`` holds ``cutoff_energies`` and
``cutoff_parameter_rows`` (each row's ``cutoff``), and
``ui_state["kpoint_convergence_form"]`` holds ``kpoint_grids`` and
``kpoint_parameter_rows`` (each row's ``grid``); both also hold the generator
dialog's ``range`` values, and per configured row its parameters and sorted
``added_advanced`` names. Restoring lists every key the key list or a
configured row names, once, in that order. A configured row is restored with
the parameters it was saved with, never compared with the page's defaults, so
it stays configured whichever project the page showed before. Only a sweep
with no saved rows takes them from its definition, which lists every value
with parameters; the controller marks those rows
(``ROWS_FROM_DEFINITION_FIELD``), and there a row equal to the page's defaults
reads as using them, as it does in the cutoff sweep's legacy ``shared_params``
form. Opening a project gives the sweep pages its defaults before their rows
are restored, so those rows are compared with the opened project's defaults.

Each sweep is a tab in a ``JobTableTabs`` (``mufinder.app.workflow_table_utils``),
one table per tab, each wired with ``wire_job_table`` and an ``on_show`` test,
so the shared controls, the selection count, Examine and the run buttons act on
the tab on show. The base keeps each tab's rows' own state (parameters, added
advanced names, runtime states) with its table; the row code works on the tab
on show, or on a hidden tab while restoring or removing its rows. The
controller pushes the tabs (``set_sweeps`` with ``SweepTab`` records from
``mufinder.app.convergence_types``: id, name, whether it may be renamed, and
its job counts for the removal question); a tab the page already has keeps its
rows, and the page's one sweep before the project stores any (id ``None``)
becomes the first sweep stored. The page emits ``sweep_shown``,
``new_sweep_requested`` (a name and the rows to start with: a copy of the tab
on show, or none), ``rename_sweep_requested`` and ``remove_sweep_requested``;
``SweepNameDialog`` asks for a name and refuses one
``sweep_name_problem`` refuses, staying open. The form state's top-level fields
are the tab on show's, with its name as ``name_prefix``, and ``sweep_forms``
holds every stored sweep's rows by id (see :doc:`/compatibility_policy`).

A subclass declares its codec, workflow stage, sweep keyword, persisted field
names, removal signal name and wording as class attributes and implements
three public hooks: ``next_key`` (the key a new row starts from),
``prompt_new_key`` (what Add asks for: the cutoff sweep adds the next cutoff,
the k-point sweep opens a grid dialog) and ``generate_keys`` (the range or
spacing generator dialog). A behaviour only one sweep has is an override of a
private base method with a default: the cutoff sweep reads a task-only row as
the defaults (``_is_legacy_default_row``) and restores legacy
``shared_params`` / ``overrides`` state (``_restore_legacy_parameters``); the
k-point sweep generates grids for the lattice of the shown sweep's cell
(``set_generation_context``) and drops the shared defaults that conflict with
the project cutoff (``set_cutoff_default``).

Controller naming
~~~~~~~~~~~~~~~~~

A workflow's definition stores its jobs in ``job_ids_by_<key>`` (and
``job_seed_names_by_<key>`` when seed names differ from labels), its calc type
is ``castep_<workflow>``, and ``build_states`` projects each job through
``effective_row_status`` so a ``defined`` job with configured inputs reads
``ready``.

Workflow controllers
--------------------

``mufinder.app.workflow_controllers`` is a thin controller layer inside the app
layer, between the ``MainWindow`` widgets and the services, workflow and science
layers. Each
:class:`~mufinder.app.workflow_controllers.base.WorkflowJobController` owns one
workflow's submit, materialize, result and refresh cycle. The job actions
that cross workflows (the Job Dashboard's actions, submission to the local
runner or a cluster, resubmission, cancel and inspect) live on
:class:`~mufinder.app.jobs_controller.JobsController`, which the context's job
dispatch callables reach; ``tests/test_agent_harness.py`` fails if an
``_on_submit_*`` / ``_materialize_*`` handler appears on ``MainWindow``.

Construction
~~~~~~~~~~~~

A controller is a plain Python object (not a ``QObject``; it owns no signals)
built from three inputs:

1. the shared
   :class:`~mufinder.app.workflow_controllers.base.WorkflowControllerContext`:
   the narrow, late-bound callables every controller needs (document access,
   persistence, job dispatch, status reporting, warnings,
   ``prepare_jobs_for_resubmission``, the ``job_file_cleanup`` service and
   the row-removal handles). Nothing workflow-specific goes in it;
2. an optional per-controller deps dataclass of required, precisely typed
   callables, defined in the controller's own module (for example
   ``ConvergenceCutoffDeps``);
3. the controller's own view. A controller whose view is created lazily takes
   a ``view_getter: Callable[[], Widget | None]`` instead and makes
   ``refresh_view`` a no-op while the getter returns ``None``; it is still
   constructed and registered at startup so a completed job dispatches through
   it whether or not the view was ever opened.

A controller holds no reference to ``MainWindow`` and never imports the
``main_window`` module, so it is unit-testable without a window.

Three class attributes declare which calculation definitions a controller owns:

- ``stage``: the :class:`~mufinder.domain.enums.WorkflowStage` of its
  definitions;
- ``definition_calc_type``: the calc type of its definitions, or ``None`` to
  accept any at ``stage``. It is distinct from ``calc_types``, which lists the
  calc types of the controller's *jobs* for result dispatch;
- ``active_key``: the ``ui_state`` key that stores the id of the definition the
  user last configured, or ``None`` when the newest definition is always the
  active one (quantum corrections, energy barriers).

From these the base class answers every definition and job lookup through the
read-only queries in :mod:`mufinder.services.project_document`, so no workflow
repeats them:

- ``definitions()`` returns the matching definitions, newest first
  (``definitions_for_stage``). Registration gives each definition a
  ``created_at`` strictly later than every existing one
  (``next_definition_created_at``), so the order is creation order before and
  after a reload; definitions that share a timestamp are ordered by id;
- ``active_definition()`` returns the definition named by ``active_key`` when
  it still matches, and otherwise the newest match (``active_definition``);
- ``job_for_key(definition, key, *, mapping_name="job_ids_by_label",
  calc_type=None)`` returns the job a definition's id mapping binds to a row
  key, or ``None`` when the mapping, the id or the job is missing or the job's
  calc type differs (``job_for_mapping_key``).

Controllers whose rows bind jobs differently wrap ``job_for_key``: the two
convergence sweeps read ``job_ids_by_cutoff`` / ``job_ids_by_grid`` and fall
back, for a definition written before the mapping, to legacy ``job_labels``
(cutoff) or the grid's job label under the configured prefix (k-point), through
the lookups in ``mufinder.services.convergence_sweeps``; muon
relaxation tries the charge-qualified key before the bare label, and energy
barriers accepts only NEB jobs.

Hooks
~~~~~

``submit`` is a template method; a subclass supplies workflow behaviour by
overriding these hooks.

.. list-table::
   :header-rows: 1
   :widths: 26 50 24

   * - Hook
     - Responsibility
     - Overridden by
   * - ``normalize(value)``
     - Turn a widget-emitted key into the controller's canonical key.
     - all
   * - ``build_states()``
     - Map every row key to its run state from the active definition's job
       mapping and the live form state.
     - all
   * - ``is_ready(states, key)``
     - Decide whether a key can be submitted.
     - muon relaxation
   * - ``jobs_for_keys(keys)``
     - Resolve keys to existing ``Job`` records. Each workflow table's row-menu
       Cancel and Inspect Failure signals connect to one
       generic window handler per action, bound to the table's controller,
       which passes the selected keys here.
     - all
   * - ``materialize(keys)``
     - Create the rows' jobs at once, outside a submission (continuing a
       relaxation, staging a row in a test): the base ``materialize`` is
       ``plan_jobs`` then ``write_jobs``, and records a definition it
       registered at once. Muon relaxation, quantum corrections, hyperfine
       coupling and energy barriers then save the project through
       ``save_materialized``, which writes only when the project holds
       something unsaved.
     - muon relaxation, quantum corrections, hyperfine coupling, energy barriers
   * - ``plan_jobs(keys)`` / ``write_jobs(keys, going=..., run_again_ids=...)``
     - The two halves of ``materialize`` a submission runs (see Jobs created on
       acceptance, below):
       ``plan_jobs`` returns each row's existing job or a planned one and
       changes nothing; ``write_jobs`` writes and adopts, once accepted. The
       shared versions read ``describe_rows`` as ``(definition, output folder,
       [(key, spec, job)])``; ``collect_row_writes`` and ``bind_planned`` are
       the shared steps of an override.
     - ``describe_rows``: all; ``plan_jobs``: muon relaxation, quantum
       corrections; ``write_jobs``: muon relaxation, quantum corrections,
       hyperfine coupling, energy barriers
   * - ``pre_submit_check(keys)``
     - Refuse the submission before any plan is built (host-mismatch guards).
     - muon relaxation, quantum corrections, energy barriers
   * - ``store_shown_configuration(keys)``
     - Store the configuration the page shows, as its ``Run`` does before it
       submits, and say whether to go on. ``run_rows(keys, target=…)`` calls
       it, then ``submit``. The default stores nothing, for a page whose
       ``Configure…`` stores each edit when it is made.
     - pristine and muon relaxation, UEP (``LabelledRowController``: the
       page's ``submission_config``, then ``configure``); cutoff and k-point
       convergence (the sweep on show)
   * - ``sync_mappings(definition)``
     - Copy job bindings into a definition from its equivalent definitions
       (see Definition mappings and row removal). The default does nothing.
     - pristine and muon relaxation, UEP
   * - ``remove_labels_from_definition(definition, labels)``
     - Drop the named rows and their job bindings from one definition and
       report whether it was deleted for having no row left. Called by the
       ``remove_rows(labels)`` template method for each of ``definitions()``.
     - pristine and muon relaxation, UEP, energy barriers
   * - ``row_key_matcher(labels)``
     - The predicate picking the job-mapping keys of removed rows, which
       ``jobs_for_removed_rows(labels)`` uses to find the jobs whose files and
       records a row removal cleans up. The default matches a key whose string
       form is one of the labels.
     - muon relaxation
   * - ``submission_groups(jobs)``
     - Split the planned jobs into separately dispatched groups.
     - muon relaxation, quantum corrections
   * - ``validate_artifacts(job, parsed, run, artifacts)``
     - Return the message that fails a completed job before any result is
       built, or ``None`` to accept it (Result dispatch, below).
     - pristine relaxation, muon relaxation, UEP, quantum corrections, energy
       barriers
   * - ``handles_job(job)`` / ``build_result(...)``
     - Own a completed job's calc types and contribute its
       :class:`~mufinder.app.workflow_controllers.base.ControllerResult`.
     - every controller except the two convergence sweeps
   * - ``route``
     - Navigator route key for this workflow's page, derived from
       ``mufinder.domain.workflows.stage_spec(self.stage).route_key`` when
       ``stage`` is set (``None`` otherwise).
     - base property
   * - ``refresh_view()``
     - Push the latest states into the widget (default: no-op). Driven across
       all registered controllers on submissions, job status changes, resets
       and dashboard flushes (where downstream controllers with
       ``refreshes_on_dashboard_sync = False`` are timed individually).
     - all
   * - ``refresh_job_states()``
     - Show what a lightweight Job Dashboard sync reports (a job starting, a
       cluster connection change), driven across every registered controller.
       Default: ``refresh_view`` when ``refreshes_on_dashboard_sync`` is set,
       nothing otherwise. A controller whose full refresh is too heavy for
       every sync but whose view shows jobs refreshes just those parts.
     - base; energy barriers
   * - ``clear_runtime_state()``
     - Clear runtime state shown by the view when no project is open. Default
       delegates to ``refresh_view``; row-table and sweep controllers reset
       their table runtime states directly.
     - ``SweepConvergenceController``, ``LabelledRowController``
   * - ``close_dialogs()``
     - Close non-modal floating windows owned by the controller on project
       change or shutdown (default: no-op).
     - UEP, quantum corrections
   * - ``task_farming_for_job(job)``
     - Return ``(farming_enabled, num_farms)`` for a farm-aware job, or
       ``None`` when the workflow does not configure task farming for that
       job (default: ``None``). Shared row-configuration lookup lives in
       ``row_task_farming``.
     - quantum corrections, energy barriers
   * - ``row_is_continuable(key)`` / ``continue_job(...)``
     - Report whether a row's job can be continued from its checkpoint and
       prepare the row and job for continuation (defaults: ``False`` / ``None``).
     - ``RelaxationController`` (pristine and muon relaxation)
   * - ``update_row_parameters(...)``
     - Edit one submitted row's CASTEP parameters in place (below).
     - ``RelaxationController`` (pristine and muon relaxation)

Submission sequence
~~~~~~~~~~~~~~~~~~~

``submit`` runs ``pre_submit_check``, then ``build_states``, then builds the
plan (ready keys and skipped rows) with ``plan_jobs``, which changes nothing,
then the run-again decision for ended jobs, then one backend call per
``submission_groups`` group (which, once accepted, runs the accept step for
that group's jobs), and finally ``refresh_view`` with a status message naming
the skipped count.

The run-again decision mutates nothing before the submission is accepted.
When any planned job is ``ended`` (a row whose job failed, stopped or was
cancelled, dismissed or not), or is a completed job the controller's
``completed_jobs_to_run_again`` names (an ``edited`` Quantum Corrections row,
which always starts again), ``submit`` calls the context's
``prepare_jobs_for_resubmission`` with exactly those jobs. The hook decides
whether each continues from its previous run's files or starts again, asking
only when there is something to lose, and changes nothing; it returns a
``RunAgainPlan``, or ``None`` (the user cancelled), which aborts the
submission silently. ``submit`` passes the plan to the backend as
``run_again`` and the accept step as ``on_accepted``; once the submission is
accepted the accept step rebuilds the jobs' inputs from their rows, clears the
start-again jobs' output and returns the jobs to ``defined``, so a cancelled
dialog changes no job or file. The Job Dashboard's ``Resubmit…`` runs the
job's row through ``run_rows`` (``key_for_job`` finds the row; after a
cancelled ``Run`` of an edited row, ``earlier_row_for_job`` finds the row an
earlier configuration bound the job to, while the job ran last in its folder
and the row holds no job in the active one), with
``default_cluster_name`` set to the job's own cluster, so it stores the page's
configuration first as the row's ``Run`` does and a ``Configure…`` edit not
run since is never left out. Every step acts on the plan's own job objects, so a row
never gains a duplicate job (see :doc:`/job_lifecycle`, Ended rows are
submittable and editable; Dismiss only hides).

A Job Dashboard redraw asks every ended job whether ``Resubmit…`` applies,
and so do the context menu and a row button's multi-row prompt for every
selected job, and ``Resubmit…`` finds each selected job's row. Each asks inside
``JobsController.answering_rows_once``, which opens each controller's
``answering_rows_once`` block, and closes it before any menu or question opens.
In the block ``key_for_job`` and ``earlier_row_for_job`` answer from one read
of the page's rows: its row states, built on the first lookup, and each row's
jobs, read at most once. Hyperfine Coupling and Quantum Corrections, whose
tables also list orphaned results, use the same ``answering_rows_once`` block
to cache their listed rows, eligible candidates, newest results and orphan-job
bindings once per block. The read is dropped when the block ends, so no lookup
outside a block sees it.
The binding copies a read makes (``sync_mappings``) come out the same however
often it runs; beyond those, code in a block adds, removes or rebinds no row
or job.

Jobs created on acceptance
~~~~~~~~~~~~~~~~~~~~~~~~~~

Jobs are created only once a submission is accepted and every refusal is
past: a controller creates no job and writes no file before then. The harness
(``tests/test_agent_harness.py``) checks that the submission plan calls no
``materialize``. For every job workflow (Pristine Relaxation, UEP, both
convergence sweeps, Muon Relaxations, Quantum Corrections, Hyperfine Coupling
and Energy Barriers):

- ``submit`` builds its plan with ``plan_jobs``. A
  row with no job gets a planned job (``plan_new_job``): a ``defined`` ``Job``
  from ``ProjectService.new_job``, in no project and no mapping, with no
  folder. The controller keeps it, with its folder, seed (the folder's name),
  definition and row key, as a ``PlannedJob`` until the submission ends,
  accepted or not (``clear_planned``). A muon-relaxation job is labelled with
  its row and planned in its charge-state folder; a quantum-phonon job is
  labelled with its spec's name and planned under its row's seed, or a fresh
  one when that folder exists (the controller passes the ``seed`` it chose to
  ``plan_new_job``, avoiding ``reserved_names``). Quantum Corrections,
  Hyperfine Coupling and Energy Barriers plan on their active definition, or on
  none before their first submission, under ``files/`` ``output_folder``
  (``planned_output_root``); the first two share
  ``RelaxedSiteSourceController.describe_rows``. A
  convergence sweep plans on its cell as ``repair_supercell_asset_if_needed``
  would leave it (``repaired_supercell_structure``), and repairs the cell's
  asset itself only once accepted (``rows_written``).
- The window's folder read (``job_folder``, then ``job_output_directory``, and through it
  ``job_seed_name``), the farm-count read (``WorkflowJobController.task_farming_for_job``
  via ``row_task_farming``, and through it ``retrieval_flags_for_job``) and the shared-folder refusal
  (``JobFileCleanup``, whose folders in use include every planned job's) consult
  the active submission plan first (``planned_job_entry`` / ``planned_job``), since a planned job is in no mapping yet. A
  planned job's folder is the spec's own name or, when another job or another
  planned job uses that name, a free one (``free_job_seed`` with the names
  already reserved).
- ``submit`` passes the backends ``on_accepted`` (``accept_submission``). The
  local backend calls it once the dialog is accepted; the cluster backend
  calls it after the planner
  (connection, previous-run check, remote checks, overwrite prompts, missing
  folders) and before the jobs are prepared, with the planned items' jobs only,
  so a job skipped at a prompt is never created. A submission of several
  groups (Muon Relaxations' charge states) calls it once per group, with that
  group's jobs, so a cancelled or refused group creates nothing. It calls
  ``write_jobs`` for the jobs going ahead, which writes every input or none
  (``workflow.write_job_directories``, remembering what each file held) and
  only then adopts each planned job under its id (``ProjectService.adopt_job``)
  and binds it, and does every other change the workflow's ``materialize``
  makes (seed and source-run maps, renamed jobs, the ``ensure_definition`` of
  Quantum Corrections, Hyperfine Coupling and Energy Barriers, which gains only
  the sources of the rows going ahead). Only then does it clear the start-again jobs'
  previous output, through the backend's clearing (the cluster planner leaves
  it to this step), so a write that fails loses no output; a job whose output
  cannot be cleared is left out with its inputs put back
  (``workflow.restore_job_inputs``). Then it writes the held "Configured …"
  record, applies the run-again plan (whose inputs ``write_jobs`` has already
  rebuilt) and saves. A write that fails is reported and starts nothing, with
  no job, folder, record or cleared output left behind. The backends remember
  the dialog's settings (cores, cluster settings) only after it.
- A changed configuration is still stored, and made active, when Run is
  pressed (``store_configuration``; a convergence sweep also stores the
  configuration its Configure dialog accepts), but its "Configured …" record
  is held on the controller (the ``hold_record`` of ``register_*_definition``)
  and written by ``on_accepted`` for the definition that submission runs. A
  definition a source workflow's ``ensure_definition`` registers in the accept
  step is recorded there too; one its Configure dialog registers is recorded
  at once. A configuration
  no accepted submission runs is never recorded; one whose held record went
  with a closed session gets it rebuilt (``configuration_record``) when a Run
  of it is accepted. The folder sharers of a planned job include its row, so a
  reconfigured row runs in its earlier job's folder, as a defined job of its row would.

A submission cancelled at its dialog, or refused at any point before
``on_accepted``, therefore leaves the project folder byte for byte, the
in-memory project and the Journal as they were.

MuFinder offers task farming for quantum-phonon and NEB jobs. CASTEP also
uses farms for other tasks such as
`path-integral molecular dynamics <https://castep-docs.github.io/castep-docs/documentation/Molecular_Dynamics/pimd/>`_.
The shared local submit backend resolves each job's farm count. Both runners
use the count to choose the primary log and NEB band. Phonon results use
the shared ``<seed>.phonon`` name.

Result dispatch
~~~~~~~~~~~~~~~

Dispatch is registry-based: the job-finished handler calls
:func:`~mufinder.app.workflow_controllers.base.validate_controller_artifacts`
and then
:func:`~mufinder.app.workflow_controllers.base.merge_controller_result`. Both
ask the registered controllers ``handles_job`` and use the first that claims the
job. The merge additively combines the owning controller's
:class:`~mufinder.app.workflow_controllers.base.ControllerResult`: the result
payload, derived structures, and sanctioned document side effects such as
rewriting a muon site's status, run id and total energy.

**Parse once, off the GUI thread.** A completed job's secondary outputs (the
relaxed ``-out.cell``, the ``.phonon`` file with its derived quantum
quantities, the ``.ts`` transition-state file and the ``.magres`` hyperfine
tensor) are parsed once, on the
runner worker thread. Each runner calls
:func:`~mufinder.services.job_artifacts.collect_job_artifacts` after the primary
``.castep`` parse succeeds and delivers a
:class:`~mufinder.services.job_artifacts.ParsedJobArtifacts` carrier with the
``job_finished`` signal. Collection follows the
:class:`~mufinder.services.job_artifacts.RetrievalFlags` the runners track
(per-calc-type output flags plus the farm count; see :doc:`/job_lifecycle`),
and every failure travels as data (missing-file flags and
error strings), never as an exception across the signal boundary. Callers with
no carrier (reconciliation, retry, direct test invocation) fall back to one
synchronous ``collect_job_artifacts`` call. ``build_result`` consumes the
carrier and never re-reads disk.

**Failing a completion.** ``ControllerResult`` cannot fail a job; the owning
controller's ``validate_artifacts(job, parsed, run, artifacts) -> str | None``
does. The job-finished handler resolves the carrier and the job's run, then
dispatches the hook once. A returned message fails the job through the shared
job-failure path with that text, and no result is built; ``None`` lets
``build_result`` run. The hook reads the carrier's missing-file flags and error
strings and never re-reads a file the carrier holds. The overrides are:

- pristine and muon relaxation: the geometry optimisation did not converge, or
  the ``-out.cell`` is missing, unparseable, or older than the current run (a
  continuation reuses its directory). Both share
  :func:`~mufinder.app.workflow_controllers.base.relaxation_artifact_failure`;
  muon relaxation also fails a relaxed cell with no ``H:mu`` position;
- UEP: ``{seed}.den_fmt`` is missing (a plain existence check, because the
  density is not parsed on completion);
- quantum corrections: a phonon job's ``.phonon`` is missing or unparseable,
  including a ``PhononParseError`` from the ZPE, gamma-point or witness
  computation;
- energy barriers: an NEB or transition-state job's ``.ts`` is missing or
  unparseable;
- hyperfine coupling: a magres job's ``.magres`` is missing, unparseable or
  older than the current run.

``build_result`` therefore contributes only the success-path payload. A new
failure check goes in the owning controller's ``validate_artifacts`` and reads
the carrier rather than disk.

Refreshing pages that are not showing
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A page that embeds 3D structure viewers costs far more to rebuild than a table,
so it is rebuilt only while it is the page in the main stack. Callers ask for a
refresh as usual; a hidden page is marked stale instead, and the project-tree
route dispatch rebuilds a stale page as it shows it. A job-status change or a
dashboard flush therefore never rebuilds a hidden viewer page.

- The Relaxation Analysis page follows this rule. A project change defers the
  cascade of refresh requests from the jobs table, the muon relaxation rows and
  the form restore to one request at its end, so the page is rebuilt at most
  once per project change. Within the page, each workspace tab builds its
  ``AtomicStructureViewer`` the first time the tab is current. The page keeps
  a fingerprint of what each tab shows (the workspace's stored state and the
  completed relaxations it uses), so a refresh with an unchanged context, such
  as a dashboard flush while the page is showing, returns without touching a
  tab. A changed workspace refills its tab in place, keeping its viewer and
  camera; a new workspace adds a tab, and a deleted one shuts down its tab's
  viewer. Only a change of host structure, or of the host's cell or atoms,
  rebuilds every tab, shutting down the viewers it replaces. An edit made on the page (renaming a workspace,
  showing shifted positions, clustering it, adding structures) updates that tab
  in place the same way.
- The Muon Sites summary's panels are refreshed on every project, host and pin
  change; its viewers draw the change only when the page is shown (see below).
- A dashboard flush includes each workflow's job states in its full refresh
  when one is due. Energy barriers builds the hop rows once on the current
  page. Other pages leave that work until route activation, unless an open
  hop dialog needs it. Endpoint selections are reconciled before autosave
  even when the page is hidden. A standalone job update still refreshes the
  visible hop statuses and card. Each table build shares one saddle lookup
  per path for its owning definition and indexes each source list once.
  The index lives only for that build so edits appear on the next refresh.
- The project-change refresh and the dashboard flush time their stages with
  ``PerfTrace`` (``mufinder.services.perf_trace``), which logs a WARNING naming
  the slow stage when either runs long.

One render per structure-viewer change
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``AtomicStructureViewer`` draws each change with one VTK render. A render pass
adds every mesh with ``render=False`` and ends with a single ``render()``; the
cell outline is one polyline actor. Each public setter (``set_structure``,
``set_spins``, the overlay setters, ``select_atoms`` and the rest) renders the
scene at most once. A caller that makes several changes for
one update, such as a structure with its spins, overlays or muon highlight,
wraps them in ``with viewer.batch_update():``. Inside the block the setters
record their state and defer drawing; the outermost block's exit rebuilds the
scene once, or only redraws when every change was applied to existing actors.
The host page, the Supercell Editor, Muon Sites generation, the analysis
workspaces, Magnetic Fields, Energy Barriers, Quantum Corrections and the UEP
viewers all batch their multi-step updates this way.

A structure with the shown one's species, order and cell moves the drawn atoms
instead of rebuilding the scene. ``set_structure_preserving_view`` does this
while no overlay is shown (loading a structure clears the overlays), and
``update_structure_geometry_preserving_view`` does it with the overlays kept.
The atom glyphs, pick points and selection highlight move by each atom's
displacement; the bonds are re-measured and the one bond mesh, every bond of
the scene in one actor, takes the new geometry in place. The spin
arrows are one mesh with one actor, a shaft and a head per atom whose moment is
not zero; they move with their atoms, and are drawn again (still one actor)
only when the spins change. ``set_spins`` and ``set_moment_vectors`` on a drawn
scene, and the ``Spins`` button, redraw only that spin actor and set the atom and
bond actors' opacity (translucent while spins are shown). The new spin actor takes
its place after the bonds and before the cell outline and overlays in the renderer's
draw order, so
translucent actors blend as after a rebuild. The scene is rebuilt instead when no
atom actor is drawn yet, when slice planes now leave other atoms showing than those
drawn, and, for ``set_spins``, when the viewer is hidden (the stale scene is drawn
once on show, with the last spins set). The first non-zero spin ticks ``Spins``,
whose handler draws the arrows, so the change still draws once. A change of colours, radii or visible atoms rebuilds the
atom meshes, and a change of species, order or cell loads the structure as
new. Stepping an NEB band or animating a phonon mode therefore adds no atom
mesh per frame.

A viewer whose next structure is the same crystal in another cell takes it with
``set_structure_preserving_angle``, which keeps the side the camera looks from,
frames the new cell whole and clears the selection and overlays. The Supercell
Editor and the magnetic structure builder's preview cells use it. While the
cell is unchanged both leave the structure loaded; the builder then replaces
only the moment arrows, as the relaxation clustering dialog replaces only its
site markers when it regroups.

A viewer has one render window, whose layers are the scene, the overlays drawn
on top of it and the axis triad. The triad is a renderer in the bottom-left corner
that takes the scene camera's orientation as each frame starts, so it turns with
the scene in the same render. The window is multisampled. Order-independent
translucency is off in the scene, so translucent actors blend in the order they
were added and the spin arrows stay solid over the half-transparent atoms.

A point or line overlay entry with ``"on_top": True`` is drawn over the atoms:
its actors go to a second renderer on the next render-window layer, which shares
the scene's camera and takes no interaction, so the depth test never hides them.
Energy Barriers draws its hop markers, arrow, saddle diamond, band track and
current muon this way. ``set_atom_focus(images)`` draws only the given atom
images, each an atom index and a lattice translation, at full strength: bonds join
them (across cell boundaries too), spin arrows, picking and the selection
highlight follow them, and every other atom is one faint, unpickable ghost actor
(no image ghosts every atom). A geometry update moves the focused images and the
ghosts in place; loading a structure, view-preserving or not, clears the focus,
and no other page sets one. A rebuild of the scene and an in-place move of the
atoms keep the camera's zoom and pan; ``frame_structure()`` fits the whole
structure again from the current side, and ``keep_in_view(points)`` does so only
when one of ``points`` is off the canvas. A view that moves to another subject
calls one of them: the transition state chooser fits the structure again when its
hop changes, and Muon Sites generation keeps its marked sites in view. Energy Barriers'
``Clip`` sets it to the images
``science.energy_barriers.periodic_images_near_path`` finds within 4 Å of the hop,
or ``periodic_images_near_band`` over all the images of a band, whose atoms the
page first unwraps along the band (``unwrapped_frames``) so one translation names
one image throughout. ``frame_points(points, look_across=direction)`` frames a set
of points with the camera looking across ``direction``, which then runs left to
right across the view.

A viewer that is not visible (on a page, tab or dialog that is not showing)
does not render at all. A change, including a theme change, records its state
and marks the scene stale; the viewer's ``showEvent`` draws a stale scene once,
and a viewer shown inside a ``batch_update()`` block draws when the block ends.
Callers therefore update a viewer the same way whether or not it is showing,
and need no visibility check of their own. A viewer creates its VTK render
window on its first show, so a viewer on a page that is never opened costs only
its Qt controls. A viewer shown while PyVista is still being imported in the
background (``mufinder.app.pyvista_import``) finishes its show when the import
ends. Interactors are built one
at a time: building one can send the viewer a show event, and pyvistaqt patches
``BasePlotter.__init__`` for the whole process while it builds one, so a show
event that arrives then is finished once the construction returns, and a cell
survey asked for its viewer then creates it at that point. A VTK render window
draws only into its interactor's current native window: closing a window
(``close()``, a dialog's ``done()``) destroys its native windows, so each render
window in it is finalized as Qt drops its native window and is pointed at the
new one when the window shows again. A window may therefore keep a viewer
without shutting it down when it closes.

Calling ``AtomicStructureViewer.shutdown()`` permanently closes the viewer: it
stops the interactor's timer, finalizes the render window and closes and
detaches the interactor. Repeated shutdown does nothing, and shutdown before
first show leaves the interactor uncreated.

The pages that a dashboard
refresh updates check what their viewer draws with ``structure_render_guard``
and skip the update when nothing has changed. A spin edit on Host Structure
reaches Generation at once: the page hands its viewer the new spins
(``set_spins``, keeping the user's Spins choice), which redraws only the arrows
while it shows and rebuilds once when it is next shown otherwise. Any other
property change (atom colours, periodicity) reloads the viewer with the camera
and markers kept, and on Host Structure leaves the atom table as it is.

Controller summary
~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - Controller
     - Specifics
   * - ``ConvergenceCutoffController`` /
       ``ConvergenceKpointController``
     - Sweep workflows keyed by cutoff energy and by k-point grid, with jobs
       mapped in ``job_ids_by_cutoff`` / ``job_ids_by_grid``. Both subclass
       ``SweepConvergenceController``
       (``mufinder.app.workflow_controllers.sweep_convergence``), which owns
       ``build_states``, ``jobs_for_keys``, ``describe_rows`` (with the asset
       repair in ``rows_written``) and the form
       snapshot (the live widget state first, then the persisted form); the
       concrete controllers declare the key codec, sweep parameter, job calc
       type, mapping name and form-state key, and supply ``mapping_key``,
       ``parse_mapping_key`` (its inverse) and ``legacy_job_for_key`` (the
       label lookups of ``mufinder.services.convergence_sweeps``). The
       definition a key belongs to is the active definition when its
       configuration sweeps that key. ``build_states`` gives a running or
       completed row the parameters its job ran with (``sweep_point_params``
       of the stored configuration), which the widget's dialogs and Run use
       for that row in place of its defaults; ``describe_rows`` names new jobs
       after the sweep on show (``job_prefix``). The controller also owns the
       page's tabs: ``sweep_tabs`` and ``refresh_sweeps`` push the listed
       sweeps, ``restore_view`` gives each its saved rows when a project opens
       (the rows of a sweep saved with none come from its configuration),
       ``show_sweep`` writes the tab the user picks as the active key,
       ``add_sweep`` stores a sweep with no values on the page's cell,
       ``rename_sweep`` renames one with no job, ``remove_sweep`` removes one
       row by row as ``remove_keys`` does and deletes it once every row has
       gone (never the last), and ``reveal_job`` shows the tab holding a job
       the Job Dashboard opens. A row's own jobs, which
       may share its folder, are those of the sweep on show and of the
       definitions no list names (``row_definitions``): another listed sweep's
       job never lends its folder to a new job.

       The page's removal signal calls the base's ``remove_keys`` (see Row
       removal), the same way on both pages: each row becomes a clean-up item
       (``removal_items``, through ``removal_cleanup_item``: the key's job,
       its folder ``<definition output>/<job label>``), and
       ``job_file_cleanup`` deletes the job's records and asks, through the
       context's ``prompt_job_file_disposition``, what to do with the folder's
       files. The page itself cancels nothing: a row's queued or running job
       is cancelled through the context's ``cancel_jobs`` only once that row's
       removal is going ahead (``JobFileCleanup.execute``'s ``before_going``
       hook), so Cancel at either question leaves it running. A row whose
       clean-up went leaves the page and the sweep on show
       (``drop_removed_rows``) through the ``remove_key_from_definition`` hook: the cutoff sweep drops the cutoff
       with ``remove_cutoff_from_definition`` and the k-point sweep drops the
       grid with ``remove_grid_keys_from_definition``; both keep the
       definition, so an emptied sweep stays as an empty tab. A sweep written
       before job mappings finds its jobs by name (``finds_jobs_by_name``),
       and a name may find another sweep's job, so its rows' clean-up items
       hold no job and no folder: the row and its key go, the job and its
       files stay, nothing is cancelled, and the row's run state
       (``found_by_name``), the tab (``jobs_found_by_name``) and the status
       bar say so. ``remove_sweep`` does the same for such a sweep. A job
       another listed sweep binds in its job mapping (``jobs_other_sweeps_show``;
       a name found by a sweep without one is no claim, and a sweep no list
       names claims nothing) is left to that sweep by ``remove_sweep`` and by
       a row removal alike (``leaves_job``): the row's clean-up item holds no
       job and no folder, nothing is cancelled, and the row's run state
       (``shown_by_another_sweep``), the tab (``shared_job_count``), the
       confirmations and the status bar say so. Such a job is never one of a
       row's own jobs (``jobs_for_removed_rows``), so a value added again
       never takes its folder. The
       ``row_noun`` and ``removed_entry_noun`` attributes word the file
       question, the failure warning and the status reported through the
       context's ``report_cleanup_outcome``, and ``removal_status`` adds the jobs a
       removal left. ``drop_removed_rows`` saves the project through
       ``autosave_after_removal`` after every removal, as Energy Barriers does,
       once the rows have left the page (the widget's ``remove_keys`` also drops
       the repeated and unreadable rows its removal request takes alongside),
       so reopening without saving brings none of them back. ``remove_sweep``
       cleans up a sweep's rows through the same ``clean_up_removed_rows`` step
       and, once the sweep or a row has gone and the page shows what is left,
       saves the same way, its status followed by ``; autosave failed`` when
       that save failed (``with_removal_save_failure``). No ``build_result``: the convergence metrics come from the primary
       ``.castep`` parse.

       ``SweepConvergenceController`` also owns the Examine button and the
       adoption of a result as the project default. ``examine`` opens the
       examiner on the cell the sweep ran on (``sweep_cell``: the
       definition's input structure, else the host), passes it the
       parameters its completed rows ran with differently
       (``differing_parameters``, through ``differing_sweep_parameters``), and
       keeps the examiner's state in ``ui_state``; ``adopt`` confirms a change
       of project functional, records the default and pins its overview
       snapshot, named after the sweep, through
       ``mufinder.services.convergence_defaults``, saves, and reports in the
       status bar. Two hooks carry what differs: ``examiner_input`` (the
       k-point sweep keeps one grid per k-point count and passes those grids
       and the lattice to the examiner as data) and
       ``record_adopted_default`` (the project-service setter and the
       snapshot). The examiner's one ``default_adopted`` signal carries the
       adopted sweep key itself, the cutoff in eV or the recommended point's
       grid, so ``adopt`` never reads a value back from a label. The
       examiner dialog, the message boxes and the window refreshes come in
       through the deps (``run_examiner``, ``show_warning``,
       ``confirm_choice``, ``refresh_after_default_adopted``).

       It also owns the ``Simulation cell`` selector, which shows the cell of
       the sweep on show (``shown_sweep``): a sweep's cell is its definition's
       input structure and simulation-cell mode, and every resolution with
       ``follow_sweep`` first writes it into the stage's ``workflow_supercells``
       selection (``convergence_sweep_cell`` in
       ``mufinder.services.convergence_sweeps``). ``refresh_view`` calls
       ``refresh_simulation_cell``, which shows the stage's saved supercells,
       that cell and the species of the resolved cell, and passes ``locked``
       while the sweep holds a job (``cell_locked``, the test ``Rename…``
       uses); the ``show_simulation_cell_structure`` hook hands the cell to a
       widget that needs more of it (the k-point sweep generates grids for its
       lattice). ``select_simulation_cell`` and ``use_unit_cell`` change the
       stage's selection through ``mufinder.services.supercell_assets`` and
       move a sweep with no job to it in place (``update_convergence_sweep``),
       saving the project; on a locked sweep they change nothing.
       ``create_simulation_cell`` opens the Supercell Editor on
       ``supercell_initial_matrix`` through the
       ``select_simulation_cell_in_editor`` dep, the window's one editor entry,
       and uses the cell the editor returns with; for a locked sweep it passes
       no ``on_selected``, so the editor opens to manage saved supercells only.
       ``add_sweep`` stores a ``New sweep…`` on the cell its dialog chose.
       ``restore_view`` moves a jobless sweep on show to the cell
       ``pending_sweep_cell`` returns (see :doc:`/persisted_data`).

       ``configure`` stores the configuration a Run sends. It checks it by
       expanding it on the stage's resolved cell, without creating jobs or
       writing inputs, then writes it into the sweep on show in place, its job
       bindings kept (``updated_config``): every row the page lists, plus any
       running or completed row it no longer lists, each running or completed
       row with the parameters its job ran with, regrouped into shared
       parameters and override groups (``shared_sweep_params``,
       ``group_sweep_overrides``). While no row has a job the sweep takes the
       page's prefix as its name, made unique on the page; after that it keeps
       its name. A cell change moves a sweep with no job to the new cell. A
       new sweep is registered (``register_sweep``, through the
       ``register_configured_definition`` hook) and listed when the stage has
       none or when the one on show was written before job mappings; its name
       is the page's prefix made unique, which the page's field then shows. A
       sweep that holds a job (one written before job mappings, when its rows
       find one by name) on a cell no longer available (``cell_unavailable``:
       after a change of host, or when its saved supercell stops resolving, its
       cell resolves to another input structure or mode; the supercell's source
       workflow is provenance and not compared) stores nothing, and
       ``pre_submit_check`` refuses its submission with a warning, so the run
       buttons, the row menu and the Job Dashboard's ``Resubmit…`` all refuse
       it; ``refresh_simulation_cell`` puts the same text on the selector's
       warning line. When the page's Run starts a new sweep in place of one
       written before job mappings that holds a job in another context (its
       output folder), the new one takes the page's configuration without the
       parameters the old rows ran with (the widget's
       ``build_config(ran_with=False)``): each row's own values, else the
       current defaults. ``write_held_records`` writes a
       rebuilt "Configured …" record once a submission is accepted when the
       definition's last ``configure_*`` record does not hold its current
       configuration. The job dashboard and journal refresh through the
       ``refresh_jobs_table`` and ``refresh_journal_view`` deps.
   * - ``PristineRelaxationController``
     - Subclasses ``RelaxationController`` (``mufinder.app.workflow_controllers.relaxation``)
       with ``RelaxationDeps`` (k-point adjustment note, Journal refresh and
       window shutdown guard). Keyed by row label; rows sync by row signature
       under the relaxation priority order. ``build_result`` reads the
       carrier's relaxed cell, contributes ``lattice_a`` / ``lattice_b`` /
       ``lattice_c``, and creates or refreshes the derived relaxed structure.
       Lists the completed relaxations a comparison can use
       (``completed_jobs``), resolves the unrelaxed parent host through
       ``pristine_host_structure`` (``source_structure``) so promoting a
       relaxed structure stays anchored to its parent, and scopes
       ``active_definition`` by that source structure id so separate imported
       hosts keep independent definitions.
   * - ``ComparisonTablesController``
     - Not a ``WorkflowJobController``: a comparison table has no job. In
       ``mufinder.app.workflow_controllers.comparison_tables``, it generates,
       renames and deletes saved tables and rebuilds their page
       (``ComparisonTablesPage``). The job dialog, the message boxes and the
       navigator arrive through ``ComparisonTablesDeps``. The module owns the
       tables' navigator routes (``comparison_route``,
       ``comparison_table_id_from_route``).
   * - ``AnalysisWorkspacesController``
     - Not a ``WorkflowJobController``: an analysis workspace has no job. In
       ``mufinder.app.workflow_controllers.analysis_workspaces``, it creates,
       edits and deletes relaxation analysis workspaces and pins their sites to
       the Muon Sites summary, driving the Relaxation Analysis page
       (``RelaxationAnalysisWidget``). The dialog parent, the completed
       relaxations, the page refreshes and the navigator arrive through
       ``AnalysisWorkspacesDeps``.
   * - ``SiteGenerationController``
     - Not a ``WorkflowJobController``: a start has no job. In
       ``mufinder.app.workflow_controllers.site_generation``, it generates,
       removes and clusters starts on the Generation page
       (``MuonGenerationWidget``) and runs the generation worker thread. The
       dialog parent, the page and Journal refreshes and whether the window
       is closing arrive through ``SiteGenerationDeps``. The worker's signals
       reach it through a receiver ``QObject`` on the GUI thread, one per
       run, so they are delivered queued.
   * - ``ImportedRelaxationsController``
     - Not a ``WorkflowJobController``: an imported relaxation is never
       submitted. In ``mufinder.app.workflow_controllers.imported_relaxations``,
       it runs the File menu's import and removal of CASTEP relaxations and
       mirrors imported rows through the Muon Relaxation page
       (``MuonRelaxationWidget``). The dialog parent, the import action's
       enabled state, the active muon-relaxation definition and the page
       refreshes arrive through ``ImportedRelaxationsDeps``. A removal deletes
       its folders through ``JobFileCleanup.delete_path``, off the GUI thread
       and with retries, once the rows are detached; a scan that ends
       meanwhile is held until the removal is done. The scan worker's
       signals reach it through a receiver ``QObject`` on the GUI thread, so
       they are delivered queued.
   * - ``MuonRelaxationController``
     - Subclasses ``RelaxationController`` (``mufinder.app.workflow_controllers.relaxation``).
       Keyed by ``"{charge prefix}:{label}"``. ``sync_mappings`` reads a
       bare-label key as its row's qualified key, carries only jobs that fit
       the key's charge state and have left ``defined``, and copies each
       winner's ``job_seed_names_by_label`` entry; row removal also clears
       seed names. ``pre_submit_check`` requires
       every staged site to match the active host; ``submission_groups``
       dispatches positive-muon jobs and then muonium jobs; ``validate_artifacts``
       extends ``RelaxationController.validate_artifacts`` to require an
       ``H:mu`` position; ``build_result``
       adds the muon's final fractional position (supercell and folded host
       coordinates) and rewrites the source site's status, run id and total
       energy. It also stages generated sites as rows and carries out the
       row-removal steps on its rows; ``MuonRelaxationDeps`` extends
       ``RelaxationDeps`` with the host-mismatch question, the dialog
       parent and the page refreshes after staging or after a removal
       returns a site to ``generated``. Another page drives one of its rows
       by key through its row-keyed entry points, each through the page's own
       dialogs, checks and questions: ``stage_transition_state_row`` (the row
       a transition state already has in a charge state, else a new one,
       without showing the page), ``configure_row`` (the row's own
       ``Configure…`` dialog, parented to the window), ``run_row`` (the page's
       checks through ``RowTableWidget.submission_config``, which its own run
       buttons use, then ``configure`` (``store_shown_configuration``) and
       ``submit`` for that row alone),
       ``remove_row`` (the row's removal and its question, over the window and
       ending with the caller's note, refused while a definition binds the
       key to another site's job), ``row_run_settings`` (the cut-off, basis
       precision and k-points the row would run with, resolved by expanding
       its job as submission does, without writing inputs),
       ``cancel_row_job`` and ``inspect_row_failure`` (only while the row
       still holds that job; inspection goes through the page's
       ``inspect_failed_requested``), ``show_row`` and ``row_site`` (the site
       the page's row under a key relaxes).
   * - ``UepController``
     - Keyed by row label; rows sync by row signature under the convergence
       priority order. ``active_definition`` resolves the active UEP definition
       for ``selected_uep_source_structure`` through
       ``uep_definition_for_structure`` (``None`` when that structure has no
       UEP definition yet), ``active_job_ids`` collects the bound jobs across
       every source structure's active UEP definition so Generation keeps
       access to completed UEP searches regardless of the picker selection,
       ``select_source_structure`` refreshes the page's row states and the Job
       Dashboard alongside the source picker and defaults, and ``reveal_job``
       switches
       to the offered source structure holding a job opened from the Job
       Dashboard. ``build_states`` attaches the active definition's recorded
       supercell, parameters and advanced names to locked ``UepRunState``
       entries so ``UEPWidget`` displays and inspects what a completed or
       active job actually ran with without overwriting the shared draft used
       on other structures. ``folder_sharing_definitions`` narrows folder
       sharing to definitions on the same source structure so running the same
       row on a second structure never overwrites an earlier structure's
       outputs (and ``open_analysis`` refuses a legacy folder shared with
       another structure's job), while row removal and rename still span every
       UEP definition. ``build_result`` contributes the ``density_available``
       flag only. It also owns the UEP page's source structure, form state,
       Configure and row removal, and the analysis windows. The dialog parent,
       the page's project defaults, the k-point note for the coming submission,
       the Journal and Generation page refreshes and whether the window is
       closing arrive through ``UepDeps``.
   * - ``QuantumCorrectionsController``
     - One phonon job per source, bound through ``phonon_job_ids_by_label``
       (aliased as ``job_ids_by_label``) plus ``job_seed_names_by_label``;
       row state is the shared projection of that job. ``materialize`` gives a
       new job whose seed directory already exists a fresh seed and records
       the legacy singlepoint's seed in ``singlepoint_seed_names_by_label``;
       ``pre_submit_check`` refuses a Run over sites on more than one host,
       checks the sites a Run includes against the active host
       (``confirm_active_host``), refuses a row whose legacy singlepoint
       is still active, and shows a one-line notice for a row an older
       version configured for DFPT or linear response, which runs as finite
       displacement like every row; ``build_result`` derives the muon ZPE,
       gamma-point eigenvalues, mode participations and zero-point widths and
       the ``w1`` witness with its ``w1_definition`` from the carrier's parsed
       phonon calculation, and a legacy ``castep_quantum_singlepoint`` job
       contributes an empty result. Both calc types are ``handles_job``-owned.
       Its source rows come from :mod:`mufinder.services.source_candidates`.
       A failed row runs again from its row; ``directory_companions`` names
       a row's legacy singlepoint so starting the phonon job again may clean
       the directory they share. It also owns the Configure dialog's seed,
       with its lock explanation (``configure_request``), and the analysis window
       (``open_analysis``, ``close_analysis_dialogs``). ``refresh_view`` builds
       one row per site from ``services.zpe_ranking``, whose stale-ZPE rule
       reads the run ``materialize`` records in
       ``phonon_source_run_ids_by_label`` (a job without a record is settled by
       its timestamps where they prove it). A completed result that no listed
       site's job stands behind gets a read-only row keyed by ``result:<id>``
       with its recovered site name and charge state, outside the ranking;
       ``key_for_job`` and Site catalogue ``Used in`` links resolve to that key,
       ``Open analysis`` opens it, and row removal deletes it through the shared
       ``remove_keys`` procedure (cleaning both phonon and legacy singlepoint
       jobs, their definition mappings and any open analysis window). It
       subclasses ``RelaxedSiteSourceController``
       (``mufinder.app.workflow_controllers.relaxed_site_sources``), which
       lists, stores and names its source rows and, through
       ``CompletedRowEditsController``, runs a completed row again with other
       parameters; it names the row's phonon job, the ``TASK`` and
       ``PHONON_METHOD`` it fixes, its farm count and the phonon result the
       question and notice speak of. Another page drives its muon Hessians by
       source key, each through the page's own submission, dialogs, checks and
       questions: ``run_missing_muon_hessians`` submits, as one Run to one
       target, a muon-only Hessian for each source the page neither lists nor
       binds a job for (``missing_hessian_reason``), never replacing a result;
       it asks the page's unrelaxed pre-screen question or its converged NEB
       peak question once (whose safe answer leaves that saddle out when others
       go on), checks the
       sources again at acceptance (``accept_submission``) against the page's
       own rule, the caller's recheck (one call for the whole batch) and the
       geometry each was planned on, and returns a
       ``MuonHessianSubmission`` (``mufinder.services.muon_hessians``) for each
       source: ``submitted`` (the runner took its job, which is active),
       ``skipped`` or ``refused`` with a reason. A finished legacy singlepoint
       is no Hessian and leaves its source missing; a running one does not. The
       muon-only scope a batch asks for holds only while it is planned, and is
       recorded with the job once it is accepted. ``configure_row`` and
       ``run_row`` act on a listed row as its ``Configure…`` and run buttons
       do, only while the row holds the job the caller shows (none for a
       staged row; ``shows_row`` asks); ``cancel_row_job`` and
       ``inspect_row_failure`` act only while the row still shows that job
       (inspection through ``inspect_failed_requested``); ``show_row`` shows
       the page with the row of a given job selected (an earlier definition's
       result under its own row) and shows nothing for a job without a row,
       else the source's row;
       ``site_name`` names
       a source as the page's questions do, quotes included
       (``'8g · site 1' (positive muon)``); ``hessian_scope`` gives the Mode
       (``Muon only`` or ``Full cell``) a listed row or a bound job runs with,
       which the card's staged and running Hessian lines name; ``ensure_and_run_muon_hessian``
       adds one source and runs it, asking before it replaces a result.
   * - ``HyperfineCouplingController``
     - One magres job per relaxed-site source, bound through
       ``job_ids_by_label`` and written to ``<output>/<job label>``; row
       state is the shared projection of that job, and its source rows are the
       quantum-corrections candidates from
       :mod:`mufinder.services.source_candidates`. ``materialize`` expands
       through ``expand_hyperfine_jobs``; ``validate_artifacts`` fails a job
       without a readable ``.magres``; ``build_result`` stores the muon's
       sign-corrected tensor and contact field, and the
       contact-shell inputs from the source relaxation's Mulliken spins
       (:mod:`mufinder.services.hyperfine_results`, which plans and applies the
       hand-off to Magnetic Fields rows). ``use_in_magnetic_fields`` runs that
       hand-off — confirming before overwriting a different coupling, creating
       a new Magnetic Fields row when none matches the site yet, refreshing the
       Magnetic Fields table and open results windows, persisting project state
       and reporting filled, warned and skipped rows — via narrow window
       callbacks on ``HyperfineCouplingDeps``. It subclasses
       ``RelaxedSiteSourceController``, which lists, stores and names its
       source rows and, through ``CompletedRowEditsController``, owns its
       Configure dialog (``configure_sources``); it names the row's magres job,
       the parameters the workflow sets itself and the hyperfine result the
       question and notice speak of. Rows (unsubmitted, with a magres job, or
       read-only completed results whose source relaxation is no longer
       eligible) are removed through the shared ``remove_keys`` procedure
       (``removal_items`` and ``drop_removed_rows``, which cleans up job
       folders/records, drops each removed row only from its owning hyperfine
       definition — the active definition for a current source row, or the
       older owning definition for a historical ``result:<id>`` row —
       reconciles stopping sites and saves). A coupling the hand-off already
       wrote into a Magnetic Fields row is left as it is when the row runs
       again.
   * - ``EnergyBarriersController``
     - Keyed by diffusion-path source key, stamped on each spec as
       ``provenance={"source_key": key}``. Owns the single page of
       ``EnergyBarriersWidget`` (the ``Hops`` table, the viewer and the step
       card) and its two dialogs in ``energy_barriers_dialogs``: ``AddHopsDialog``,
       whose Site catalogue endpoint pickers (``accepted_kinds="stopping_sites"``)
       call ``generate_paths``, and the non-modal ``ChooseTransitionStateDialog``
       embedding ``TransitionStateExplorerWidget``, whose candidate loci are
       discovered only while it is open, for its hop. One gate,
       ``uep_closed_reason``, decides per hop whether the explorer gets the
       UEP at all (card readout, ``Snap to UEP``, the profile curve and the
       UEP discovery samples at candidates): only for a positive muon, and only when the
       hop's supercell is an integer supercell, to 0.001 Å, of the cell the UEP
       source job ran on (read from the job's ``.cell``, else the structure it
       was configured on; ``uep_registered`` in
       ``mufinder.science.energy_barriers``, which also refuses to read a field
       in any other cell). A closed hop gets no
       field and its reason as ``ExplorerHopOption.uep_unavailable``, and no
       UEP is loaded for it; discovery also drops a loaded field its hop's
       cell is not registered to. The project records no revision of a host
       structure, so the source's membership of the host (its own structure
       or one derived from it) stands for "this host as it is now". It binds view signals
       through ``bind_view``. The explorer's and the card's saddle actions
       delegate through ``EnergyBarriersDeps`` to
       ``MuonRelaxationController``'s row-keyed entry points (the
       ``SaddleRelaxationOwner`` protocol, ``saddle_relaxations``),
       ``QuantumCorrectionsController``'s source-keyed entry points (the
       ``MuonHessianOwner`` protocol, ``muon_hessians``),
       ``QuantumPhononAnalysisDialog`` (``open_analysis``), ``SiteCatalogueController``,
       ``nudge_transition_state_off_ridge`` and ``set_stopping_site_kind``
       (``Reclassify site as transition state…`` asks through
       ``site_reclassification``, as the Site catalogue does, and links
       nothing);
       ``saved_transition_state_actions`` (``mufinder.services.energy_barrier_hops``)
       is the one home of the rules for which of them a saved transition state
       offers, and why staging is not offered (relaxed, a row already in
       ``Muon Sites > Relaxations``, or no site to stage). An endpoint Hessian line's ``Open modes`` opens its result
       through ``EnergyBarriersDeps.open_phonon_analysis``. It links shared
       transition states per hop in ``row_settings`` extras
       (``saddle_site_id``, ``saddle_source_key``), carries links across
       ``generate_paths`` for matching hops, populates ``Forward``,
       ``Fwd + ΔZPE``, ``Reverse`` and ``Method`` via ``evaluate_path_barriers``
       (``direct`` when a relaxed TS supplies barriers without NEB, ``NEB``
       when a finished band does, which takes precedence), and
       promotes strict interior NEB peaks via ``promote_neb_peak_to_transition_state``,
       which reads the run's log (``parse_converged_climbing_image``) to record
       the climbing image of a converged band as a converged NEB peak
       (``is_converged_neb_peak`` in ``services/source_candidates.py``).
       ``materialize`` aligns the endpoints into the pristine host and seeds
       ``POSITIONS_FRAC_INTERMEDIATE`` via ``seeded_intermediate_structure``
       (from the linked transition state or ``Auto (IDPP)``), snapshotting
       ``seeding_mode``, ``seeded_saddle_site_id`` and ``seeded_saddle_run_id``
       in ``NEB_SEED_PROVENANCE_MAPPING`` and copying them into ``Result.data``
       in ``build_result`` so later edits never relabel completed bands.
       ``pre_submit_check`` blocks stale endpoints or stale linked saddles and
       validates the endpoints against the active host; ``build_result`` also
       reads the carrier's parsed transition-state path and contributes
       ``transition_state_file``, ``barrier_height_eV``, ``num_images``,
       ``image_labels``, ``reaction_coordinates`` and ``image_energies_eV``.
       Both the NEB and transition-state-search calc types are ``handles_job``-owned.
       Takes a ``view_getter`` because its view is created on first visit.
       ``show_path`` and ``path_preview`` frame the hop and its linked saddle
       marker in the viewer.
       A finished band without an eligible path keeps a row of its own, listed
       after the hops.
       ``hop_projection`` returns one path key's ``EnergyBarrierHopProjection``
       (``mufinder.services.energy_barrier_hops``), or ``None`` for a key the
       page has no row for; it only reads and changes no table. The step card
       for the current hop is built from it alone by ``hop_card_model``
       (``workflow_controllers/energy_barrier_card``), which words each
       owner's line (``relaxation_status_text``, which the
       ``Choose transition state`` window's saved table also uses, and
       ``hessian_card_line``); the page's row status only decides run, cancel
       and inspect, as the row menu's does. ``hessian_verdict_wording`` in
       ``services/hessian_wording.py`` is the page's one home for a Hessian
       verdict's words: the card's Hessian lines, the catalogue-match notes,
       the saved table's short cell and tooltip, the Hops tooltip and the
       barrier notes of ``evaluate_path_barriers`` use it, and
       ``hessian_is_pre_screen`` decides when a count is only a pre-screen (neither
       a relaxation nor a converged NEB peak, or a muon force over its tolerance,
       or a relaxation that recorded none). Both
       reword ``evaluate_hessian_saddle_verdict``'s verdicts without changing
       a check, so a count never claims a saddle's connectivity. A missing
       force counts as checked when the converged relaxation held the muon by
       symmetry: ``relaxation_held_muon_by_symmetry`` in
       ``services/source_candidates.py`` reads that from the run's own result
       (carried on ``MuonHessianLine.muon_held_by_symmetry`` for a current
       result only), and ``relaxation_muon_constraint`` beside it is the one
       reader of how a relaxation held the muon, falling back to the bound row
       only for a run that records none. The page shows the status and at
       most one short detail; the user guide explains the verdicts. The card module carries the
       imaginary-mode vs hop/band tangent angle
       (``imaginary_mode_tangent_angle_deg``) on its ``Saddle Hessian`` line.
       ``run_card_action`` carries out the card's actions, confirming unlink
       and cancel first. The ``Relaxation`` line's buttons
       (``relaxation_card_actions``) go through ``run_relaxation_action``,
       which checks the action again against the relaxation as it stands and
       acts only on the row and job the card showed, takes one action at a
       time, asks before cancelling (naming the other hops that link the
       transition state, ``hops_linking_transition_state``), acts on a page
       row only while ``row_site`` says it is the transition state's, and
       leaves the keyboard focus on the line's next button (on its own button
       when the action was dismissed). The line names,
       as a warning, the settings the deciding row
       (``SiteRelaxationLine.staged_row``) does not share with the hop's
       initial endpoint: a staged row by ``row_run_settings``, a submitted one
       by what its job ran with, and the endpoint by its own inputs, each job's
       read while they are still its own (``observed_relaxation_settings``,
       ``mufinder.services.stopping_sites``), which staging also requires
       before it copies the endpoint's settings. A staged row also names the
       settings it took from the project's defaults because the endpoint's
       ``.param`` or ``.cell`` was not found (``relaxation_input_files_found``
       in the same module). ``refresh_job_states``
       refreshes the Hops table's statuses and the card on every Job Dashboard
       sync while the page is shown, so the card's job lines follow other
       workflows' jobs as they start; a hidden page catches up when shown. The band's run,
       cancel and inspect follow
       ``workflow_table_utils.row_status_can_run``, ``row_status_can_cancel``
       and ``row_status_can_inspect``, the rules every row menu uses.
       The Hessian lines' buttons (``hessian_card_actions``) go through
       ``run_hessian_action`` on the same terms as the Relaxation line's:
       ``Run missing Hessians…``, shown only while a line is missing and on a
       row of its own under the Hessian lines (``hessian_batch``), asks where
       to run once (when a cluster is set up) and hands every line Quantum Corrections has neither a row nor a
       job for (``missing_hessian_lines``) to ``run_missing_muon_hessians``,
       with a recheck that the source is still one of the hop's missing lines,
       on the geometry it was offered on;
       the status bar gives each outcome in one sentence
       (``hessian_batch_status``). A line's own buttons act on its Quantum
       Corrections row by disposition (its ``Quantum Corrections →`` link is one of
       ``LINE_LINKS``, left out while the job runs), and cancelling asks first, naming the
       other hops that use the Hessian (``hops_linking_transition_state`` for
       the saddle's, ``hops_through_site`` for an endpoint's); a job the row no
       longer shows is cancelled from the Job Dashboard. The card's
       ``Nudge off ridge`` needs a current higher-order verdict, the hop's own
       tangent (no other hop's) and a link it can change, checked again with
       the Hessian result and geometry after its question; it saves the child
       and links it to the hop through ``set_path_saddle``, leaving the
       parent's other links, and when the hop refuses the link the child stays
       saved and the parent linked.
       Subclasses ``CompletedRowEditsController``, whose ``configure_sources``
       route ``configure_paths`` takes; a completed path's dialog opens
       read-only and its row never reads ``edited``.

Source table controllers
~~~~~~~~~~~~~~~~~~~~~~~~

The quantum-corrections and energy-barriers controllers back the two
``SourceTableWidget`` subclasses, so they share a small contract beyond the
hooks above:

- ``candidates()`` returns the table's sources, ``ensure_definition(keys)``
  returns the active definition with the given sources recorded (creating it
  on first use) and ``definition_and_key_for_job(job)`` finds the row a job
  belongs to, which the submit backends use to read the row's farm count.
- ``configure_request(keys)`` returns the Configure dialog's seed, a
  ``SourceConfigureRequest`` (each row's effective parameters, the dialog's
  title and intro text, whether it opens read-only, the agreed farm count and
  the species options); the controller's ``run_configure_dialog``, which
  ``CompletedRowEditsController.configure_sources`` calls, hands ``run_source_configure_dialog`` a builder for the workflow's dialog and
  a reader for its own controls (the farm count). The runner passes the shared
  values, advanced names and mixed names to the dialog's constructor, so the
  rows are built once per open, records the values the dialog opened with
  (``SourceConfigureResult.opening_values``), reads the controls into
  ``SourceConfigureResult.extras`` and deletes the dialog once it closes. The
  result goes to ``apply_configuration(keys, result, extras)``, which stores
  each row's ``row_settings`` entry (a mixed parameter left untouched keeps
  each row's own value; on a completed row, a value the dialog filled in by
  itself and the user left alone is not stored), refreshes the view and
  persists.
- A row's effective parameters layer its stored ``row_settings`` over the
  settings of its source relaxation
  (``source_relaxation_parameter_values``, combined by
  ``workflow_config_codecs.source_row_parameter_values``, which also drops the
  keywords the workflow writes itself and clears inherited mutually exclusive
  partners via ``workflow_parameters.drop_explicit_conflicts``); an
  energy-barrier path also starts from the project defaults (clearing
  conflicting defaults at each layer) and rounds its image count up to an odd
  number.

Their deps hold only what needs the window: the host-mismatch dialogs
(``handle_structure_host_mismatch``, ``handle_site_host_mismatch``) and a
warning. The energy-barriers deps add the NEB dialog's
parent, the shared prompt for a removed job's files and the repaint of the pages
that list jobs. The window keeps the phonon analysis windows.

NEB output names under task farming
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For a farmed NEB job MuFinder prefers ``<seed>_farm001.castep`` over
``<seed>.castep`` and looks for the band only in ``<seed>_farm001.ts``.
An unsuffixed ``<seed>.ts`` could belong to an earlier run. See
:doc:`/job_lifecycle` for missing and stale logs.

A local CASTEP 26.11 Si/H NEB calculation limited to one iteration with
two farms on three MPI ranks wrote two identical five-image ``_farmNNN.ts``
files, no ``<seed>.ts`` and one shared ``<seed>.check``. The process exited
with status zero and the root log had a timing summary, but farm 001
reported a convergence failure. MuFinder classified the output as incomplete.

Definition mappings and row removal
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Reconfiguring a workflow registers a new definition, so one workflow context
can hold several definitions, each binding rows to jobs in its own
``job_ids_by_<key>`` mapping. :mod:`mufinder.services.definition_mappings`
keeps them consistent; the controllers pass it their configuration codec and
row helpers, and ``MainWindow`` never edits a mapping or a definition's rows
itself.

A row page stores its configuration when Run is pressed. Pristine Relaxation,
Muon Relaxations, UEP and the two convergence sweeps register nothing when the
configuration equals the active definition's: the definition's stored
``configuration`` and the page's configuration are compared as they would be
stored (``to_jsonable`` of each, the page's being the workflow codec's
serialized form), together with the definition's input structure, its input
sites (the sites of the muon-relaxation rows, ``configured_site_ids``) and its
output directory (``definition_stores_configuration`` through the controller's
``store_configuration``). That Run then adds no
definition and no "Configured …" Journal record and leaves the unsaved-changes
state as it was; only a project whose UI state does not yet name its active
definition gets it named. A changed configuration is registered and made active
at once. The convergence sweeps instead update the sweep on show in place (see
the sweep controllers above). Quantum Corrections, Hyperfine Coupling and
Energy Barriers register a definition only when they have none, and add sources
to the active one in place.

``sync_equivalent_mappings`` runs before a row workflow's controller reads its
active definition's bindings; for the convergence sweeps only the load step
runs it, once, on a copy (see ``mufinder.services.convergence_sweeps``). A
definition is a source when it shares the target's
context (stage, calc type, input structures and output directory for the row
workflows; input structure, output directory, simulation cell mode and
supercell source for the sweeps) and its configuration deserialises. A
source's binding is a candidate when its row has the same signature in both
configurations; for the row workflows a key neither configuration lists also
matches, for the sweeps both must list it. The highest-priority candidate per
key wins, and it replaces the target's own binding only when that is missing
or ranks strictly lower. Two priority orders exist: in flight, then completed,
then failed, stopped or cancelled, then defined for the sweeps and UEP
(``convergence_mapping_job_priority``); the relaxations rank a defined job
above a failed one (``relaxation_mapping_job_priority``). A target with no
candidate is left untouched.

Row removal
~~~~~~~~~~~

``WorkflowJobController.remove_keys(keys, rows_alongside)`` is the controller procedure for
removing a page's rows with their jobs. The convergence sweeps, Pristine
Relaxation, both Muon Relaxations tabs, UEP, Hyperfine Coupling, Quantum
Corrections and Energy Barriers remove their rows through it. The page has confirmed the
removal, and both the confirmation and the multi-row removal scope prompt say
how many of the rows' jobs are queued or
running and will be cancelled (``cancelled_job_count``) and how many submitted
jobs in total will be removed (``submitted_job_count``), both counted over
``removal_items`` so jobs hidden on other source structures are disclosed too.
Both end with ``removal_note``: the grouped relaxation analyses whose grouping
the removal clears, and whether their sites are unpinned from the Muon Sites
summary (``analysis_workspaces.relaxation_removal_note``; empty when no
grouped analysis holds a job of the rows), then a warning like the one
``Dismiss`` gives when a job the removal takes may still have output on its
cluster (``job_monitoring.removal_unretrieved_note``). It counts those jobs as
"being removed", so it reads the same after whatever sentence comes before
it. The row tables, the relaxed-site tables and the Energy Barriers path
table read it from their row remover; the convergence pages from the provider
``connect_sweep_tabs`` gives them (``set_removal_note_providers``). Remove
Sweep's confirmation ends with the same warning for the jobs the sweep takes
(``sweep_removal_note``), asked as the question opens. The
procedure's steps, in order:

1. the clean-up items of the rows, in the order given (``removal_items``): one
   per row, or one per job folder of a row, all with the row's key;
2. every file question, before anything changes, through
   ``clean_up_removed_rows``: each item whose folder holds files asks what to do
   with them, worded with ``row_noun`` and ``removed_row_name``. ``keys`` has
   one key per table row (a saved repeated label's key once for each of its
   rows), and ``rows_alongside`` counts the rows with no key that the page
   drops once any row goes (a repeated or unreadable sweep value, an unlabelled
   row). When several rows go the question says which row of how many it is
   about; when more than one folder may be asked about it offers ``Delete all``
   / ``Move all``; its text names every button it shows. ``Cancel`` at any of
   them keeps every row, its jobs (still queued or running) and its files;
3. through ``JobFileCleanup.execute`` (``stop_on_error=False``): first the
   folder of every item with a queued or running job is checked
   (``JobFileCleanup.file_update_error``, a check that changes nothing that
   the folder can be deleted, or renamed into the archive folder on the same
   file system; asked for through ``check_first``); a row with a folder that
   fails it keeps all its folders, jobs and records. Then the queued or
   running jobs of every other row are cancelled together, in one
   ``cancel_jobs`` request (the ``before_going`` hook, given those rows' items
   before any change, with ``removing_rows`` set to the number of those rows,
   so ``Cancel``'s reconnect question says the rows go whatever it is
   answered; see :doc:`/job_lifecycle`), so a local run slot that a cancelled running job frees
   cannot start a queued job of the same removal; an item whose folder was
   not on disk when the questions were asked, or holds the archive folder an
   earlier item's files move into, has its jobs cancelled at its turn.
   Then item by item, its files are deleted or moved and its jobs' records
   deleted, except that a job whose cancellation is not confirmed yet keeps its
   record, bound to no row, until it is (``wait_for``; see :doc:`/job_lifecycle`,
   A removed row's job waits for its cancellation); an item
   whose files cannot be updated is warned about and keeps its jobs, its row
   stays, and the other rows still go. A folder the check refuses keeps its
   jobs queued or running; one that fails after the cancel (a file another
   program holds) keeps them cancelled, and the refreshed page shows that;
4. the status message (``removal_status``, the table rows that went, with
   ``rows_alongside``, read
   once the rows' job records are deleted and before the rows leave), the rows
   that went leave the page and their definitions (``drop_removed_rows``), the
   Job Dashboard and the page refresh (even when every row stayed, since a job
   may have been cancelled), and the status bar reports the outcome,
   folders moved by ``Move files`` counted as ``moved`` (``Removed no …`` when
   only some of a row's jobs went), and ``; autosave failed`` after the removal's
   own words when the last save during the removal (``autosave_after_removal``)
   failed, so a status such as ``Removed 1 relaxation; autosave failed; deleted 1
   folder`` does not hide that the project was not saved.

Without a project the rows just leave the page. The window handles are on the
shared context: ``prompt_job_file_disposition``, ``cancel_jobs``,
``show_warning``, ``refresh_jobs_table`` and ``report_cleanup_outcome``.
After a removal the page's table has the keyboard focus, on the row that took
the first removed row's place, or the last row
(``mufinder.app.selection_snapshot.focus_table_after_removal``, called by the
row table, the sweep table and the Energy Barriers path table when their rows
go).

A page supplies facts, never the procedure: ``removal_items(keys)`` returns
``JobCleanupItem`` objects whose ``jobs`` are the jobs that go with the row (an
item with no jobs is a row whose job stays) and whose ``key`` is the page's
handle on the row; ``removed_row_name``, ``removal_status`` and
``drop_removed_rows`` name, count and drop the rows; ``rows_kept_partly``
deals with a row that stays although some of its jobs went (one of its other
items failed), and ``autosave_after_removal`` saves the project with
``removal_autosave_failure`` as the status when the save fails (the context's
``persist_ui_state`` returns ``False`` then, and ``remove_keys`` adds
``; autosave failed`` to its own status, which replaces it, through
``with_removal_save_failure``); a page saves during a removal through it only; ``row_noun`` and ``removed_entry_noun`` word the question, the
warning and the status. ``row_removal_items(keys, row_jobs, row_name=...)``
builds the items of rows with string keys from each row's jobs and the folders
their moved files go under: one item per job, a job two rows share with the
first, and one item with no jobs for a row without a job.

``mufinder.app.workflow_controllers.labelled_rows.LabelledRowController``
supplies these hooks for a page whose rows are labels on a row table (Pristine
Relaxation, Muon Relaxations and UEP). A row's items (``row_removal_items``) are one per job its key binds
in any of the workflow's definitions (``jobs_for_removed_rows``, checking
``binding_fits`` so a bare legacy key on Muon Relaxations only collects a job
of the removed row's charge state), with moved
files kept under the binding definition's output folder
(``removal_archive_root``). The table's confirmation counts the queued or
running jobs those items cancel (``cancelled_job_count``), whether or not a row
shows them, through ``confirm_removal_with_jobs``
(``mufinder.app.workflow_row_widget``). Its rows leave through ``drop_labelled_rows``: the
definitions (``remove_rows``, keeping a bare legacy muon binding whose live job
belongs to the other charge state), the form saved in ``ui_state`` under
``form_state_key`` (``remove_labels_from_form_state``) and the table
(``RowTableWidget.remove_rows_for_keys``). The project is then saved when the
saved copy held the rows (``removal_touches_saved_project``: a removed row had
files on disk, the saved project holds one of its jobs, or a saved definition
lists it), so reopening without saving does not bring a removed row back; a
row that stays after losing some of its jobs saves the project the same way
(its ``rows_kept_partly``). The
muon controller's ``drop_labelled_rows`` also returns the sites no row lists any
more to ``generated`` (``unstage_unlisted_sites``), saving when one of them is
saved, and its ``clean_up_removed_rows`` refreshes the Relaxation Analysis page
once any job went. A UEP row is one row on every source structure, since the
page's saved form is shared: its items are its jobs in every UEP definition, a
job it ran on another source structure included. The UEP controller's ``drop_removed_rows``
and ``rows_kept_partly`` first let go of what the jobs that went leave behind
(``forget_removed_jobs``: each job's analysis window closes,
``close_analysis_dialogs_for``, then its stored search and the window's kept
layout and view go, ``mufinder.services.uep_results.forget_uep_source_jobs``,
after the window has closed since a closing window hands on its layout), so
the save that follows holds neither, and then rebuild the Generation page,
whose UEP rows list the active UEP definitions' stored searches. The Journal's
``UEP minima found`` entry stays: it is a provenance record, and a removal
changes no provenance.

A renamed row keeps its jobs. The row table hands the old and new keys, the
row (as a configuration row under its old label) and the rows that keep the old
label to ``LabelledRowController.rename_row``, which, in every row definition
binding the old key to a job, moves the binding (and on Muon the seed name, and
a bare legacy key naming the same job) to the new key and relabels the
configuration row (``rename_row_in_definition``; any stale unbound row left
under the new label or colliding with its normalised CASTEP seed name is
dropped, and the definition's input sites follow its rows), then refreshes the
page. Of a definition an older build saved with the key twice, the
row with the renamed row's settings is relabelled, and with neither nothing
moves there. Muon
matches a bare legacy key as removal does, and moves it only when its job fits
the tab's charge state (``binding_fits``). Each controller names its codec and
row signature (``deserialize_config``, ``serialize_config``, ``row_signature``)
and its row keys (``config_row_key``, ``label_for_key``). The jobs keep their
labels and folders. When a saved form repeats the old label on another row, each
definition's job stays with that label unless only the renamed row has the
settings that definition's row ran with (``row_takes_jobs`` asks the same
question without renaming; ``ownership_config_for_rows`` supplies each row's
draft settings so recorded ran-with display overrides never mask duplicate
labels). The Muon dashboard fallback that binds an active job
to a row by its job label (``sync_active_dashboard_jobs``) skips a job any of the
page's definitions binds to another row key, so a row that takes a renamed row's
old label does not take its job.

``remove_rows(labels)`` drops label-keyed rows from every definition.
``remove_labels_from_definition`` drops the matching configuration rows
(rewriting the configuration through the codec only when one is dropped) and
the matching keys of the named mappings, then ``remove_definition_if_no_rows``
deletes a definition whose ``rows`` list is empty and clears the workflow's
``active_key`` when it names it. ``remove_rows`` returns the deleted
definitions' ids.

Energy Barriers supplies the hooks for its hops in the ``Hops`` table:
each row's ``x`` control, ``Remove selected``, the row menu's ``Remove`` and the
``Delete`` / ``Backspace`` shortcuts confirm through ``confirm_removal_with_jobs``
(``EnergyBarriersWidget._confirm_path_removal``) and pass the target keys, in
table order, to the controller (``EnergyBarriersWidget.set_row_remover``). A path's items are
one per job ``jobs_for_removed_sources`` finds for its key (in its NEB
definitions, the transition-state-search sets older configurations stored
paths in, and a finished band no definition binds), named by the path's hop as
its row shows it, with moved files kept under the binding definition's output
folder (``row_removal_items``). Its rows leave through ``drop_removed_rows``: the energy-barrier
definitions drop sources and their row settings through
``remove_source_keys_from_definition`` and are deleted with no source left,
the removed paths leave the Energy Barriers form state
(``remove_generated_sources``), and the project is saved, as it is when a path
stays after losing some of its jobs (``rows_kept_partly``); the procedure's
page refresh then redraws the table. After a removal the path table has the
focus on the row that took the place of the first path that went.

The harness holds the procedure as the one way to remove rows with their jobs
(``tests/test_agent_harness.py``,
``test_rows_are_removed_only_through_the_shared_procedure``). The
confirmation (``confirm_row_removal``, ``confirm_removal_with_jobs``), the
file question (``prompt_job_file_disposition``), the clean-up
(``clean_up_removed_rows``, ``JobFileCleanup.execute``) and deleting a job's
records (``delete_job_records``, or the project's ``jobs`` directly) are
reached only from the procedure (with ``JobFileCleanup.execute``, which
deletes the records, and the Muon Relaxations override of
``clean_up_removed_rows``), the convergence sweeps' Remove Sweep (which takes
a whole sweep's rows through ``clean_up_removed_rows``), the window handle the
procedure is given and the confirmations of the row table, the sweep table
and the Energy Barriers path table (``ROW_REMOVAL_HOMES``). The
other callers that stay are named with their reasons in
``ROW_REMOVAL_EXCEPTIONS``: ``File > Remove imported relaxations``, which
removes a whole import batch after one confirmation of its own, and the
magnetic structure builder, whose components have no jobs. The Job
Dashboard's ``Dismiss`` keeps a job's records, so it needs no entry.

In-place row parameter edits
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Editing one already-submitted relaxation row's CASTEP parameters goes through
``update_row_parameters`` on the pristine or muon controller (keyed by row label
and by the charge-qualified key respectively), never through
``register_*_relaxation_definition``. Registering produces a new
``CalculationDefinition`` with an empty ``job_ids_by_label``, which severs the
row-to-job binding and lets ``materialize`` mint a duplicate job onto the row's
existing directory. The helper rewrites that single row inside the active
definition's ``parameters["configuration"]`` through the serialize/deserialize
pair (so the stored shape stays canonical), leaves every mapping and every
other row untouched, mirrors the edit into the widget form state with
:func:`~mufinder.app.workflow_controllers.base.apply_row_parameters_to_form_state`,
and stores back the values the widget reports, because the tables strip
implicit project defaults and ``build_states`` matches each row's form
signature against its definition signature. ``ui_state`` is then refreshed
from the widget and persisted through the context.

Workflow parameter surface policy
---------------------------------

Workflow configuration dialogs should present shared CASTEP parameters first,
in a stable cross-workflow order, before any workflow-specific controls.

The shared prefix lives in ``mufinder.app.workflow_parameters`` and currently
orders the common rows as:

- ``basis_precision``
- ``cut_off_energy``
- ``elec_energy_tol``
- ``kpoint_mp_grid``

Every workflow dialog should show all four. A row a page leaves out by design
is recorded, with the reason, in ``SHARED_ROW_EXCEPTIONS`` in the same module,
keyed by workflow stage. ``tests/app/test_parameter_dialog_baseline.py`` opens
the dialog of a row that uses its page's defaults, in a project with no default
cutoff, and checks that it leaves out exactly the rows recorded for its stage:

- the cutoff sweep leaves out ``basis_precision``, the other half of the
  ``cut_off_energy`` choice it sweeps, and ``kpoint_mp_grid``, which a cutoff
  job does not write unless one is added with ``+ Add parameter``;
- the k-point sweep leaves out ``cut_off_energy`` while the project has no
  default cutoff, and offers ``basis_precision`` instead; ``+ Add parameter``
  adds a cutoff to a row. Once the project has a default cutoff the dialog
  shows all four, with the cutoff chosen.

Workflow-specific rows should follow after that common prefix. Advanced or
rarely adjusted controls such as ``fine_cut_off_energy`` should remain advanced
unless a workflow has a strong reason to expose them by default.

When adding a new workflow parameter surface, use the shared helper in
``mufinder.app.workflow_parameters`` instead of encoding another local ordering
rule in an individual widget.

Plot canvas policy
------------------

Embedded matplotlib plots are created through
``mufinder.app.plot_canvas.create_plot_canvas``, which returns a figure with
constrained layout and a canvas with a minimum size. Margins set as figure
fractions (``Figure.subplots_adjust``) reserve a fixed *share* of the canvas,
while tick and axis labels need a fixed number of *pixels*. On a small screen (a
13" laptop, or Windows at 125-150 % scaling) the dialogs open near their
minimum size, the share falls below what the labels need, and Qt clips them.
That includes the minus signs of negative tick values, so a clipped axis can
show the wrong sign. Constrained layout recomputes the margins from the
rendered labels on every resize, and the minimum canvas size stops a splitter
or box layout from squeezing a plot into an unreadable strip.

Rules for plot widgets:

- leave text sizes and the font to ``create_plot_canvas``, which sets the
  interface's font and its body size for labels and ticks, its caption size for
  legends and its emphasis size for titles. A smaller or larger text takes its
  size from ``mufinder.app.theme.plot_text_sizes()``. The sizes grow by
  half as much as the interface's when the desktop's text size is larger, up to a
  fifth, so that dialogs still fit small screens. The canvas's minimum size grows
  with them;
- build new figures with ``create_plot_canvas``; pass a larger
  ``minimum_size`` when a plot needs more room (the magnetic field distribution
  uses 400x280), never a smaller one;
- do not call ``subplots_adjust``, and do not switch a figure's layout engine
  off on small windows; that is exactly when the layout engine is needed;
- keep axis labels short enough to fit the plot at its minimum size, since no
  layout engine can fit a label longer than its axis;
- place a legend outside the axes only through the axes' own ``legend`` call,
  so constrained layout reserves room for it.
- put a plot that shares a dialog or tab with other content in a
  ``PlotFrame`` (also in ``mufinder.app.plot_canvas``), with a short title. Its
  corner button opens the plot in a separate resizable window, titled
  ``<context> - <title>`` where the context is the host window's title or the
  frame's ``window_context`` (a page in the main window passes its own name), with zoom, pan
  and save; the window borrows the live canvas, so the plot keeps updating and
  stays interactive, and it returns when the window or dialog closes. While
  it is out, any navigation toolbar the dialog had on that canvas is switched
  out of pan/zoom and disabled, so only one set of tools drives the canvas, and
  drag handlers of their own should stand
  down whenever the canvas's ``widgetlock`` is held. The
  window is a dialog-type window (``POP_OUT_WINDOW_FLAGS``): many plot dialogs
  run with ``exec()``, and while a modal dialog runs macOS keeps an ordinary
  ``Qt.Window`` child behind it and will not bring it forward. A dialog
  whose only content is its plot needs no frame. Extra controls that belong on
  the plot go in the frame's overlay (``add_overlay_widget``) so they do not
  cover the pop-out button;
- draw a note that follows the pointer (a hover annotation) with
  ``add_hover_annotation`` from ``mufinder.app.plot_canvas``, never a bare
  ``annotate`` call. The helper alone places the note, by the usual tooltip
  rule: beside its point with a small fixed gap, up and right of it
  (``HOVER_NOTE_OFFSET``); on an axis where that side has no room within the
  figure it flips to the opposite side of the point, and if it still does not
  fit it slides along until it does. The boundary is the whole figure except
  that any visible legend placed outside the right edge of its panel caps the
  right boundary so the note flips left instead of covering the legend; the
  note is a figure artist drawn above every panel and legend
  (``HOVER_NOTE_ZORDER``) and takes no part in the layout, so showing it moves
  no panel. Callers style the text only. A canvas from ``create_plot_canvas``
  hides every such note while it saves an image, from any toolbar or
  ``savefig`` call, so a saved image shows the plot only; the note is drawn
  back on screen afterwards. A Qt tooltip (``QToolTip``), such as the Energy
  Barriers reaction profile's, is placed by Qt beside the pointer, is never
  part of a saved image and needs nothing;
- find the point a hover belongs to with ``nearest_point_on_screen`` from
  ``mufinder.app.plot_canvas``, which measures the distance in display pixels
  through the axes' scales, so a point on a log axis is as near as it looks;
  never compare the event's data coordinates with the points';
- size markers and labels that must fit inside the plot (such as the
  relaxation clustering graph's nodes) in data units, as patches, rather than
  in points: a point-sized marker keeps its size as the canvas shrinks and
  spills past the axes.

``tests/test_agent_harness.py`` rejects ``subplots_adjust`` and typed plot text
sizes anywhere in ``mufinder.app`` and pins the modules that still build a ``FigureCanvasQTAgg``
directly (the set may only shrink). ``tests/app/test_plot_canvas_layout.py``
opens each plot dialog at its minimum size and at small-laptop window sizes and
fails if any tick label, axis label, title or legend extends past its canvas,
or if a canvas is squeezed below its minimum size. Add a new plot dialog to its
``PLOT_DIALOGS`` table; ``tests/app/test_plot_frame.py`` then also checks that
each of its plots can be popped out.

Project defaults surface
------------------------

The project-wide calculation defaults (XC functional, cutoff energy, k-point
grid) are shown by one shared widget,
``mufinder.app.project_defaults_widget.ProjectDefaultsStrip``, placed in the
header of every workflow tab that consumes them. Workflow widgets expose it as
``project_defaults_strip`` and must not build their own "Project Defaults"
labels: ``MainWindow`` pushes one ``ProjectDefaultsSummary`` (built from the
``Project`` record) to every strip, so the tabs cannot drift apart.

The strip only *displays* defaults and requests edits through its
``xc_functional_change_requested``, ``cutoff_energy_change_requested`` and
``kpoint_grid_change_requested`` signals (``None`` clears); ``ProjectService``
owns the mutation and its provenance record. A hand-entered cutoff or grid is
stored with ``MANUAL_DEFAULT_METHOD`` (``mufinder.domain.models``) as its
method. Seeding a workflow widget's row defaults
is a separate step: the widgets' ``set_project_defaults`` /
``set_xc_functional_default`` methods update the shared row defaults, using
``seed_xc_functional_default`` from ``mufinder.app.workflow_parameters`` for
the functional and ``seed_cutoff_energy_default`` for the cutoff (on K-Point,
Pristine Relaxation, UEP and Muon Relaxations), which also gives rows their
``basis_precision`` default back when the cutoff is cleared. When adding a workflow that consumes project defaults, give
its widget a strip, add it to ``MainWindow._project_defaults_strips``, and pass
``project_xc_functional`` to its adapter alongside the cutoff and k-point
defaults.

CASTEP parameter dialogs
------------------------

Workflow parameter entry is metadata-driven (``mufinder.app.param_dialog``,
opened through ``mufinder.app.workflow_dialogs``):

- The parameters a dialog offers depend on the job type and are read from the
  CASTEP keyword metadata (:doc:`/castep_keyword_catalog`).
- Parameters are split into basic and advanced ones, and advanced parameters
  are disclosed on demand; ``+ Add parameter`` offers only editable advanced
  parameters that do not already have a row in the dialog (including
  always-visible and locked rows).
- Each parameter kind has its own typed widget: drop-downs, checkboxes,
  tri-state optional booleans (``OptionalBoolParamEditor``: ``Unspecified`` to
  omit the keyword and leave it to CASTEP's default, ``True``, or ``False``,
  showing a ``Mixed`` placeholder when rows edited together differ), numeric
  controls, triplets and unit-aware float inputs.
- Always-visible advanced rows such as ``Spin polarised`` are never added to
  ``added_advanced`` and carry no remove button.
- ``Reset`` shows only on a row whose value differs from its default, and the
  column keeps its width while it is hidden. It puts back the value the dialog
  would show for the targeted rows with no setting of their own: the project's
  default where there is one (the inherited source relaxation setting on
  Quantum Corrections, Hyperfine Coupling and Energy Barriers, falling back to
  ``True`` for muonium or spin-bearing rows for ``Spin polarised``), else the
  keyword's. A pristine, muon or UEP row reset that way stores nothing of its
  own and follows the project's defaults again. Where the targeted rows'
  defaults differ, each row goes back to its own and the parameter shows
  ``mixed``. The ``Continue relaxation`` dialog resets to the run's inputs.
- Each mutually exclusive group (``basis_precision`` or ``cut_off_energy``;
  ``kpoint_mp_grid``, ``kpoint_mp_spacing`` and, when added, ``kpoints_list``)
  is one row: a choice of the keyword to set, with one value and one ``Reset``
  for the group. Which keyword is stored and written is unchanged by the layout.
- A task the dialog cannot change reads as words (``Geometry optimisation``),
  with the keyword's value in its tooltip.
  Choosing ``Unspecified`` on a row with an underlying inherited or workflow
  default stores ``None`` for that row and clears the keyword via
  ``ParamTemplate.cleared_keywords`` so the rendered ``.param`` omits it.
- Each parameter has a help dialog sourced from the keyword metadata, opened
  by the info button (the ``info`` icon) beside its name, a Tab stop of its own.
- Each parameter's info and ``Reset`` buttons, and the remove button of a
  parameter added with ``+ Add parameter``, are named for screen readers after
  the keyword as the row shows it: ``Info on Cutoff energy``, ``Reset Cutoff
  energy`` (``Reset Basis precision or Cutoff energy`` for a pair), and
  ``Remove`` with the keyword for an added parameter.
- The dialog returns structured values that map onto ``InputTemplate`` /
  ``JobPatch`` data, never raw text.
- The search box only filters which rows are shown. Pressing ``OK`` with a
  search active still validates and saves every parameter in the dialog,
  including hidden ones and either/or pairs of which only one member matches
  the search.

A Configure or Inspect dialog opened for a job table's rows starts with a line
naming the rows it applies to, built by ``included_rows_text`` in
``mufinder.app.workflow_dialogs``: ``Included <rows>:`` with the noun the page
uses for its rows (``rows``, ``cutoffs``, ``grids``, ``UEP source jobs``,
``sources``, ``paths``), then the names the table shows, comma-separated. A
name the user chose (a row label, a site, a path) is in single quotes, as
``docs/ui_text.rst`` asks; a value the app writes (``300 eV``, ``2×2×2``) is
not. A muon relaxation, Hyperfine Coupling or Quantum Corrections row adds its
charge state in brackets after the name (``'siteA' (positive muon)``); an
energy-barrier hop gives its length inside the quotes (``'siteA → siteB · 2.5 Å'``). Past the
third name the rest are counted (``Included rows: 'a', 'b', 'c' and 27
more``), with no-break spaces so ``and 27 more`` stays on one line. A row with a blank label is named by its place in its table
(``row 3``), and a hop with no name ``Unnamed hop · 2.5 Å``, neither in quotes. A workflow's own note follows
on the next line. When the line is cut short, its tooltip and accessible name
name every row (``included_rows_text(..., every=True)``, passed as
``intro_full_text``); otherwise the accessible name is the line itself. The
line is plain text, so a name shows as typed, and the tooltip keeps each name's
spacing. The line wraps at the dialog's width and never widens the dialog: it
wraps between words first, and breaks inside a name (between the characters a
reader sees, through ``breakable``) only when that name is wider than a whole
line; the tooltip breaks such a name the same way. The dialog's opening size is clamped to the screen (``clamped_size``), and its
minimum width follows its parameter table (reserving room for the vertical
scroll bar and frame/viewport margins, capped to the available screen width) so
every visible row's info, ``Reset`` and remove controls stay on show without
a sideways scroll whenever the table fits the screen. Its minimum
height is its layout's least height at the dialog's width, so a narrower dialog
grows taller rather than draw this line, or any other wrapped line, over the
widgets below; a short dialog shrinks the parameter rows. The row widgets, the sweep widgets and the source
tables' Configure requests all build that intro line through ``included_rows_text``. The ``Continue relaxation`` dialog
keeps its own note instead, and wraps its checkpoint status and reused-directory
summary the same way so a long path component never widens the dialog past the
screen, with the full escaped directory path wrapped in the summary's tooltip.

Configuring several rows at once (``Configure selected parameters…`` or
``Configure…`` in the row menu) opens one parameter dialog for all of them:

- A parameter the rows agree on is shown with that value. A parameter on which
  they differ is marked ``mixed``, and a note at the top of the dialog explains
  the marker.
- On ``OK`` each row keeps its own value for every mixed parameter that was
  left alone, including rows that had no value for it. Everything else in the
  dialog is written to every row.
- Changing a mixed parameter, pressing its ``Reset``, removing its row, or
  choosing which member of an either/or pair is active (for example k-point
  grid or spacing) clears the marker, and that choice then applies to every
  row. While one member of such a pair is still mixed the whole pair is left as
  it is on each row, since the rows may differ in which member they use.
- Accepting the dialog without changing anything leaves every mixed parameter
  as it was on each row.

This applies in the cutoff and k-point convergence, pristine and muon
relaxation, UEP, Energy Barriers and Quantum Corrections tables. The Energy
Barriers ``Farms`` count follows the same contract (``num_farms_mixed`` on
``SourceConfigureRequest`` and ``NudgedElasticBandConfigDialog``): when
selected paths disagree it opens blank with a ``mixed`` marker and leaves each
path's own count untouched unless edited; editing it (including to ``1``)
applies the new count to every selected path. In Quantum Corrections, ``Mode``
shows ``Mixed`` when sites differ and ``Farms`` is written only when edited.

Domain model and persistence
----------------------------

The core domain records are ``Project``, ``Structure``, ``MuonSite``,
``CalculationDefinition``, ``CalculationRun``, ``Result``, ``ComparisonTable``,
``GenerationRun``, ``RelaxationAnalysisWorkspace``, ``StoppingSite``, ``Job`` and the
structured ``ProvenanceRecord`` (:doc:`/project_specification` lists the full
model and the project directory layout). A project is stored as JSON, one file
per entity under ``entities/`` (``structures``, ``sites``, ``clusters``,
``calculations``, ``runs``, ``jobs``, ``results``, ``comparison_tables``,
``generation_runs``, ``analysis_workspaces``, ``stopping_sites``), alongside a project manifest
(which also carries ``Project.muon_sites_summary``), a state snapshot
and a provenance JSONL stream. Cross-entity references are validated before
save.

A ``StoppingSite`` is one distinct muon stopping site: a cluster of a grouped
relaxation analysis (origin ``cluster``, with its ``workspace_id`` and
``cluster_index``) or a relaxed site in no cluster (origin
``single_relaxation``). Its id outlives regrouping: the reconcile matches a
record to its cluster by representative relaxation job, then by nearest-image
position within the grouping's tolerance, preferring a current record to a
stale one, so a custom name and notes survive. A record carries its
representative relaxation's source key; downstream rows keep the source keys
they store, and a record they still use stays, marked stale (``stale_reason``),
after its cluster is gone, as does a stale copy of a key a record left behind
when its cluster took a new representative. A cluster's members are read from
the grouping's labels while they still agree with its stored representatives,
and are otherwise its representative alone. The default name is
``"<Wyckoff label> · site <rank>"``, or ``"Site <rank>"`` without a Wyckoff
label, where the rank is the energy rank within the analysis. Building the
records needs jobs, runs and site eligibility, which persistence cannot read, so
``ProjectService.load_project`` runs the services reconcile on the decoded
project; persistence only stores the records and the summary pins.

A ``MuonSite`` keeps two host-cell positions apart.
``initial_fractional_position`` / ``initial_cartesian_position`` are where the
site was generated or staged, and never change when it relaxes; generation,
clustering, duplicate checks and staging read them.
``relaxed_fractional_position`` is a copy of the linked run's
``muon_final_fractional_position_host``, set when the muon relaxation that
``relaxation_run_id`` names completes and cleared when that link is removed; it
is ``None`` for a site that has not relaxed. The run's result stays the record:
per-row views of muon relaxations (both charge states of one site) read their
positions from each job's result. ``MuonSite.current_fractional_position()``
returns the relaxed position when there is one and the initial one otherwise,
for consumers that want where the muon is now, such as the magnetic-field
calculation and the project-home quantum-corrections layer.

``ProjectService.save_project`` tracks changes by content hash: it skips
rewriting any entity file (and ``state.json``) whose canonical serialized
payload is unchanged since the last save or load, guarding each skip with a
file-existence check so an externally deleted file is always regenerated. The
check reads the entity directory listing that pruning stale files already takes,
rather than one ``stat`` per entity. The encoder (``persistence.codec.to_jsonable``)
reads dataclass fields directly instead of deep-copying them through
``dataclasses.asdict``, so serializing an unchanged project to compare hashes stays
cheap. The manifest is always written, because its ``modified_at`` is bumped on
every save. This is a save-time optimization only and does not change the on-disk
format.

Schema-advancing saves use ``mufinder.persistence.migration_save`` to commit
one redo journal before writing metadata. The journal contains the target
manifest, changed entity and state payloads, and live IDs for pruning. Loading
and save retries replay a pending journal before decoding or consulting cached
hashes. Replay writes target values directly, writes the manifest last, and
removes the journal after success, so an interruption cannot repeat a migration's
unit conversion. Cache changes from a migrating save are published only after
the full snapshot succeeds. The recovery format is defined in
:doc:`/persisted_data` and the failure handling in :doc:`/compatibility_policy`.

Saving is split between autosave and manual save:

- Durable project state, such as imported structures, saved workflow assets,
  generated and removed muon-site entities, calculation definitions, run
  tracking and results, including each UEP batch search once it finishes, is
  autosaved, so active work is not lost if MuFinder
  rebuilds the project view.
- Analysis-session state stays in memory until the user chooses ``Save
  project`` or an autosave writes the document. ``ProjectService.unsaved_changes``
  compares it with what the last save left, or what the window left once it had
  finished showing the opened project (``settle_ui_state``): pages tidy some saved
  forms as they fill, which is no change of the user's, and loading brings saved UEP
  searches to the form the analysis wizard writes. Closing a window asks
  ``Save project?`` only if that comparison finds analysis-session state changed,
  or the last save on closing failed. Otherwise closing writes, without asking,
  whatever else differs from disk. If durable state waiting for its coalesced
  autosave cannot be written, the window stays open. If the only thing to write is
  what loading upgraded or tidied, or the project home's stage, which moves with
  every page visited, a failed write closes anyway and the next open redoes it,
  unless a migration journal is pending: that keeps the window open and reports
  that the filesystem error needs resolving before recovery can finish.
  Opening a different project flushes the autosave but does not prompt, so
  unsaved analysis-session state is discarded; save first.
- The manual-save bucket holds exploratory UI state: the UEP analysis
  window's tab, form values, isosurface levels and colours, slice-plane
  definitions, saturation and overlaid muons, viewer camera and orientation,
  bond and spin visibility. The window hands its display state on once a change
  has settled, and it holds no potential grid, mesh or slice sample: those are
  computed again when the window shows them.

``Save project`` is therefore the action that commits the current analysis
layout and visualization choices for the next session, while autosave
protects durable project and job state.

Supercell selections
~~~~~~~~~~~~~~~~~~~~

The per-workflow simulation cells described in :doc:`/user_guide/supercells`
are stored as follows.

A saved supercell is an ordinary ``Structure`` entity whose
``parent_structure_id`` is the active host, with its asset metadata under
``properties["supercell_asset"]``: ``matrix`` (a 3×3 integer matrix),
``owner_workflow_stage`` (nullable, the workflow it was saved from),
``source_asset_structure_id`` (nullable, the cell it was copied from) and
``saved_at`` (ISO 8601, when it was last saved). Creating, renaming or editing a
cell gives it a timestamp later than every recorded save for that host, including
the cell's own last save. Among matching cells, equal timestamps resolve in
case-insensitive label order, then by structure ID. Undated cells rank behind
dated cells. Every workflow selects the same asset, so the library holds one
entry per cell. Each workflow's selection is
stored in ``state.json`` under ``workflow_supercells``:

.. code-block:: json

   {
     "workflow_supercells": {
       "convergence_cutoff": { "mode": "unit_cell" },
       "muon_relaxation": { "mode": "saved_supercell", "structure_id": "<uuid>" }
     }
   }

``unit_cell`` mode resolves to the active host and ``saved_supercell`` mode to
the selected saved structure. A missing, invalid or other-host selection falls
back to the host unit cell, and the stored selection can be normalized to
match. Row-based workflows (Pristine Relaxation, UEP and Muon Relaxations)
store a per-row ``supercell_matrix`` on their forms and calculation
definitions; ``mufinder.services.supercell_assets`` matches them by
``(source_structure_id, matrix)`` (resolving Pristine Relaxation through
``pristine_host_structure``, UEP through ``selected_uep_source_structure``, and
Muon Relaxations through ``active_host_structure``) so ``Usage``, freeze protection, shared-edit
and delete propagation, and display labels (``supercell_display_label``) treat
row-based workflows on equal footing with convergence sweeps.
``Project.supercell_matrix`` is written by nothing: it seeds the Supercell
Editor only when the active host has no saved supercell
(``supercell_editor_seed_matrix``), and it never decides a workflow's calculation
structure.

Spins follow the host's magnetic data. When a host's scalar spin list is
missing or invalid, spins are taken from ``magnetic_structure`` moment
vectors (the ``z`` component), and a host whose scalar spins are all zero while
its magnetic moments are not is treated as stale and given the moment-derived
spins. A saved supercell keeps its own explicit spins. A saved supercell whose
spins are stale zeros is repaired from the host's magnetic data when it is
selected, resolved or written, so spin-polarized ``.cell`` files keep their
``SPIN=...`` tokens.

Structure comparison
--------------------

The comparison table (:doc:`/user_guide/comparison_table`) is computed by the
``science`` layer and rendered by ``app``. The implementation is intentionally
layered:

- normalization in ``mufinder.science.supercell_matching``,
- atom matching in ``mufinder.science.atom_matching``,
- space-group detection in ``mufinder.science.symmetry_analysis``,
- metric registry and evaluation in ``mufinder.science.structure_metrics``,
- orchestration in ``mufinder.science.structure_comparison``,
- the saved table in ``mufinder.services.structure_comparison``,
- generating, renaming and deleting tables in
  ``mufinder.app.workflow_controllers.comparison_tables``,
- rendering in ``mufinder.app.comparison_table_widget``, whose
  ``ComparisonTablesPage`` is one main-stack page holding a widget per table.

A saved table holds values only: metric keys with their raw values, display
text and warnings, the column labels and structure ids, the warnings and the
parameter differences. The widget takes each row's label, unit, group and
tooltip from the metric registry, looked up by those keys; the method behind
the metrics is described in the user guide, which the table links to.

Keyboard baseline
-----------------

Every dialog and workflow page meets one keyboard baseline, and nothing more is
promised:

1. Tab and Shift+Tab reach every enabled, shown control.
2. Tab follows the screen panel by panel: it finishes one panel (a form column,
   a viewer's toolbar, a splitter pane, a scroll area) before the next, and
   inside a panel goes top to bottom, then left to right within a row. A
   table is one stop (``TabStopTable``), a ``QDialogButtonBox`` keeps its own
   order and an exclusive group of options is one stop, its chosen option.
3. Enter presses the default button, where a dialog has one, and Escape cancels.
4. Every control has an accessible name (``tests/app/test_accessible_names.py``).

Qt's Tab order is the order controls were made in, and a control made without a
parent joins it where a layout adopts it. ``set_screen_tab_order``
(``mufinder.app.table_keyboard``) chains Tab in the order the layouts place the
controls instead, hidden controls included, so a control a dialog shows later is
already in its place. A box layout is read by its items as they are drawn
(backwards for a right-to-left or bottom-to-top box, and inside a widget laid out
right to left), a grid by row then column, a form by row with the label side
first, a splitter by its panes, and a layout inside another in its place; the
screen is read left to right, and a button box keeps its own order. Children no layout places, such as a button set by hand in a
corner, are put by where they are on screen among the laid-out ones. A table, a
spin box or a combo box is one stop, a tab widget is one stop whose pages keep
Qt's own order, a stop that holds stops of its own (a checkable group box, a
scroll area) comes before them, and a scroll area keeps its place while Tab
passes over it. A window keeps the control it opens on; a part of a window is
given the control Tab reaches after it (``followed_by``) and goes just before it.
Finding the control a window opens on walks at most 200 steps of its focus
chain, so a main window's whole chain is never walked.

Dialogs write no Tab-order code. ``install_screen_tab_order``, installed by
``mufinder.main`` once the main window is shown (and by the documentation
screenshot renderer), orders every dialog of a
``QDialog`` subclass defined in MuFinder each time it becomes the active window.
It is one connection to the application's ``focusWindowChanged`` signal: no
event filter, nothing watched. ``keep_own_tab_order(widget, reason)`` marks a
widget that keeps its own order: on a dialog the hook leaves the whole dialog
alone, on a panel the order keeps the panel's stops in the order they have. No
widget carries the mark now.

The layout order is meant to be the screen's order, and the baseline test checks
that it is: ``screen_tab_order`` reads the shown controls by where they are, and
each walk is compared with it. What the layout reading does not cover:

- A control created after a dialog has its order takes Qt's place until the
  helper runs again, so a dialog that builds controls while open calls
  ``set_screen_tab_order`` after building them. The parameter dialog and the
  dialogs built on it do so after rebuilding their rows, and the dipolar tensor
  dialog after adding its result tables. A table's cell controls and a tab
  widget's pages need no call.
- Children no layout places are put by position among the laid-out ones, shown
  ones only; one shown later takes Qt's place. A focusable panel marked with
  ``keep_own_tab_order`` comes before its own controls.
- Top-level windows that are not dialogs, Qt's own dialogs (message boxes, file
  dialogs) and a plain ``QDialog`` built in place keep Qt's order.

Qt keeps Tab on one option of an exclusive group only once one of its options
has had focus, so until then the first Tab into the group stops on its first
option, chosen or not. Every exclusive group of radio buttons, on a page or in
a dialog, is passed to ``keep_tab_on_chosen_option`` once it is built: a
``QButtonGroup`` with its buttons added, or radio buttons that exclude each
other as siblings. It takes only options that keep click focus when unchosen
and refuses a Tab-only button, such as a tool button; the Magnetic Texture
dialog's light and dark preview switch keeps Qt's behaviour. Only the chosen option then has Tab focus, from the first
Tab on. The stop follows the choice, made by click, key or code, and comes back
to it when focus leaves an option that was focused without being chosen, as by
a right click; while the chosen option is disabled or hidden, the first option
that is neither takes the stop, so the group stays in reach; with nothing
chosen the stops are left as Qt has them. It watches only the group's own
options, for their choice, for losing focus and for being enabled, shown or
hidden: no other widget and nothing application-wide. A group's options are
removed together.

The main window uses creation order for pages built at startup.
``ProjectPages`` calls ``set_screen_tab_order`` with ``followed_by`` to place
each page built on first use and its tab contents before the job dashboard.
The dashboard's header strip repeats this step as its buttons come and go.

``tests/app/test_keyboard_baseline.py`` builds every ``QDialog`` subclass in
``mufinder.app`` and opens every workflow page and the job dashboard, walks
each with real Tab and Shift+Tab presses against rules 1 and 2, and presses
Enter and Escape in each dialog from every stop. Each walk takes every
exclusive group it reaches at exactly one option, the chosen one whenever it is
shown and enabled. It also checks where Tab goes
after a page in the main window: to the job dashboard, then the status bar,
then the navigator, and Shift+Tab the other way round. A new dialog class that
is not in its registry fails the test. A dialog marked with
``keep_own_tab_order`` is not checked against rule 2, and a marked panel is
read in its own order. Its ``KNOWN_EXCEPTIONS`` lists the places that keep a
deliberate difference, each with its reason, and fails once one meets
the baseline: Enter in the cluster submission dialog's editable queue box keeps
the typed name instead of pressing OK, Enter in the Magnetic Structure Builder
presses Use Structure only from a focused button, and the Geometry Progress
dialog's criteria table is display-only and not a Tab stop. The Energy Barriers
page is built after the job dashboard, when first opened, so Qt puts it last in
the window's Tab chain and Tab leaves it for the navigator first. So is each
analysis's tab on Muon Site Analysis, so Tab leaves its tab bar for the
dashboard and comes back to the analysis.

Cross-platform appearance
-------------------------

MuFinder renders identically on macOS, Windows and Linux rather than inheriting
each platform's native look:

- The Qt ``Fusion`` base style is forced on every platform
  (``mufinder.app.theme.apply_base_style``), giving the stylesheet one
  predictable, fully styleable baseline instead of leaking native controls
  through on unstyled widgets.
- With the application stylesheet active, moving a container to a new parent
  makes Qt restyle its children. The window assembles the page area and
  navigator splitter while the stack is empty. The site generation page
  (``MuonGenerationWidget``) follows the same principle inside the page.
  It creates the form, method pages, tables and viewer under their final
  parents before filling them.
- Typography ships with the application. The bundled families, **Fraunces**
  for the "field-journal" headings and **Inter** for body text, live in
  ``mufinder/assets/fonts`` and are registered at startup by
  ``mufinder.app.theme.ensure_fonts_loaded``, so the same fonts appear whatever
  is installed on the machine. System fonts (Helvetica Neue/Arial, Georgia)
  remain only as a fallback.
- Icons come from one outline family, Lucide, bundled as SVG files with its
  licence (``mufinder.app.icons``), never from the desktop theme or the
  platform's ``QStyle.standardIcon`` artwork. A ``QIconEngine`` renders the SVG
  when Qt asks for a pixmap, at the requested size and the device pixel ratio
  of the screen it is shown on, so an icon is never a resampled bitmap. The
  engine reads the palette at paint time: after ``apply_theme`` an existing
  icon paints in the new theme's colours the next time it is drawn, so widgets
  do not re-create their icons on a theme change. A disabled icon is drawn in
  ``text_disabled``. One icon per role is shared by every widget that shows it,
  and each SVG file is read once, on first use.
- Message boxes show the family's icons, not the desktop's: the base style
  (Fusion in a ``QProxyStyle``) answers ``standardIcon`` for information
  (``info``, in the ink), warning (``triangle-alert``, in ``warning``), error
  (``circle-x``, in ``danger``) and question (``circle-question-mark``, in the
  ink), and for a line edit's clear button (``x``). This covers every box, the
  static ``QMessageBox.warning`` and its siblings included, with no code at the
  call. A box asks its style again on a theme change, so an open box takes the
  new theme's colours.
- Standard dialog buttons (``OK``, ``Cancel``, ``Yes``, ``No`` and the rest, in
  every ``QDialogButtonBox`` and ``QMessageBox``) carry no icon, whatever the
  platform theme asks for. The app stylesheet sets
  ``dialogbuttonbox-buttons-have-icons: 0`` on ``QDialogButtonBox``, overriding
  the platform theme that would otherwise make Fusion add an icon to each button
  on a Linux desktop. Dialogs need no code of their own for this.
- A dialog's default button, the one Enter presses, is filled: with the accent
  in dark, and with the primary text colour in light, where a red accent would
  make a safe answer such as ``Don't cancel`` read as the dangerous one
  (``default_button_colours``). ``Close`` commits nothing, so it stays plain
  where it is the default. Only an answer in the dialog's
  ``QDialogButtonBox`` takes the fill. The base style is Fusion wrapped in a
  proxy whose ``polish`` makes a reset, help or destructive button in a button
  box not auto-default, and every push button outside the box too when the box
  holds an accept answer: ``Browse…``, ``Reset`` or ``Info`` never becomes the
  default while it has focus, so Enter presses the dialog's default from them,
  and the safe default of a destructive question stays the one filled. A dialog
  whose box holds only ``Close`` or ``Cancel``, or that has no box, keeps Qt's
  behaviour, since an action outside the box (``Calculate``) is its answer.
  ``set_message_box_details`` keeps a box's ``Show details…`` toggle from
  becoming the default, and ``ask_selection_scope`` does the same for both
  scope answers of a destructive action. Other dialogs need no code of their own.
- In a dialog, Enter presses the default button, the filled one, and Space
  presses the focused button, on every platform. A GNOME desktop's platform
  theme makes Return and Enter press a focused button whatever its
  auto-default, so the proxy style also gives every push button and tool button
  in a dialog a key filter (``_DialogEnterKeys``): Enter or Return on a focused
  button that is not the default presses the dialog's enabled default and is
  consumed. A
  dialog with no default button or no button box (the asset editors press the
  focused button on Enter themselves), Enter with a modifier other than the
  keypad's, and buttons outside dialogs are left as they are; a disabled default
  or a repeated key presses nothing.
- A page marks its one main action with ``mark_main_action``
  (``mufinder.app.theme``): an accent outline and heavier text. ``SelectionFeedback``
  marks a job page's ``Run all on cluster``, and Magnetic Fields and Site
  Generation mark ``Calculate all`` and ``Create relaxation jobs…``. A disabled
  main action or default button looks like any disabled button, a destructive
  button is never marked, and hover changes only a button's fill, so a hovered
  button does not look like the main action.
- Checkbox and radio-button indicators are drawn by the stylesheet with bundled
  tick and dot glyphs and tinted with the muon-red accent, instead of each
  operating system's native artwork and accent colour. Checkable rows in tree,
  table and list views get the same treatment, so table checkboxes match form
  checkboxes.
- Keyboard focus shows as a 2 px ring in the accent colour (red in light, amber
  in dark) on push buttons, tool buttons, combo boxes, line edits, text edits,
  spin boxes, sliders, scroll areas, tab bars (around the current tab), item views and
  checkbox and radio indicators, in ``mufinder.app.theme``. A 1 px surface-coloured
  keyline keeps the ring visible on an accent fill: along its inner edge everywhere,
  and along its outer edge too for a control in an item view, whose row may be
  selected. On a page's main action the ring runs a keyline's width inside the
  accent outline, so focus shows as a double line. The ring is painted by a small
  child widget of the focused control rather than by a stylesheet border: a
  focused control keeps its size and contents, the ring stays inside a row
  button's table row, and a feature-local stylesheet cannot remove it. It
  appears when focus moves during keyboard use: by Tab, Shift+Tab or a shortcut,
  and when focus then returns from a dialog or popup or a handler moves it. A
  mouse click that moves focus shows no ring, and a click on the ringed control
  removes it. Fusion's own focus tint is switched off where the ring replaces it
  and stays on the current cell or row of an item view, on tabs and on plain tool
  buttons. Controls that draw their own
  focus state, such as the project home chart and journal entry cards, do not get
  the ring.
- Every scroll area comes from one of two helpers in ``mufinder.app.theme``.
  ``controls_scroll_area`` holds content the keyboard reaches through its controls:
  it is not a Tab stop, though a click still takes focus so a line edit commits. Its
  content scrolls as a control takes focus. ``reading_scroll_area`` holds content the
  keyboard cannot reach that way, because it is read-only or the controls in it sit
  above what they leave out of view: the Journal, the Convergence Testing overview, the
  quantum analysis help and a read-only Parameter Dialog. While its content overflows
  it is a Tab stop, so the arrow and page keys can scroll, and shows the ring; when the
  content fits it is neither, following resizes and content changes. The Journal is
  always a stop. It keeps a fixed gutter around its viewport so that the ring covers no
  content. Whenever focus moves during keyboard
  use, every scroll area around the focused widget scrolls to show it; a click scrolls
  nothing.
- The project home (``mufinder.app.project_home``) only lays out what
  ``project_summary``, ``muon_sites_summary`` (``all_pinned_muon_sites``),
  ``project_survey`` and ``journal`` (``recent_entries``) return. Its summary
  is recomputed only while the page is visible, and opening another project
  resets every section. Its cell survey (``mufinder.app.cell_survey_widget``)
  embeds an ``AtomicStructureViewer`` with ``set_compact_chrome(True)``, which
  hides the viewer's status line. The survey creates the
  viewer only for a project with a host, from a single-shot timer its card's
  first paint starts, so the page is on screen before the render window is made.
  While PyVista is still being imported the card says ``Loading 3D view…``, and
  the viewer is created when the import ends. Each
  ``project_survey`` marker is one point overlay, converted with
  ``lattice_frac_to_cart``, and the highlighted marker gets a second, larger
  translucent overlay in ``STRUCTURE_OVERLAY_COLOURS.highlight``. The viewer
  sits in a ``cellSurveyViewerFrame`` inset of the page colour, which its
  controls and 3D area paint, inside a view area with no layout, so the
  viewer's height-for-width never resizes the card. A refresh with the same host geometry,
  viewer properties (spins, atom colours and periodicity, compared by
  ``ViewerStructureCheck``) and layer leaves the viewer and its camera alone,
  changed properties alone are redrawn with the camera kept, and a viewer that cannot be created or first
  shown leaves a one-line notice in the card.
- Embedded plots keep their labels inside the plot area at every window size
  (see Plot canvas policy). The plots that share a window with other content,
  namely the relaxation clustering and displacement plots and the pinned
  convergence plots, have
  a pop-out button in their top-right corner. Their original spot shows a
  ``Show here`` button while the plot is out, and the plot returns when its
  window is closed, when Escape is pressed in it, or when the dialog closes.
- On Linux Wayland sessions the entry point (``mufinder.main``) forces the Qt
  ``xcb`` platform before the ``QApplication`` is created. The 3D viewers embed
  VTK render windows that draw through X11/GLX; under a native Qt Wayland
  window the widget has no X11 window id and VTK aborts the process with a
  fatal ``BadWindow`` X error. Routing Qt through XWayland gives VTK real X11
  windows. The override applies only on Linux, is skipped when the user has
  set ``QT_QPA_PLATFORM``, and requires an XWayland ``DISPLAY``.
