Compatibility and Deprecation Policy
====================================

MuFinder keeps a small number of compatibility aliases and persisted-field
shims so older projects, tests, and user workflows continue to load while the
workflow model evolves. New aliases should be added only when they protect a
saved-project migration path or a documented public import path.

Regression-test lifecycle
-------------------------

Compatibility shims follow a strict test lifecycle so legacy coverage stays
compact and retires with the code it guards:

- **Active read-side shims** (payload migrations, legacy field mappings, and
  read-only aliases retained for opening older saved projects) are tested in
  one table-driven codec test at the ``persistence`` or ``from_json`` boundary
  rather than through widget or ``MainWindow`` tests. Delete the corresponding
  cases in the same pull request that retires the shim.
- **Removed or ignored entries** — ledger entries marked *"Removed; no
  compatibility shim needed"* or *"Retired fields, ignored"* (fields silently
  dropped on load with no active translation) — carry zero dedicated regression
  tests.

Compatibility ledger
--------------------

.. list-table::
   :header-rows: 1
   :widths: 24 20 36 20

   * - Name
     - Location
     - Purpose
     - Expiry policy
   * - Relaxation ``Result.output_files``
     - ``mufinder.services.job_paths`` and
       ``mufinder.services.relaxation_import_removal``
     - On POSIX, compare a Windows project-relative output with a native
       claim only when both match the same safe relaxation folder and seed.
       Import removal accepts Windows seed-relative evidence only for a
       verified file written under that seed. Neither check rewrites results.
     - Retain while projects with native separators are supported.
   * - Calculation ``output_directory``
     - ``mufinder.services.job_paths`` and configuration provenance
     - Project-relative paths use ``/``. On POSIX, a leading ``./`` on a
       path containing backslashes marks literal backslashes. Windows
       refuses this spelling. Unmarked relative backslashes on POSIX
       require a single existing safe interpretation. Foreign drives,
       shares, rooted relative paths and parent traversal cannot supply a
       project-relative directory. Native external absolute paths stay native.
     - Retain while projects with native separators are supported. Reading
       and saving alone leave the recorded spelling unchanged.
   * - ``ui/project_navigator_shown``, ``ui/job_dashboard_collapsed`` and
       ``ui/main_window_state``
     - Application settings (``QSettings``)
     - Ignored. Every project starts with the navigator and dashboard strip
       visible. Navigator width and window geometry have independent keys.
     - Retired. Leave stored values untouched.
   * - ``site_kinds_by_charge`` and ``transition_state`` on
       ``MuonSite.properties``, ``StoppingSite.origin_kind == "transition_state"``,
       and ``ui_state["muon_sites_dialog"]["kind"]``
     - ``entities/sites/<id>.json``; ``entities/stopping_sites/<id>.json``;
       project ``ui_state``; ``mufinder.domain.models``;
       ``mufinder.services.stopping_sites``; ``mufinder.services.source_candidates``
     - Additive schema-11 metadata storing per-charge site classification
       (``"stopping_site"`` or ``"transition_state"``) and transition-state
       provenance (``origin``, ``seed_structure_id``, ``seed_site_fractional``,
       ``supercell_matrix``, and optional per-charge ``by_charge`` overrides)
       on ``MuonSite.properties``. Unrelaxed transition states pre-stamp
       ``source_key_charge_state`` so their canonical source key stays stable
       before and after relaxation. Nudging a relaxed transition state off a
       ridge in place unbinds its muon-relaxation row's ``site_id`` for that
       charge state and records ``superseded_site_id`` so historical jobs remain
       intact and excluded from equilibrium clustering.
       ``reconcile_stopping_sites`` reconciles transition-state records under
       ``origin_kind="transition_state"`` with ``pinned=False``.
       ``ui_state["muon_sites_dialog"]["kind"]`` persists non-default Site
       catalogue kind filters (``"stopping_sites"`` or ``"transition_states"``)
       and defaults to ``"all"`` when omitted. Projects saved without these keys
       decode every site as a stopping site and every filter as ``"all"``.
     - Current schema-11 optional fields, not deprecated.
   * - ``phonon_source_fingerprints_by_label`` and additive quantum-phonon
       result keys (``phonon_scope``, ``source_relaxation_run_id``,
       ``source_geometry_fingerprint``, ``source_unrelaxed_transition_state``,
       ``unconstrained_muon_force_eV_per_A``)
     - Quantum Corrections ``CalculationDefinition.parameters``;
       ``castep_quantum_phonon`` ``Result.data``;
       ``mufinder.services.source_candidates``;
       ``mufinder.services.quantum_results``; ``mufinder.services.zpe_ranking``
     - Additive schema-11 keys binding quantum-phonon ZPEs and Hessian saddle
       verdicts strictly to the geometry revision and phonon scope
       (``"full_cell"`` or ``"muon_only"``) they ran on. ``phonon_scope``
       defaults to ``"full_cell"`` when absent; ``w1_from_result_data`` returns
       ``None`` for ``"muon_only"`` payloads; ``phonon_zpe_source_state``
       rejects unrelaxed pre-screen results and mismatched geometry fingerprints
       once a transition state is relaxed or nudged.
     - Current schema-11 optional fields, not deprecated.
   * - Per-path Energy Barriers saddle-link and reclassification keys
       (``saddle_site_id``, ``saddle_source_key``, ``saddle_stale_reason``,
       ``stale_reason``)
     - ``ui_state["energy_barriers_form"]`` (``generated_sources`` and
       ``row_settings``); Energy Barriers ``CalculationDefinition``
       ``configuration``; ``mufinder.services.stopping_sites``
     - Additive schema-11 fields recording a diffusion path's linked
       transition-state site and flagging unsubmitted rows when an endpoint or
       linked saddle is reclassified between stopping-site and transition-state
       pools, while leaving completed NEB results untouched. Adding the hops
       of a pair again also sets ``stale_reason`` on a stored hop that is not a
       hop under the spin-aware hop symmetry (its start or end is no longer an
       image of the relaxed site) and that keeps an NEB job, saved settings or
       a linked saddle; the reason starts ``Not listed by Add hops:`` and says
       which end, and NEB submission is refused for the row. Every stored copy
       is judged against the relaxed structures it was stored with, even when
       no hop is listed, including copies held only in NEB or
       transition-state-search set definitions; a saved ``Not regenerated:``
       reason is replaced or cleared the same way. An invalid stored hop with
       none of a job, settings or saddle is removed from every copy. A stored hop that
       is still a hop but is not listed (longer than the maximum length, or
       equivalent to another row's hop) is left unflagged, and a later Add
       hops that finds a flagged hop valid clears its flag. A reason already
       set by a reclassification is not replaced. Loading a project never sets
       or clears it, and stored hops are not re-keyed on load. Omitting these
       keys reads as no linked saddle and no stale flag.
     - Current schema-11 optional fields, not deprecated.
   * - Energy Barriers hop positions (``path_start_fractional``,
       ``path_end_fractional``, ``path_length_ang``) in the initial endpoint
       cell's frame
     - ``ui_state["energy_barriers_form"]["generated_sources"]``; Energy Barriers
       ``CalculationDefinition`` ``configuration``;
       ``mufinder.science.energy_barriers`` (``cell_host_drift``);
       ``mufinder.services.source_candidates``
     - A stored hop's ends are fractional positions in its initial endpoint
       cell's frame: the pristine host moved by that cell's rigid host drift,
       the geometric median of its host ions' displacements from their pristine
       sites.
       Whether a stored hop is still a hop is judged with each relaxed cell's
       drift taken out; no other frame is accepted and stored positions are
       never converted. Loading and saving a project leaves every stored hop as
       saved, and nothing is re-keyed on load. Add hops judges every stored hop
       of the pair: one whose start or end is not an image of its relaxed site in
       this frame is removed when it has no NEB job, saved settings or linked
       saddle (its key is not reused, so the listed hop takes a new path number)
       and is flagged ``Not listed by Add hops:`` and blocked from NEB submission
       when it has one.
     - Current behaviour, not deprecated; no shim.
   * - ``PolarisationWidget`` (``mufinder.app.polarisation_widget``),
       standalone ``"polarisation"`` navigator stage, and
       ``ui_state["polarisation_form"]``
     - ``mufinder.app``; ``mufinder.domain.routes``
       (``MAGNETIC_FIELDS_POLARISATION_ROUTE``, ``LEGACY_POLARISATION_ROUTE``);
       ``mufinder.app.polarisation_controller``
       (``register_magnetic_fields_routes``); ``mufinder.persistence.migrations``
       (``RETIRED_UI_STATE_KEYS``); ``mufinder.services.project_summary``;
       ``mufinder.services.journal``
     - Retired. Polarisation simulations live on the ``Polarisation`` tab inside
       ``MagneticFieldWidget`` (``PolarisationTabWidget`` +
       ``PolarisationController`` + ``PolarisationConfigureDialog`` +
       ``PolarisationResultsDialog``) rather than in a standalone navigator
       stage. New ``polarisation_simulated`` journal entries route to
       ``"magnetic_fields:polarisation"``; legacy ``"polarisation"`` routes open
       Magnetic Fields on its ``Polarisation`` tab and highlight
       ``"magnetic_fields"`` in the Project Navigator. ``"polarisation_form"``
       is listed in ``RETIRED_UI_STATE_KEYS`` so ``drop_retired_ui_state_keys``
       strips it on load (after the schema 10 → 11 source-owner remap) and
       production code never writes it. Stored ``muon_polarisation`` ``Result``
       records remain unchanged and load directly into the ``Polarisation`` tab.
     - Keep the legacy ``"polarisation"`` route alias and
       ``RETIRED_UI_STATE_KEYS`` stripping while older projects with legacy
       journal entries or ``polarisation_form`` UI state may be opened.
   * - Retired numerical ``PolarisationSettings`` keys: ``time_points``,
       ``sphere_points``, ``dynamics_method``, ``subtract_baseline``,
       ``apodisation_sigma_us``, ``apodisation_lambda_us``, and
       ``padding_factor``; removed grid helpers ``PolarisationSettings.times_us``,
       ``PolarisationSettings.nyquist_MHz``, and ``MAX_SPHERE_POINTS``;
       optional ``host_structure_id`` on ``muon_polarisation`` ``Result.data``
     - ``mufinder.science.polarisation_simulation``
       (``PolarisationSettings.from_json`` / ``from_json_with_warnings``,
       ``PolarisationSimulation.from_json``,
       ``RETIRED_NUMERICAL_SETTINGS_KEYS``);
       ``mufinder.services.polarisation_simulations``
       (``store_polarisation_simulation``, ``polarisation_simulations``,
       ``polarisation_simulation_summaries``, ``polarisation_export_table``);
       ``muon_polarisation`` ``Result`` records and retired
       ``ui_state["polarisation_form"]``
     - New simulations choose ``time_points`` (via ``automatic_time_points``)
       and powder ``sphere_points`` (adaptively over
       ``300 → 600 → 1200 → 2400 → 4800``) automatically, run exact dynamics
       (``dynamics_method="exact"``), and compute baseline-subtracted spectra
       with ``padding_factor=4`` and no apodisation, recording all resolved
       numerical parameters in ``PolarisationResult.parameters``.
       ``PolarisationSettings`` no longer carries these seven fields or the
       grid helpers ``times_us`` (replaced by ``simulation.static.times_us``),
       ``nyquist_MHz`` (replaced by ``automatic_time_points`` and
       ``0.5 * (simulation.time_points - 1) / settings.end_time_us``), or
       ``MAX_SPHERE_POINTS`` (replaced by ``ADAPTIVE_SPHERE_POINTS_STEPS``).
       ``PolarisationSettings.from_json_with_warnings`` ignores the seven
       retired keys cleanly without errors or warnings when loading older
       projects or form states.
       ``PolarisationSimulation.from_json`` prefers resolved parameters in
       ``static.parameters`` and falls back to legacy ``payload["settings"]``
       (defaulting omitted ``padding_factor`` to ``1`` and validating
       ``1 <= padding_factor <= MAX_PADDING_FACTOR`` before computing spectra)
       so historical stored simulations with custom apodisation, baseline
       subtraction, zero-padding, time-grid count, sphere points, or dynamics
       method reload and reconstruct their stored spectra identically. New
       ``muon_polarisation`` ``Result.data`` records also carry an additive
       optional ``host_structure_id`` string (keeping schema version 11);
       listings filter to the active host using ``data["host_structure_id"]``
       first, inferring from referenced ``MagneticFieldRow`` records next only
       when every source maps to a row on one host, and keeping unscoped or
       partially identifiable legacy records visible across hosts.
     - Read-side replay and additive optional metadata. Keep while stored
       projects written before automatic numerics or host-scoped simulations
       may be opened.
   * - Legacy ``PolarisationSettings`` keys: ``polarisation_direction``,
       ``detector_direction``, ``crystal_along_z_uvw``, ``crystal_along_x_uvw``,
       ``added_applied_field_T``, ``sigma_from_nuclear_widths``, missing
       ``dynamics_model``, ``polycrystalline`` and ``include_nuclear_fields``
       defaults
     - ``mufinder.science.polarisation_simulation``
       (``PolarisationSettings.from_json`` /
       ``from_json_with_warnings``);
       ``mufinder.services.polarisation_simulations``;
       ``mufinder.services.journal.findings`` (``_polarisation_simulated_entry``);
       ``muon_polarisation`` ``Result`` records and ``polarisation_simulated``
       provenance records
     - ``PolarisationSettings`` describes the experiment in the laboratory
       frame with scalar ``applied_field_mT`` along lab ``+z``,
       ``polycrystalline`` defaulting to ``True``, ``crystal_along_beam_uvw``
       and ``crystal_along_spin_uvw`` (used in TF single crystal),
       ``include_nuclear_fields`` defaulting to ``True``, and one mutually
       exclusive ``dynamics_model`` (``"none"``, ``"phenomenological"``, or
       ``"strong_collision"``). ``from_json_with_warnings`` accepts optional
       ``lattice_vectors`` (resolved from the simulation's source host via
       ``source_host_lattice_vectors`` in
       ``services.polarisation_simulations``,
       falling back to ``None`` when sources span multiple hosts or a
       multi-host source's host cannot be identified) and optional
       ``fallback_applied_field_T`` (from ``data["result"]["applied_field_T"]``
       on legacy LF/TF records whose settings omit ``applied_field_mT`` and
       carry no non-zero ``added_applied_field_T``). It maps legacy keys on
       load: ``crystal_along_z_uvw`` → ``crystal_along_beam_uvw``,
       ``crystal_along_x_uvw`` → ``crystal_along_spin_uvw``, non-default ZF
       ``polarisation_direction`` → ``crystal_along_beam_uvw`` (solved in
       fractional ``[uvw]`` using ``lattice_vectors`` when supplied, or with a
       cubic-cell fallback and load warning when unavailable),
       ``added_applied_field_T`` or ``fallback_applied_field_T`` →
       ``applied_field_mT = |B| × 10³`` (clearing unused
       ``added_applied_field_T`` with a load warning in ZF; warning in
       single-crystal LF/TF whenever ``lattice_vectors`` is unavailable or the
       stored crystal-Cartesian vector does not align with the actual beam axis
       ``[uvw] @ lattice``), and ``sigma_from_nuclear_widths`` →
       ``include_nuclear_fields`` (clearing the stale ignored ``sigma_per_us``
       on legacy payloads without ``dynamics_model``). A non-default ZF
       ``detector_direction`` not parallel to the spin records a load warning.
       Missing ``dynamics_model`` checks legacy eligibility (including legacy
       ZF detector parallelism) so inactive collision rates stay cleared with a
       load warning; active ``collision_rate_per_us > 0`` infers
       ``"strong_collision"`` (clearing legacy ``sigma_per_us`` /
       ``lambda_z_per_us`` with a load warning when both were set), and
       otherwise infers ``"phenomenological"`` or ``"none"``. Stored records
       always wrote ``polycrystalline`` and ``include_nuclear_fields``
       explicitly; partial payloads omitting ``polycrystalline`` take
       ``False`` when any legacy-only key is present and the current default
       (``True``) otherwise, and partial payloads omitting both
       ``include_nuclear_fields`` and ``sigma_from_nuclear_widths`` likewise
       take ``False`` when any legacy-only key is present and the current
       default (``True``) otherwise. Journal entries format both current and
       legacy stored keys.
     - Read-side compatibility mapping. Keep while projects saved with legacy
       ``PolarisationSettings`` or ``polarisation_simulated`` provenance
       records may be opened.
   * - Legacy ``applied`` / ``applied_T`` on stored field results,
       ``crystal_rotation_from_directions``, and optional direction arguments
       on ``dynamics_supported``
     - ``mufinder.science.polarisation`` (``stored_applied_field_T``,
       ``stored_applied_magnitudes_T``, ``strip_applied_field``);
       ``mufinder.science.polarisation_simulation``
       (``resolve_applied_field_T``, ``summarize_stored_applied_magnitudes_T``,
       ``crystal_rotation_from_directions``, ``dynamics_supported``);
       ``mufinder.services.polarisation_simulations``
       (``sources_applied_field_summary``)
     - Magnetic Fields calculates internal fields only, while older stored
       field results may carry a non-zero ``applied`` / ``applied_T`` vector.
       ``simulate_polarisation`` strips any stored applied field to recover
       the internal field, inspects every result and grouped member magnitude,
       adopts a uniform legacy ``|applied_T|`` along the beam in LF/TF when
       ``applied_field_mT == 0`` (recording the resolved ``applied_field_mT``
       on the saved ``PolarisationSimulationRecord``), and applies explicit
       ``applied_field_mT`` without double-counting.
       ``crystal_rotation_from_directions`` delegates to
       ``crystal_rotation_from_beam``. ``dynamics_supported`` keeps optional
       ``polarisation_direction`` and ``detector_direction`` trailing arguments
       (defaulting to ``None``) so callers passing either two or four arguments
       stay compatible.
     - Keep field-result readers while pre-internal-only field results may be
       loaded; keep ``crystal_rotation_from_directions`` and the optional
       trailing arguments on ``dynamics_supported`` for public API
       compatibility.
   * - ``DemagnetizingFieldAdvancedDialog``, ``ADVANCED_DEMAG_SHAPE_OPTIONS``
       and ``ADVANCED_DEMAG_SHAPES``
     - ``mufinder.app.demagnetizing_dialogs``
     - Removed. Demagnetizing sample editing lives in ``SampleEditorDialog``
       (``mufinder.app.sample_editor_dialog``), while
       ``mufinder.app.demagnetizing_dialogs`` keeps
       ``create_sample_preview_canvas``, ``demag_sample_summary``,
       ``DEMAG_ORIENTATION_OPTIONS``, ``DEMAG_VOXEL_GRID_OPTION`` and
       ``DEMAG_SAVED_ROTATION_OPTION``.
     - Removed; no compatibility shim needed.
   * - ``magnetic_field_form``, ``magnetic_field_workspaces``,
       ``show_every_relaxed_site_magnetic_fields`` in ``ui_state``
     - ``mufinder.persistence.migrations`` (``RETIRED_UI_STATE_KEYS``,
       ``DEFERRED_MAGNETIC_FIELD_UI_STATE_KEYS``);
       ``mufinder.services.project_service``;
       ``mufinder.services.magnetic_field_results``;
       ``mufinder.services.polarisation_simulations``
     - Retired. Magnetic Fields state lives in durable
       ``SavedMagneticStructure``, ``SavedSample`` and ``MagneticFieldRow``
       entities (schema 11). Schema 10 → 11 migration and post-load finalization
       read ``magnetic_field_form`` and ``magnetic_field_workspaces`` before
       ``drop_retired_ui_state_keys`` removes all three keys from ``ui_state``.
       Read-only fallbacks in ``magnetic_field_results`` and
       ``polarisation_simulations`` keep unmigrated or legacy-owner results
       readable. ``ALLOWED_UI_STATE_KEYS`` in ``tests/test_agent_harness.py``
       pins the remaining live ``ui_state`` keys.
     - Keep the Schema 10 → 11 migration readers while pre-schema-11 projects
       may be loaded; production code never writes these keys.
   * - ``magnetic_field_workspace_route`` /
       ``magnetic_field_workspace_id_from_route``
     - ``mufinder.domain.routes``; ``mufinder.app.project_navigator``;
       ``mufinder.services.journal``
     - Removed. Magnetic Fields no longer creates child workspace entries in the
       Project Navigator; all calculations live as rows on the unified
       ``magnetic_fields`` page. Historical ``field_calculated`` journal entries
       route to ``magnetic_fields``.
     - Removed; no compatibility shim needed.
   * - ``MagneticStructureBuilderDialog``
     - ``mufinder.app.magnetic_structure_builder``
     - Removed. Magnetic structures are created, edited, previewed and saved
       through ``MagneticStructureManagerDialog``
       (``mufinder.app.magnetic_structure_manager_dialog``), which embeds
       ``MagneticStructureBuilderPanel`` (``mufinder.app.magnetic_structure_builder``).
       The underlying science helpers (``magnetic_builder_checklist``,
       ``move_magnetic_components``) remain in
       ``mufinder.science.magnetic_structure``.
     - Removed; no compatibility shim needed.
   * - ``MuonSiteSelectionDialog`` / ``mufinder.app.magnetic_site_dialog`` and
       ``magnetic_fields_stylesheet``
     - ``mufinder.app``; ``mufinder.app.theme``
     - Removed. Candidate muon sites are added to Magnetic Fields through the
       shared Site catalogue (``mufinder.app.muon_sites_dialog.choose_sites``)
       and manual coordinates through ``ManualMuonSiteDialog``; the unified
       ``MagneticFieldWidget`` uses the shared ``theme.py`` scales and
       application stylesheet without a page-specific stylesheet.
     - Removed; no compatibility shim needed.
   * - ``uep_analysis_tabs_stylesheet``,
       ``uep_isosurface_layer_button_stylesheet``,
       ``uep_slice_plane_dialog_stylesheet`` and the
       ``emphasised_radio_buttons`` argument of ``feature_dialog_stylesheet``
     - ``mufinder.app.theme``
     - The UEP window uses ``style_tab_widget``, ``style_icon_button``,
       ``style_option_card`` and the application stylesheet, which also
       draws the radio buttons on option cards.
     - Removed; no compatibility shim needed.
   * - ``preserved_site_annotations`` on ``RelaxationAnalysisWorkspace``
     - ``entities/analysis_workspaces/<id>.json``; ``mufinder.domain.models``;
       ``mufinder.persistence.project_codec``;
       ``mufinder.services.analysis_workspaces``;
       ``mufinder.services.stopping_sites``
     - Optional additive list of plain dicts (defaulting to ``[]``) storing
       custom-annotated cluster records (``site_id``, ``name``,
       ``name_is_custom``, ``notes``, ``representative_job_id``,
       ``member_job_ids``, ``fractional_position``) remembered while a
       workspace's grouping is cleared so re-applying clustering restores
       custom site names, notes and ids. Older schema-11 workspaces saved
       without the key decode cleanly as ``[]`` and malformed entries are
       skipped.
     - Current schema-11 optional field, not deprecated.
   * - ``dipolar_tensor_selector`` / ``nuclear_relaxation_options`` on
       ``MagneticFieldRow``
     - ``entities/magnetic_field_rows/<id>.json``; ``mufinder.domain.models``;
       ``mufinder.persistence.project_codec``; ``mufinder.persistence.migrations``
     - Optional additive mappings (defaulting to ``{}``) storing each row's
       secondary Dipolar Tensor atom selector and Nuclear Relaxation options.
       Migrated from legacy ``magnetic_field_form`` and
       ``magnetic_field_workspaces`` when present; schema-11 rows saved without
       them decode cleanly with empty defaults.
     - Current schema-11 optional fields, not deprecated.
   * - ``Photo`` records
     - ``entities/photos/<id>.json``, with a thumbnail and the points of its isosurfaces
       (``surface-<digest>.npz``) in ``photos/<id>/``;
       ``mufinder.domain.photos``; ``mufinder.persistence.photo_codec``
     - Optional additive records at schema 11: a project without them opens with an
       empty Photo album. ``figure`` is read when its photo opens. A part it lacks takes
       its default and one it does not know is ignored, so parts can be added. A
       thumbnail that is missing shows as a blank page; without the file of an isosurface
       the photo does not open, and says why. A version without the album
       ignores the records and leaves them in place. ``figure.edits.lighting`` replaces
       ``figure.edits.glossy``: a figure without ``lighting`` is ``Glossy`` where
       ``glossy`` is true and ``Matt`` otherwise. ``figure.first_camera`` is written
       as a copy of ``figure.camera`` and never read: Photo mode's ``Reset view``
       looks from the default side, but versions that return to ``first_camera``
       call a figure without it damaged.
     - Current, not deprecated, apart from ``figure.first_camera``, which can stop being
       written once those versions need not open new photos.
   * - ``"spin_polarized": null`` in row parameter mappings
     - ``parameter_values`` in workflow row configurations (Muon Relaxations,
       Quantum Corrections, Energy Barriers); ``mufinder.app.adapter_common``,
       ``mufinder.app.workflow_row_widget``,
       ``mufinder.app.workflow_controllers``
     - Records an explicit user choice of ``Unspecified`` when overriding a
       non-``None`` workflow or inherited spin default (such as Muonium
       relaxation, a source relaxation's ``.param``, or a spin-bearing NEB
       reactant), so rendering omits ``SPIN_POLARIZED`` instead of re-applying
       the underlying default. Rows without an underlying spin default omit the
       key instead. Legacy rows saved with ``false`` or ``true`` continue to
       round-trip unchanged.
     - Current project data, not deprecated.
   * - ``.migration-save.json`` recovery journal
     - Project root; ``mufinder.persistence.migration_save``
     - A pending schema-advancing save's redo plan. Format 1 stores
       ``journal_version``, the target ``manifest``, changed ``entities``
       keyed by type and UUID, per-type ``keep_ids`` for pruning, and
       ``state`` (a replacement UI-state dict, or ``null`` to leave it alone).
       Recovery validates the plan and project identity, replays the target
       payloads without migration, writes the manifest last, then removes
       the journal. Ordinary entity formats and schema versions are unchanged.
     - Current recovery data. Keep readers for format 1 until pending journals
       can be upgraded safely. Do not open a project with a pending journal
       in a build without journal recovery, or remove the journal by hand.
   * - ``accounting_command_path`` absent from cluster settings
     - ``mufinder.cluster_setup``
     - Redwood profiles without the key use
       ``/usr/local/shared/slurm/bin/sacct``. Other profiles default to command
       discovery; explicit empty or custom paths are preserved.
     - Settings read default. Keep while profiles without the key may be loaded.
   * - ``node_groups`` absent from cluster settings
     - ``mufinder.cluster_setup``
     - SCARF and Redwood profiles on their preset's host without the key take
       the preset's node groups, with memory (SCARF: 388 nodes of 64 processes
       and 257 GB, 66 of 384 and 1536 GB; Redwood: 1 node of 32 and 155 GB,
       18 of 32 and 190 GB, 28 of 64 and 510 GB). Other profiles, and a preset
       profile pointed at another host, have none; a saved list, empty or not,
       is kept as saved.
     - Settings read default. Keep while profiles without the key may be loaded.
   * - ``memory_gb`` absent from a ``node_groups`` entry
     - ``mufinder.cluster_setup``
     - A node group saved without the key, or with a value that is not a
       finite positive number, has
       no memory figure (``ClusterNodeGroup.memory_gb`` is ``None``) and limits
       nothing by memory. Such an entry is saved again without the key. Node
       groups are read for SLURM profiles as well as ``addqueue`` ones.
     - Settings read default. Keep while profiles without the key may be loaded.
   * - ``template_script_text`` absent from cluster settings and from a
       ``queues`` entry
     - ``mufinder.cluster_setup``
     - A profile or queue saved without the key has no template text and uses
       its ``template_script_path`` (a ``$name`` file or a built-in) as
       before. Text is stored with ``\n`` line ends; blank text is stored as
       ``""`` and is no template text, and a queue entry leaves the key out.
     - Settings read default. Keep while profiles without the key may be loaded.
   * - ``processes_per_node`` absent from the last cluster submission
     - ``mufinder.app.main_window`` (project ``ui_state``)
     - A last-used submission saved without the key, or with an unreadable
       value, restores as ``None`` (the scheduler places the processes).
     - Settings read default. Keep while projects without the key may be loaded.
   * - ``num_atoms`` absent from a convergence ``plot_data``
     - ``mufinder.app.convergence_plot`` (``ConvergencePlotData.from_mapping``;
       examiner state and overview snapshots in project ``ui_state``)
     - A plot saved without the atom count, or with one that is not a positive
       whole number, draws its energy panel as the cell's energy relative to the
       finest point, in meV, labelled ``ΔE of the cell (meV)``, with no threshold
       band. The examiner fills the count
       in when it restores its own plot; an overview snapshot gains it when a
       default is adopted again.
     - Read default. Keep while projects without the key may be loaded.
   * - ``replace_existing`` in a convergence sweep's generator ``range``
     - ``mufinder.app.sweep_convergence_widget`` (``_restore_range_state``;
       ``ui_state["convergence_form"]`` and
       ``ui_state["kpoint_convergence_form"]``)
     - The generator dialogs have no option to replace the list, so a saved
       flag, ticked or not, is ignored when the form state is restored and is
       not written again; the generator only adds values not listed yet. The
       dialog's other values (``start``, ``stop``, ``step``; ``spacing``) load
       as before.
     - Read and dropped; nothing to migrate. Keep the reader ignoring unknown
       ``range`` keys while projects saved with the flag may be loaded.
   * - A sweep row's cutoff saved with more than twelve significant figures
     - ``mufinder.app.sweep_convergence_widget`` (``_restore_rows``) and
       ``mufinder.app.convergence_widget`` (legacy ``overrides``), through
       ``SweepKeyCodec.coerce_shown``; ``cutoff_energies``,
       ``cutoff_parameter_rows[].cutoff`` and legacy ``overrides[].cutoffs`` in
       ``ui_state["convergence_form"]`` and its ``sweep_forms``
     - A row's cutoff is shown, keyed and saved to twelve significant figures,
       the figures its CASTEP input and job name write. A row saved with more
       (such as ``360.00000000000006``) reads as the cutoff its row shows
       (``360``), so it reopens with its parameters; of two saved rows alike to
       those figures, the later one's parameters are kept, as for a cutoff
       saved twice. A cutoff saved with up to twelve figures reads unchanged.
       Job definitions, their ``sweep_values`` and ``job_ids_by_cutoff`` keys
       are read as saved.
     - Read normalisation; the saved value is rewritten only when the form is
       next saved. Keep while projects saved with such a cutoff may be
       loaded.
   * - ``convergence_sweeps``
     - Project ``ui_state``; ``mufinder.services.convergence_sweeps``
       (``settle_convergence_sweeps``, run by ``ProjectService.load_project``;
       ``add_convergence_sweep`` and ``delete_convergence_sweep``, called by the
       sweep pages)
     - ``{"convergence_cutoff": [definition id, ...], "convergence_kpoint":
       [...]}``: each convergence stage's sweeps, in tab order. The sweep pages
       add a sweep when they register one (a Run, ``New sweep…``) and drop one
       ``Remove sweep`` deletes; an emptied sweep stays listed. A stage whose
       list is empty while it has a sweep on show lists that sweep. A project saved
       without it, or with a list that no longer names the sweep on show (an
       older build's Run registered a new definition), has it derived when it
       loads; ids that name no definition of the stage are dropped. A stage
       with no definition lists no sweep: when the other stage has definitions
       its entry is dropped, and a project with no convergence definition at
       all keeps its ``ui_state`` exactly as it was, a stale list included. An
       older build ignores the key and saves it as it is. No schema version:
       the list is derived from the jobs and their states, which the payload
       migrations cannot read. A failure of the step is logged and never stops
       a project opening; nothing it would have changed is changed.
     - Current project data, not deprecated. Re-derived whenever it is stale.
   * - ``active_convergence_cutoff_definition_id`` /
       ``active_convergence_kpoint_definition_id``
     - Project ``ui_state``
     - Name the sweep on show, the first of a derived list, and the tab the page
       shows; choosing a tab writes it, so the tab on show is remembered with
       the project. Their meaning is unchanged: a key naming no definition of
       its stage falls back to the newest, so an older build shows the same
       sweep.
     - Current project data, not deprecated.
   * - Convergence sweep definitions updated in place
     - ``configuration`` of the cutoff and k-point convergence definitions
     - A Run writes the sweep on show's configuration in place and keeps its
       ``job_ids_by_cutoff`` / ``job_ids_by_grid``; earlier builds registered a
       new definition for every changed Run. A running or completed row's
       parameters are written as an ordinary override group with the values its
       job ran with, so the stored configuration says what each job ran with.
       ``name_prefix`` is the sweep's name, shown on its tab and changed only by
       ``Rename…`` while no row has a job. ``New sweep…`` stores a sweep at once
       with no ``sweep_values``; a cutoff sweep whose last row is removed is
       kept with none, as a k-point sweep always was. An older build reads the
       definition as any other and shows the same rows; it shows an empty sweep
       as an empty table.
     - Current project data, not deprecated.
   * - Row definitions rewritten when a row is renamed
     - ``configuration["rows"][].label``, ``job_ids_by_label`` and (Muon)
       ``job_seed_names_by_label`` keys of the Pristine Relaxation, Muon
       Relaxations and UEP definitions;
       ``LabelledRowController.rename_row``
     - A data change, not a renamed field. Renaming a row moves its jobs to the
       new label: in every definition of the page that binds the old key to a
       job (every source structure's on UEP; on Muon the charge-qualified key,
       or a bare legacy key whose job fits the tab, and a bare legacy key naming
       the same job goes too) the binding and seed name are stored under the
       new key and the configuration row takes the new label; a row the
       definition still listed under the new label, with no job, is dropped.
       Of two rows a saved form gives one label, a definition's binding moves
       only when the renamed row alone has the settings its row ran with.
       Written in memory when the edit is accepted and to disk by the next
       save, with the page's form. The jobs' labels and folders are not
       changed. Projects saved before this keep a renamed row's binding under
       its old label, and nothing rewrites it on loading, since nothing records
       which row was renamed: that label stays held (refused to a new or
       renamed row). An older build reads the rewritten definitions as any
       other and shows the job on the renamed row.
     - Current project data, not deprecated.
   * - Bindings older builds copied between equivalent convergence sweeps
     - ``job_ids_by_cutoff`` / ``job_ids_by_grid`` of the sweep on show,
       written by ``settle_convergence_sweeps``
     - Older builds copied bindings into the sweep on show from equivalent
       definitions (same cell, folder and row parameters) on every read and kept
       them only in memory until a save. When a project loads, the same copy is
       replayed on a copy of the definition and the bindings for the rows it
       binds no job for are added, when the project holds the job; the next
       save writes them. No binding is removed or replaced, so a row the sweep
       binds keeps its own job even where an older build showed a higher-ranked
       one from an equivalent definition; that job stays bound in its older
       definition, which is listed when the job is completed or in flight. A
       value recorded in ``removed_sweep_keys`` on the sweep never gains a
       carried binding. When the stored list names the sweep on show, its other
       sweeps are sweeps of their own and lend no binding. Running it again adds
       nothing.
     - Read-side repair, idempotent. Keep while projects saved by builds that
       copied bindings may be loaded.
   * - ``removed_sweep_keys``
     - ``parameters`` of a cutoff or k-point convergence definition;
       ``REMOVED_SWEEP_KEYS`` in ``mufinder.services.definition_mappings``
       (written by ``remove_cutoff_from_definition`` and
       ``remove_grid_keys_from_definition``; read by
       ``settle_convergence_sweeps`` in ``mufinder.services.convergence_sweeps``)
     - List of canonical mapping key strings (``"300"``, ``"2x2x2"``) of values
       removed from a mapped sweep definition. Loading never carries an older
       definition's job binding onto any key listed here, so a value removed
       from a sweep and added back stays a new row after saving and reopening.
       Additive and absent until a value is removed; projects without the key
       load as an empty list, and older builds ignore the key.
     - Current project data, not deprecated. Keep while the load-time binding
       carry-over remains.
   * - ``name_prefix`` and ``sweep_forms`` of a convergence page's form state
     - ``ui_state["convergence_form"]`` and ``ui_state["kpoint_convergence_form"]``;
       ``mufinder.app.sweep_convergence_widget`` (``collect_state``,
       ``set_form_state``) and ``SweepConvergenceController.restore_view``
     - The pages have no ``Job name prefix`` field: a sweep's name is its
       definition's ``name_prefix``. The form state's top-level
       ``name_prefix`` and rows are still written, as the sweep on show's name
       and rows, so an older build's prefix field shows that sweep's name and
       its table that sweep's rows. ``name_prefix`` is read only while the
       project stores no sweep for the page, to name its one sweep (``Sweep 1``
       without it); a saved prefix that differs from a stored sweep's name, a
       prefix edit an older build had not run yet, is ignored. ``sweep_forms``
       (``{sweep id: {<values>, <configured rows>}}``) holds each stored
       sweep's rows. A form state without it, or without an entry for a sweep,
       gives the sweep on show the top-level rows and any other sweep the
       values and parameter groups of its configuration; an entry that lists
       no row is read the same way, with each value's parameters as its
       configuration stores them. An older build drops ``sweep_forms`` when it
       saves the form state.
     - Current project data; the top-level fields stay for older builds.
   * - ``generated_for_cell_id`` / ``generated_for_lattice`` of the k-point
       page's form state
     - ``ui_state["kpoint_convergence_form"]``, at the top level and in each
       ``sweep_forms`` entry
     - Retired. They recorded the cell a sweep's grids were generated for, so
       the page could warn when another cell was selected. A sweep's cell is now
       its definition's, and the selector is locked once a row has a job. Grids
       stay listed, without a warning, when a sweep with no job moves to
       another cell or ``New sweep…`` copies them to a sweep on another cell.
       A project saved with them opens as any other: they are not read, and the
       next save of the form state leaves them out. An older build that reads
       a form state without them shows no warning.
     - Retired fields, ignored. Nothing to keep: no reader remains.
   * - The simulation cell of a convergence sweep
     - ``input_structure_ids`` and ``simulation_cell_mode`` of a cutoff or
       k-point convergence definition; ``workflow_supercells`` in ``ui_state``
     - A sweep's cell is its definition's input structure and simulation-cell
       mode. The stage's ``workflow_supercells`` selection is written from the
       sweep on show whenever the page resolves its cell, so it names the cell
       of the last sweep shown, and a jobless sweep moves to a newly chosen cell
       at once. A project an older build saved with a selection that differs
       from its jobless sweep on show, a cell chosen there and not run yet, gives
       that sweep the selected cell when it opens
       (``pending_sweep_cell``), when both cells resolve on the active host; a
       sweep with a job, or whose own supercell no longer resolves, keeps its
       own. An older build reads the selection as before and shows the cell of
       the sweep that was on show.
     - Current project data, not deprecated.
   * - ``sweep_id`` of a convergence page's examiner state
     - ``ui_state["convergence_examiner_state"]`` and
       ``ui_state["kpoint_examiner_state"]``;
       ``SweepConvergenceController.examine`` / ``store_examiner_state``
     - Names the sweep the saved analysis was made on. The examiner opens on
       another sweep without the saved analysis, and that sweep's analysis then
       replaces it. A state saved without the field is given the sweep on show
       when the project opens. Older builds ignore the field.
     - Current project data, not deprecated.
   * - ``sweep_name`` of a pinned convergence overview snapshot
     - ``ui_state["convergence_overview_snapshots"]``;
       ``mufinder.services.convergence_defaults``
       (``build_cutoff_overview_snapshot``, ``build_kpoint_overview_snapshot``,
       ``overview_snapshot_sweep_name``)
     - Names the sweep a default was adopted from, which the overview card
       shows as its ``Sweep`` row. A snapshot pinned without the field, or
       with an empty one, shows no ``Sweep`` row until a default is adopted
       again. Additive, so no migration; older builds ignore the field.
     - Current project data, not deprecated.
   * - Repeated convergence sweep names
     - ``configuration.name_prefix`` of a listed convergence definition
     - A listed sweep whose name the sweep on show or an earlier listed sweep
       has, ignoring case or as a file-safe job name, gains `` 2`` (`` 3``, ...)
       when the project loads. Its jobs keep their labels; only the jobs it creates from
       then on take the new name. The sweep on show, and a definition written
       before job mappings (whose jobs are found by that name), keep their
       names.
     - Current behaviour, not a shim.
   * - Convergence definitions no sweep list names
     - Project ``calculations``
     - When the list is derived, an older definition becomes a further sweep
       only when it shows a completed or in-flight (queued or running) job that
       no sweep placed before it shows; the sweep on show is placed first and
       keeps every job it binds. The others, which earlier builds registered for
       every changed Run, stay in the project as they were, with their jobs.
       The load step's replay of the older binding copy reads them, and a row's
       folder may be shared with their jobs of the same row.
     - Kept as they are. Never changed or deleted.
   * - ``job_labels`` and convergence definitions without a job mapping
     - Cutoff and k-point convergence definitions; read through
       ``cutoff_job_by_label`` and ``kpoint_job_by_label`` in
       ``mufinder.services.convergence_sweeps``, by the sweep pages and the
       load step
     - A definition written before job mappings finds a row's job by label: a
       cutoff by its ``job_labels`` entry, a grid by its job name under the
       configured prefix, the newest job with that label winning. Such a
       definition is never converted to a mapping, and a Run while it is on
       show starts a new sweep instead. When its rows find jobs by name and
       its cell is no longer available (a change of host, a saved supercell
       that stopped resolving), every run of it is refused, as for any sweep
       that holds a job; with no job found it is not. Removing one of its rows drops the
       value (and its ``job_labels`` entry) and leaves the job the label found,
       with its files, in the project, since the label may find another
       sweep's job; removing the sweep does the same for each of its rows.
     - Read-side fallback. Keep while projects with such definitions may be
       loaded.
   * - ``ConvergenceWidget``
     - ``mufinder.app.convergence_widget``
     - Import alias for ``CutoffConvergenceWidget``, also exported from
       ``mufinder.app``, kept for external imports. No in-repo code or test
       imports it; one test checks that it still resolves. Not persisted.
     - Public import alias. Keep for one minor release (through 0.6.x) or until
       the next major release, whichever comes first; then drop the alias and
       its ``mufinder.app`` export.
   * - ``imported`` / ``import_batch_id`` row fields
     - ``MuonRelaxationRow`` / muon-relaxation definition ``configuration``
     - Mark a relaxation row ingested from a calculation performed outside
       MuFinder, and group the rows one import produced. Both are additive with
       defaults, so a project saved before relaxation import existed loads with
       every row treated as natively staged, which is correct.
     - Current project data, not deprecated. These fields are load-bearing for
       read-only enforcement: a row whose ``imported`` flag is lost becomes
       editable and resubmittable while its imported entities and files remain,
       so neither field may be dropped without a schema migration that first
       relocates the marker.
   * - ``mufinder.services.legacy_import``, ``legacy_import_commit``,
       ``legacy_import_removal``
     - Those modules
     - Import aliases for ``mufinder.services.relaxation_import``,
       ``relaxation_import_commit`` and ``relaxation_import_removal``, with
       ``LegacyFolderScan``, ``scan_legacy_folder``, ``LegacyImportOutcome`` and
       ``commit_legacy_import`` naming ``RelaxationFolderScan``,
       ``scan_relaxation_folder``, ``RelaxationImportOutcome`` and
       ``commit_relaxation_import``. No in-repo code imports them; one test checks
       that they resolve. Not persisted.
     - Public import alias. Keep for one minor release; then drop the three modules.
   * - ``job_seed_names_by_label`` values read exactly
     - ``mufinder.services.job_paths``
     - A muon-relaxation seed names the folder with exactly that name when one
       exists, and is trimmed otherwise, as it always was. No saved value changes and
       no existing job's path moves, except an imported seed with a space at either
       end, which now resolves to the folder that was written, where it used to
       resolve to another job's.
     - Current behaviour, not a shim.
   * - ``configure_muon_relaxation`` records with no rows
     - ``provenance.jsonl``, read by ``mufinder.services.journal``
     - An empty definition no longer records one. The Journal shows no entry for one
       an older project holds, and the record stays in the append-only file.
     - Read-side filter. Keep while such projects may be opened.
   * - ``StageSpec.journal_label`` removed
     - ``mufinder.domain.workflows``
     - The Journal named a workflow by its own label (``Cutoff Convergence``,
       ``Muon Relaxations``). It now names the page as the navigator does,
       through ``stage_page_name`` and ``StageSpec.section``
       (``NAVIGATOR_SECTIONS``). Nothing persisted held the label, so no project
       changes; ``StageSpec`` is built by keyword in that module only.
     - Removed without an alias: no saved data or import path depends on it.
   * - Provenance records without the names their page shows: ``configure_*``
       records without ``shown_source_names``, Energy Barriers job records and
       ``uep_minima_found`` records without ``row_label``, and ``submit_jobs``
       jobs without ``calc_type``
     - ``provenance.jsonl``, read by ``mufinder.services.journal``
     - Additive keys. The Journal names a configured source by
       ``shown_source_names`` (by source key), an NEB job by its path's hop name
       and a UEP batch search by its row; a record written before these keys
       gives the source's stored label or the job's label, as it always did.
       A Quantum Corrections or Energy Barriers batch is titled as phonon or NEB
       calculations only when every job's ``calc_type`` says so; an older
       record, which may hold a single-point or LST/QST job, keeps
       ``Calculations launched``.
     - Read-side fallback. Keep while such projects may be opened.
   * - ``import_legacy_relaxations`` provenance action
     - ``provenance.jsonl``, read through ``IMPORT_ACTIONS`` in
       ``mufinder.services.relaxation_import_commit`` and the action tables in
       ``mufinder.services.journal``
     - The action an import batch recorded before it was named
       ``import_castep_relaxations``. Its batch keeps its source-folder name in
       ``Remove imported relaxations`` and its Journal entry. ``site_index`` in
       such a record's ``skipped`` entries is read where a newer record has
       ``run``. ``provenance.jsonl`` is append-only, so nothing rewrites them.
     - Project-file shim. Keep while projects holding such records may be opened;
       removing it needs a schema version bump that rewrites the action.
   * - ``imported_legacy`` site ``generation_method``
     - ``MuonSite.generation_method``, read by
       ``mufinder.services.project_survey`` and
       ``mufinder.app.muon_generation_widget``
     - The value an imported site stored before ``imported``. Both readers show
       either as ``imported``.
     - Project-file shim. Keep until a schema version bump migrates the value.
   * - ``legacy_mufinder`` job tag and ``import_source`` kind,
       ``legacy_site_index`` site property, ``import_source["site_index"]``,
       ``legacy_source/`` job folder
     - ``Job.tags``, ``Structure.properties``, ``MuonSite.properties``, the
       imported job's directory
     - What an import batch stored before it was named from the seed. Current
       batches write ``castep_folder`` as the kind, no tag or index, and
       ``original_inputs/source_manifest.json``. Read-only rows, the run-again
       guards and removal key on the ``imported`` tag and ``import_batch_id``, so these
       stored values load, stay where they are and are removed with their batch.
     - Inert stored data, with no reader to retire. Needs no migration.
   * - Task-only ``cutoff_parameter_rows`` entries
     - ``convergence_form`` UI state, read by
       ``CutoffConvergenceWidget._is_legacy_default_row``
     - A cutoff row saved with parameters of exactly ``{"task": ...}`` and no
       advanced keywords is read back as "uses the defaults". A restore bug
       wrote such entries for default rows, which made the rows stop matching
       the definition their jobs ran under, so they were submitted again. The
       parameter dialog cannot produce a task-only row, so nothing a user
       configured is reinterpreted.
     - Read-side repair. Keep until a saved-project schema version bump
       includes a migration that drops task-only rows from ``convergence_form``.
   * - Bare site-id source keys and Quantum ``sources`` without ``key``
     - Quantum Corrections and Energy Barriers row keys;
       ``mufinder.services.source_candidates`` (``quantum_source_key``) and the
       Quantum Corrections definition ``configuration["sources"]``
     - A relaxed site's source key is its bare site id for the relaxation the
       site records, which is every source key a project held before one site
       could reach those stages in both charge states; a relaxation in the
       other charge state keys by ``"{site id}:{charge-state prefix}"``. The
       owning charge state is ``MuonSite.properties["source_key_charge_state"]``,
       written when the site is first relaxed; a site saved before the property
       existed takes it from the charge state of its linked relaxation, and the
       property is written at its next relaxation. A stored Quantum Corrections
       source entry without ``key`` is read as keyed by its ``site_id``.
     - Current project data, not deprecated. Row bindings, seed names and
       generated paths are stored under these keys, so the bare-id form may
       not change without a schema migration that rewrites them.
   * - ``magnetic_structures``, ``magnetic_samples``, and
       ``magnetic_field_rows`` entities and ``legacy_owner`` bridge
     - ``entities/magnetic_structures/*.json``,
       ``entities/magnetic_samples/*.json``,
       ``entities/magnetic_field_rows/*.json``
       (``mufinder.persistence.project_codec``:
       ``magnetic_structure_from_dict``, ``magnetic_sample_from_dict``,
       ``magnetic_field_row_from_dict``);
       ``mufinder.services.magnetic_structures``,
       ``mufinder.services.magnetic_samples``,
       ``mufinder.services.magnetic_field_rows``,
       ``mufinder.services.magnetic_field_results``,
       ``mufinder.services.polarisation_simulations``
     - Durable host-scoped magnetic structures, demagnetizing samples, and
       Magnetic Fields calculation rows. Owned ``Result`` records carry
       ``data["owner"] == "magnetic_field_row:<row.id>"``. Migrated rows keep
       their origin owner (``"magnetic_fields"`` or the legacy workspace id) in
       ``legacy_owner`` while ``ui_state["magnetic_field_form"]`` and
       ``ui_state["magnetic_field_workspaces"]`` remain readable, and
       ``mufinder.services.magnetic_field_results`` resolves lookups for either
       owner form so existing pages and polarisation simulations read the same
       records without duplication or false staleness. Malformed optional entity
       fields decode to safe defaults.
     - Current project data. Keep ``legacy_owner`` resolution while legacy
       Magnetic Fields UI state remains readable.
   * - ``stopping_sites`` entities and the schema 10 summary pin shape
     - ``entities/stopping_sites/*.json`` (``mufinder.persistence.project_codec``,
       ``stopping_site_from_dict``) and ``Project.muon_sites_summary`` in
       ``project.json``, both kept in step by
       ``mufinder.services.stopping_sites.reconcile_stopping_sites``
     - Each distinct stopping site is a durable ``StoppingSite`` record: a
       cluster of a grouped analysis, or a relaxed site no grouped analysis
       includes. A summary pin keeps only ``charge_state``, ``workspace_id``,
       ``workspace_name``, ``host_structure_id`` and ``grouping``
       (``SUMMARY_PIN_KEYS``); the pinned sites are the records of that
       analysis, so the summary follows its current grouping. A pin whose
       analysis is missing or holds no grouping is dropped when the project
       loads or the workspaces change, and the card shows its empty state.
       Malformed optional record fields decode to safe defaults. A project
       saved before the records existed gets them when it loads, and the next
       save writes them.
     - Current project data, not deprecated. A build from before schema 10
       ignores ``entities/stopping_sites`` and reads a pin with no ``sites`` as
       pinning nothing.
   * - ``analysis_workspaces`` entities, ``Project.muon_sites_summary`` and
       ``relaxation_analysis_view_states`` UI state
     - ``entities/analysis_workspaces/*.json`` (``mufinder.persistence.project_codec``,
       ``analysis_workspace_from_dict``), ``Project.muon_sites_summary`` in
       ``project.json`` (``project_from_dict``), and
       ``ui_state["relaxation_analysis_view_states"]``
       (``mufinder.services.analysis_workspaces``)
     - Each relaxation-analysis workspace's scientific fields (``id``, ``name``,
       ``charge_state``, ``host_structure_id``, ``job_ids``, ``clustering``,
       ``position``, ``created_at``) are stored as a durable
       ``RelaxationAnalysisWorkspace`` entity, and each charge state's Muon
       Sites summary pin, which names its analysis, is stored on
       ``Project.muon_sites_summary``.
       Display-only per-workspace view state (``show_shifted_positions``,
       ``viewer_state``, ``displacement_state``) lives in
       ``ui_state["relaxation_analysis_view_states"][str(workspace_id)]`` when
       non-default. Malformed optional entity or manifest entries fall back to
       empty defaults on decode rather than failing project load.
     - Current project data, not deprecated. Deleting a workspace removes both
       its entity file and its ``relaxation_analysis_view_states`` entry along
       with any summary pin taken from it.
   * - Retired ``relaxation_analysis_workspaces`` and
       ``muon_sites_summary_snapshots`` UI state keys
     - ``ui_state`` (``state.json``); migrated by
       ``mufinder.persistence.migrations.move_analysis_workspaces_and_summary``
       (schema 8 to 9 and load-time fallback at every schema version)
     - Schema 8 stored relaxation-analysis workspaces under
       ``ui_state["relaxation_analysis_workspaces"]`` and pinned Muon Sites
       summary snapshots under ``ui_state["muon_sites_summary_snapshots"]``.
       Loading moves those workspaces into ``entities/analysis_workspaces`` (and
       non-default display fields into ``ui_state["relaxation_analysis_view_states"]``)
       and merges snapshots into ``manifest["muon_sites_summary"]`` so that an
       existing usable manifest snapshot for a charge state takes precedence,
       while a malformed or unusable manifest entry is replaced by a recoverable
       legacy pin; both legacy keys are then removed from ``ui_state``. Non-UUID workspace ids map deterministically via
       ``uuid5`` with matching references updated in ``muon_sites_summary``,
       ``relaxation_analysis_view_states`` and
       ``active_relaxation_analysis_workspace_id``. An empty legacy workspace
       list never removes existing durable workspaces.
     - Schema 8 to 9 migration plus idempotent load-time fallback for projects
       re-saved by pre-schema-9 builds; keep the load-time helper while schema 8
       builds may still touch schema 9 projects. Note that opening and saving a
       schema 9 project in a schema 8 build permanently drops
       ``Project.muon_sites_summary`` pins, because schema 8 decodes
       ``project.json`` without that field and rewrites ``project.json`` on
       every save (whereas unknown ``entities/analysis_workspaces/*.json`` files
       remain on disk). Do not save a migrated schema 9 project in an older
       build without a backup.
   * - ``generation_runs`` entities and generated sites without a run
     - ``entities/generation_runs`` (``mufinder.persistence.project_codec``,
       ``generation_run_from_dict``); ``MuonSite.source_generation_batch_id``;
       ``mufinder.services.generation_runs`` (``generation_run_groups``)
     - Each ``Generate sites`` run is saved as a ``GenerationRun`` and its sites
       name it in ``source_generation_batch_id``. A project saved before runs
       existed has no ``generation_runs`` directory and loads with none; its
       sites keep ``source_generation_batch_id`` ``null`` and are listed under
       an "Earlier starts" header built from their ``properties``, as is a site
       whose run is missing. Optional run fields that are missing or malformed
       load as ``None``. The same additive rule covers the ``grouping`` key of a
       Muon Sites summary snapshot: a snapshot pinned before it existed shows no
       grouping lines and exports none, until the analysis is pinned again.
     - Current project data, not deprecated. Additive with defaults, so no
       migration; runs may not be dropped without a schema migration that keeps
       the seed and inputs elsewhere.
   * - ``relative_energy_eV`` muon-site key
     - ``mufinder.persistence.project_codec`` (``site_from_dict``)
     - ``MuonSite`` stored the source relaxation's absolute final total energy
       under the misleading name ``relative_energy_eV``. The field is now
       ``total_energy_eV`` and new saves write only that key; a project saved
       before the rename is read through the old key, which holds the same
       value. Relative energies are computed for display and never stored on
       the site.
     - Read-side repair. Keep until a saved-project schema version bump
       includes a migration that renames the key in stored sites.
   * - ``castep_transition_state_search`` /
       ``castep_transition_state_search_set`` calc types
     - ``TRANSITION_STATE_SEARCH_CALC_TYPE`` /
       ``TRANSITION_STATE_SEARCH_SET_CALC_TYPE``
       (``mufinder.workflow.energy_barriers``, re-exported from
       ``mufinder.workflow``) / job, result and calculation entity files
     - Calc types of the LST/QST transition-state search, which Energy
       Barriers no longer creates; it expands only NEB jobs. They are read so
       an older project's records still load:
       ``EnergyBarriersController`` owns jobs of the search calc type,
       ``RetrievalFlags.for_calc_type`` retrieves their ``.ts`` output, and the
       Energy Barriers completion rule and stage facts in
       ``mufinder.services.project_summary`` count their results.
       The diffusion-path ``sources`` in a set definition's ``configuration``
       join the generated paths
       (``mufinder.services.source_candidates.energy_barrier_generated_sources``)
       and are removed with them (``EnergyBarriersController.path_definitions``).
     - Project-file shim. The set calc type can go once a saved-project schema
       version bump includes a migration that moves each set's ``sources``
       into the Energy Barriers form state. The search calc type names what
       CASTEP ran, so a stored job or result keeps it; drop its readers only
       when projects holding such records are no longer supported.
   * - ``castep_quantum_singlepoint`` calc type
     - ``QUANTUM_SINGLEPOINT_CALC_TYPE`` (``mufinder.workflow.quantum``) / job
       and result entity files
     - Calc type of the singlepoint job Quantum Corrections ran before each
       phonon job; it now runs one phonon job per row and creates no such
       job. It is read so an older project's records still load and collect:
       ``QuantumCorrectionsController`` owns jobs of the type, contributes an
       empty result for them, shows a row whose singlepoint is still active
       with that job's status and refuses to submit it, and names a finished
       one as the phonon job's directory companion when the phonon job
       starts again.
     - Project-file shim. The calc type names what CASTEP ran, so a stored
       job or result keeps it; drop its readers only when projects holding
       such records are no longer supported.
   * - Quantum Corrections ``phonon_method`` / ``method`` and
       ``pseudopotential_family`` values
     - Quantum Corrections ``castep_quantum_phonon_set`` definitions: a row's
       ``row_settings`` entry (``parameter_values["phonon_method"]`` and the
       ``phonon_method`` / ``pseudopotential_family`` extras) and the
       definition ``configuration`` (``method``, ``pseudopotential_family``);
       read by ``QuantumCorrectionsController.legacy_phonon_method``
     - Quantum Corrections runs finite displacement only, and new
       configurations write none of these keys. A row an older version
       configured for ``DFPT`` or ``LINEARRESPONSE`` loads; submitting it
       writes ``PHONON_METHOD : FINITEDISPLACEMENT``, also over a ``defined``
       job an older version wrote, and shows a one-line notice naming the row
       and its stored method unless the row's job already has finite
       displacement in its ``.param``. The stored method is read only for
       that notice (the row's own parameter, then its extras, then the
       definition), and ``pseudopotential_family`` is ignored. Saving the
       row's Configure dialog replaces its ``row_settings`` entry, which drops
       the row-level keys. A completed job keeps its result and its
       provenance's ``phonon_method``.
     - Project-file shim. Keep until a saved-project schema version bump
       includes a migration that removes the keys from stored definitions.
   * - ``grid_size`` / ``padding`` arguments of
       ``magnetometric_rectangular_prism_tensor``
     - ``mufinder.science.demagnetization``, also exported from
       ``mufinder.science``
     - The function returns the exact closed-form tensor of a rectangular
       prism, so the two keyword arguments of its sampled predecessor are
       ignored; passing either raises a ``DeprecationWarning``. One test checks
       the warning.
     - Deprecated public arguments. Keep for one minor release (through 0.9.x)
       or until the next major release, whichever comes first; then drop them.
   * - ``fourier_grid``, ``thickness_voxels``, ``padding`` and ``smoothing``
       keys of a saved demagnetizing sample
     - ``demag_sample`` in the ``magnetic_field_form`` and
       ``magnetic_field_workspaces`` UI state; ``DemagnetizingSample.from_json``
       (``mufinder.science.demagnetization``)
     - A sample stored its Fourier resolution and Gaussian filter before they
       were fixed. The keys are read and ignored, so a saved plate or voxel grid
       loads and takes the fixed resolution and no filter when it is next
       calculated, or is refused if its proportions are too extreme. Saves write
       none of them, except a voxel grid's ``padding`` and ``smoothing`` while
       results calculated with them are still stored, since those keys are what
       mark such results as older. A result already stored keeps its numbers. An
       incommensurate distribution also records the sample's summary, with these
       keys if it had them; a commensurate result records no sample.
     - Read-side repair. Ignoring an unknown key needs no code; keep this entry
       until a saved-project schema version bump includes a migration that drops
       the keys from stored forms.
   * - ``plate_method_version`` key of a field result and a simulation source
     - ``data`` of a ``magnetic_field`` result, ``magnetic_field_results`` in a
       form, and each source of a polarisation simulation
       (``mufinder.services.magnetic_field_results``, ``PLATE_METHOD_VERSION``)
     - Written for a field result calculated with a ``Plate from photo``, and for
       every source of a simulation, where 0 means its fields used no plate. A
       field record or source without it was written before the key existed, or
       is a field record with no plate, and reads the sample in its owner's saved
       form: a plate from a photo, or a voxel grid saved with another padding or
       with smoothing, is older. Additive, so no migration.
     - Current project data, not deprecated. It may not be dropped without a
       schema migration that first records which results used a plate.
   * - ``translation_method_version`` key of a field result and a simulation source
     - ``data`` of a ``magnetic_field`` result, ``magnetic_field_results`` in a
       form, and each source of a polarisation simulation
       (``mufinder.services.magnetic_field_results``, ``TRANSLATION_METHOD_VERSION``)
     - Written for a commensurate field result with a component at ``q ≠ 0``, for every
       distribution, and for every source of a simulation, where 0 means the method
       does not apply. A commensurate record without it reads its own rows: one whose
       rows have ``modulated`` in ``calculation_parameters`` and all lie in the home cell
       is older. A distribution without it reads the magnetic structure its owner keeps
       (the project's for the page, the workspace's own for a workspace), which is the
       one it was calculated from because a new structure clears the results: one with
       a ``q ≠ 0`` term of period up to the ``commensurate_max_period`` in its
       ``calculation_parameters``, or 64 when none is recorded, is older. A simulation source without it reads the record named by its
       ``record_id`` and that owner's structure, and is not marked once that record is
       gone, when the simulation is stale instead. Version 3 also resolves the signed
       phase of reciprocal-equivalent long-period terms. Version 2 distributions and
       keyless distributions with such a pair are older; unaffected version 2 fields
       retain their status. Simulation sources read their original field record to scope
       version 2 and keep the recorded older status when that record is unavailable.
       Additive, so no migration.
     - Current project data, not deprecated. It may not be dropped without a schema
       migration that first records which results list their translations.
   * - ``host_moment_method_version`` key of a field result, a tensor result and a
       simulation source
     - ``data`` of a ``magnetic_field`` and a ``magnetic_dipolar_tensor`` result,
       ``magnetic_field_results`` and each ``dipolar_tensor_results`` row in a form, and
       each source of a polarisation simulation
       (``mufinder.services.magnetic_field_results``, ``HOST_MOMENT_METHOD_VERSION``)
     - Written for every field and tensor result and every simulation source. A record,
       row or source without it reads the spin record its owner's model is built from
       (the host's ``magnetic_structure`` when the owner keeps no model with
       ``components``): one with a non-MCIF moment without ``atom_index`` whose label
       names another atom than its list position is older (version 1); anything else is
       not. A tensor is read that way only when its saved ``dipolar_tensor_selector``
       sums over the atoms with assigned moments. The version each such result reads
       as is written into it before a spin edit rewrites the host's record, before the
       active host changes (switching or loading one), into a pinned workspace's copy,
       and into tensor rows when the ``Dipolar tensor`` dialog opens, so the mark does
       not change with the spins, the host, the workspace's own model or the selection. A simulation source without it reads the field record named by its
       ``record_id``, or the owner's spin record once that is gone. Additive, so no
       migration.
     - Current project data, not deprecated. It may not be dropped while saved host
       records without ``atom_index`` can still be read.
   * - ``sphere_method_version`` key of a field result, a tensor result and a
       simulation source
     - ``data`` of a ``magnetic_field`` and a ``magnetic_dipolar_tensor`` result,
       ``magnetic_field_results`` and each ``dipolar_tensor_results`` row in a form, and
       each source of a polarisation simulation
       (``mufinder.services.magnetic_field_results``, ``SPHERE_METHOD_VERSION``)
     - Written for every dipolar-field and dipolar-tensor result and every simulation
       source (version 2: fixed 100 Å summation sphere with plane-height cell counts and
       full-cell margin). Nuclear-relaxation results do not record or check it. A stored
       field result, tensor row or simulation source without the key counts as older
       (version 1, box-based sums) until recalculated. Additive, so no migration.
     - Current project data, not deprecated. It may not be dropped while saved field or
       tensor results from box-based sums can still be read.
   * - ``generate_random_sites_by_distance``
     - ``mufinder.science.site_generation``, also exported from
       ``mufinder.science``
     - Public helper that filled the cell with random sites at a minimum
       spacing. ``generate_random_sites`` with ``count=None`` does the same, and
       the helper now calls it and raises a ``DeprecationWarning``. No in-repo
       code calls it; one test checks the warning and the result. Not persisted.
     - Public helper, deprecated. Keep for one minor release (through 0.9.x)
       or until the next major release, whichever comes first; then drop it.
   * - ``singlepoint_job_ids_by_label`` /
       ``singlepoint_seed_names_by_label`` definition keys
     - Quantum Corrections ``castep_quantum_phonon_set`` definitions;
       ``QUANTUM_SINGLEPOINT_JOB_MAPPING`` / ``QUANTUM_SINGLEPOINT_SEED_MAPPING``
       (``mufinder.services.job_paths``)
     - ``singlepoint_job_ids_by_label`` binds a row to its legacy singlepoint
       job; new definitions no longer write it. It is read by
       ``QuantumCorrectionsController`` (``legacy_singlepoint_job_for_key``,
       ``definition_and_key_for_job``), by ``job_output_directory`` to find
       the job's directory and by ``JobFileCleanup.delete_job_records``, which
       unbinds a deleted job. ``singlepoint_seed_names_by_label`` is written
       only when such a row's new phonon job is given a fresh seed because the
       shared seed directory already exists; it keeps the singlepoint's
       directory resolving to the seed it ran under.
     - Project-file shim, read only for rows that hold a legacy singlepoint
       job. Keep both keys with the ``castep_quantum_singlepoint`` readers.
   * - Phonon jobs with no ``phonon_source_run_ids_by_label`` entry
     - Quantum Corrections ``castep_quantum_phonon_set`` definitions;
       ``phonon_zpe_source_state`` (``mufinder.services.source_candidates``)
     - ``materialize`` records the relaxation run each phonon job's inputs were
       written from. A job with no entry is settled by its timestamps where they
       prove the answer, and is otherwise unconfirmed and left out of ``Δ(E + ZPE)``.
     - Read-time shim for stored jobs. Keep while projects may hold such jobs; a
       job gains an entry the next time its inputs are written.
   * - ``recommended_cutoff_*`` project fields
     - ``Project`` / project manifest
     - Persisted project defaults used by current cutoff, k-point, relaxation,
       and UEP setup flows.
     - Current project data, not deprecated. Do not remove without a schema
       migration and replacement project-default model.
   * - ``recommended_xc_functional`` /
       ``recommended_cutoff_xc_functional`` /
       ``recommended_kpoint_xc_functional`` project fields
     - ``Project`` / project manifest
     - The project default XC functional, and the functional each convergence
       default was converged with. All three are additive and default to
       ``None``, so a project saved before they existed loads with no project
       functional and no recorded converged-with functional: workflows keep
       their schema-default functional and nothing is flagged as stale, which
       matches the pre-existing behaviour. ``recommended_cutoff_method`` /
       ``recommended_kpoint_method`` may now also hold ``manual`` for a
       hand-entered default; older builds display that string verbatim.
     - Current project data, not deprecated. Do not remove without a schema
       migration and replacement project-default model.
   * - ``recommended_cutoff_method`` / ``recommended_kpoint_method`` values
       ``delta-threshold``, ``derivative`` and ``asymptotic``
     - ``Project`` / project manifest; read by ``project_codec`` through
       ``normalize_default_method`` (``mufinder.domain.models``)
     - Builds that offered a choice of energy method stored its name. There is
       now one convergence criterion, so a project default is either
       ``converged`` or ``manual``: any stored value other than ``manual``
       (these three included) loads as ``converged``, and new adoptions write
       ``converged``. The manifest keeps the old string until the project is
       next saved. Older builds display ``converged`` verbatim.
     - Keep until the next saved-project schema version bump, whose migration
       can rewrite the values to ``converged``.
   * - ``execution_target`` / ``num_processes`` /
       ``remote_job_id`` / ``remote_directory`` job fields
     - ``Job`` (``mufinder.domain.models``) / job entity files
     - Load-bearing persisted job-contract state, not deprecation shims.
       ``execution_target`` and ``num_processes`` drive resubmission and
       dashboard columns; ``remote_job_id`` and ``remote_directory`` are the
       metadata each cluster check uses to ask the scheduler about a job and
       to look at its remote folder, including after a project is reopened. The
       local job check also reads ``execution_target`` to decide which active
       jobs it looks at.
     - Current job data, not deprecated. Renaming or removing any of these
       fields breaks reload of saved projects and cluster checks, so it
       requires a schema-version bump with a migration entry (and an update to
       the persistence codec and the check call sites).
   * - ``last_checked_at`` / ``last_status_source`` /
       ``last_status_message`` job fields
     - ``Job`` (``mufinder.domain.models``) / job entity files
     - Persisted monitor metadata, not deprecation shims. ``last_checked_at``
       records when a job's status was last confirmed (cluster check, local
       runner event, or the local job check); ``last_status_source`` names
       that origin; ``last_status_message`` carries non-failure context such as
       the raw scheduler state or what the job's folder held. The dashboard uses
       them to distinguish "still queued" from "not checked recently" and to
       render stale/offline markers. All three are optional and default to
       ``None``, so projects saved before their introduction load unchanged.
     - Current job data, not deprecated. Removing or renaming any of these
       fields silently degrades staleness display for existing projects, so it
       requires a schema-version bump with a migration entry and updates to the
       persistence codec and dashboard rendering.
   * - ``dismissed_at`` job field
     - ``Job`` (``mufinder.domain.models``) / job entity files
     - Persisted dismissal timestamp for ended jobs hidden from the
       dashboard via the Dismiss action. The job record, its runs, results,
       and provenance remain in the project; only dashboard visibility
       changes, and nothing else reads the stamp. Every change of state
       clears it. Optional with a ``None`` default, so older projects load
       unchanged and are fully visible.
     - Current job data, not deprecated. Removing the field un-dismisses jobs
       in existing projects, so it requires a schema-version bump with a
       migration entry and an update to the persistence codec and the
       dashboard visibility filter.
   * - ``end_reason`` job field
     - ``Job`` (``mufinder.domain.models``) / job entity files
     - Why an ``ended`` job did not finish (an ``EndReason`` value such as
       ``walltime``, ``out_of_memory`` or ``cancelled``), shown beside the
       dashboard status and deciding whether an ended job reads ``failed``,
       ``stopped`` or ``cancelled``; see ``docs/job_lifecycle.rst``. Written
       from schema 7, when it replaced ``failure_reason``. An ended job saved
       without one, or with a value this build does not know (a newer build's),
       loads as ``unknown``; any other job loads with none.
     - Current job data, not deprecated. Removing the field or renaming an
       ``EndReason`` value drops recorded causes from existing projects, so it
       requires a schema-version bump with a migration entry and updates to the
       persistence codec and dashboard rendering.
   * - ``activity`` job field
     - ``Job`` (``mufinder.domain.models``) / job entity files
     - What an ``active`` job was last seen doing (``submitting``,
       ``queued``, ``running``, ``retrieving``), shown as its status word.
       Display only: it has no transitions. Written from schema 7. An active
       job saved without one, or with a value this build does not know, loads
       with none and reads ``active``; any other job loads with none.
     - Current job data, not deprecated. Renaming a value changes what existing
       rows show, so it requires a schema-version bump with a migration entry.
   * - ``FailureReason``
     - ``mufinder.domain.enums`` (also exported from ``mufinder.domain``)
     - Import alias for ``EndReason``, which added ``cancelled`` and
       ``unknown`` to its seven values. Not persisted.
     - Public import alias. Keep for one minor release (through 0.9.x); then
       drop it and its ``mufinder.domain`` export.
   * - ``RESULT_NOT_RECORDED_PREFIX``
     - ``mufinder.services.failure_diagnosis``
     - Import alias for ``mufinder.services.job_monitoring.RESULT_NOT_RECORDED_PREFIX``,
       which moved there so ``has_unretrieved_cluster_output`` can read it.
       The text itself is persisted: it starts the ``error_message`` of a job
       whose result could not be recorded, and ``result_not_recorded`` matches
       saved jobs on it, so it must not be reworded.
     - Public import alias. Keep for one minor release (through 0.9.x); then
       drop the alias. The text stays while saved jobs may carry it.
   * - ``created_at`` job field
     - ``Job`` (``mufinder.domain.models``) / job entity files
     - Persisted creation timestamp that fixes a job's position in the
       dashboard across reloads (``load_project`` sorts jobs by
       ``(created_at, id)``). Job files written before the field existed are
       backfilled on load by
       ``mufinder.persistence.project_codec.jobs_in_creation_order``: the
       job's first provenance mention (plus its position within a batch
       record), else its earliest lifecycle timestamp, else the load time so
       it sorts last. Backfilled jobs are left out of the dirty-tracking cache
       so the next save persists the value.
     - The field is current job data, not deprecated. The backfill is the
       shim: keep it until the next saved-project schema version bump, whose
       migration can stamp ``created_at`` on every job file that lacks it.
   * - UEP searches and display data of schema 7: ``batch_results``,
       ``batch_summary_data`` and ``batch_summary_text`` in each UEP analysis
       state; ``potential_grid``, ``clustering_window_state``,
       ``batch_zpe_completed``, ``isosurface_slider_value``,
       ``isosurface_status_text``, ``isosurface_status_kind``,
       ``slice_status_text`` and ``slice_status_kind``; the retired page keys
       ``probe_point``, ``latest_probe``, ``probe_output``, ``line_start``,
       ``line_end``, ``line_points``, ``line_sample``, ``line_data``,
       ``plane_origin``, ``plane_x``, ``plane_y``, ``plane_points_x``,
       ``plane_points_y``, ``plane_sample`` and ``plane_data``; ``mesh``,
       ``status_text`` and ``status_kind`` in each of ``isosurface_layers``;
       ``sample``, ``status_text`` and ``status_kind`` in each of
       ``slice_planes``; all but ``level_ev`` of a top-level
       ``isosurface_mesh``; and every ``uep_potential_grid`` result
     - ``mufinder.persistence.migrations``
       (``_uep_batch_searches_become_results``, the schema 7 to 8 step); no
       other reader remains
     - Schema 7 kept each UEP batch search in ``ui_state`` and could hold the
       full-cell potential grid as a result, the isosurface meshes and the
       slice samples. The step moves each search into a ``uep_batch_search``
       result as it was saved and drops the rest; see
       `Saved-project schema migrations`_. The window computes the grid,
       meshes and samples again from the density.
     - Migration step, which loading also runs at every schema version: keep
       while schema 7 projects may be loaded, or projects a build from before
       schema 8 has saved. Such a build does not read ``uep_batch_search``
       results: it shows a migrated project with no UEP search and no
       Generation UEP rows, keeps the manifest's version, and saves a search
       it runs in ``ui_state``. Opened again here, that search moves into the
       job's record, replacing the one moved before. Its window writes an empty
       ``batch_results`` whenever it closes, so an empty one removes nothing: a
       search discarded in such a build comes back here.
   * - ``group_relaxed_sites`` provenance action
     - ``provenance.jsonl``; read by ``mufinder.services.journal``
     - A grouping applied to an analysis workspace is recorded as
       ``sites_grouped``, with its sites. Records written as
       ``group_relaxed_sites`` keep their own Journal entry.
     - Provenance is append-only and never rewritten, so the reader stays for as
       long as a project may hold such a record.
   * - Top-level ``isosurface_mesh`` (its ``level_ev``), ``isosurface_level_value`` and
       ``isosurface_color`` in UEP analysis UI state
     - ``uep_analysis_states`` UI state; read by ``UepAnalysisDialog._restore_initial_state``
       when a snapshot has no ``isosurface_layers``
     - A window saved before isosurface layers kept one level and colour. The schema 8
       step keeps only ``level_ev`` of the mesh, and the next save of the window's state
       writes ``isosurface_layers`` instead.
     - Keep the read until a saved-project schema version bump includes a migration that
       wraps the keys into a one-entry ``isosurface_layers`` list.
   * - ``current_tab`` of a window saved with the ``Isosurfaces`` and ``Slices`` tabs or the
       seven tabs before them
     - ``uep_analysis_states`` UI state; read by
       ``UepAnalysisDialog._normalized_visible_tab_index``
     - The window now has ``Batch search`` (0) and ``Potential`` (1), and saves that index.
       A saved 1, 2, 4 or 5 opens ``Potential``, a saved 0, 3 or 6 ``Batch search``, as does
       anything else.
     - Read-side repair of a view setting. Keep until a saved-project schema version bump
       includes a migration that rewrites saved tabs.
   * - ``isosurface_viewer_muons``, ``slice_viewer_muons``, ``isosurface_selected_muon_keys``
       and ``slice_selected_muon_keys``
     - ``uep_analysis_states`` UI state; read by ``UepAnalysisDialog._restored_viewer_muons``
       and ``_restore_initial_state``
     - The two viewers became one, with ``viewer_muons`` and ``selected_viewer_muon_keys``.
       The two lists are shown together, a muon in both once, and the next save writes
       the new keys.
     - Read-side repair. Keep until a saved-project schema version bump includes a migration
       that merges the lists.
   * - ``isosurface_zero_minimum``
     - ``uep_analysis_states`` UI state, written and read by ``mufinder.app.uep_wizard``
     - The key was the ``Set minimum potential to zero`` checkbox, and now says which scale
       the saved ``level_ev`` values and ``slice_saturation_bounds`` are on. ``True`` holds
       them above the grid's minimum. ``False`` or absent holds them on the potential's own
       scale, whose zero is the cell average: they are moved above the minimum when the grid
       is computed, so a surface stays at the potential it was at, and a saturation over the
       whole range becomes the default. It reads ``False`` only until then.
     - Keep until a saved-project schema version bump includes a migration, which needs the
       density to find each job's minimum.
   * - Optional ``visible`` key on ``isosurface_layers`` and ``slice_planes`` entries
     - ``uep_analysis_states`` UI state, written and read by ``mufinder.app.uep_wizard``
     - Each entry in ``isosurface_layers`` and ``slice_planes`` stores a boolean ``visible``
       display flag. Saved states that omit ``visible`` default to ``True`` in
       ``UepAnalysisDialog._restore_initial_state`` so saved surfaces and planes stay visible
       on load, and the next save writes ``visible`` explicitly.
     - Current display key; keep the default-to-``True`` fallback for backwards compatibility
       with saved states created without ``visible``.
   * - ``default_cut_off_*`` / ``default_kpoint_stress_threshold`` keys in
       project UI state
     - Top-level ``ui_state`` (``state.json``); removed by
       ``mufinder.persistence.migrations.drop_retired_ui_state_keys``, which
       ``ProjectService.load_project`` calls on every load
     - Projects saved by earlier releases may carry
       ``default_cut_off_energy``, ``default_cut_off_energy_method``,
       ``default_cut_off_energy_threshold``, ``default_cut_off_force_threshold``,
       ``default_cut_off_stress_threshold`` and
       ``default_kpoint_stress_threshold``, copies of the adopted convergence
       defaults that the project's ``recommended_*`` fields record. They may also
       carry ``_integrity_warnings``, the findings of an integrity check at an
       earlier load, which a save kept so that the warning came back after the
       problem was mended; the findings are now ``ProjectDocument.integrity_warnings``,
       made afresh at each load and never saved. Nothing reads or writes these
       keys. Loading removes them (``RETIRED_UI_STATE_KEYS``), and the next save
       writes ``state.json`` without them.
     - Keep until the next saved-project schema version bump, whose migration
       can drop the keys; then remove the load-time helper.
   * - ``castep/keywords_json_path`` setting pointing outside the
       application-data directory
     - ``mufinder.castep_setup`` / application settings (``QSettings``)
     - Before catalogs were installed as a managed copy, this setting held a
       path the user chose. At startup,
       ``mufinder.castep_setup.apply_saved_castep_environment`` installs a
       complete catalog at such a path as the managed copy and repoints the
       setting at it, once. A path that cannot be adopted (missing, not a
       complete catalog, or the copy cannot be written) stays in the setting
       and is still read; a missing file, or one that is not a keyword catalog
       at all, is reported as the catalog issue.
     - Application setting, not project data. Keep indefinitely: reading an
       unadoptable path costs nothing, and dropping it would silently return
       existing users to the starter catalog.
   * - ``candidate`` muon-site status
     - ``MuonSite.status`` / site entity files; read by
       ``mufinder.persistence.project_codec.site_from_dict`` and
       ``MuonGenerationWidget._display_site_status``
     - Older projects stored freshly generated sites as ``candidate``. Loading
       maps the value to ``generated``, the display shows it as
       ``generated``, and ``mufinder.services.site_generation_service`` still
       treats ``candidate`` as a generated, stageable status
       (``LEGACY_GENERATED_SITE_STATUSES``).
     - Keep until the next saved-project schema version bump, whose migration
       can rewrite ``candidate`` to ``generated`` in every site file.
   * - ``converged_cutoff`` key in convergence-examiner result snapshots
     - Examiner UI state; written and read by
       ``ConvergenceExaminerDialog._serialize_result`` /
       ``_deserialize_result``
     - Cutoff-only snapshots stored the converged value as
       ``converged_cutoff``. Snapshots now write ``converged_value`` and still
       write ``converged_cutoff`` alongside it; loading falls back to
       ``converged_cutoff`` when ``converged_value`` is absent.
     - Keep until the next saved-project schema version bump, whose migration
       can rename the key to ``converged_value``.
   * - ``task_farming_for_job`` / ``retrieve_flags_for_job`` keywords
     - ``JobExecutionController.submit_local_jobs``
     - The two-callback form of ``retrieval_for_job``: one callback returns
       ``(task_farming_enabled, num_farms)`` and the other a mapping of
       ``retrieve_*`` flags. They are read only when ``retrieval_for_job`` is
       ``None`` and are combined into one
       ``mufinder.services.job_artifacts.RetrievalFlags``. The application
       passes ``retrieval_for_job``. Not persisted.
     - Public keyword alias. Keep for one minor release (through 0.6.x); then
       move the remaining test callers to ``retrieval_for_job`` and drop both
       keywords.
   * - ``lattice_frac_to_cart`` / ``lattice_cart_to_frac``
     - ``mufinder.science.site_generation``
     - Public names for the scalar conversions that live in
       ``mufinder.science.lattice``. The ``site_generation`` versions are thin
       wrappers that raise ``SiteGenerationError`` for a malformed or singular
       lattice, which callers in ``mufinder.app``, ``mufinder.services`` and
       ``mufinder.science`` catch. Not persisted.
     - Public import path. Keep until the callers that catch
       ``SiteGenerationError`` around these conversions move to
       ``mufinder.science.lattice`` and ``LatticeError``; then drop both
       wrappers.
   * - ``radius`` / ``convergence_rtol`` keys
     - ``nuclear_relaxation_options`` in the Magnetic Fields form state, read by
       ``NuclearRelaxationDialog``
     - Saved options of projects written when the nuclear sum had a user-set
       radius and tolerance. The dialog ignores both keys and writes options
       without them, and ``NuclearRelaxationOptions`` has no such fields: every
       width uses the fixed sum radius and the analytic tail. Saved results
       keep the numbers they were calculated with until recalculated.
     - Read-side tolerance, no code to remove while the dialog reads named keys
       only. Drop the keys in a migration if a later schema version rewrites
       this form state.
   * - ``convergence_radius_a``
     - ``NuclearRelaxationResult``, ``NuclearWidthTensors`` and their saved
       ``nuclear_relaxation`` results
     - Persisted name kept as it is: it holds the largest radius of the explicit
       sum over the elements.
       The Magnetic Fields dialog
       labels it ``Explicit sum radius (Å)``.
     - Current project data, not deprecated. Rename only with a schema
       migration.
   * - ``structure_to_atoms``
     - ``mufinder.science.nuclear_relaxation``
     - Thin wrapper over ``mufinder.science.ase_bridge.structure_to_ase_atoms``
       that keeps the muon-skipping default, sanitised symbols, recorded
       species labels and ``NuclearRelaxationError``. Imported by the nuclear
       relaxation tests. Not persisted.
     - Public helper alias. Keep for one minor release (through 0.6.x); then
       move the tests to ``structure_to_ase_atoms`` and make the wrapper
       private.
   * - ``ClusterConfig``
     - ``mufinder.cluster_setup``
     - Re-export of ``mufinder.domain.cluster.ClusterConfig``, so the cluster
       record carries no Qt dependency into ``mufinder.services``. MuFinder
       code imports it from the domain module. Not persisted: the ``QSettings``
       keys that ``cluster_setup`` reads and writes are unchanged.
     - Public import alias. Keep for one minor release (through 0.6.x); then
       drop the re-export and its ``__all__`` entry.
   * - ``parse_formatted_density`` / ``parse_castep_pseudopotentials``
     - ``mufinder.science.uep``
     - Thin wrappers over the ``mufinder.castep_io.charge_density`` readers
       that turn ``ChargeDensityInputError`` into ``UepError``. Callers of
       ``load_uep_source`` (the UEP analysis window) and the UEP science
       tests catch ``UepError``. Not persisted.
     - Public import path. Keep until the callers that catch ``UepError``
       around these readers catch ``ChargeDensityInputError`` instead; then
       drop both wrappers.
   * - ``batch_summary_data`` with a retired ``clustering_method``
       (``hier``, ``kmeans``, ``legacy_cartesian_hier``, or none) and
       ``clustering_window_state``
     - The ``grouping`` of a ``uep_batch_search`` result, into which the schema 8
       step moves ``batch_summary_data`` unchanged; read by
       ``mufinder.services.uep_results`` (``regroup_saved_uep_searches``) when a
       project loads and by ``mufinder.app.uep_wizard`` when its window opens
     - Older projects saved the Soprano clustering of a batch search, with its
       ``clustering_hier_t``, ``clustering_kmeans_k``,
       ``clustering_linkage_method``, ``feature_mode`` and ``similarities``, and the
       state of its clustering window. Such a search, or one saved with no grouping,
       is regrouped from its stored results at the default tolerance when the project
       loads, and its selection, which named the old clusters, is dropped. The next
       save writes the new form. A search whose results are malformed, or whose
       structure is gone, keeps what it has and stays a retired summary until it is
       searched again.
     - Read-side repair. Keep until a saved-project schema version bump
       includes a migration that regroups stored searches; the step that moves
       them does not, as the persistence layer cannot reach the science that
       groups them.
   * - ``fractional_position`` of a saved UEP ``selected_muon_site`` that holds the
       job cell's position
     - Magnetic Fields form state in ``ui_state``, repaired on project load by
       ``mufinder.services.magnetic_field_sites``
       (``repair_saved_uep_site_selections``) and on page restore
       (``uep_site_in_host_cell``)
     - A selection saved from a supercell UEP job holds the position in the job cell.
       It carries the result it was chosen from, so while its source job and source
       structure are still in the project its position is worked out again on load
       and restore, as a new option's is, and the next save writes that. Once its
       source job or source structure is gone, or when the selection has no result,
       it keeps its stored position. Stored field, tensor and relaxation results are
       not rewritten: they keep the numbers they were calculated with until
       calculated again.
     - Read-side repair. Keep until a saved-project schema version bump includes a
       migration that rewrites saved selections.
   * - ``batch_selected_row``
     - UEP analysis states in ``ui_state``, read by ``mufinder.app.uep_wizard`` when its
       window opens; dropped by ``mufinder.services.uep_results`` when it regroups a
       stored search
     - Older projects saved the selected row of the batch-search table by position
       rather than by key. Opening the window selects that row's group when the
       state has no ``batch_selected_keys``, and the next save writes the keys.
     - Read-side repair. Keep until a saved-project schema version bump includes a
       migration that turns the row into a key, which needs the search's groups.
   * - ``uep_source`` name prefix
     - ``name_prefix`` of the UEP page's saved form state; read by
       ``mufinder.app.uep_widget``
     - Older projects may hold the job-name prefix ``uep_source``. The page reads it
       as ``uep``, the default, and saves ``uep``. Jobs already named from the old
       prefix keep their names.
     - Read-side repair. Keep until a saved-project schema version bump includes a
       migration that rewrites saved prefixes.
   * - ``batch_optimization_tolerance_ev``
     - UEP analysis states in ``ui_state`` and the ``settings`` of a
       ``uep_batch_search`` result, written and read by ``mufinder.app.uep_wizard``
       and ``mufinder.services.uep_results``
     - The field is ``Force tolerance (eV/Å)``, a gradient norm in eV/Å, and the key
       keeps its older name and holds that value, so saved projects restore it. The
       schema 8 step copies it into the search's settings under the same name.
     - Current key. Rename only with a saved-project schema version bump whose
       migration rewrites both the form state and the stored settings.
   * - ``uep_clusters`` and ``uep_cluster`` persisted method keys
     - ``GenerationRun.method``, ``generate_candidates`` provenance,
       ``MuonSite.generation_method``; ``GENERATION_METHOD_LABELS``
       (``mufinder.domain.models``), ``mufinder.services.generation_runs``,
       ``mufinder.services.project_summary``, ``mufinder.services.uep_results``
     - The Generation method picker, run summaries and Project Home display
       ``UEP sites`` and new generated rows are labelled ``UEP site <n>``,
       while persisted keys remain ``uep_clusters`` (generation method) and
       ``uep_cluster`` / ``uep_cluster_member`` (site ``generation_method``).
       Saved selections labelled ``UEP cluster <n>`` / ``UEP Site <n>`` with
       ``Cluster <n>`` display normalised as ``UEP site <n>`` in Magnetic Fields
       without rewriting stored records.
     - Current project data, not deprecated. Keep persisted keys unchanged
       unless a saved-project schema migration rewrites them.
   * - ``hier`` and ``kmeans`` grouping values on sites, generation runs and
       Journal records
     - ``MuonSite.properties`` of sites made from UEP sites;
       ``GenerationRun.parameters["grouping"]``; ``uep_minima_found`` provenance.
       Read by ``mufinder.services.generation_runs``
       (``_UEP_CLUSTERING_NAMES``) and ``mufinder.services.journal.findings``
       (``_UEP_GROUPING_TEXT``)
     - Sites generated from an older clustering keep the source job, cluster
       index, member index and clustering settings they recorded, and those are
       history, so they are not regrouped. Their methods sentence and Journal entry
       still name the old method, and an old Journal record's ``includes_zpe`` is
       still read. A Magnetic Fields selection saved as ``UEP cluster <n>`` keeps
       that text until it is chosen again, displays normalised as ``UEP site <n>``,
       and still matches today's ``UEP site <n>`` (``same_muon_site`` and
       ``matching_muon_site_index``); ``site_source`` stays ``uep_clustering``.
       Such a site also keeps its ``UEP Cluster <n>`` label, where a new one
       reads ``UEP site <n>``, and the field names ``cluster_index``,
       ``cluster_size``, ``clusters``, ``uep_cluster`` and ``uep_source_key`` stay
       as they are in new records.
     - Current project data, not deprecated. These records say how a past result
       was made and are not rewritten.
   * - ``clusters/<name>/default_queue_name`` without
       ``clusters/<name>/queues``
     - ``mufinder.cluster_setup`` (``load_cluster_configs``)
     - A cluster profile saved before profiles listed queues holds at most one
       queue, ``default_queue_name``, and no ``queues`` key. It loads with an
       empty ``queues`` tuple, so the submission dialog offers that one name
       with no overrides and every resource comes from the profile, as
       before. An ``addqueue`` profile with no queue at all still loads with
       ``redwood``. The setup dialog shows such a profile's queue as one row
       and saves it into ``queues`` the next time the profile is saved.
     - Application setting, not project data. Current behaviour, not
       deprecated: ``default_queue_name`` stays the name of the default queue,
       and a profile with no queues is valid.
   * - ``clusters/<name>/username`` holding ``username`` and
       ``clusters/<name>/jump_username`` holding ``physics_username``
     - ``mufinder.cluster_setup`` (``load_cluster_configs``) and
       ``ClusterSubmissionDialog`` (a project's last cluster submission)
     - The built-in presets once shipped these literal names as values, so a
       profile saved from them never held a real username. Each reads as empty,
       and ``username`` path components of that profile's
       ``default_working_directory`` read as ``{username}``. The next save
       stores the values as read. A profile with any other username keeps its
       directory unchanged. A project's recorded submission with the username
       ``username`` restores neither its username nor its directory.
     - Application setting and ``ui_state`` read-side repair. Keep until the
       next major release.
   * - ``magnetic_structure`` moments with ``coordinate_system: "crystalaxis"``
     - ``mufinder.science.magnetic_structure``
       (``magnetic_model_from_host_spins``)
     - The MCIF importer stores each moment as a Cartesian ``vector`` in μB,
       with ``coordinate_system: "cartesian"`` and the components as written
       in ``source_components`` under ``source_coordinate_system``. A moment
       saved with ``coordinate_system: "crystalaxis"`` holds the file's
       components along the unit lattice directions, so building the magnetic
       model converts it with the host lattice. The per-atom spins such a
       project already stores are not recomputed.
     - Read-side repair. Keep until a saved-project schema version bump
       includes a migration that converts stored crystal-axis moments.
   * - ``magnetic_structure`` moments without ``atom_index`` stored from the
       atom table's spins
     - ``mufinder.science.magnetic_structure``
       (``magnetic_model_from_host_spins``)
     - ``ProjectService.set_host_magnetic_configuration`` writes each moment
       with the ``atom_index`` of its atom. A record saved without the indices
       has a moment only for each atom with a non-zero spin, labelled by
       species and one-based atom number (``Co2``), so its list position is
       not its atom when a zero-spin atom comes first. In a record without
       ``source: "mcif"``, a moment with no ``atom_index`` whose label is
       exactly one atom's species followed by its one-based number goes on
       that atom; any other moment with no index keeps its list position, as
       does every moment with no index in an MCIF record. The stored record is
       not rewritten; the next spin edit writes the indices.
     - Read-side repair. Keep until a saved-project schema version bump
       includes a migration that adds ``atom_index`` to such moments.
   * - ``magnetic_model_from_legacy_structure``
     - ``mufinder.science.magnetic_structure``, also exported from
       ``mufinder.science``
     - Import alias for ``magnetic_model_from_host_spins``, kept for external
       imports. Only the ``mufinder.science`` export and one test that it still
       resolves refer to it. Not persisted. The component ``kind`` value ``legacy_moment``
       and the ``legacy_atom_N`` component ids are unchanged, so saved models
       need no shim.
     - Public import alias. Keep for one minor release (through 0.9.x); then
       drop the alias and its ``mufinder.science`` export.
   * - ``magnetic_field`` records without ``site_source``
     - ``mufinder.services.magnetic_field_results``
       (``field_result_site_source``, ``attach_magnetic_field_results``)
     - A dipolar-field record names the source of the muon site it was
       computed at in ``data["site_source"]``, so fields at an unrelaxed UEP
       site are shown as estimates. A record saved before the key existed
       takes the ``source`` of its form's ``selected_muon_site``, which is the
       site the results were computed at because choosing another site clears
       them. A record whose form has no selected site shows no estimate
       marker. The next calculation writes the key.
     - Read-side repair. Keep until a saved-project schema version bump
       includes a migration that copies the selected site's source into each
       stored ``magnetic_field`` record.
   * - ``magnetic_field``, ``magnetic_dipolar_tensor`` and ``nuclear_relaxation``
       records without ``calculation_version``
     - ``mufinder.services.magnetic_field_results`` (``uses_older_method``,
       ``CALCULATION_METHOD_VERSION``), read by the Magnetic Fields page, its
       dipolar-tensor, nuclear-relaxation and distribution dialogs and, for
       field records, ``mufinder.services.polarisation_simulations``, which
       copies the version
       into each simulation source
     - A calculation writes the method version of its numbers in
       ``data["calculation_version"]``. A record saved before the key existed
       counts as older than any version: it keeps its numbers and shows the
       older-method note until it is recalculated. Saving, reopening or copying
       a record to a workspace never writes the key. An older MuFinder ignores
       the key and drops it on save, which marks the result older again.
     - Current project data, not deprecated. The key is additive and no
       migration may fill it in, because a missing version is what marks a
       result as older.
   * - ``muon_polarisation`` simulation ``sources`` entries without
       ``calculation_version``
     - ``mufinder.services.polarisation_simulations`` (``SimulationSource``,
       ``older_method_sources``)
     - Each source records the method version of its fields when the simulation
       ran, because the stored traces came from those fields whatever has
       happened to them since. An entry saved before the key existed, or from
       fields with no version, counts as older until the simulation is run
       again. An older MuFinder ignores the key.
     - Current project data, not deprecated. The key is additive and no
       migration may fill it in, for the same reason as on the field records.
   * - ``magnetic_field`` distribution entries without ``terms``
     - ``mufinder.science.magnetic_fields``
       (``MagneticFieldDistributionResult.from_json``,
       ``regenerate_phase_samples``), read by the Magnetic Fields results
       table
     - A distribution entry stores ``terms``, ``total_rms_T``, ``applied_T``
       and ``demag_T``, and its ``calculation_parameters`` hold
       ``phase_sampling_seed``, ``component_phase_coefficients`` and
       ``listed_phase_q_rlu``. An entry saved before the first of these keys
       existed loads with empty ``terms`` and ``None`` for the rest; selecting its
       row shows its convergence checks and asks for a recalculation instead of a
       breakdown, and ``regenerate_phase_samples`` refuses it. One without
       ``listed_phase_q_rlu`` sampled no exact phases, and
       ``regenerate_phase_samples`` rebuilds it with none. The next calculation
       writes the keys. Nothing is recomputed on load.
     - Read-side repair. Current behaviour for any entry without the keys;
       keep until a saved-project schema version bump includes a migration
       that drops such entries or the page stops reading them.
   * - ``multiplicity``, ``members`` and ``group_mean_magnitude_T`` on
       ``magnetic_field`` result entries
     - ``mufinder.science.magnetic_fields`` (``MagneticFieldResult``,
       ``MagneticFieldGroupMember``, ``MagneticFieldDistributionResult``,
       ``MagneticFieldDistributionMember``, ``group_commensurate_field_results``,
       ``group_incommensurate_field_distributions``),
       ``mufinder.science.polarisation`` (``expand_grouped_field_results``),
       ``mufinder.services.polarisation_simulations``,
       ``mufinder.science.field_histograms``
     - Grouped symmetry-orbit and commensurate-translation results record
       ``multiplicity`` (positive integer count of equivalent images represented
       by the group) and ``members`` (per-image site label, fractional position,
       and full vector/term breakdown for commensurate entries or compact
       ``fields_T_harmonics``—and optional per-member sampling parameters or
       legacy raw/factorised samples—for distribution entries). On commensurate
       results, ``magnitude_T`` always equals ``|total_T|`` of the displayed
       representative vector; when grouped members span a non-zero magnitude
       spread (> ``1e-9 T``), ``group_mean_magnitude_T`` records the group mean
       separately. Legacy entries saved without ``multiplicity`` or ``members``
       load with ``multiplicity = 1`` and empty ``members``.
     - Current project data, not deprecated. Keep the read defaults for entries
       without ``multiplicity`` or ``members`` while older projects may be loaded.
   * - Deprecated fractional ``tolerance`` keyword on
       ``find_equivalent_muon_sites``
     - ``mufinder.science.magnetic_fields.find_equivalent_muon_sites``
     - ``find_equivalent_muon_sites`` now merges near-coincident symmetry images
       by nearest-image Cartesian distance via ``merge_tolerance_ang`` (in Å,
       default ``0.05`` Å). Passing the legacy ``tolerance`` keyword (a
       fractional-coordinate distance, not Å) remains accepted for backward
       compatibility, emits ``DeprecationWarning`` and delegates to the legacy
       fractional deduplication path; passing both ``merge_tolerance_ang`` and
       ``tolerance`` raises ``MagneticFieldError``. Not persisted.
     - Deprecated public keyword alias. Keep for one minor release or until the
       next major release, whichever comes first; then drop ``tolerance``.
   * - Retired Magnetic Fields ``applied_field_T`` / ``applied_field`` form
       settings; legacy ``applied_T`` in stored field results
     - ``ui_state["magnetic_field_form"]``, saved workspaces;
       ``mufinder.services.magnetic_field_settings``
       (``RETIRED_CALCULATION_SETTING_KEYS``),
       ``mufinder.science.magnetic_fields``
       (``MagneticFieldOptions.applied_field``, ``MagneticFieldResult.from_json``,
       ``MagneticFieldDistributionResult.from_json``),
       ``mufinder.services.polarisation_simulations``,
       ``mufinder.app.magnetic_field_widget``
     - Magnetic Fields calculates internal fields only, leaving Polarisation as
       the single home for external applied fields. Saved forms holding
       ``applied_field_T`` or ``applied_field`` ignore those keys on load and do
       not write them back. ``MagneticFieldOptions.applied_field`` remains
       defaulted to ``(0, 0, 0)`` in the low-level science API for backward
       compatibility. Legacy saved field results carrying non-zero ``applied_T``
       (and legacy provenance records with ``applied_field_T``) remain readable:
       their ``Applied`` row still appears in the field breakdown and Polarisation
       simulates them unchanged; zero ``Applied`` rows are omitted from
       internal-field breakdowns.
     - Read-and-drop for form keys; read-side compatibility for legacy non-zero
       ``applied_T`` payloads. Keep until a schema migration retires stored
       applied-field results.
   * - ``include_equivalent_sites`` absent from Magnetic Fields form state
     - ``ui_state["magnetic_field_form"]``, saved workspaces;
       ``mufinder.app.magnetic_field_widget``
     - New calculations and forms saved without ``include_equivalent_sites``
       default to ``true`` (expanding the site's symmetry orbit with a 0.05 Å
       nearest-image merge without snapping and grouping unique ``|B|`` values
       within 0.25 mT). Saved forms that explicitly record ``false`` keep
       ``false`` on load.
     - Settings read default. Keep while forms without the key may be loaded.
   * - ``fields_T_harmonics``, ``fields_T_factors`` and ``fields_T`` of a
       ``magnetic_field`` distribution entry
     - ``mufinder.science.magnetic_fields`` (``FieldHarmonicDecomposition``,
       ``MagneticFieldDistributionResult``, ``distribution_fields_from_json``,
       ``distribution_has_samples``), read by the Magnetic Fields results
       table, Polarisation sources and the non-finite field check
     - New distribution entries store compact harmonic coefficients under
       ``fields_T_harmonics`` (``offset_T``, ``continuous_cos_T``,
       ``continuous_sin_T``, ``listed_cos_T``, ``listed_sin_T``) together with
       the deterministic phase-sampling parameters in
       ``calculation_parameters`` (``phase_basis_rlu``, ``listed_phase_q_rlu``,
       ``component_phase_coefficients``, ``phase_sample_count``,
       ``phase_sampling``, ``phase_sampling_seed``), from which ``fields_T`` is
       evaluated bit for bit on the same math runtime and deterministically to
       float64 machine precision across platforms. Legacy entries storing
       ``fields_T_factors`` (``continuous_T`` and ``listed_T``) or raw
       ``fields_T`` arrays remain readable through
       ``distribution_fields_from_json`` and ``distribution_has_samples``.
     - Current project data for ``fields_T_harmonics``; read-side compatibility
       for legacy ``fields_T_factors`` and ``fields_T`` entries. Keep the legacy
       readers until a saved-project schema version bump drops or rewrites older
       distribution entries.
   * - Retired Magnetic Fields numerical and approximant settings keys and
       aliases (``supercell``, ``phase_lookup_angles``,
       ``incommensurate_samples``, ``phase_sampling``, ``histogram_bins``,
       ``use_commensurate_approximants``, ``approximant_tolerance``,
       ``approximant_max_period``, ``nangles``, ``phase_sample_count``,
       ``monte_carlo``, ``random``)
     - ``mufinder.services.magnetic_field_settings``
       (``MagneticFieldCalculationSettings.with_state``,
       ``RETIRED_CALCULATION_SETTING_KEYS``, ``phase_sampling_label``) and
       ``mufinder.science.magnetic_fields`` (``regenerate_phase_samples``)
     - Lattice-sum sphere radius (100 Å with box-margined plane-height cells),
       exact harmonic phases, dimension-matched grid/Sobol sampling and
       automatic histogram bin counts are chosen automatically and recorded with
       each calculated result. Saved forms containing any of the retired
       numerical or commensurate-approximant keys load cleanly and ignore them;
       saving the form writes only the active contact-shell keys
       (``contact_nnn``, ``contact_rcont``). Legacy ``monte_carlo`` / ``random``
       sampling names remain readable in stored distribution results and journal
       records via ``regenerate_phase_samples`` and ``phase_sampling_label``.
     - Read-side ignore for retired form keys; keep until a saved-project schema
       version bump migrates the Magnetic Fields form out of ``ui_state`` and
       strips retired keys.
   * - ``magnetic_field`` commensurate entries without
       ``calculation_parameters``, and Magnetic Fields form state without
       ``contact_nnn`` or ``contact_rcont``
     - ``mufinder.science.magnetic_fields`` (``MagneticFieldResult.from_json``)
       and ``mufinder.app.magnetic_field_widget`` (the form-state restore)
     - A commensurate entry records the ``contact_coupling``, ``nnn`` and
       ``rcont`` its contact term used in ``calculation_parameters``, and the
       form state saves the contact shell as ``contact_nnn`` and
       ``contact_rcont``. An entry saved before the key existed loads with
       empty ``calculation_parameters``; its fields were computed with
       ``muesr``'s shell of 2 ions within 10 Å. A form without the keys, or
       with values outside the dialog's ranges, takes those defaults. The
       next calculation writes the keys. ``contact_shell_warnings`` is
       written only when a site's shell splits a tie, so an entry without it,
       including one saved before it existed, shows no tie warning.
     - Read-side repair. Current behaviour for any entry or form without the
       keys; keep until a saved-project schema version bump includes a
       migration that writes the default shell into stored entries and forms.
   * - ``w1_entanglement_witness`` result payloads without ``w1_definition``
     - ``mufinder.services.quantum_results`` (``w1_from_result_data``), read
       by the Quantum Corrections results table
     - A quantum-phonon result stores the ``w1`` witness with
       ``w1_definition: "participation_minus_3"``, the ``P - 3`` definition
       of Gomilšek et al. A payload without ``w1_definition`` holds the value
       as ``-sqrt(3 - P)``, so the witness shown is recomputed as the summed
       ``participation`` of its ``muon_zpe_modes`` minus 3. When the payload
       has no usable ``muon_zpe_modes`` the stored value is shown as it is.
       The stored value is never rewritten.
     - Read-side repair. Keep until a saved-project schema version bump
       includes a migration that rewrites the stored witness of each
       quantum-phonon result, or indefinitely.
   * - Relaxed structures without ``atomic_spins`` in a project stored below
       schema 6
     - ``mufinder.services.relaxed_structure_spins``
       (``backfill_relaxed_structure_spins``), called by
       ``ProjectService.load_project``
     - The job-file half of the 5 to 6 step (see the table below), which a
       payload migration cannot do because it never sees the job folders.
     - Keep while schema 5 projects may still be opened, or indefinitely.
   * - ``no_demag`` / ``off`` / ``plate`` demagnetizing-shape values
     - Magnetic Fields form state (``demag_shape`` in ``ui_state``), read by
       ``MagneticFieldWidget.set_form_state``;
       ``MagneticFieldOptions.demag_shape``
       (``mufinder.science.magnetic_fields``); ``DemagnetizingSample.shape``
       (``mufinder.science.demagnetization``)
     - The page writes ``none``, ``sphere``, ``infinite_plate`` or an advanced
       sample shape. A saved form and a saved sample read ``no_demag`` and
       ``off`` as ``none`` and ``plate`` as ``infinite_plate``; calculation
       options read ``plate`` as ``infinite_plate`` and refuse ``no_demag``
       and ``off`` as unknown shapes, as they always have. A form or sample
       saved under those names loads with the same demagnetizing correction.
     - Read-side alias. Keep until a saved-project schema version bump
       includes a migration that rewrites the three values in stored form
       states and samples.
   * - Comparison-table metric keys without a definition
       (``similarity_score``, ``mean_displacement``, ``delta_a_pct``,
       ``delta_b_pct``, ``delta_c_pct``, ``delta_volume_pct``,
       ``mean_bond_length_diff``, ``max_bond_length_diff``,
       ``mean_bond_angle_diff``, ``coordination_changes``,
       ``topology_preserved``)
     - ``ComparisonTable.result_data``; read by
       ``mufinder.app.comparison_export`` (``table_metric_definitions``) for
       the comparison table widget and the CSV export
     - A saved table names its metrics by key. The widget and the export show
       the keys that ``mufinder.science.structure_metrics`` still defines, with
       the current label, unit, group and tooltip, and skip every other key,
       so a table holding these keys opens with its lattice, displacement and
       space-group rows. A saved ``space_group`` value shows its stored text
       (such as ``Match (P4_2/mnm)``) under ``Space group``. The stored payload
       is never rewritten.
     - Read-side skip. Keep while projects holding such tables may be opened,
       or until a saved-project schema version bump includes a migration that
       drops the keys from stored tables.
   * - ``metric_definitions`` key of a comparison table
     - ``ComparisonTable.result_data``; read by
       ``mufinder.app.comparison_export`` (``table_metric_definitions``)
     - A new table stores values only and names its metrics by the keys of
       its values. A table saved with a ``metric_definitions`` list, whose
       entries carry each metric's label, unit, group and help text, still
       opens: only each entry's ``key`` is read, and everything else comes
       from ``mufinder.science.structure_metrics``. The stored list is not
       rewritten, so it stays in the file until the table is generated again.
       Tables carry no format marker. A table that holds supercell lattice
       values, saved before those rows were read per host cell, is recognised
       by a ``supercell_matrix`` that is not the identity in a column and no
       ``shown per host cell`` note in its ``warnings``.
     - Read-side shim. Keep while projects holding such tables may be opened,
       or until a saved-project schema version bump includes a migration that
       drops the key from stored tables.
   * - ``supercell_matrix`` project field
     - ``Project``; read by ``mufinder.services.supercell_assets``
       (``supercell_editor_seed_matrix``)
     - Nothing writes the field: new projects keep the identity, and a project
       that holds another matrix keeps it through saves. It seeds the Supercell
       Editor only when the active host has no saved supercell. The Supercell
       Editor otherwise seeds from the most recently saved cell.
     - Read-side shim. Keep while projects holding a non-identity value may be
       opened, or until a saved-project schema version bump includes a migration
       that drops the field.
   * - ``owner_workflow_stage`` and ``saved_at`` of ``supercell_asset``
     - ``Structure.properties``; read by ``mufinder.services.supercell_assets``
       (``supercell_asset``)
     - ``owner_workflow_stage`` is null for a cell saved from the Host Structure
       page. A release before null owners does not read such a cell as a saved
       supercell: it offers the cell as a host to promote, and a sweep that
       selected it falls back to the unit cell with no warning, permanently once
       the project is saved there. A named owner is provenance only: it no longer
       limits which workflows share the cell.
       A cell with no ``saved_at`` counts as older than any cell that has one;
       among cells without it, the first by name counts as the most recent.
       A copy that an older project made for another workflow stays in the
       library as an ordinary cell, with its ``source_asset_structure_id``.
     - Current project data, not deprecated. Additive with defaults, so no
       migration.
   * - Site-generation method aliases (``random_generation``,
       ``attach_muon_to_element``, ``attach_to_element``,
       ``custom_coordinates``, ``custom``, ``uep_cluster``)
     - Generation page form state (``method`` in ``ui_state``); read by
       ``MuonGenerationWidget._normalize_method_key``
       (``mufinder.app.muon_generation_widget``)
     - The form writes ``random``, ``near_element``, ``manual`` or
       ``uep_clusters``. Saved form states carrying one of the older method
       names normalise to the canonical key on restore and save the canonical
       key on the next edit.
     - Read-side alias. Keep until a saved-project schema version bump
       rewrites saved Generation form states.
   * - Random-generation mode aliases (``mode`` key; ``distance``, ``spacing``,
       ``number`` and ``target_count`` values)
     - Site-generation request parameters; read by
       ``mufinder.services.site_generation_service``
       (``_random_selection_mode``)
     - Canonical requests pass ``selection_mode`` as ``separation`` or
       ``count``. ``_random_selection_mode`` also accepts ``mode``, maps
       ``distance`` and ``spacing`` to ``separation`` and ``number`` and
       ``target_count`` to ``count``, and defaults to ``count`` when ``count``
       is present without a mode key.
     - Read-side parameter alias. Keep while external scripts or saved
       parameter payloads may pass the older names.
   * - Element-attachment parameter aliases (``max_candidates_per_atom`` and
       ``count`` for ``muons_per_atom``; ``shell_min`` for ``bond_distance``
       in saved forms)
     - Site-generation request parameters and Generation form state; read by
       ``mufinder.services.site_generation_service`` (``_muons_per_atom``) and
       ``MuonGenerationWidget.set_form_state``
       (``mufinder.app.muon_generation_widget``)
     - Current payloads write ``muons_per_atom`` and ``bond_distance``. Both
       ``_muons_per_atom`` and ``set_form_state`` accept
       ``max_candidates_per_atom`` and ``count`` as fallbacks for
       ``muons_per_atom``. ``shell_min`` is a saved-form fallback read only by
       ``set_form_state`` (``site_generation_service._generate_attached_element_sites``
       reads ``bond_distance`` only). Saved forms write the current keys on the
       next save.
     - Read-side alias. Keep until a saved-project schema version bump
       rewrites saved Generation form states.
   * - ``uep_batch_cluster`` site generation method
     - ``MuonSite.generation_method``; read by
       ``mufinder.services.site_generation_service``
       (``uep_site_coordinate_warning`` and duplicate-site detection),
       ``mufinder.services.generation_runs`` (``_UEP_SITE_METHODS``),
       ``mufinder.services.project_survey`` and
       ``MuonGenerationWidget._display_generation_method``
     - Early UEP-generated sites recorded ``generation_method`` as
       ``uep_batch_cluster`` where new sites record ``uep_cluster`` or
       ``uep_cluster_member``. Such sites still load, group under ``UEP sites``,
       display as ``UEP`` and participate in duplicate-site and coordinate-frame
       checks (see also the note below on Magnetic Fields).
     - Read-side alias. Keep while projects with early UEP starts may be
       opened, or until a saved-project schema migration rewrites the method.
   * - ``fractional`` / ``cartesian`` fallback keys alongside
       ``fractional_position`` / ``cartesian_position``
     - UEP cluster selection and Generation table row dicts; read by
       ``mufinder.services.site_generation_service`` and
       ``mufinder.app.muon_generation_widget``
     - Generation rows carry ``fractional`` / ``cartesian``, while UEP cluster
       selections carry ``fractional_position`` / ``cartesian_position`` (with
       fallback to ``fractional`` / ``cartesian``). Both readers accept either
       pair so saved or scripted selections and table rows continue to resolve.
     - Read-side payload alias. Keep until selection and row dicts share one
       typed contract.
   * - ``selected_sources`` absent from a Quantum Corrections or Hyperfine
       Coupling definition's ``configuration``
     - ``mufinder.services.source_candidates`` (``selected_source_keys``,
       ``relaxed_site_row_keys``)
     - A relaxed-site page lists the sites chosen for it with ``Add sites…``
       (``selected_sources``) and every site it has a job for. A definition
       saved without the key lists exactly its sites with a job; a site its
       ``sources`` stored that never ran is not listed, nor counted as a use
       in the Site catalogue. Nothing is migrated and the schema is unchanged.
     - Current project data, not deprecated.
   * - ``ui_state["downstream_show_every_relaxed_site"]``
     - Project ``ui_state``; ``mufinder.persistence.migrations``
       (``RETIRED_UI_STATE_KEYS``)
     - Retired. All downstream workflows (Hyperfine Coupling, Quantum
       Corrections, Magnetic Fields and Energy Barriers) pick sites from the
       shared Site catalogue rather than toggling a per-workflow "Show every
       relaxed site" scope. ``drop_retired_ui_state_keys`` drops this key on
       project load.
     - Keep in ``RETIRED_UI_STATE_KEYS`` while older projects may be loaded;
       production code never writes this key.
   * - ``PinnedSitesScopeBar`` (``mufinder.app.pinned_sites_scope``) and
       ``DownstreamSiteScope`` / ``downstream_site_scope`` /
       ``show_every_relaxed_site`` / ``set_show_every_relaxed_site`` /
       ``ENERGY_BARRIERS_SCOPE`` / ``pinned_sites_notice``
       (``mufinder.services.muon_sites_summary``)
     - ``mufinder.app``; ``mufinder.services.muon_sites_summary``;
       ``mufinder.services.energy_barrier_names``
     - Removed. Energy Barriers picks equilibrium endpoints through
       ``MuonSitesDialog`` and names hops directly from ``StoppingSite``
       records via ``stopping_sites.site_record_names``.
     - Removed; no compatibility shim needed.
   * - ``pseudo_spin_density_bohr3`` and ``pseudo_contact_field_T`` in a
       ``castep_hyperfine`` result's ``data``
     - Saved ``Result`` payloads; ``mufinder.services.hyperfine_results``,
       ``mufinder.app.workflow_controllers.hyperfine_coupling``
     - ``castep_hyperfine`` results store CASTEP's PAW-reconstructed ``magres``
       coupling and contact-shell inputs without pseudo spin density fields.
       Saved results carrying ``pseudo_spin_density_bohr3`` or
       ``pseudo_contact_field_T`` load cleanly and both keys are ignored by the
       view and the Magnetic Fields hand-off.
     - Ignored data; no schema migration is required.

Saved-project schema migrations
-------------------------------

``project.json`` records the ``schema_version`` a project was saved at, and
every save writes ``PROJECT_SCHEMA_VERSION`` (``mufinder.domain.models``).
``ProjectService.load_project`` passes the manifest and the raw entity payloads
to ``mufinder.persistence.migrations.migrate_project_payloads`` before it
builds any domain object. That function applies one step per version, from the
stored version up to the current one, and sets the manifest's version to the
result. The entity files a step changed are left out of the dirty-tracking
cache, so the next save rewrites them together with the new manifest version.
Provenance is history: no step rewrites it, and readers of provenance accept
every name a record was ever written with. A project saved at the current
version or a newer one is loaded as it is. A manifest without
``schema_version`` is read as schema 1.

A save that advances the stored schema commits a synced, atomic
``.migration-save.json`` redo plan before changing canonical metadata. Only
changed or missing entities and UI state are included; calculation outputs
and provenance are not copied. The manifest is written last and the journal
is removed only after the whole plan succeeds. Loading and retrying a save
finish a pending plan before reading project metadata or deciding which
files to skip. Recovery writes already-migrated values, so repeated recovery
cannot repeat unit conversions or create duplicate migrated results.

A failed journal creation leaves canonical metadata untouched. A failure
after journal creation leaves the plan available for retry. A malformed or
unsupported journal refuses recovery before changing files; restore a complete
backup and retain the journal for diagnosis. Filesystem failures during replay
report the project path and ask the user to resolve the error and reopen or
retry saving. The existing platform-dependent directory-sync policy applies.
This recovery covers saves that advance the schema; ordinary saves retain
their per-file atomic-write behaviour.

.. list-table::
   :header-rows: 1
   :widths: 12 44 44

   * - Step
     - Payloads changed
     - Readers that rely on it
   * - 1 to 2
     - Convergence-cutoff and convergence-k-point definitions
       (``calculations`` entities with ``workflow_stage``
       ``convergence_cutoff`` or ``convergence_kpoint``). Schema 1 stored the
       sweep in ``parameters.configuration`` under both ``sweep_values`` and
       the legacy ``cutoff_energies`` key, and read a cutoff sweep from
       ``cutoff_energies`` first. The step moves the values that reader used
       into ``sweep_values`` and removes ``cutoff_energies``.
     - ``deserialize_convergence_config`` and
       ``remove_cutoff_from_definition`` read only ``sweep_values``;
       ``ConvergenceConfig`` has no ``cutoff_energies`` field. The journal
       counts a ``configure_convergence_cutoff`` record's cutoffs from
       ``sweep_values``, else from ``cutoff_energies``. The widget form state
       (``ui_state["convergence_form"]``) is not part of the step and keeps its
       own ``cutoff_energies`` key; see :doc:`/architecture`.
   * - 2 to 3
     - Muon sites (``sites`` entities). Schema 2 stored a site's generated
       position as ``fractional_position`` / ``cartesian_position`` and kept
       it unchanged after relaxation. The step renames the keys to
       ``initial_fractional_position`` / ``initial_cartesian_position``. A
       site whose ``relaxation_run_id`` names a run with a result recording
       ``muon_final_fractional_position_host`` gains that triplet as
       ``relaxed_fractional_position``; other sites have none.
     - ``site_from_dict`` reads only the new keys, and
       ``MuonSite.current_fractional_position`` reads
       ``relaxed_fractional_position``. Muon-relaxation completion sets the
       relaxed position and removing the run's records clears it, so after
       the step every relaxed site carries it when its result does.
   * - 3 to 4
     - Results (``results`` entities) and the Magnetic Fields form state in
       ``ui_state``: ``magnetic_field_form`` for the page and the ``form`` of
       each entry in ``magnetic_field_workspaces``. Schema 3 kept the latest
       field, dipolar-tensor and nuclear-relaxation results inline in those
       forms under ``magnetic_field_results``, ``dipolar_tensor_results`` and
       ``nuclear_relaxation_results``. The step removes the three keys from
       every form and turns each non-empty value into a result entity of type
       ``magnetic_field``, ``magnetic_dipolar_tensor`` or
       ``nuclear_relaxation`` with no ``calculation_run_id``, whose
       ``data["owner"]`` is ``magnetic_fields`` for the page or the workspace
       id. A workspace without an id has no owner and keeps its form.
     - ``mufinder.services.magnetic_field_results`` reads the page's results
       only from result records and never from the persisted form; the
       project survey reads a workspace's field results from its record.
       ``migrate_project_payloads`` receives ``ui_state`` and reports it
       changed, so the next save rewrites ``state.json``.
   * - 4 to 5
     - Dipolar-tensor results (``results`` entities of type
       ``magnetic_dipolar_tensor``). Schema 4 stored ``muesr``'s tensor under
       ``dipolar_tensor_T_per_muB`` without converting it from ``Å⁻³``. The
       step multiplies every numeric ``3 x 3`` tensor in ``data["results"]``
       by :math:`\mu_0 \mu_B / (4\pi\,\text{Å}^3) = 0.9274` T/μB and leaves
       any other entry as it is. A schema 3 project reaches this step after
       its inline tensors have become records, so they are converted too.
     - The dipolar tensor dialog reads ``dipolar_tensor_T_per_muB`` as T/μB,
       and ``calculate_dipolar_tensors_for_atoms`` applies the same factor to
       new tensors. Saved commensurate field results are not rewritten.
   * - 5 to 6
     - Relaxed structures (``structures`` entities). Schema 5 did not store a
       relaxation's ``SPIN=`` values on its relaxed structure. They live in the
       job folders, which payloads cannot reach, so the payload step changes
       nothing; ``ProjectService.load_project`` instead calls
       ``backfill_relaxed_structure_spins`` for a project stored below schema
       6. Each structure a pristine or muon relaxation job derived (through
       ``source_job_id`` or its run's ``derived_structure_ids``) and that has
       no ``atomic_spins`` key gains the nonzero ``SPIN=`` values of that job's
       ``-out.cell``, else its input ``.cell``, when the file has the
       structure's atom count. Those structures are rewritten by the next
       save. A structure whose job files are gone, or whose run had no spins,
       keeps no key and is not checked again once the project is saved at
       schema 6.
     - ``workflow.bridge.structure_to_spec`` prefers ``atomic_spins``, so the
       ``.cell`` export and every job started from a relaxed structure write
       the run's spins. Relaxation completion stores them for new runs.
   * - 6 to 7
     - Jobs and calculation runs (``jobs`` and ``runs`` entities). Schema 6
       stored nine job statuses and a ``failure_reason``. The step
       (``legacy_job_state``) stores four: ``submitting``, ``queued``,
       ``running`` and ``retrieving`` become ``active`` with that
       ``activity``; ``stopped`` and ``failed`` become ``ended`` with their
       ``failure_reason`` as ``end_reason``, or ``unknown`` when none (or one
       schema 6 did not know) was recorded; ``cancelled`` becomes ``ended``
       with ``end_reason`` ``cancelled``; ``defined`` and ``completed`` keep
       their names. ``failure_reason`` is removed. A run keeps only its
       status, mapped the same way. A payload whose status schema 6 did not
       store is left as it is, and a run without a status is not touched.
       Provenance keeps the words it was written with.
     - ``job_from_dict`` and ``run_from_dict`` read only the four states, and
       a job state this build does not know refuses to load rather than being
       guessed. A build from before schema 7 cannot open a project a schema 7
       build has saved: it does not know ``active`` or ``ended``.
   * - 7 to 8
     - UEP batch searches (new ``results`` entities of type
       ``uep_batch_search``), ``uep_potential_grid`` results, and the UEP
       analysis states in ``ui_state["uep_analysis_states"]``. Each state with
       a non-empty ``batch_results`` becomes one result whose ``data`` holds
       ``source_job_id`` (the state's key), ``settings`` (``gw_factor`` and the
       ``batch_*`` form values the state holds, which it keeps), ``results``
       (``batch_results``), ``grouping`` (``batch_summary_data``, or ``None``)
       and ``log`` (``batch_summary_text``), moved without recomputing
       anything. Its ``calculation_run_id`` is the job's run with the highest
       ``run_index``, or ``None``. Results are created in the states' order,
       a microsecond apart. A record already stored for the job keeps its id
       and takes the state's search; an empty ``batch_results`` leaves the
       record as it is. Loading runs the step at every schema
       version too, as a build from before schema 8 keeps the manifest's
       version when it saves. The step removes those three keys, the
       other keys listed in the ledger row for schema 7 UEP data, the meshes
       and samples, and every ``uep_potential_grid`` result. A state that is
       not a mapping, or whose results, grouping, log, layers, planes or mesh
       have another type, is left as it is. The whole move is made in memory
       and written by the next save, through the migration journal.
     - ``mufinder.services.uep_results`` reads searches only from their
       records, and ``regroup_saved_uep_searches`` then regroups a moved search
       with a retired or missing grouping, as loading did before the step.
       The analysis window, Generation, Magnetic Fields, the project survey
       and the project summary read the records. A build from before schema 8
       loads a schema 8 project without its searches; see the ledger.
   * - 8 to 9
     - Relaxation-analysis workspaces (new ``analysis_workspaces`` entities
       under ``entities/analysis_workspaces/*.json``), pinned Muon Sites
       summary snapshots (``Project.muon_sites_summary`` in ``project.json``),
       and display-only workspace view state
       (``ui_state["relaxation_analysis_view_states"]``). Each workspace mapping
       in ``ui_state["relaxation_analysis_workspaces"]`` becomes one durable
       entity carrying ``id``, ``name``, ``charge_state``, ``host_structure_id``,
       ``job_ids``, ``clustering``, ``position`` (preserving tab order) and
       ``created_at``, while non-default ``show_shifted_positions``,
       ``viewer_state`` and ``displacement_state`` move to
       ``ui_state["relaxation_analysis_view_states"][id]``. Non-UUID legacy
       workspace ids map deterministically via ``uuid5`` (blank/missing ids get
       ``uuid4``), and matching ``workspace_id`` references in
       ``muon_sites_summary``, ``relaxation_analysis_view_states`` and
       ``active_relaxation_analysis_workspace_id`` are updated together. Each
       mapping in ``ui_state["muon_sites_summary_snapshots"]`` moves into
       ``manifest["muon_sites_summary"]`` so that an existing usable manifest
       snapshot for a charge state takes precedence, while a malformed or
       unusable manifest entry is replaced by a recoverable legacy pin. Both
       legacy ``ui_state`` keys are removed when
       they hold a list or mapping; malformed containers of other types are left
       as they are. Loading runs ``move_analysis_workspaces_and_summary`` at
       every schema version too, as a pre-schema-9 build keeps the manifest's
       version when saving to ``ui_state``; an empty legacy workspace list never
       removes existing durable workspaces. The whole move happens in memory and
       persists on the first save through the migration journal.
     - ``mufinder.services.analysis_workspaces`` assembles and splits durable
       ``ProjectDocument.analysis_workspaces`` entities and
       ``ui_state["relaxation_analysis_view_states"]`` behind the workspace dict
       shape; ``mufinder.services.muon_sites_summary`` reads and writes
       ``Project.muon_sites_summary`` (the retired
       ``downstream_show_every_relaxed_site`` key in ``ui_state`` is dropped on
       load by ``drop_retired_ui_state_keys``). Project summary,
       project survey, magnetic-field site options and imported-relaxation
       removal all read through those services rather than ``ui_state``. A build
       from before schema 9 loads a schema 9 project without its workspaces or
       summary pins, and saving in that older build permanently drops
       ``Project.muon_sites_summary`` from ``project.json`` (because schema 8
       decodes the manifest without that field and rewrites ``project.json`` on
       save, unlike unknown ``entities/analysis_workspaces/*.json`` files which
       stay on disk); do not save a schema 9 project in an older build without a
       backup.
   * - 9 to 10
     - Muon Sites summary pins (``Project.muon_sites_summary`` in
       ``project.json``) and new ``stopping_sites`` entities under
       ``entities/stopping_sites/*.json``. Schema 9 froze a copy of the pinned
       analysis's sites in each pin (``sites``). The step keeps each pin's
       ``SUMMARY_PIN_KEYS`` and drops its ``sites`` copy; a pin that is not a
       mapping is left as it is. The records are not built here: they need the
       project's relaxation jobs, runs, results and site eligibility, which only
       the services layer reads, so ``ProjectService.load_project`` runs
       ``reconcile_stopping_sites`` on the decoded project at every schema
       version. That reconcile builds the records, sets ``pinned`` on the
       pinned analysis's records, refreshes each pin's ``grouping`` from its
       analysis, and drops a pin whose analysis is missing or holds no grouping.
       The summary then shows the analysis's current grouping, not the frozen
       copy. The records and the reshaped manifest are written by the next save,
       through the migration journal.
     - ``mufinder.services.muon_sites_summary`` reads the pinned sites from
       the records (``pinned_muon_sites``, ``validated_muon_sites_summary_snapshot``),
       and the project summary counts them. A build from before schema 10 loads
       a schema 10 project with every pin empty, and saving there keeps the
       pins without sites; do not save a schema 10 project in an older build
       without a backup.
   * - 10 to 11
     - Durable Magnetic Fields entities under
       ``entities/magnetic_structures/*.json``,
       ``entities/magnetic_samples/*.json``, and
       ``entities/magnetic_field_rows/*.json``, plus re-associated
       ``Result`` ownership and ``muon_polarisation`` simulation source owners.
       ``manifest["magnetic_structure"]``, each structure's
       ``properties["magnetic_structure"]``, and each workspace's
       ``magnetic_structure`` are deduplicated by host and canonical JSON into
       ``SavedMagneticStructure`` records. Non-``none`` demagnetizing samples
       from ``ui_state["magnetic_field_form"]`` and
       ``ui_state["magnetic_field_workspaces"]`` are deduplicated by host and
       canonical JSON into ``SavedSample`` records. Non-empty main-page forms
       (those with a selected site, a magnetic structure, or owned results) and
       each identified workspace become ``MagneticFieldRow`` records linked to
       matching ``StoppingSite`` records (or manual fractional coordinates)
       with ``include_distortion`` restricted to relaxation-backed sites whose
       relaxed ``Structure`` exists. Owned ``magnetic_field``,
       ``magnetic_dipolar_tensor``, ``nuclear_relaxation``, and standalone
       ``muon_polarisation`` results, together with ``muon_polarisation``
       simulation ``sources[*]["owner"]`` and ``ui_state["polarisation_form"]``
       source owners, are re-associated to ``magnetic_field_row:<row.id>``
       while keeping every ``Result.id`` and ``record_id`` intact. ``ProjectService.load_project`` runs
       ``finalize_migrated_magnetic_field_entities`` after
       ``reconcile_stopping_sites`` to normalize raw host-spin models and
       samples, resolve ``StoppingSite`` links, enforce the relaxed-structure
       invariant, and stamp ``calculated_fingerprint`` on rows that already
       own a ``magnetic_field`` result. Legacy ``ui_state["magnetic_field_form"]``
       and ``ui_state["magnetic_field_workspaces"]`` keys remain readable.
     - ``mufinder.services.magnetic_structures``,
       ``mufinder.services.magnetic_samples``, and
       ``mufinder.services.magnetic_field_rows`` manage the durable entities;
       ``mufinder.services.magnetic_field_results`` and
       ``mufinder.services.polarisation_simulations`` resolve both
       ``magnetic_field_row:<row.id>`` and legacy owners so existing pages and
       simulations continue to read results without staleness. A build from
       before schema 11 ignores the new entity directories and sees re-owned
       results only under ``magnetic_field_row:<row.id>``; do not save a
       schema 11 project in an older build without a backup.

A schema bump adds ``PROJECT_SCHEMA_VERSION + 1``, one entry in
``_MIGRATIONS`` keyed by the version it upgrades from, a row in the table
above, and a fixture project saved at the old version under
``tests/fixtures/projects/`` that loads, round-trips and reloads.

Rules for new shims
-------------------

- Every new compatibility alias should have a row in this ledger.
- Project-file shims must state the schema version or migration event that can
  remove them.
- Public import aliases should be removed only in major releases or after a
  documented replacement has existed for at least one minor release.
- Tests that exercise legacy data should name the legacy field explicitly, so
  future cleanup work can find the remaining callers with ``rg``.


Removed aliases and settings
----------------------------

Each public import alias below was removed after its documented replacement had
shipped for at least one minor release. None was persisted, so projects need no
migration; code that imported one switches to the replacement named.

- ``radius`` and ``convergence_rtol`` of ``NuclearRelaxationOptions`` and
  ``calculate_nuclear_width_tensors`` (``mufinder.science.nuclear_relaxation``):
  drop the argument. Every width sums to ``NUCLEAR_SUM_RADIUS_A`` with the
  analytic tail, so there is no radius or tolerance to choose. These keywords had
  no replacement release, as the sum they tuned no longer exists; the saved
  option keys are covered in the ledger above.
- ``matching_sweep_definition`` (``mufinder.services.definition_mappings``):
  removed with no replacement. A convergence sweep's Run updates the sweep on
  show in place, so no existing definition is looked up for reuse; use
  ``sweep_definition_has_context`` to compare a sweep's cell.
- ``ConvergenceWorkflow`` (``mufinder.workflow.convergence``, re-exported from
  ``mufinder.workflow``): call ``expand_convergence_sweep_jobs``.
- ``MuonSiteWorkflow`` (``mufinder.workflow.muon_site``, re-exported from
  ``mufinder.workflow``): call ``expand_muon_site_jobs``.
- ``build_convergence_workflow`` (``mufinder.app.convergence_adapter``,
  re-exported from ``mufinder.app``): call ``expand_convergence_jobs``.
- ``RelaxationExpansion`` (``mufinder.app.relaxation_adapter``) and
  ``UepExpansion`` (``mufinder.app.uep_adapter``): use ``AdapterExpansion``
  from ``mufinder.app.adapter_common``.
- ``AdapterExpansion.kpoint_messages``: read ``AdapterExpansion.messages``.
- ``CutoffRunState`` (``mufinder.app.convergence_types`` and
  ``mufinder.app.main_window``): use ``SweepPointRunState`` from
  ``mufinder.app.convergence_types``.
- ``recommended_cutoff`` (``mufinder.science.convergence_analysis``,
  re-exported from ``mufinder.science``): call ``recommended_value``.
- ``ConvergenceResult.converged_cutoff``: read
  ``ConvergenceResult.converged_value``. The persisted ``converged_cutoff``
  key in convergence-examiner snapshots is a separate project-file shim and
  stays in the ledger above.
- ``workflow_tick_icon`` (``mufinder.app.icons``): call
  ``workflow_stage_icon("completed")`` or ``workflow_stage_icon("incomplete")``.
- ``ConstructionSignWidget`` (``mufinder.app.project_home_trail``, the module
  now named ``mufinder.app.project_home``, re-exported from
  ``mufinder.app.main_window`` and ``mufinder.app.jobs_controller``): no
  replacement, as no page shows a placeholder.
- ``WorkflowDefinition`` and ``MuonChargeStateDialog`` imported from
  ``mufinder.app.main_window``: import them from their defining modules,
  ``mufinder.app.project_navigator`` (see below) and
  ``mufinder.app.muon_generation_support``.
- ``clusters/<name>/keyword_python_command`` (application setting, removed with
  the shell-loop keyword generator described in :doc:`/castep_keyword_catalog`).
  Cluster keyword generation no longer runs Python on the cluster, so the value
  has no meaning. It was never project data; a value left in saved settings is
  ignored and needs no migration.
- ``supercell_editor`` (navigator route and ``--page`` value): the Supercell
  Editor is a dialog opened from the Host Structure page and the workflows'
  ``Manage supercells…``. ``--page supercell_editor`` warns of an unknown page
  and leaves the project home showing. A ``project_home_stage`` that holds the
  value is ignored with the key itself (see below). No alias is kept, since the
  route held no project data.
- ``project_home_stage`` (project ``ui_state`` key, the stage the project home
  last opened on): the project home shows the stage of the project's latest
  activity, which it reads from the jobs and the Journal, so it keeps no
  stage of its own. A project that holds the key loads as usual; the value is
  ignored, kept as it is and written back unchanged, and nothing writes it
  any more. Moving between pages no longer changes the UI state, so the save
  check has no keys it leaves out. It needs no migration, since the key held
  no project data.

The Energy Barriers page methods and signals below were removed without a
deprecation period when the page became one page with no tabs, so there is no
tab to show or read. They were not persisted; the page's form state and row settings are
unchanged, so projects need no migration.

- ``show_paths_tab``, ``show_transition_states_tab`` and ``active_tab_index``
  (``EnergyBarriersWidget``, ``mufinder.app.energy_barriers_widget``): drop the
  call; the ``Hops`` table, viewer and step card are always shown. The
  transition-state explorer is in the ``Choose transition state`` window:
  ``open_choose_dialog`` shows it and ``choose_dialog_open`` says whether it is
  open.
- ``active_tab_changed`` (signal of ``EnergyBarriersWidget``): drop the
  connection; nothing changes tab.
- ``generate_paths_requested`` (signal of ``EnergyBarriersWidget``): pass a
  handler to ``set_add_hops_handler`` instead. The ``Add hops`` window calls it
  and stays open when it returns ``False``.

The Energy Barriers symmetry helpers below were removed without a deprecation
period when one spin-aware symmetry policy
(``mufinder.science.spin_symmetry``) replaced the per-caller spin filters: a
caller that kept the old flag would choose its own operations. They were not
persisted, so projects need no migration; stored hops keep their keys until
their pair's hops are added again.

- ``path_symmetry_uses_magnetic_order`` and
  ``pristine_supercell_symmetry_operations``
  (``mufinder.science.energy_barriers``): call ``hop_symmetry_operations`` with
  the muon's charge state; its ``SpinSymmetry`` gives the operations,
  ``lowers_crystal_symmetry`` and the policy's ``label``.
- ``energy_barrier_path_symmetry_uses_magnetic_order``
  (``mufinder.services.source_candidates``): call
  ``energy_barrier_hop_symmetry``.
- The list ``keep_stored_path_keys`` returned
  (``mufinder.services.source_candidates``): it returns ``RegeneratedHops``;
  read its ``candidates``, and pass its ``invalid_reasons`` and ``valid_keys``
  (with the candidates' keys) to ``mark_invalid_hops``.
- ``RegeneratedHops.unmatched_reasons``, ``mark_unmatched_hops``,
  ``UNMATCHED_HOP_REASON_PREFIX`` and the ``UNMATCHED_HOP_*_REASON`` texts
  (``mufinder.services.source_candidates``): read
  ``RegeneratedHops.invalid_reasons`` and ``valid_keys``, call
  ``mark_invalid_hops``, and test a reason with ``is_add_hops_reason``
  (``INVALID_HOP_REASON_PREFIX``, or a saved ``Not regenerated:`` reason from
  ``LEGACY_ADD_HOPS_REASON_PREFIXES``). ``judge_stored_hops`` judges a pair's
  stored hops without listing any.
- ``PATH_SYMMETRY_CRYSTAL_NOTE`` and ``PATH_SYMMETRY_MAGNETIC_NOTE``
  (``mufinder.app.workflow_controllers.energy_barriers``): call
  ``path_symmetry_note_text`` with the ``SpinSymmetry``.
- The ``preserve_muon_spin`` argument of ``prepare_transition_state_structures``,
  ``nearest_symmetry_image``, ``enumerate_transition_state_candidates``,
  ``discover_transition_state_candidates`` and
  ``seeded_intermediate_structure`` (``mufinder.science.energy_barriers``):
  pass ``charge_state`` instead, which ``enumerate_distinct_muon_paths``,
  ``equivalent_path_indexes`` and ``site_image_rotation`` now take too. Passing
  ``preserve_muon_spin`` raises ``TypeError``. The Muon Sites relaxation
  helpers keep their own ``preserve_muon_spin`` argument.

The public helper below was removed once its ledger expiry (through 0.7.x)
had passed. It was deprecated with a ``DeprecationWarning`` in 0.8.0, and its
replacement has shipped since 0.6.0. It was not persisted, so projects need no
migration; the ``castep_quantum_singlepoint`` jobs and results of older
projects still load through the calc-type shim in the ledger above.

- ``expand_quantum_singlepoint_jobs`` (``mufinder.workflow.quantum``):
  Quantum Corrections runs one phonon job per row, which converges its own
  ground state; call ``expand_quantum_phonon_jobs``.

The demagnetizing settings below were removed without a deprecation period
when the Fourier resolution was fixed and the filter retired. Ignoring an
argument would change a result without saying so, so passing one raises
``TypeError``. Saved values are covered by the ledger entry above.

- The ``fourier_grid``, ``thickness_voxels``, ``padding`` and ``smoothing``
  fields of ``DemagnetizingSample`` (``mufinder.science.demagnetization``): a
  plate's voxels follow from its size, its box from ``PLATE_FOURIER_PADDING``
  and a voxel grid's box from ``FOURIER_PADDING``.
- The ``smoothing`` argument of ``voxel_demagnetizing_tensor``, which has no
  replacement. ``padding`` stays, with ``FOURIER_PADDING`` as its default.

The widget below was removed without a deprecation period because nothing in
MuFinder used it: every workflow edits its CASTEP parameters in the shared
parameter dialog. It was not persisted, so projects need no migration.

- ``CastepParamForm`` (``mufinder.app.param_form``, exported from
  ``mufinder.app``): use ``ParameterDialog`` (``mufinder.app.param_dialog``,
  also exported from ``mufinder.app``).

The Photo mode helper below was removed without a deprecation period when the
``Turn by`` arrows changed to turn the structure about its own axes, which left
nothing in MuFinder using it. It was not persisted, so projects need no migration.

- ``rolled`` (``mufinder.science.photo_scene``): call ``turned_about`` to turn
  the structure about one of its own Cartesian axes. A turn on the page has no
  replacement of its own; ``at_angles`` gives any orientation.

The Quantum Corrections phonon-method helpers below were removed without a
deprecation period when the workflow moved to finite displacement only. Keeping
them would keep the retired DFPT and linear-response choice in the API, and no
project data depends on them; stored method values are covered by the ledger
entry above.

- ``method_to_castep``, ``phonon_method_compatibility`` and the
  ``QuantumPhononMethod`` / ``PseudopotentialFamily`` types
  (``mufinder.workflow.quantum``), and the ``method`` and
  ``pseudopotential_family`` fields of ``QuantumPhononJobConfig``: every job
  writes ``QUANTUM_PHONON_METHOD`` (``FINITEDISPLACEMENT``), and
  ``expand_quantum_phonon_jobs`` refuses a ``PHONON_METHOD`` in
  ``param_overrides`` or ``user_overrides``. Job provenance records ``phonon_method`` as
  ``finite_displacement``, as before, and carries no ``method_warning``.

The convergence functions below were removed without a deprecation period,
together with their ``mufinder.science`` re-exports, when the examiner moved to
one criterion relative to the finest sweep point. They implemented the
retired criteria, so keeping them would keep those criteria in the API; no
project data depends on them. Code that called one switches to the
replacement named.

- ``delta_threshold_energy``, ``derivative_energy``,
  ``asymptotic_extrapolation_energy``, ``delta_threshold_force`` and
  ``delta_threshold_stress`` (``mufinder.science.convergence_analysis``): call
  ``analyze_convergence`` (cutoff sweeps, with ``max_stresses`` and
  ``stress_threshold`` for stress) or ``analyze_kpoint_convergence``, which
  return a ``ConvergenceAnalysis``. ``check_sweep_length`` runs the power-law
  sweep-length check on its own.
- ``apply_kpoint_label_to_stress_result``: pass ``max_stresses``,
  ``stress_threshold`` and ``point_grids`` to ``analyze_kpoint_convergence``.
- The ``method`` argument of ``analyze_convergence``, and the ``method``,
  ``fallback_suggestion`` and ``deltas`` fields of ``ConvergenceResult``:
  results now carry ``quantity``, ``summary``, ``explanation``,
  ``reference_value`` and ``deviations`` (each point's distance from the
  reference); ``details`` is a property joining them.

The examiner's saved state (``ui_state``) no longer writes ``method``,
``selected_method_for_recommendation`` or ``results_text`` (the results are
stored as ``results_rows``), and overview snapshots no longer write
``method``. An examiner state that still has ``method`` was produced by the
retired criteria: the examiner keeps its thresholds and plot data, drops its
results and recommendation, and says so in an ``Earlier analysis`` row. Old overview snapshots render as before; their
``method`` is ignored. No shim or migration is needed for UI state.

The setting below was removed without a deprecation period, because nothing
read it and it has no replacement.

- ``job_name_prefix``: the cluster submission dialog's ``Job name prefix``
  field, the ``ClusterSubmissionConfig.job_name_prefix`` field (``mufinder.app``,
  not in the API reference), the key of the ``last_cluster_submission_config``
  entry in project ``ui_state`` that saved it, and the helper
  ``default_cluster_job_name_prefix`` (``mufinder.workflow.naming``, never
  re-exported from ``mufinder.workflow``). No submission read the value: the
  scheduler names each job after its CASTEP seed. A project that still carries
  the key loads unchanged; the key is ignored and dropped the next time a
  cluster submission saves its settings, so no shim or schema migration is
  needed. Code that built ``ClusterSubmissionConfig`` drops the argument; the
  fields after ``username`` move up one place, so pass them by keyword.

The job-lifecycle helpers below were removed without a deprecation period.
They were service methods with no documented import path, called only by
MuFinder's own application code and tests, and nothing they wrote is
persisted differently, so projects need no migration. A job's state is decided
by ``mufinder.services.job_reconcile.reconcile`` and applied by
``JobExecutionController.apply_evidence`` (see :doc:`/job_lifecycle`).

- ``ProjectService.reconcile_orphaned_local_jobs``, the
  ``mufinder.services.job_watchdog`` module and
  ``JobExecutionController.stop_stuck_job``: use
  ``JobExecutionController.check_local_jobs``.
- ``ProjectService.retry_job_retrieval`` and
  ``ProjectService.resume_reappeared_job``: use
  ``ProjectService.mark_job_active``.
- ``JobExecutionController.prepare_retry_retrieval``,
  ``mark_cluster_status_changed``, ``resume_reappeared_cluster_job``,
  ``mark_queue_checked`` and ``stale_reappearance_watches``, and
  ``awaits_scheduler_reappearance``: use ``apply_evidence`` and
  ``check_cluster_jobs``.
- ``ClusterJobRunner.track_existing_job``, ``retrieve_outputs_for``,
  ``stop_watching``, ``clear_tracked_jobs`` and ``refresh_queue``, and the
  ``job_started``, ``job_finished``, ``job_failed``, ``status_changed`` and
  ``job_reappeared`` signals: use ``check_jobs`` and ``job_checked``.
- ``services.job_monitoring.is_unmonitored_cluster_job``: use
  ``JobExecutionController.staleness``.

The job-state names below were removed without a deprecation period when a job
came to store four states (schema 7). They were service methods and module
constants with no documented import path, called only by MuFinder's own code
and tests. Saved projects are migrated (see Saved-project schema migrations).

- ``JobStatus.SUBMITTING``, ``QUEUED``, ``RUNNING`` and ``RETRIEVING``: use
  ``JobStatus.ACTIVE`` with a ``JobActivity``. ``JobStatus.FAILED``,
  ``STOPPED`` and ``CANCELLED``: use ``JobStatus.ENDED`` with an
  ``EndReason``. ``services.job_monitoring.job_status_word`` gives the word a
  job table shows.
- ``ProjectService.mark_job_queued``, ``start_job``, ``mark_job_retrieving``
  and ``reactivate_job``: use ``ProjectService.mark_job_active``.
  ``ProjectService.stop_job``, ``fail_job`` and ``cancel_job``: use
  ``ProjectService.end_job``.
- ``mufinder.domain.enums.ACTIVE_JOB_STATUSES``,
  ``mufinder.services.job_reconcile.ENDED_JOB_STATUSES``,
  ``ProjectService.TERMINAL_RECOVERABLE_JOB_STATUSES`` and
  ``mufinder.app.workflow_submission.RESUBMITTABLE_AFTER_DISMISSAL_STATUSES``:
  compare with ``JobStatus.ACTIVE`` or ``JobStatus.ENDED``.
- ``Scheduler.map_to_job_status``: use ``Scheduler.map_to_scheduler_state``,
  which returns a ``SchedulerState``.

The names below were removed without a deprecation period when Reset stopped
being a user action, since an ended job runs again from its row or the Job
Dashboard's ``Resubmit…``. Only MuFinder's own code and tests used them. Nothing
persisted changes: a project's ``job_reset`` journal milestones load and show
as before, and running a job again still records them.

- ``JobExecutionController.reset_ended_jobs`` lost its ``clean_folders``,
  ``file_cleanup``, ``directory_companions`` and ``detach_convergence_job``
  arguments and returns the ids of the jobs reset; ``EndedJobReset`` is gone.
  Clear a job's output before starting it again with
  ``JobFileCleanup.clear_directory_contents``, after
  ``JobFileCleanup.directory_ownership_refusals``.
- ``mufinder.services.job_file_cleanup.refusal_because``, and the ``cleaned``
  count of ``mufinder.domain.text.folder_outcome_status``: no route reports
  cleaned folders.
- The ``reuse_existing_remote_files`` argument of
  ``cluster_submission_planner.plan_remote_targets`` and
  ``plan_cluster_submission``, ``RemoteTarget.reuse_existing_files``,
  ``ClusterJobSubmission.reuse_existing_files`` and the ``reuse_existing_files``
  argument of ``ClusterJobRunner.submit``: every cluster submission uploads its
  ``.cell`` and ``.param``. A job continuing on its own cluster is submitted
  into its folder with ``continue_job_ids``.
- A cutoff-convergence job an earlier version left unbound and ``defined`` in a
  folder when it was reset (Reset detached it from its sweep point) still loads,
  and ``JobFileCleanup`` does not count it as another job using that folder.
  Nothing creates one now. Keep this exemption while projects holding such jobs
  are supported; it needs no migration.
- In ``mufinder.app``: ``JobsController.reset_failed_jobs``; the
  ``reset_failed_requested`` signal of every workflow widget; and in
  ``workflow_table_utils`` ``RESETTABLE_ROW_STATUSES``,
  ``RESET_FAILED_ACTION_TEXT``, ``RESET_FAILED_TABLE_TOOLTIP``,
  ``resettable_keys`` and ``add_reset_failed_action``.
  ``bind_reset_failed_context_menu`` and ``open_reset_failed_context_menu`` are
  ``bind_row_context_menu`` and ``open_row_context_menu``, which take one
  ``actions`` sequence; ``standard_row_actions`` returns one tuple.

The helper below was removed without a deprecation period when Dismiss came to
only hide a job from the dashboard. It was an app-layer function with no
documented import path, called only by MuFinder's own code and tests. Projects
need no migration: ``dismissed_at`` keeps its name and meaning.

- ``mufinder.app.workflow_submission.job_is_resubmittable_after_dismissal``:
  compare with ``JobStatus.ENDED``; ``effective_row_status`` reads the job's
  state alone.

The names below moved to a lower layer without a deprecation period or a
shim. They were app-layer names with no documented import path, called only by
MuFinder's own code and tests. Nothing persisted changes: the
``last_cluster_submission_config`` entry of project ``ui_state`` keeps its key
and fields.

- ``ClusterSubmissionConfig``: import it from ``mufinder.domain.cluster``. The
  ``mufinder.app`` export now points there.
- ``job_is_imported`` and ``job_resumes_from_checkpoint``
  (``mufinder.app.workflow_submission``): import them from
  ``mufinder.services.job_monitoring``.

The private forwarders below were removed without a deprecation period. They
were one-line ``MainWindow`` methods, not part of any public import path, and
only MuFinder's own code and tests called them.

- ``_serialize_uep_config`` / ``_deserialize_uep_config`` /
  ``_serialize_pristine_relaxation_config`` /
  ``_deserialize_pristine_relaxation_config`` /
  ``_serialize_muon_relaxation_config`` /
  ``_deserialize_muon_relaxation_config`` / ``_serialize_convergence_config`` /
  ``_deserialize_convergence_config``: call the codec of the same name without
  the leading underscore in ``mufinder.app.workflow_config_codecs``. The stored
  configuration shape is unchanged.

The names below were removed without a deprecation period. None is in the API
reference and no project data depends on them: nothing constructed the dialog,
the Supercell Editor was the only caller of the private forwarder, and the main
window was the only caller of the host widget's setter.

- ``HostStructureWidget.set_project_supercell_matrix`` and the
  ``supercell_matrix`` key of its ``magnetic_configuration_changed`` payload
  (``mufinder.app.host_structure_widget``): call
  ``ProjectService.supercell_editor_seed_matrix`` for the matrix the Supercell
  Editor opens on.
- The ``magnetic_structure`` key of ``HostStructureWidget``'s
  ``magnetic_configuration_changed`` payload
  (``mufinder.app.host_structure_widget``): the payload carries
  ``atomic_spins`` and ``propagation_vector`` only, and
  ``ProjectService.set_host_magnetic_configuration`` builds and stores the
  magnetic structure. What the page stores for each spin and propagation
  vector is unchanged. The service raises ``ValueError``, before storing
  anything, for a propagation vector without three components.
- ``SupercellPreviewDialog`` (``mufinder.app.supercell_dialog``): open
  ``SupercellEditorDialog`` from the same module, which previews, names and
  saves supercells.
- ``ProjectService._supercell_asset``: call ``supercell_asset`` from
  ``mufinder.services.supercell_assets``.

The helper below was removed without a deprecation period. ``mufinder.app`` is
not in the API reference, no project data depends on it, and only MuFinder's own
code called it.

- ``ConvergenceExaminerDialog.recompute_spacings_in_snapshot``
  (``mufinder.app.convergence_examiner``): call ``recompute_snapshot_spacings``
  from ``mufinder.services.convergence_defaults``, which takes the same
  arguments and returns the same copy.

The names below were removed without a deprecation period. ``mufinder.app`` is
not in the API reference, no project data depends on them, and nothing outside
MuFinder's own code and tests used them.

- ``ConvergenceExaminerDialog.cutoff_adopted`` and its ``point_labels``
  keyword (``mufinder.app.convergence_examiner``): connect to
  ``default_adopted``, which carries the adopted cutoff in eV or k-point grid,
  and pass ``point_grids`` (the grid of each k-point count).
- ``ConvergenceExaminerDialog._recommended_cutoff``: read
  ``_recommended_value``.

The helper below was removed without a deprecation period. It is not in the API
reference, no project data depends on it, and only MuFinder's own code called it.

- ``count_phrase`` (``mufinder.app.workflow_table_utils``): call ``plural`` from
  ``mufinder.domain.text``; ``count_phrase(n, ("row", "rows"))`` is
  ``plural(n, "row", "rows")``.

The helpers below were removed without a deprecation period when one rule came
to size the columns of the app's tables. ``mufinder.app`` is not in the API
reference, no project data depends on them, and only MuFinder's own code and
tests called them.

- ``fill_with_last_column`` (``mufinder.app.workflow_table_utils``): call
  ``balance_table_columns`` from the same module, which shares the spare width
  among the columns without dropping any below its contents.
- ``set_flex_column_base_width`` (``mufinder.app.workflow_table_utils``): call
  ``balance_table_columns``, which sizes each column to its contents; a table
  sets no widths of its own.

The name below moved without a deprecation period or a shim when the project
navigator left the main window. It is not in the API reference, no project data
depends on it, and only MuFinder's own code and tests used it.

- ``WorkflowDefinition`` (``mufinder.app.project_home_trail``, the module now
  named ``mufinder.app.project_home``): import it from
  ``mufinder.app.project_navigator``, with ``workflow_definitions``, which lists
  the navigator's nodes.

The names below were removed or renamed without a deprecation period or a shim
when the project home stopped drawing a workflow chart. None is in the API
reference, no project data depends on them, and only MuFinder's own code and
tests used them.

- ``mufinder.app.project_home_trail``: the module is ``mufinder.app.project_home``.
  Import ``ProjectHomeWidget`` from there. ``ProjectHomeChartWidget``,
  ``FieldNotesPanel`` and ``_FitToViewportLayout`` have no replacement; the
  project home's own sections replace the chart and its field notes.
- ``STAGE_DEPENDENCIES``, ``StageDependency``, ``DependencyKind`` and
  ``PROJECT_HOME_STAGE_KEY`` (``mufinder.services.project_summary``): no
  replacement. The dependency graph only drew the chart.
- ``ProjectSummary.current_stage``, ``ProjectSummary.completed_count`` and
  ``ProjectSummary.active_jobs``, and ``StageSummary.guidance``,
  ``StageSummary.unmet_requirements`` and ``StageSummary.active_jobs``: read
  ``ProjectSummary.last_stage`` for where the user left off and
  ``StageSummary.status`` and ``StageSummary.facts`` for a stage's progress.
  ``WorkflowStageInfo.guidance`` and its positional argument are gone.
- ``survey_layers`` and ``SurveyPath`` (``mufinder.services.project_survey``,
  with ``SurveyLayer.paths``): call ``discovered_sites_layer`` or
  ``pinned_sites_layer``. The per-stage zero-point energy, contact field,
  magnetic field and diffusion path layers have no replacement; each
  workflow's own page shows them.
- ``FALLBACK_NOTE``, ``CellSurveyWidget.layer_changed``, ``layers``,
  ``current_index``, ``step`` and the ``previous_button`` and ``next_button``
  (``mufinder.app.cell_survey_widget``): the survey shows one layer, set with
  ``set_survey(host, layer)``.

The names below were removed without a deprecation period or a shim when the
project home's cell survey became a 3D view. None is in the API reference
except ``mufinder.science.cell_projection``, no project data depends on them,
and only MuFinder's own code and tests used them.

- ``CellSurveyWidget.set_axis``, ``axis``, ``axis_buttons`` and ``canvas``
  (``mufinder.app.cell_survey_widget``), with the private ``_SurveyCanvas``:
  the survey's ``viewer`` (an ``AtomicStructureViewer``) has its own ``Along``
  buttons and ``Reset view``. ``set_survey``, ``current_layer``,
  ``highlight_marker`` and ``highlighted_marker`` stay.
- ``mufinder.science.cell_projection`` (``cell_projection``,
  ``CellProjection``, ``ProjectedPoint``, ``PROJECTION_AXES`` and
  ``periodic_boundary_images``): no replacement; nothing draws a flat
  projection of a cell any more.
- ``cell_survey_species_tones`` (``mufinder.app.theme``): no replacement; the
  3D view colours atoms by element.

The names below were removed or renamed without a deprecation period or a shim
when the project navigator became a flat list. None is in the API reference, no
project data depends on them, and only MuFinder's own code and tests used them.

- ``WorkflowDefinition`` and ``workflow_definitions``
  (``mufinder.app.project_navigator``): ``navigator_rows`` lists the rows as
  ``NavigatorRow`` records, built from the stage catalogue.
- ``ProjectNavigator.tree``, ``home_button``, ``find_item``, ``rebuild``,
  ``refresh_stage_icons``, ``select_route``, ``set_item_label``,
  ``clear_selection``, ``focus_tree``, ``COMPLETE_ROLE`` and ``GOAL_ROLE``:
  use ``view``, ``rows``, ``row``, ``has_route``, ``index_of``, ``refresh``,
  ``set_current_route`` (which emits nothing), ``set_row_label`` and
  ``focus_list``. The ``Project Home`` row replaces the home button.
- ``ProjectSummary.completed_groups`` (``mufinder.services.project_summary``):
  call ``group_status``, which calls a group complete when every stage in it
  is complete. ``convergence_complete``,
  ``relaxation_analysis_workspace_clustered`` and
  ``magnetic_field_workspace_complete`` have no replacement: a group's rule
  is ``COMPLETION_CHECKS[group_key]``, and workspace rows carry no seal.
- ``AnalysisWorkspacesDeps.refresh_stage_icons`` and
  ``refresh_project_tree`` (``mufinder.app.workflow_controllers``), and
  ``ComparisonTablesDeps.refresh_project_tree`` and ``set_tree_label``: use
  ``refresh_navigator`` and ``set_navigator_label``.

The name below was removed without a deprecation period or a shim when the
Energy Barriers step card came to drive a transition state's relaxation. It is
not in the API reference, no project data depends on it, and only MuFinder's
own code and tests used it.

- ``EnergyBarriersDeps.stage_transition_state``
  (``mufinder.app.workflow_controllers.energy_barriers``): pass
  ``saddle_relaxations``, the ``MuonRelaxationController`` whose row-keyed
  entry points (``stage_transition_state_row`` and its peers) the step card
  and the ``Choose transition state`` window call.

The name below was removed in the same way when the step card came to drive a
hop's muon Hessians.

- ``EnergyBarriersDeps.ensure_and_run_muon_hessian``
  (``mufinder.app.workflow_controllers.energy_barriers``): pass
  ``muon_hessians``, the ``QuantumCorrectionsController`` whose source-keyed
  entry points (``ensure_and_run_muon_hessian``,
  ``run_missing_muon_hessians`` and their peers) the step card and the
  ``Choose transition state`` window call.

The keywords below were removed without a deprecation period. They belonged to
an unpersisted record that is not in the API reference and that only MuFinder
constructs, so no project data or packaged build depends on them. Code that
passed one switches to the replacement named.

- ``retrieve_den_fmt`` / ``retrieve_out_cell`` / ``retrieve_phonon`` /
  ``retrieve_ts`` / ``task_farming_enabled`` / ``num_farms`` keywords of
  ``ClusterJobSubmission`` (``mufinder.services.job_execution_controller``,
  last accepted in 0.5.0): pass ``retrieval=RetrievalFlags(...)`` with the
  same keyword names, or ``retrieval=RetrievalFlags.for_calc_type(...)``, from
  ``mufinder.services.job_artifacts``.

The module below was removed without a deprecation period, together with the
analysis window tab that was its only caller. It was in the API reference, but
no workflow fed it and nothing it returned was persisted, so projects need no
migration and load unchanged. It has no replacement: each muon mode's harmonic
zero-point energy and width are in the Quantum Corrections results, from
``mufinder.science.quantum_phonons``.

- ``mufinder.science.quantum_adiabatic``, with ``DirectionalPotential``,
  ``SingleParticleResult``, ``solve_single_particle_ground_state`` and
  ``effective_mass_from_relaxed_scan``.

The names below were removed without a deprecation period. They were in the
API reference (last in 0.8.0), but no MuFinder code called them and nothing
they returned was persisted, so projects need no migration and load
unchanged. Code that used one switches to the replacement named.

- ``calculate_dipolar_tensors`` (``mufinder.science.magnetic_fields``,
  re-exported from ``mufinder.science``): call
  ``calculate_dipolar_tensors_for_atoms`` with
  ``magnetic_ion_indices=assigned_magnetic_atom_indices(structure, model)``,
  and ``to_json()`` on each result for the dictionaries it returned.
- ``rectangular_prism_tensor``, ``rectangular_prism_shape``,
  ``fourier_k_grid``, ``magnetometric_demagnetizing_tensor``,
  ``demagnetizing_tensor_field`` and ``DemagnetizingTensorField``
  (``mufinder.science.demagnetization``): the magnetometric tensor of a voxel
  shape is ``voxel_demagnetizing_tensor``, and of a rectangular prism
  ``demagnetizing_factors_rectangular_prism``. The local tensor at a point
  has no replacement.
- ``MUON_GYROMAGNETIC_RATIO_MHZ_PER_T`` (``mufinder.science.magnetic_fields``)
  and ``GAMMA_MU_OVER_2PI_MHZ_T`` / ``GAMMA_MU_RAD_S_T``
  (``mufinder.science.nuclear_relaxation``): import
  ``MUON_GAMMA_OVER_2PI_MHZ_T`` / ``MUON_GAMMA_RAD_S_T`` from
  ``mufinder.domain.constants``, which hold the same values.

The dialog below was removed without a deprecation period. ``mufinder.app`` is
not in the API reference, no project data depends on it, and only MuFinder's
tests constructed it.

- ``DipolarTensorResultsDialog`` (``mufinder.app.magnetic_field_widget``):
  ``DipolarTensorDialog`` from ``mufinder.app.magnetic_analysis_dialogs``
  shows the calculated tensors in the same units.

The module and method below were removed without a deprecation period, with
the ``Using: …`` lines of the Generation and Relaxations pages that were their
only users. ``mufinder.app`` is not in the API reference, no project data
depends on them, and only MuFinder's code and tests used them.

- ``mufinder.app.active_host_badge``, with ``ActiveHostBadge``, and
  ``MuonRelaxationWidget.set_active_host``: the navigator's ``Host Structure``
  row names the active host (``mufinder.app.project_navigator``).

The module-level names below live in another module and keep no import alias
at their former path. That module is not in the API reference and no MuFinder
code imported these names from it. Code that did imports them from the module
named.

- ``REMOTE_STALE_OUTPUT_SLACK_SECONDS``
  (``mufinder.services.cluster_runner``): import it from
  ``mufinder.services.cluster_retrieval``.

The names below belong to the relaxation import and keep no alias. No project
data depends on them, and only MuFinder's own code and tests used them.

- ``mufinder.app.legacy_import_dialog``, with ``LegacyImportDialog``,
  ``LegacyScanWorker`` and ``start_legacy_scan``: use
  ``mufinder.app.relaxation_import_dialog``, with ``RelaxationImportDialog``,
  ``RelaxationScanWorker`` and ``start_relaxation_scan``.
- ``site_index_from_stem`` and ``LEGACY_MUON_LABELS``
  (``mufinder.services.legacy_import``), ``LEGACY_SOURCE_DIRNAME`` and
  ``LEGACY_MANIFEST_NAME`` (``mufinder.services.legacy_import_commit``): runs are
  named from their seed, and ``SOURCE_DIRNAME`` and ``SOURCE_MANIFEST_NAME`` name
  the current archive. ``DetectedRun.site_index`` and
  ``RelaxationFolderScan.host_cif`` are gone with them.

The Magnetic Fields names below live in the module named and keep no import
alias in ``mufinder.app.magnetic_field_widget``, which holds the page and its
Calculation Settings dialog. ``mufinder.app`` is not in the API reference, no
project data depends on where a class is defined, and only MuFinder's own code,
tests and documentation scripts imported them from there.

- ``MagneticComponentDialog``, ``AtomPhaseDialog`` and
  ``MagneticComponentTable``: ``mufinder.app.magnetic_component_dialogs``.
- ``MagneticTextureDialog``, ``MagneticTexturePreview`` and
  ``CornerHelpGroupBox``: ``mufinder.app.magnetic_texture_dialog``.
- ``MuonSiteSelectionDialog``: ``mufinder.app.magnetic_site_dialog``.
- ``MagneticFieldDistributionDialog``:
  ``mufinder.app.magnetic_field_distribution_dialog``.
- ``demag_sample_summary`` and the ``DEMAG_VOXEL_GRID_OPTION``,
  ``DEMAG_ORIENTATION_OPTIONS`` and ``DEMAG_SAVED_ROTATION_OPTION`` constants:
  ``mufinder.app.demagnetizing_dialogs``.
- ``NuclearRelaxationDialog`` and ``DipolarTensorDialog``:
  ``mufinder.app.magnetic_analysis_dialogs``.

The keywords below were replaced without a deprecation period, last accepted
in 0.8.0. They are in the API reference, but only MuFinder's own code passed
them and neither changes what a project stores: a k-point overview snapshot
still records its grids as ``point_labels``, and older snapshots read as
before. Code that passed one passes the grids instead.

- ``point_labels`` of ``analyze_kpoint_convergence``
  (``mufinder.science.convergence_analysis``): pass ``point_grids``, which maps
  each k-point count to its grid (``{27.0: (3, 3, 3)}``) in place of the grid's
  text (``{27.0: "3 x 3 x 3"}``).
- ``labels`` of ``build_kpoint_overview_snapshot``
  (``mufinder.services.convergence_defaults``): pass ``point_grids``, which
  maps each k-point count to its grid in place of its ``Grid: a x b x c``
  label.

The Magnetic Fields page no longer offers a stored muon site whose
``generation_method`` is ``uep_batch_cluster``, a value that only an early
version of the UEP workflow wrote and that nothing writes now. Such a site
stays in the project: it loads unchanged, the duplicate-site check of site
generation still reads it, and the project survey and the muon generation
table still label it as a UEP site. It is left off the ``UEP sites`` source of
``Select muon site`` (``UEP_CLUSTER_SITE_METHODS`` in
``mufinder.services.magnetic_field_sites``), so no shim or schema migration is
needed; a field calculation for that position uses a custom site, or a site
generated again with the ``UEP sites`` method.

The hierarchical and k-means clustering of relaxed sites lives in
``mufinder.science.feature_clustering`` and keeps no import alias in
``mufinder.science.uep_clustering``, which now holds the grouping of UEP minima:
only MuFinder's own code and tests imported these names, and no project stores
them. ``UepClusterSimilaritySummary`` is ``FeatureClusterSimilarity``,
``UepClusteringConfig`` is ``FeatureClusteringConfig``, ``UepClusteringResult`` is
``FeatureClusteringResult``, ``UepPreparedClusteringDataset`` is
``PreparedFeatureDataset``, ``prepare_uep_clustering_dataset`` is
``prepare_feature_dataset`` and ``cluster_prepared_uep_dataset`` is
``cluster_prepared_features``; ``dendrogram_node_clusters`` keeps its name. In
``mufinder.science.relaxation_analysis``, ``uep_summary_to_relaxation_clusters`` is
``feature_summary_to_relaxation_clusters``.

``cluster_optimized_positions``, ``cluster_uep_optimizations`` and
``mufinder.services.uep_optimize_job.summarize_batch_results`` are gone, with no
replacement of the same shape: group a batch with ``group_uep_minima``. So is the
lazy ``__getattr__`` in ``mufinder.science.uep`` that resolved the clustering names
from there; its one minor release of grace ended with 0.6.x.

``calculate_optimization_zero_point_energy`` and the ``include_zero_point_energy``
argument of ``probe_point`` and ``optimize_muon_position`` are gone:
``optimize_muon_position`` always returns the zero-point energy. Its ``tolerance_ev``
argument is ``force_tolerance_ev_per_ang``, because it holds a gradient norm. No alias
is kept, since nothing outside MuFinder calls them and no project stores them.

The names below were removed without a deprecation period, together with the
point-probe, line and plane pages of the UEP analysis window, which were built but
never shown, and a UEP job runner that nothing started. They were in the API
reference (last in 0.8.0), but no MuFinder code called them, nothing they returned
was persisted, and no project refers to a file the runner wrote, so projects need
no migration and load unchanged. The saved inputs and outputs of those pages are
covered in the ledger above.

- ``sample_line``, ``sample_plane``, ``UepLineSample`` and ``UepPlaneSample``
  (``mufinder.science.uep``): ``sample_grid_slice`` samples the potential on a
  plane through the cell, and ``UepField.potential`` at any points.
- ``particle_mass_kg_from_amu`` (``mufinder.science.uep``): multiply by
  ``ATOMIC_MASS_KG`` from ``mufinder.domain.constants``.
- ``mufinder.services.uep_optimize_job``, with ``UepJobResult``,
  ``manifest_file_name``, ``result_file_name``, ``write_manifest``,
  ``parse_result_file``, ``payload_to_probe`` and ``run_manifest_file``: the batch
  search of the UEP analysis window runs ``optimize_muon_position`` from
  ``mufinder.science.uep``.
- ``regroup_saved_uep_searches`` and ``UEP_ANALYSIS_STATES_KEY``
  (``mufinder.services.uep_grouping``, the key also re-exported from
  ``mufinder.services.project_survey``): import them from
  ``mufinder.services.uep_results``, where regrouping works on stored searches.

``serialize_potential_grid`` and ``deserialize_potential_grid``
(``mufinder.science.uep``) are removed with no replacement. Their payload was
stored, as the ``uep_potential_grid`` result, and the schema 7 to 8 step removes
those results; the window computes the grid with ``potential_grid`` from a
``UepField`` whenever it shows it.

The names below are no longer importable from ``mufinder.science.uep``. Their
one minor release of grace ended with 0.6.x; only MuFinder's tests imported them
from there, and none is persisted.

- ``FormattedDensity``, ``IonicPseudopotential`` and ``castep_total_charge``:
  import them from ``mufinder.castep_io.charge_density``.

The callbacks below were replaced without a deprecation period or a shim.
``mufinder.app`` is not in the API reference, no project data depends on them,
and only MuFinder's own code and tests used them.

- ``JobsController.on_continue_relaxation_requested_from_pristine_relaxation``
  and ``JobsController.on_continue_relaxation_requested_from_muon_relaxation``
  (``mufinder.app.jobs_controller``): call
  ``JobsController.on_continue_relaxation_requested(stage, key)`` with
  ``WorkflowStage.PRISTINE_RELAXATION`` or ``WorkflowStage.MUON_RELAXATION``.

``MuonSite.fractional_position`` and ``MuonSite.cartesian_position``
(``mufinder.domain.models``) are no longer attributes of ``MuonSite``. Their
one minor release of grace ended with 0.6.x, and stored site files already use
the renamed keys through the schema 2 to 3 step above. Use
``initial_fractional_position`` and ``initial_cartesian_position``, or
``current_fractional_position()`` for the relaxed-or-initial host-cell
position.

The Relaxation Analysis names below live in the module named and keep no import
alias in ``mufinder.app.relaxation_analysis_widget``, which holds the page
(``RelaxationAnalysisWidget``) and its job picker
(``RelaxationAnalysisJobDialog``). ``mufinder.app`` is not in the API
reference, no project data depends on where a class is defined, and only
MuFinder's own code and tests imported them from there.

- ``RelaxationClusteringDialog``, ``pack_graph_components``, ``GRAPH_NODE_GID``
  and ``GRAPH_NODE_MAX_RADIUS_PT``: ``mufinder.app.relaxation_clustering_dialog``.
- ``DisplacementAnalysisDialog``: ``mufinder.app.displacement_analysis_dialog``.
- ``default_workspace_state`` and ``WORKSPACE_SCHEMA_VERSION``:
  ``mufinder.services.analysis_workspaces``.

``RELAXATION_ANALYSIS_WORKSPACES_KEY``, ``MUON_SITES_SUMMARY_SNAPSHOTS_KEY``
and ``relaxation_analysis_workspaces`` (``mufinder.services.project_summary`` /
``mufinder.services.muon_sites_summary``) were internal ``ui_state`` key
constants and a direct ``ui_state`` reader removed when schema 9 moved
relaxation-analysis workspaces and summary pins into durable storage; read them
through ``mufinder.services.analysis_workspaces.analysis_workspaces`` and
``mufinder.services.muon_sites_summary.muon_sites_summary_snapshots``.

The ``RelaxedSiteSourceController`` methods below (``mufinder.app.workflow_controllers.relaxed_site_sources``)
were removed without a deprecation period or a shim when Hyperfine Coupling and
Quantum Corrections began listing the sites chosen for them. ``mufinder.app`` is
not in the API reference, no project data depends on them, and only MuFinder's
own code and tests called them.

- ``listed_candidates_and_scope`` and ``tracked_row_keys``: use ``listed_rows``,
  which reads ``mufinder.services.stopping_sites.relaxed_site_rows``.
- ``set_show_every_site``: use ``add_sites`` and ``remove_sources``; the two
  pages have no scope to switch.
- ``rename_source``: rename the site in the Site catalogue
  (``mufinder.services.stopping_sites.rename_stopping_site``).

The Energy Barriers step-card names below
(``mufinder.app.workflow_controllers.energy_barrier_card`` and
``mufinder.app.workflow_controllers.energy_barriers``) were removed without a
deprecation period or a shim when the card came to be built from the hop's
projection alone. ``mufinder.app`` is not in the API reference, no project data
depends on them, and only MuFinder's own code and tests used them.

- ``HopSaddleActions`` and the ``row`` and ``saddle`` arguments of
  ``hop_card_model``: the projection carries the linked transition state's
  actions (``EnergyBarrierHopProjection.saddle_actions``, a
  ``SavedTransitionStateActions``) and the row's state (``row_state``,
  ``farms``, ``configured``, ``can_promote_peak``); ``hop_card_model`` takes
  the projection, the row's status and the extra Saddle Hessian and Band notes.
- ``saved_transition_state_actions`` of the controller module: it lives in
  ``mufinder.services.energy_barrier_hops``, takes ``held_by_running_neb`` and
  no longer words the relaxation; ``relaxation_status_text`` in the card module
  does.

Hyperfine Coupling reads CASTEP's PAW-reconstructed ``.magres`` output
exclusively and does not write or retrieve ``.den_fmt``; the following
pseudo-density fields and parameter are absent (no shim, and no persisted data
depends on them), while ``mufinder.science.hyperfine.spin_density_at`` remains
available as a pure science helper:

- ``ParsedJobArtifacts.pseudo_spin_density_angstrom3`` and
  ``ParsedJobArtifacts.spin_density_error``
  (``mufinder.services.job_artifacts``): ``collect_job_artifacts`` parses only
  ``<seed>.magres`` for hyperfine jobs.
- The ``pseudo_spin_density_angstrom3`` keyword argument of
  ``hyperfine_result_payload`` (``mufinder.services.hyperfine_results``): call
  ``hyperfine_result_payload(tensor, shell=..., source=...)``.
- ``HyperfineResultRow``, ``RESULT_COLUMNS`` and
  ``HyperfineCouplingWidget.set_results``
  (``mufinder.app.hyperfine_coupling_widget``): the separate Completed Results
  table is replaced by inline result columns on ``HyperfineSourceRow`` in the
  unified ``Hyperfine Jobs`` table (``HYPERFINE_COLUMNS``); persisted projects
  and ``Result`` records are unchanged.
- ``mufinder.app.workflow_steps`` (``WorkflowSteps``, ``WorkflowStep``) and
  ``QuantumCorrectionsWidget.open_energy_barriers_requested``
  (``mufinder.app.quantum_corrections_widget``): ``QuantumCorrectionsWidget``
  uses the standard ``Phonon Jobs`` table and ``Run Jobs`` bar rather than the
  three-step header and inline Energy Barriers button; persisted projects and
  ``Result`` records are unchanged.
- ``CommensurateApproximant``, ``find_commensurate_approximant``,
  ``approximant_lists_its_fields`` and
  ``calculate_commensurate_approximant_fields``
  (``mufinder.science.magnetic_fields``, also exported from
  ``mufinder.science``): commensurate approximant search is retired. Use
  ``snap_model_wavevectors`` / ``snap_wavevector_rlu``
  (``mufinder.science.magnetic_structure``) to snap typed near-rational
  wavevectors to exact fractions up to denominator 12,
  ``calculate_commensurate_fields`` for commensurate models up to period 12, and
  ``calculate_incommensurate_field_distributions`` for longer-period or
  incommensurate models. Saved projects ignore the retired approximant form
  keys (see the Compatibility ledger above).
- ``normalized_probabilities``, ``probability_steps_with_zero_baseline``,
  ``summed_probability_steps`` and ``summed_probability_intervals``
  (``mufinder.science.field_histograms``): the distribution plot and export now
  compute normalised probability densities in ``T^-1`` and a site-average
  density (integrating to 1 over the continuous and single-valued sites) rather
  than summed per-site probability counts. Use ``normalized_density``,
  ``density_steps_with_zero_baseline``, ``averaged_density_intervals`` and
  ``prepare_distribution_plot`` instead; persisted distribution data is
  unchanged.
- ``MagneticPresetDialog`` (``mufinder.app.magnetic_component_dialogs``):
  retired; crystal-axis directions, reciprocal-axis wavevectors in ``r.l.u.``
  or ``Å⁻¹``, typed propagation vectors and basis-row selection live in the
  unified ``MagneticComponentDialog``. ``mufinder.app`` is not in the API
  reference, no persisted project data depends on the dialog class, and
  ``mufinder.science.magnetic_structure.build_magnetic_preset_component``
  remains available.
- ``AtomTargetCardsMixin`` (``mufinder.app.magnetic_component_dialogs``):
  removed; ``MagneticComponentDialog`` and ``MagneticTextureDialog`` share
  ``AtomTargetCombo`` and ``resolve_atom_target`` for atom-target selection.
  ``mufinder.app`` is not in the API reference and no persisted project data
  depends on the mixin.
- ``AtomicStructureViewer.set_interaction_hint_as_tooltip``
  (``mufinder.app.atomic_structure_viewer``): removed; the viewer's help icon
  lists the mouse actions on every page, and ``set_compact_chrome`` keeps it.
- ``magnetic_structure_builder_stylesheet`` (``mufinder.app.theme``): removed; it
  styled only the viewer's checkboxes, which are buttons styled by
  ``style_viewer_toggle_button`` in the application stylesheet.
- ``feature_dialog_stylesheet``, ``clustering_toolbar_stylesheet`` and
  ``transparent_spin_box_stylesheet`` (``mufinder.app.theme``): removed; the
  application stylesheet draws the magnetic dialogs' group boxes, cards and
  scroll areas, and the dendrogram's buttons are plain buttons and
  ``style_viewer_toggle_button`` ones. The third had no users.
- ``track_item_view_corners`` and ``use_tabbed_table_corners``
  (``mufinder.app.theme``), and the ``corner_style`` option of
  ``create_workflow_table`` and ``create_tree_table``
  (``mufinder.app.workflow_table_utils``): removed; the application stylesheet
  pads every rounded frame, so its corners do not depend on the scroll bar or
  the header. ``use_square_top_table_corners`` remains.

UEP generated-site coordinate frame
-----------------------------------

``MuonSite.properties["uep_position_frame"] == "host"`` records that a UEP
selection was converted to host-cell coordinates at generation. It is additive;
no schema migration is required. A saved UEP start without the marker retains
both stored positions and shows a coordinate warning. The warning is conservative:
absence of the marker does not prove that a site is wrong. The marker survives
clustering and staging, which operate in the host cell. Keep the missing-marker
reader while projects with unverified starts can be opened.
