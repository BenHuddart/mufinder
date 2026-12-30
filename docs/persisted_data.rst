Persisted Data Reference
========================

This page describes saved names whose meaning is not obvious from the code:
what each one records, how a project without it reads, and what limits a change
to it. Every name here is current. Aliases and retired names are in the ledger
in :doc:`/compatibility_policy`.

Some entries also describe a fallback: how a project that lacks the name is
read, or what loading repairs in a project an older build saved. A fallback
stays while such projects may be opened. A schema migration that writes the
name into every project can retire it.

How a name can be renamed or removed depends on where it is stored:

- A name in the project manifest, an entity file or ``ui_state`` needs a
  saved-project schema version bump whose migration rewrites it (see
  *Saved-project schema migrations* in :doc:`/compatibility_policy`).
- A value in provenance is never rewritten, so its readers keep accepting every
  name a record was written with.
- The recovery journal is read before any migration runs and has its own
  ``journal_version``.
- A setting in ``QSettings`` has no schema version, so a renamed setting needs a
  read of the old name.

A *Constraint* below says what else a change must respect.

Project files and settings
--------------------------

Migration recovery journal
~~~~~~~~~~~~~~~~~~~~~~~~~~

:Name: ``.migration-save.json`` recovery journal
:Location: Project root; ``mufinder.persistence.migration_save``

A pending schema-advancing save's redo plan. Format 1 stores
``journal_version``, the target ``manifest``, changed ``entities``
keyed by type and UUID, per-type ``keep_ids`` for pruning, and
``state`` (a replacement UI-state dict, or ``null`` to leave it alone).
Recovery validates the plan and project identity, replays the target
payloads without migration, writes the manifest last, then removes
the journal. Ordinary entity formats and schema versions are unchanged.

*Constraint:* Keep readers for format 1 until pending journals
can be upgraded safely. Do not open a project with a pending journal
in a build without journal recovery, or remove the journal by hand.

Cluster profiles with one default queue
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:Name: ``clusters/<name>/default_queue_name`` without
  ``clusters/<name>/queues``
:Location: ``mufinder.cluster_setup`` (``load_cluster_configs``)

A cluster profile saved before profiles listed queues holds at most one
queue, ``default_queue_name``, and no ``queues`` key. It loads with an
empty ``queues`` tuple, so the submission dialog offers that one name
with no overrides and every resource comes from the profile, as
before. An ``addqueue`` profile with no queue at all still loads with
``redwood``. The setup dialog shows such a profile's queue as one row
and saves it into ``queues`` the next time the profile is saved.

``default_queue_name`` stays the name of the default queue,
and a profile with no queues is valid.

Recommended cutoff defaults
~~~~~~~~~~~~~~~~~~~~~~~~~~~

:Name: ``recommended_cutoff_*`` project fields
:Location: ``Project`` / project manifest

Persisted project defaults used by current cutoff, k-point, relaxation,
and UEP setup flows.

*Constraint:* Do not remove without a schema
migration and replacement project-default model.

Recommended XC functional
~~~~~~~~~~~~~~~~~~~~~~~~~

:Name: ``recommended_xc_functional`` /
  ``recommended_cutoff_xc_functional`` /
  ``recommended_kpoint_xc_functional`` project fields
:Location: ``Project`` / project manifest

The project default XC functional, and the functional each convergence
default was converged with. All three are additive and default to
``None``, so a project saved before they existed loads with no project
functional and no recorded converged-with functional: workflows keep
their schema-default functional and nothing is flagged as stale, which
matches the pre-existing behaviour. ``recommended_cutoff_method`` /
``recommended_kpoint_method`` may now also hold ``manual`` for a
hand-entered default; older builds display that string verbatim.

*Constraint:* Do not remove without a schema
migration and replacement project-default model.

Jobs
----

Execution target and cluster identifiers
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:Name: ``execution_target`` / ``num_processes`` /
  ``remote_job_id`` / ``remote_directory`` job fields
:Location: ``Job`` (``mufinder.domain.models``) / job entity files

Load-bearing persisted job-contract state, not deprecation shims.
``execution_target`` and ``num_processes`` drive resubmission and
dashboard columns; ``remote_job_id`` and ``remote_directory`` are the
metadata each cluster check uses to ask the scheduler about a job and
to look at its remote folder, including after a project is reopened. The
local job check also reads ``execution_target`` to decide which active
jobs it looks at.

*Constraint:* Renaming or removing any of these
fields breaks reload of saved projects and cluster checks, so it
requires a schema-version bump with a migration entry (and an update to
the persistence codec and the check call sites).

Last status check
~~~~~~~~~~~~~~~~~

:Name: ``last_checked_at`` / ``last_status_source`` /
  ``last_status_message`` job fields
:Location: ``Job`` (``mufinder.domain.models``) / job entity files

Persisted monitor metadata, not deprecation shims. ``last_checked_at``
records when a job's status was last confirmed (cluster check, local
runner event, or the local job check); ``last_status_source`` names
that origin; ``last_status_message`` carries non-failure context such as
the raw scheduler state or what the job's folder held. The dashboard uses
them to distinguish "still queued" from "not checked recently" and to
render stale/offline markers. All three are optional and default to
``None``, so projects saved before their introduction load unchanged.

*Constraint:* Removing or renaming any of these
fields silently degrades staleness display for existing projects, so it
requires a schema-version bump with a migration entry and updates to the
persistence codec and dashboard rendering.

Dismissal time
~~~~~~~~~~~~~~

:Name: ``dismissed_at`` job field
:Location: ``Job`` (``mufinder.domain.models``) / job entity files

Persisted dismissal timestamp for ended jobs hidden from the
dashboard via the Dismiss action. The job record, its runs, results,
and provenance remain in the project; only what the dashboard shows
changes. The dashboard reads the stamp to hide the job and to show how
long ago it was dismissed. Loading also reads it, as one of the times
that date a job file saved without ``created_at``. Every change of state
clears it. Optional with a ``None`` default, so older projects load
unchanged and are fully visible.

*Constraint:* Removing the field un-dismisses jobs
in existing projects, so it requires a schema-version bump with a
migration entry and an update to the persistence codec and the
dashboard visibility filter.

End reason
~~~~~~~~~~

:Name: ``end_reason`` job field
:Location: ``Job`` (``mufinder.domain.models``) / job entity files

Why an ``ended`` job did not finish (an ``EndReason`` value such as
``walltime``, ``out_of_memory`` or ``cancelled``), shown beside the
dashboard status and deciding whether an ended job reads ``failed``,
``stopped`` or ``cancelled``; see ``docs/job_lifecycle.rst``. Written
from schema 7, when it replaced ``failure_reason``. An ended job saved
without one, or with a value this build does not know (a newer build's),
loads as ``unknown``; any other job loads with none.

*Constraint:* Removing the field or renaming an
``EndReason`` value drops recorded causes from existing projects, so it
requires a schema-version bump with a migration entry and updates to the
persistence codec and dashboard rendering.

Activity
~~~~~~~~

:Name: ``activity`` job field
:Location: ``Job`` (``mufinder.domain.models``) / job entity files

What an ``active`` job was last seen doing (``submitting``,
``queued``, ``running``, ``retrieving``), shown as its status word.
Display only: it has no transitions. Written from schema 7. An active
job saved without one, or with a value this build does not know, loads
with none and reads ``active``; any other job loads with none.

*Constraint:* Renaming a value changes what existing
rows show, so it requires a schema-version bump with a migration entry.

Convergence sweeps
------------------

Sweep lists
~~~~~~~~~~~

:Name: ``convergence_sweeps``
:Location: Project ``ui_state``; ``mufinder.services.convergence_sweeps``
  (``settle_convergence_sweeps``, run by ``ProjectService.load_project``;
  ``add_convergence_sweep`` and ``delete_convergence_sweep``, called by the
  sweep pages)

``{"convergence_cutoff": [definition id, ...], "convergence_kpoint":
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

The list is re-derived whenever it is stale.

Sweep on show
~~~~~~~~~~~~~

:Name: ``active_convergence_cutoff_definition_id`` /
  ``active_convergence_kpoint_definition_id``
:Location: Project ``ui_state``

Name the sweep on show, the first of a derived list, and the tab the page
shows; choosing a tab writes it, so the tab on show is remembered with
the project. Their meaning is unchanged: a key naming no definition of
its stage falls back to the newest, so an older build shows the same
sweep.

Sweep definitions
~~~~~~~~~~~~~~~~~

:Name: Convergence sweep definitions updated in place
:Location: ``configuration`` of the cutoff and k-point convergence definitions

A Run writes the sweep on show's configuration in place and keeps its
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

Removed sweep values
~~~~~~~~~~~~~~~~~~~~

:Name: ``removed_sweep_keys``
:Location: ``parameters`` of a cutoff or k-point convergence definition;
  ``REMOVED_SWEEP_KEYS`` in ``mufinder.services.definition_mappings``
  (written by ``remove_cutoff_from_definition`` and
  ``remove_grid_keys_from_definition``; read by
  ``settle_convergence_sweeps`` in ``mufinder.services.convergence_sweeps``)

List of canonical mapping key strings (``"300"``, ``"2x2x2"``) of values
removed from a mapped sweep definition. Loading never carries an older
definition's job binding onto any key listed here, so a value removed
from a sweep and added back stays a new row after saving and reopening.
Additive and absent until a value is removed; projects without the key
load as an empty list, and older builds ignore the key.

*Constraint:* Keep while the load-time binding
carry-over remains.

Simulation cell of a sweep
~~~~~~~~~~~~~~~~~~~~~~~~~~

:Name: The simulation cell of a convergence sweep
:Location: ``input_structure_ids`` and ``simulation_cell_mode`` of a cutoff or
  k-point convergence definition; ``workflow_supercells`` in ``ui_state``

A sweep's cell is its definition's input structure and simulation-cell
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

Examiner state of a sweep
~~~~~~~~~~~~~~~~~~~~~~~~~

:Name: ``sweep_id`` of a convergence page's examiner state
:Location: ``ui_state["convergence_examiner_state"]`` and
  ``ui_state["kpoint_examiner_state"]``;
  ``SweepConvergenceController.examine`` / ``store_examiner_state``

Names the sweep the saved analysis was made on. The examiner opens on
another sweep without the saved analysis, and that sweep's analysis then
replaces it. A state saved without the field is given the sweep on show
when the project opens. Older builds ignore the field.

Sweep name of an overview snapshot
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:Name: ``sweep_name`` of a pinned convergence overview snapshot
:Location: ``ui_state["convergence_overview_snapshots"]``;
  ``mufinder.services.convergence_defaults``
  (``build_cutoff_overview_snapshot``, ``build_kpoint_overview_snapshot``,
  ``overview_snapshot_sweep_name``)

Names the sweep a default was adopted from, which the overview card
shows as its ``Sweep`` row. A snapshot pinned without the field, or
with an empty one, shows no ``Sweep`` row until a default is adopted
again. Additive, so no migration; older builds ignore the field.

Repeated sweep names
~~~~~~~~~~~~~~~~~~~~

:Name: Repeated convergence sweep names
:Location: ``configuration.name_prefix`` of a listed convergence definition

A listed sweep whose name the sweep on show or an earlier listed sweep
has, ignoring case or as a file-safe job name, gains `` 2`` (`` 3``, ...)
when the project loads. Its jobs keep their labels; only the jobs it creates from
then on take the new name. The sweep on show, and a definition written
before job mappings (whose jobs are found by that name), keep their
names.

Definitions in no sweep list
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:Name: Convergence definitions no sweep list names
:Location: Project ``calculations``

When the list is derived, an older definition becomes a further sweep
only when it shows a completed or in-flight (queued or running) job that
no sweep placed before it shows; the sweep on show is placed first and
keeps every job it binds. The others, which earlier builds registered for
every changed Run, stay in the project as they were, with their jobs.
The load step's replay of the older binding copy reads them, and a row's
folder may be shared with their jobs of the same row.

*Constraint:* These definitions are never changed or deleted.

Workflow rows and sources
-------------------------

Renamed rows
~~~~~~~~~~~~

:Name: Row definitions rewritten when a row is renamed
:Location: ``configuration["rows"][].label``, ``job_ids_by_label`` and (Muon)
  ``job_seed_names_by_label`` keys of the Pristine Relaxation, Muon
  Relaxations and UEP definitions;
  ``LabelledRowController.rename_row``

A data change, not a renamed field. Renaming a row moves its jobs to the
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

Unspecified spin polarisation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:Name: ``"spin_polarized": null`` in row parameter mappings
:Location: ``parameter_values`` in workflow row configurations (Muon Relaxations,
  Quantum Corrections, Energy Barriers); ``mufinder.app.adapter_common``,
  ``mufinder.app.workflow_row_widget``,
  ``mufinder.app.workflow_controllers``

Records an explicit user choice of ``Unspecified`` when overriding a
non-``None`` workflow or inherited spin default (such as Muonium
relaxation, a source relaxation's ``.param``, or a spin-bearing NEB
reactant), so rendering omits ``SPIN_POLARIZED`` instead of re-applying
the underlying default. Rows without an underlying spin default omit the
key instead. Legacy rows saved with ``false`` or ``true`` continue to
round-trip unchanged.

Imported relaxation rows
~~~~~~~~~~~~~~~~~~~~~~~~

:Name: ``imported`` / ``import_batch_id`` row fields
:Location: ``MuonRelaxationRow`` / muon-relaxation definition ``configuration``

Mark a relaxation row ingested from a calculation performed outside
MuFinder, and group the rows one import produced. Both are additive with
defaults, so a project saved before relaxation import existed loads with
every row treated as natively staged, which is correct.

*Constraint:* These fields are load-bearing for
read-only enforcement: a row whose ``imported`` flag is lost becomes
editable and resubmittable while its imported entities and files remain,
so neither field may be dropped without a schema migration that first
relocates the marker.

Muon-relaxation seed names
~~~~~~~~~~~~~~~~~~~~~~~~~~

:Name: ``job_seed_names_by_label`` values read exactly
:Location: ``mufinder.services.job_paths``

A muon-relaxation seed names the folder with exactly that name when one
exists, and is trimmed otherwise, as it always was. No saved value changes and
no existing job's path moves, except an imported seed with a space at either
end, which now resolves to the folder that was written, where it used to
resolve to another job's.

Source keys
~~~~~~~~~~~

:Name: Bare site-id source keys and Quantum ``sources`` without ``key``
:Location: Quantum Corrections and Energy Barriers row keys;
  ``mufinder.services.source_candidates`` (``quantum_source_key``) and the
  Quantum Corrections definition ``configuration["sources"]``

A relaxed site's source key is its bare site id for the relaxation the
site records, which is every source key a project held before one site
could reach those stages in both charge states; a relaxation in the
other charge state keys by ``"{site id}:{charge-state prefix}"``. The
owning charge state is ``MuonSite.properties["source_key_charge_state"]``,
written when the site is first relaxed; a site saved before the property
existed takes it from the charge state of its linked relaxation, and the
property is written at its next relaxation. A stored Quantum Corrections
source entry without ``key`` is read as keyed by its ``site_id``.

*Constraint:* Row bindings, seed names and
generated paths are stored under these keys, so the bare-id form may
not change without a schema migration that rewrites them.

Sources selected on relaxed-site pages
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:Name: ``selected_sources`` absent from a Quantum Corrections or Hyperfine
  Coupling definition's ``configuration``
:Location: ``mufinder.services.source_candidates`` (``selected_source_keys``,
  ``relaxed_site_row_keys``)

A relaxed-site page lists the sites chosen for it with ``Add sites…``
(``selected_sources``) and every site it has a job for. A definition
saved without the key lists exactly its sites with a job; a site its
``sources`` stored that never ran is not listed, nor counted as a use
in the Site catalogue. Nothing is migrated and the schema is unchanged.

Saved supercells
~~~~~~~~~~~~~~~~

:Name: ``owner_workflow_stage`` and ``saved_at`` of ``supercell_asset``
:Location: ``Structure.properties``; read by ``mufinder.services.supercell_assets``
  (``supercell_asset``)

``owner_workflow_stage`` is null for a cell saved from the Host Structure
page. A release before null owners does not read such a cell as a saved
supercell: it offers the cell as a host to promote, and a sweep that
selected it falls back to the unit cell with no warning, permanently once
the project is saved there. A named owner is provenance only: it no longer
limits which workflows share the cell.
A cell with no ``saved_at`` counts as older than any cell that has one;
among cells without it, the first by name counts as the most recent.
A copy that an older project made for another workflow stays in the
library as an ordinary cell, with its ``source_asset_structure_id``.

Both keys are additive with defaults, so no migration is needed.

Muon sites and analyses
-----------------------

Stopping sites and transition states
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:Name: ``site_kinds_by_charge`` and ``transition_state`` on
  ``MuonSite.properties``, ``StoppingSite.origin_kind == "transition_state"``,
  and ``ui_state["muon_sites_dialog"]["kind"]``
:Location: ``entities/sites/<id>.json``; ``entities/stopping_sites/<id>.json``;
  project ``ui_state``; ``mufinder.domain.models``;
  ``mufinder.services.stopping_sites``; ``mufinder.services.source_candidates``

Additive schema-11 metadata storing per-charge site classification
(``"stopping_site"`` or ``"transition_state"``) and transition-state
provenance (``origin``, ``seed_structure_id``, ``seed_site_fractional``,
``supercell_matrix``, and optional per-charge ``by_charge`` overrides)
on ``MuonSite.properties``. ``transition_state["converged_neb_peak"]``
(``charge_state``, ``geometry_fingerprint`` and optional
``force_tolerance_eV_per_A``) records that a saved peak was
the climbing image of a converged NEB band; it holds for that charge state and
geometry only, and a site without it is an ordinary unrelaxed transition
state. Unrelaxed transition states pre-stamp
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

Stopping-site records and the summary pin
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:Name: ``stopping_sites`` entities and the schema 10 summary pin shape
:Location: ``entities/stopping_sites/*.json`` (``mufinder.persistence.project_codec``,
  ``stopping_site_from_dict``) and ``Project.muon_sites_summary`` in
  ``project.json``, both kept in step by
  ``mufinder.services.stopping_sites.reconcile_stopping_sites``

Each distinct stopping site is a durable ``StoppingSite`` record: a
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

A build from before schema 10
ignores ``entities/stopping_sites`` and reads a pin with no ``sites`` as
pinning nothing.

Relaxation-analysis workspaces
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:Name: ``analysis_workspaces`` entities, ``Project.muon_sites_summary`` and
  ``relaxation_analysis_view_states`` UI state
:Location: ``entities/analysis_workspaces/*.json`` (``mufinder.persistence.project_codec``,
  ``analysis_workspace_from_dict``), ``Project.muon_sites_summary`` in
  ``project.json`` (``project_from_dict``), and
  ``ui_state["relaxation_analysis_view_states"]``
  (``mufinder.services.analysis_workspaces``)

Each relaxation-analysis workspace's scientific fields (``id``, ``name``,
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

Deleting a workspace removes both
its entity file and its ``relaxation_analysis_view_states`` entry along
with any summary pin taken from it.

Preserved site annotations
~~~~~~~~~~~~~~~~~~~~~~~~~~

:Name: ``preserved_site_annotations`` on ``RelaxationAnalysisWorkspace``
:Location: ``entities/analysis_workspaces/<id>.json``; ``mufinder.domain.models``;
  ``mufinder.persistence.project_codec``;
  ``mufinder.services.analysis_workspaces``;
  ``mufinder.services.stopping_sites``

Optional additive list of plain dicts (defaulting to ``[]``) storing
custom-annotated cluster records (``site_id``, ``name``,
``name_is_custom``, ``notes``, ``representative_job_id``,
``member_job_ids``, ``fractional_position``) remembered while a
workspace's grouping is cleared so re-applying clustering restores
custom site names, notes and ids. Older schema-11 workspaces saved
without the key decode cleanly as ``[]`` and malformed entries are
skipped.

Generation runs
~~~~~~~~~~~~~~~

:Name: ``generation_runs`` entities and generated sites without a run
:Location: ``entities/generation_runs`` (``mufinder.persistence.project_codec``,
  ``generation_run_from_dict``); ``MuonSite.source_generation_batch_id``;
  ``mufinder.services.generation_runs`` (``generation_run_groups``)

Each ``Generate sites`` run is saved as a ``GenerationRun`` and its sites
name it in ``source_generation_batch_id``. A project saved before runs
existed has no ``generation_runs`` directory and loads with none; its
sites keep ``source_generation_batch_id`` ``null`` and are listed under
an "Earlier starts" header built from their ``properties``, as is a site
whose run is missing. Optional run fields that are missing or malformed
load as ``None``. The same additive rule covers the ``grouping`` key of a
Muon Sites summary snapshot: a snapshot pinned before it existed shows no
grouping lines and exports none, until the analysis is pinned again.

*Constraint:* Runs may not be dropped without a schema migration that keeps
the seed and inputs elsewhere.

UEP generation method keys
~~~~~~~~~~~~~~~~~~~~~~~~~~

:Name: ``uep_clusters`` and ``uep_cluster`` persisted method keys
:Location: ``GenerationRun.method``, ``generate_candidates`` provenance,
  ``MuonSite.generation_method``; ``GENERATION_METHOD_LABELS``
  (``mufinder.domain.models``), ``mufinder.services.generation_runs``,
  ``mufinder.services.project_summary``, ``mufinder.services.uep_results``

The Generation method picker, run summaries and Project Home display
``UEP sites`` and new generated rows are labelled ``UEP site <n>``,
while persisted keys remain ``uep_clusters`` (generation method) and
``uep_cluster`` / ``uep_cluster_member`` (site ``generation_method``).
Saved selections labelled ``UEP cluster <n>`` / ``UEP Site <n>`` with
``Cluster <n>`` display normalised as ``UEP site <n>`` in Magnetic Fields
without rewriting stored records.

*Constraint:* Keep persisted keys unchanged
unless a saved-project schema migration rewrites them.

Older UEP grouping values
~~~~~~~~~~~~~~~~~~~~~~~~~

:Name: ``hier`` and ``kmeans`` grouping values on sites, generation runs and
  Journal records
:Location: ``MuonSite.properties`` of sites made from UEP sites;
  ``GenerationRun.parameters["grouping"]``; ``uep_minima_found`` provenance.
  Read by ``mufinder.services.generation_runs``
  (``_UEP_CLUSTERING_NAMES``) and ``mufinder.services.journal.findings``
  (``_UEP_GROUPING_TEXT``)

Sites generated from an older clustering keep the source job, cluster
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

*Constraint:* These records say how a past result
was made and are not rewritten.

UEP searches
------------

Force tolerance
~~~~~~~~~~~~~~~

:Name: ``batch_optimization_tolerance_ev``
:Location: UEP analysis states in ``ui_state`` and the ``settings`` of a
  ``uep_batch_search`` result, written and read by ``mufinder.app.uep_wizard``
  and ``mufinder.services.uep_results``

The field is ``Force tolerance (eV/Å)``, a gradient norm in eV/Å, and the key
keeps its older name and holds that value, so saved projects restore it. The
schema 8 step copies it into the search's settings under the same name.

*Constraint:* Rename only with a saved-project schema version bump whose
migration rewrites both the form state and the stored settings.

Quantum corrections and energy barriers
---------------------------------------

Phonon source fingerprints and scope
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:Name: ``phonon_source_fingerprints_by_label`` and additive quantum-phonon
  result keys (``phonon_scope``, ``source_relaxation_run_id``,
  ``source_geometry_fingerprint``, ``source_unrelaxed_transition_state``,
  ``source_converged_neb_peak``,
  ``unconstrained_muon_force_eV_per_A``,
  ``unconstrained_muon_force_vector_eV_per_A``)
:Location: Quantum Corrections ``CalculationDefinition.parameters``;
  ``castep_quantum_phonon`` ``Result.data``;
  ``mufinder.services.source_candidates``;
  ``mufinder.services.quantum_results``; ``mufinder.services.zpe_ranking``

Additive schema-11 keys binding quantum-phonon ZPEs and Hessian saddle
verdicts strictly to the geometry revision and phonon scope
(``"full_cell"`` or ``"muon_only"``) they ran on. ``phonon_scope``
defaults to ``"full_cell"`` when absent; ``w1_from_result_data`` returns
``None`` for ``"muon_only"`` payloads; ``phonon_zpe_source_state``
rejects unrelaxed pre-screen results and mismatched geometry fingerprints
once a transition state is relaxed or nudged. ``source_converged_neb_peak``
is written beside ``source_unrelaxed_transition_state`` when the Hessian ran
at a converged NEB peak, with ``geom_force_tol_eV_per_A`` holding the band's
force tolerance when the site records one; a result without it reads as an
unrelaxed estimate. A NEB peak's force check uses the components of
``unconstrained_muon_force_vector_eV_per_A``, or the magnitude when the result
has no vector.

Result file references
~~~~~~~~~~~~~~~~~~~~~~

:Name: ``phonon_file``, ``transition_state_file`` and ``magres_file``
:Location: ``Result.data`` of ``castep_quantum_phonon``, NEB and hyperfine
  results; ``mufinder.services.result_files``

The ``.phonon``, ``.ts`` or ``.magres`` file the result was read from:
relative to the project root with ``/``, or an absolute path for a file
outside the project. MuFinder does not read ``magres_file`` back. An external
``.phonon`` file the user picked is also listed in ``output_files``. Saved projects can hold an
absolute path into the project's earlier folder; see
:doc:`/compatibility_policy`.

Saddle links and stale hops
~~~~~~~~~~~~~~~~~~~~~~~~~~~

:Name: Per-path Energy Barriers saddle-link and reclassification keys
  (``saddle_site_id``, ``saddle_source_key``, ``saddle_stale_reason``,
  ``stale_reason``)
:Location: ``ui_state["energy_barriers_form"]`` (``generated_sources`` and
  ``row_settings``); Energy Barriers ``CalculationDefinition``
  ``configuration``; ``mufinder.services.stopping_sites``

Additive schema-11 fields recording a diffusion path's linked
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

Hop positions
~~~~~~~~~~~~~

:Name: Energy Barriers hop positions (``path_start_fractional``,
  ``path_end_fractional``, ``path_length_ang``) in the initial endpoint
  cell's frame
:Location: ``ui_state["energy_barriers_form"]["generated_sources"]``; Energy Barriers
  ``CalculationDefinition`` ``configuration``;
  ``mufinder.science.energy_barriers`` (``cell_host_drift``);
  ``mufinder.services.source_candidates``

A stored hop's ends are fractional positions in its initial endpoint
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

Magnetic fields and polarisation
--------------------------------

Tensor selector and nuclear-relaxation options
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:Name: ``dipolar_tensor_selector`` / ``nuclear_relaxation_options`` on
  ``MagneticFieldRow``
:Location: ``entities/magnetic_field_rows/<id>.json``; ``mufinder.domain.models``;
  ``mufinder.persistence.project_codec``; ``mufinder.persistence.migrations``

Optional additive mappings (defaulting to ``{}``) storing each row's
secondary Dipolar Tensor atom selector and Nuclear Relaxation options.
Migrated from legacy ``magnetic_field_form`` and
``magnetic_field_workspaces`` when present; schema-11 rows saved without
them decode cleanly with empty defaults.

Explicit sum radius
~~~~~~~~~~~~~~~~~~~

:Name: ``convergence_radius_a``
:Location: ``NuclearRelaxationResult``, ``NuclearWidthTensors`` and their saved
  ``nuclear_relaxation`` results

Persisted name kept as it is: it holds the largest radius of the explicit
sum over the elements.
The Magnetic Fields dialog
labels it ``Explicit sum radius (Å)``.

*Constraint:* Rename only with a schema
migration.

Calculation version of a result
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:Name: ``magnetic_field``, ``magnetic_dipolar_tensor`` and ``nuclear_relaxation``
  records without ``calculation_version``
:Location: ``mufinder.services.magnetic_field_results`` (``uses_older_method``,
  ``CALCULATION_METHOD_VERSION``), read by the Magnetic Fields page, its
  dipolar-tensor, nuclear-relaxation and distribution dialogs and, for
  field records, ``mufinder.services.polarisation_simulations``, which
  copies the version
  into each simulation source

A calculation writes the method version of its numbers in
``data["calculation_version"]``. A record saved before the key existed
counts as older than any version: it keeps its numbers and shows the
older-method note until it is recalculated. Saving, reopening or copying
a record to a workspace never writes the key. An older MuFinder ignores
the key and drops it on save, which marks the result older again.

*Constraint:* The key is additive and no
migration may fill it in, because a missing version is what marks a
result as older.

Calculation version of a simulation source
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:Name: ``muon_polarisation`` simulation ``sources`` entries without
  ``calculation_version``
:Location: ``mufinder.services.polarisation_simulations`` (``SimulationSource``,
  ``older_method_sources``)

Each source records the method version of its fields when the simulation
ran, because the stored traces came from those fields whatever has
happened to them since. An entry saved before the key existed, or from
fields with no version, counts as older until the simulation is run
again. An older MuFinder ignores the key.

*Constraint:* The key is additive and no
migration may fill it in, for the same reason as on the field records.

Plate method version
~~~~~~~~~~~~~~~~~~~~

:Name: ``plate_method_version`` key of a field result and a simulation source
:Location: ``data`` of a ``magnetic_field`` result, ``magnetic_field_results`` in a
  form, and each source of a polarisation simulation
  (``mufinder.services.magnetic_field_results``, ``PLATE_METHOD_VERSION``)

Written for a field result calculated with a ``Plate from photo``, and for
every source of a simulation, where 0 means its fields used no plate. A
field record or source without it was written before the key existed, or
is a field record with no plate, and reads the sample in its owner's saved
form: a plate from a photo, or a voxel grid saved with another padding or
with smoothing, is older. Additive, so no migration.

*Constraint:* It may not be dropped without a
schema migration that first records which results used a plate.

Translation method version
~~~~~~~~~~~~~~~~~~~~~~~~~~

:Name: ``translation_method_version`` key of a field result and a simulation source
:Location: ``data`` of a ``magnetic_field`` result, ``magnetic_field_results`` in a
  form, and each source of a polarisation simulation
  (``mufinder.services.magnetic_field_results``, ``TRANSLATION_METHOD_VERSION``)

Written for a commensurate field result with a component at ``q ≠ 0``, for every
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

*Constraint:* It may not be dropped without a schema
migration that first records which results list their translations.

Host-moment method version
~~~~~~~~~~~~~~~~~~~~~~~~~~

:Name: ``host_moment_method_version`` key of a field result, a tensor result and a
  simulation source
:Location: ``data`` of a ``magnetic_field`` and a ``magnetic_dipolar_tensor`` result,
  ``magnetic_field_results`` and each ``dipolar_tensor_results`` row in a form, and
  each source of a polarisation simulation
  (``mufinder.services.magnetic_field_results``, ``HOST_MOMENT_METHOD_VERSION``)

Written for every field and tensor result and every simulation source. A record,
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

*Constraint:* It may not be dropped while saved host
records without ``atom_index`` can still be read.

Sphere method version
~~~~~~~~~~~~~~~~~~~~~

:Name: ``sphere_method_version`` key of a field result, a tensor result and a
  simulation source
:Location: ``data`` of a ``magnetic_field`` and a ``magnetic_dipolar_tensor`` result,
  ``magnetic_field_results`` and each ``dipolar_tensor_results`` row in a form, and
  each source of a polarisation simulation
  (``mufinder.services.magnetic_field_results``, ``SPHERE_METHOD_VERSION``)

Written for every dipolar-field and dipolar-tensor result and every simulation
source (version 2: fixed 100 Å summation sphere with plane-height cell counts and
full-cell margin). Nuclear-relaxation results do not record or check it. A stored
field result, tensor row or simulation source without the key counts as older
(version 1, box-based sums) until recalculated. Additive, so no migration.

*Constraint:* It may not be dropped while saved field or
tensor results from box-based sums can still be read.
