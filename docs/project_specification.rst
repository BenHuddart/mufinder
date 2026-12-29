Project Specification
=====================

This document is the normative product and architecture specification for
MuFinder, a PySide6 desktop application for muon stopping-site workflows built
around CASTEP and scientific Python tools. It states what the product must do
and the constraints every feature must satisfy. The development process itself
(branching, gates, where code lives) is defined by ``AGENTS.md`` and
:doc:`/architecture`; the per-workflow user guides describe the implemented
behaviour in detail.

When a change alters user-visible behaviour, architecture, validation logic or
the persistence model, update the affected requirement here in the same change.
Git history is the version history of this document.

Product goals
-------------

1. Use a project as the unit of scientific work for a material.
2. Support resumable work across app restarts with full relevant state
   persistence.
3. Track reproducibility through structured provenance, not console text only.
4. Manage all jobs at the project level with lifecycle-aware filtering.
5. Make scientific stage dependencies explicit in product navigation.
6. Keep domain logic, persistence, orchestration, and UI clearly separated.
7. Maintain growth paths for new workflows and execution backends.

Non-goals for the current major release:

- multi-user collaborative editing of one project
- cloud-native orchestration backends beyond local and SSH HPC execution
- DFT engines beyond CASTEP
- a web UI replacing the desktop application
- a public plugin API

Workflow model
--------------

The staged workflow is:

1. project setup and host structure import
2. convergence testing
3. optional pristine host relaxation
4. muon-site generation and structural relaxation
5. relaxation analysis and clustering to distinct muon sites
6. downstream workflows consuming completed relaxed sites: hyperfine coupling,
   magnetic fields, quantum corrections and energy barriers

Dependency policy:

- downstream workflows consume completed structural muon relaxations as durable
  project entities, never unrelaxed candidates, with one stated exception:
  magnetic fields may use UEP sites as unrelaxed estimates, for a quick field
  estimate before any relaxation has run. Fields, dipolar tensors and nuclear
  relaxation computed at a UEP site are labelled as estimates wherever they are
  shown, and the workflow offers relaxation-analysis clusters before UEP sites
  once they exist for the host
- hyperfine coupling, quantum corrections, magnetic fields and energy barriers
  select sites from the shared Site catalogue (``StoppingSite`` records):
  equilibrium relaxed sites for endpoints and downstream DFT workflows,
  unrelaxed UEP estimates in magnetic fields, and transition-state records in
  energy barriers and opt-in quantum-corrections Hessian pre-screens
- convergence outputs prefill the project calculation defaults
- a pristine relaxation output may become the active host basis for later
  stages

Information architecture
------------------------

The main shell has a project navigator listing the stages by phase on the left, a stacked
stage/workflow panel in the centre, and the global job dashboard in a
collapsible tray along the bottom. Project-wide views are always available regardless of the selected stage,
and stage panels surface their prerequisites and dependency gaps.

The project home reminds a user returning to a project what it found and where
they stopped, without repeating the navigator: the host and its convergence
defaults; the stage of the latest activity with a link to it; the pinned muon
sites beside a survey of the host cell; one line of the later workflows'
results; and the newest Journal entries (see :doc:`/user_guide/project_home`).

Project model and persistence
-----------------------------

A project is a directory ending in ``.mufinder`` that stores all scientific and
application state for one material: structures, calculations, runs, jobs,
results, muon sites and clusters, provenance records, a UI state snapshot,
imported raw source files and generated run artifacts.

Storage layout:

- ``project.json`` manifest
- ``state.json`` for UI state, including per-workflow simulation-cell selection
  under ``workflow_supercells``
- ``provenance.jsonl`` append-only provenance stream
- ``entities/<type>/<uuid>.json`` for structures, sites, calculations, runs,
  jobs and results
- ``imports/`` for copied source inputs
- ``files/`` for run input and output artifacts

Persistence requirements:

- projects are saved and loaded explicitly, and closing a visible session with
  an open project prompts to save first when workflow UI state changed since the
  last save
- workflow-relevant UI state is persisted where appropriate
- provenance and the source files needed for reproducibility are preserved
- cross-entity references are validated before save
- each project file is replaced atomically, so a full disk or a crash during a
  save leaves the file being written with its earlier content
- saved supercell assets are persisted as ``Structure`` entities with
  ``properties.supercell_asset`` metadata rather than as a separate entity type
- current persisted names follow :doc:`/persisted_data`, and compatibility shims
  follow :doc:`/compatibility_policy`

Domain model
------------

Core entities: ``Project``, ``Structure``, ``WorkflowStage``,
``CalculationDefinition``, ``CalculationRun``, ``Job``, ``Result``,
``MuonSite``, ``MuonSiteCluster``, ``ProvenanceRecord``, and the
application-level ``ExecutionTarget`` profile referenced by project jobs. The
project also stores its ``host_structure_id`` and a project-level
``magnetic_structure`` (including MCIF-derived content). All references between
entities are UUID-based.

Job model and execution
-----------------------

Job lifecycle
~~~~~~~~~~~~~

A job record stores one of four states (``JobStatus`` in
``mufinder.domain.enums``): ``defined``, ``active``, ``completed`` or
``ended``. An active job also stores what it was last seen doing
(``submitting``, ``queued``, ``running`` or ``retrieving``) and an ended job
why it did not finish; job tables show those as the words ``failed``,
``stopped`` and ``cancelled``. Workflow rows show a ``defined`` job whose
inputs are configured as ``ready``.
:doc:`/job_lifecycle` is the authoritative transition contract. The job system
provides a centralized registry and dashboard, typed tags for stage and
calculation type, strictly validated lifecycle transitions, and restart and
reload synchronization.

Calculation job architecture
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- Workflow expansion produces resolved ``JobSpec`` objects.
- CASTEP input rendering consumes only resolved ``JobSpec`` objects.
- Workflow logic, template expansion and variation handling stay separate from
  CASTEP syntax rendering.
- Validation and serialization are separate concerns.
- Default and override behaviour uses one explicit precedence order in one
  implementation location (``mufinder.workflow.merge``).
- HPC execution metadata accompanies ``JobSpec`` objects and never replaces
  their scientific content.

Local execution
~~~~~~~~~~~~~~~

- Submission entry points exist on workflow rows in ``ready`` state and on
  shared job-dashboard rows once jobs have entered the submission lifecycle.
- Each workflow panel exposes a run action that persists the current
  configuration and submits the selected rows, or every row when none is
  selected; the action's label states which of the two it will do.
- Configuring a sweep persists the configuration snapshot without generating
  CASTEP input files; inputs are materialized when the user submits ready rows.
- Configured rows show ``ready`` before submission even though no input files
  exist yet, and a row's sweep value becomes read-only while its job is active
  and once it completes; a failed, stopped or cancelled row stays editable.
- Local execution runs in background process management and never blocks the
  UI. Multi-job submission supports sequential and parallel modes with
  user-controlled concurrency.
- Local execution configuration persists an MPI launcher path (``mpirun``) with
  user path selection and discovery fallback.
- Output parsing extracts at least the final energy (preferring
  ``NB est. 0K energy`` where available), the maximum force magnitude, and
  success or failure markers. Convergence tables show final energy and maximum
  force per row with enough numeric precision to compare small differences.
- Cancellation is available for active local jobs. Completed jobs leave the
  shared dashboard after a successful finish.
- Failed, stopped and cancelled jobs can be resubmitted from the dashboard,
  which runs the job's workflow row again with inputs rebuilt from the row;
  when the job has a checkpoint, the user chooses between continuing from it
  in the same working directory and starting again. Their ``*.err`` files can
  be inspected with contextual
  excerpts around failure lines. Starting a job again clears its outputs and
  keeps its regenerated inputs.
- Status displays use intuitive colour cues for running, completed, failed and
  cancelled states.

Remote (HPC) execution
~~~~~~~~~~~~~~~~~~~~~~

- Cluster profiles are persisted globally and selectable at submission time,
  and support configurable CASTEP executable paths. A profile lists the
  cluster's queues (partitions), each able to override the walltime, cores per
  node, memory, executable and template, and a submission picks one.
- SSH key authentication is primary; password fallback is supported.
- Unknown SSH host keys require explicit user trust confirmation before first
  use (trust on first use). Trusted keys are persisted in user-scoped settings
  keyed by cluster endpoint, and a host-key mismatch hard-fails with explicit
  recovery guidance.
- The scheduler abstraction supports SLURM script submission and addqueue
  command submission. Submission scripts for script-based schedulers are
  generated from user templates with runtime variable substitution. A built-in
  Redwood/Glamdring preset exists. Both schedulers expose a queue (partition)
  choice; addqueue clusters also expose memory-per-process and comment
  runtime controls and allow a blank walltime, while script-based SLURM
  clusters require one.
- Scheduler command resolution uses a configured absolute command path when
  one is set and otherwise probes the non-interactive SSH shell.
- The dashboard tracks cluster name and remote scheduler job id alongside
  status; queue monitoring supports periodic polling and manual refresh;
  connection state is surfaced with a status indicator and last-checked
  timestamp; queue-polling transport failures surface an explicit error with
  troubleshooting guidance.
- Completed remote jobs trigger automatic output retrieval for workflow
  parsing. Walltime-stopped jobs map to ``stopped`` and run again
  directly from their row or with ``Resubmit…``; a successful resubmission updates the row with the
  replacement scheduler id.
- Before a job is submitted into a new remote directory, the application
  checks whether that directory exists and asks before overwriting one that
  does. A job whose directory cannot be checked is not submitted and is
  reported as a submission failure.
- Labels used in scheduler commands and remote paths are validated against a
  strict safe character set before submission, and recursive remote deletion
  uses SFTP traversal rather than a shell ``rm -rf``.
- Cluster-facing connection, submission, cancellation, refresh and polling
  failures present concise summaries with expandable details and actionable
  recovery suggestions.

Job tables and the dashboard
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- Shared dashboard rows appear in the order their jobs were created, and that
  order survives closing and reopening the project; changing a job's state,
  including resubmitting or continuing it, never moves its row.
- Dashboard controls are per-row action buttons; a context menu may offer the
  same actions for the selection in addition.
- Text inside table rows does not change with the selection. Selection counts,
  hints and scope are shown outside the rows so tables stay usable on a small
  screen.
- Every workflow job table offers the same right-click row menu, in the same
  order, omitting only the actions that table does not have. The Menu key and
  Shift+F10 open it from the keyboard for the current row.
- Workflow row tables support removing the current row or the selected rows
  with Delete and Backspace, not only with pointer-driven controls.
- Editing the parameters of several rows in one dialog never changes a
  parameter the user did not touch. Parameters whose values differ between the
  rows are marked as such, keep each row's own value unless edited, and apply
  to every row once edited.
- An action on a selection that mixes applicable and inapplicable rows acts on
  the applicable rows and reports how many it left out: before the action where
  the control can show it (menu entries, prompts) and afterwards otherwise (the
  status bar after a submission). It is unavailable only when no selected row
  qualifies.
- A control embedded in a table row acts on the whole selection when its row is
  part of a multi-row selection, after a prompt offering "all selected rows",
  "this row only" and "cancel". A control on a row outside the selection first
  moves the selection to that row and then acts on it alone. Inherently
  single-row controls never prompt. A row's Configure button is one of them:
  it opens that row alone whatever is selected, and the selection is
  configured together from ``Configure selected parameters…`` or the row menu.
- Every action that removes, cancels, dismisses or deletes is confirmed
  before it takes effect, from every entry point, with the safe choice as the
  default. An action covering several operations at once (Delete on a mixed
  dashboard selection) presents them in a single summary before any runs.
- Removing rows asks one confirmation for the whole batch, stating how many
  rows have a submitted job and how many running jobs will be cancelled.
  Removing a row that already has associated files warns and offers both
  permanent deletion and moving the files into an archival subfolder outside
  the active workflow set; for several such rows the prompt offers
  ``Delete all`` / ``Move all``.

Provenance and the journal
--------------------------

Provenance is structured and queryable. Each significant action records its
action type, stage context, parameter snapshot, input and output entity links,
associated job where relevant, timestamp and actor, so that what was run, with
which inputs and options, can be reconstructed.

The ``provenance_log`` route surfaces as a user-facing ``Journal`` page derived
from the persisted ``provenance.jsonl`` records rather than inferred job
history. Entries are grouped by local calendar day with human-readable date
headers, one compact card each with the local time. The default presentation is
curated and narrative-focused: it includes major workflow actions, submission
milestones, comparison-table creation, terminal calculation outcomes and the
findings that conclude a study (UEP minima, grouped sites, magnetic fields,
polarisation simulations, zero-point energies and barriers), and omits intermediate runtime states such as queued, running and retrieving. A card
expands to the details logged for it and the exact time, and links to its
workflow page. The Journal follows MuFinder branding as a notebook-style
expedition record using the existing palette and typography tokens; a stamp
marks milestones, completions, entries needing attention and failures, and red
marks failures only. Export supports plain text by default and Markdown as a
secondary format, giving the curated summary of each entry rather than its
details or raw provenance rows.

UI architecture
---------------

- MVVM-like separation with a service layer: views are thin and delegate to
  services; services own orchestration and validation; the domain layer stays
  GUI-independent. The package layers and their dependency directions are
  defined in :doc:`/architecture`.
- Long-running operations never block the UI; background execution signals
  updates thread-safely.
- Startup shows the splash screen as early as practical after ``QApplication``
  setup. Heavyweight feature imports and non-critical initialization run only
  after the splash is exposed, and new startup functionality must preserve
  this ordering.

Workflow requirements
---------------------

Convergence testing
~~~~~~~~~~~~~~~~~~~

- The parent ``Convergence Testing`` node opens a dedicated overview page. The
  parent stage is complete only when both the project default cutoff and the
  project default k-point grid are set.
- The overview page explains that both the plane-wave cutoff energy and the
  reciprocal-space sampling must be converged before later workflows are
  trusted, and shows two horizontally arranged notebook-style pinned regions
  (cutoff on the left, k-points on the right). Each region has a short
  explanation, a summary of the stored project default that mirrors the child
  workflow's formatting, and an action card that opens the child workflow.
- Pinned plots update only when the user adopts a project default from the
  corresponding convergence analysis dialog. Overview snapshots persist in
  ``Document.ui_state["convergence_overview_snapshots"]``, separately from the
  examiner-dialog restore state, and record ``host_structure_id``,
  ``simulation_cell_structure_id``, the adopted ``default_value``,
  ``energy_threshold``, ``force_threshold``, the plot
  payload derived from the examiner's ``plot_data``, and k-point point-label
  metadata when needed. A snapshot renders only when it matches the active host
  structure and the current recommended default; otherwise the page shows a
  dotted placeholder plus the current project-default summary without blocking
  the child workflows.
- Each child workflow has setup, run and analysis stages with persisted
  datasets and plot metadata, workflow-aware CASTEP parameter entry with
  curated basic fields and advanced disclosure, typed controls and parameter
  help backed by keyword metadata, a sweep builder supporting manual lists and
  start/stop/step range generation, and optional subset overrides that apply
  alternate parameter values to selected rows.
- The examiner judges energy per atom, maximum force and optional maximum
  stress with one criterion, relative to the finest point of the sweep, and
  checks a cutoff sweep's length with a power-law fit that never changes the
  recommendation. It persists its inputs and outputs so plots and results are
  restorable when it is reopened.
- Adopting a converged default persists the value, the thresholds, the cell
  and the functional, and records it as converged rather than set manually.
  Project-level defaults, including the cutoff, are visible from the GUI.
- The k-point spacing and grid mapping follows
  :doc:`/castep/kpoint_spacing_convention`.

Project defaults
~~~~~~~~~~~~~~~~

- The project stores three calculation defaults: XC functional, cutoff energy
  and k-point grid.
- Every workflow tab that consumes them shows the same compact project-defaults
  strip; criteria and converged-with functional belong in its tooltips
  and details dialog, not in the tab header.
- Adopting a cutoff or k-point default records the XC functional the sweep was
  run with and makes it the project default functional; a sweep whose points
  used different functionals records none and does not change the project
  default. Adopting a result converged with a functional different from the
  current project default must be confirmed by the user.
- All three defaults are directly editable and clearable without running a
  convergence test. A manually entered cutoff or grid is recorded as such (no
  criteria or converged-with functional) and does not change the
  project default functional.
- Changing the functional never discards a converged cutoff or k-point default;
  a default converged with a different functional is visibly flagged instead.
- The project default functional seeds the default ``XC_FUNCTIONAL`` of new
  rows in every workflow and never overrides a functional set explicitly on a
  row. Projects without a stored functional behave as they did before the
  default existed.

Pristine relaxation
~~~~~~~~~~~~~~~~~~~

- Optional host-only geometry relaxation whose relaxed structure is persisted
  as a first-class ``Structure``.
- The workflow supports multiple user-labelled rows in one configuration
  snapshot. Each row chooses its own simulation cell (unit cell or a saved
  supercell) and exposes a fixed-cell control that serializes to
  ``FIX_ALL_CELL : TRUE/FALSE``.
- Workflow defaults include the project cutoff energy and k-point grid when
  set. A row that uses a supercell has its k-point grid recomputed to preserve
  equivalent reciprocal-space density relative to the recommendation reference
  lattice, scaling each component by the reciprocal-axis change and rounding
  up; the recommendation persists the lattice it was derived from so the
  scaling is deterministic.
- Completion handling retrieves and parses both ``.castep`` and ``-out.cell``.
  A run whose geometry optimization did not converge is not treated as
  successful. Parsed relaxed lattices expose ``a``, ``b`` and ``c`` in the
  workflow table, each with its change against the host, and in the result
  payload.
- A ``Generate comparison table`` feature compares one or more completed DFT
  relaxations against the active experimental host structure as a persisted
  subtab with editable title, a one-line tooltip on each metric, a link to the
  metric descriptions in the user guide and CSV export
  (see :doc:`/user_guide/pristine_relaxation` and
  :doc:`/user_guide/comparison_table`).

Muon site generation and relaxation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- Generation methods: random constrained filling (by direct muon-muon
  separation or by a target number of positions with automatic spacing
  estimation), near-element placement, manual entry (fractional or Cartesian),
  and UEP cluster source rows from saved UEP analysis state (see
  :doc:`/user_guide/uep_workflow`).
- Generation constraints: periodic minimum-image muon-muon and muon-atom
  distances, attempt-capped sampling, symmetry-equivalent random-position
  reservation, and an internal deterministic seed for regression tests (not
  exposed in the UI).
- Staging selected positions prompts for positive muon, muonium or both charge
  states before rows are created. The relaxation table presents charge states
  as separate positive-muon and muonium tabs rather than a per-row charge
  column, and CASTEP total charge stays workflow-controlled: ``+1`` for the
  positive muon and ``0`` for muonium.
- Relaxations performed outside MuFinder can be imported as read-only rows
  (see :doc:`/user_guide/relaxation_import`).

Relaxation analysis and clustering
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- Relaxed sites and energies are extracted from completed relaxations,
  filtered by displacement and quality constraints, clustered, and summarised
  as distinct sites with representative structures (see
  :doc:`/user_guide/structural_relaxation_analysis` and :doc:`/user_guide/site_generation`).
- Distinct sites can be pinned on the Muon Sites summary page, which is the
  source downstream workflows read, and exported as CIF. Each pinned site
  records its cluster's representative relaxation job, which resolves it to the
  relaxed muon site quantum corrections and energy barriers start from, under
  the same eligibility rules as the full list. A charge state with no pin, or a
  pinned site that no longer resolves, is reported on the downstream page with
  a link to the Muon Sites page.

Host structure magnetic editing and the supercell editor
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- The host-structure view supports per-atom scalar spin entry in units of
  ``ħ/2`` and propagation-vector entry in reciprocal-lattice units.
- Spin-arrow display defaults to disabled for a non-magnetic host and
  auto-enables when any per-atom spin is set non-zero; spins render as clearly
  visible 3D arrows with signed styling for opposite directions.
- The panel opens the atom table at the width of its contents and gives the rest
  to the viewer, with a user-resizable split between them; current-structure
  metadata is a one-line summary; left-clicking empty space in the viewer clears
  the atom selection.
- The Supercell Editor names the host whose supercells it lists, provides a
  compact diagonal scaling row (Nx × Ny × Nz) and a general full 3×3 integer
  matrix mode that, while ticked, sets the cell and disables the scaling row
  (an unticked general matrix returns when it is ticked again while the editor
  is open),
  states the previewed cell's matrix, atom count, image distance
  and cell lengths, warns when the cell does not fit a non-zero propagation
  vector, gives read-only visual verification of the magnetic pattern across
  the generated supercell, and lets the user save, name, edit, delete and
  select reusable project supercells. The saved list says which workflows
  select each cell or use it in configured jobs. Editing the matrix of a saved
  supercell already frozen into a configured calculation creates a future-use
  copy with its own name, reported in the status line, rather than rewriting
  the frozen structure (see :doc:`/user_guide/supercells`).

Workflow-scoped simulation cells and supercell assets
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- Each workflow stage resolves its own effective simulation cell independently
  and persists its selection under ``state.json`` ``workflow_supercells``. The
  modes are ``unit_cell`` (the active host) and ``saved_supercell`` (a saved
  derived structure snapshot).
- Saved supercell assets are regular ``Structure`` entities carrying
  ``parent_structure_id`` equal to the active host id,
  ``properties.supercell_asset.matrix``,
  ``properties.supercell_asset.owner_workflow_stage`` (nullable: the workflow it
  was saved from, null when saved from the host page),
  ``properties.supercell_asset.source_asset_structure_id`` (nullable: the frozen
  cell a future-use copy came from, or the source of a copy in an older project) and
  ``properties.supercell_asset.saved_at`` (when it was last saved). They are
  reusable across workflows for the same host and have user-facing names
  editable in the Supercell Editor.
- Workflows that select the same asset share it; selecting never copies, so the
  library holds one entry per cell. Saving a changed matrix on an asset that other
  workflows select asks first and names them.
- Convergence definition snapshots freeze the resolved simulation cell: the
  resolved structure id in ``CalculationDefinition.input_structure_ids[0]`` and
  lightweight provenance (``simulation_cell_mode``,
  ``supercell_source_workflow``) in the calculation parameters. Materialized
  ``.cell`` files render from that frozen snapshot, never from host-preview
  state.
- ``Project.supercell_matrix`` is read-only compatibility data: it seeds the
  Supercell Editor only in a project with no saved supercell for the active host,
  nothing writes it, and it does not govern workflow calculations.
- Invalid, missing or host-mismatched saved selections fall back safely to
  unit-cell mode, and selection state can be normalized.
- Stale all-zero supercell spin arrays are repairable from host magnetic
  metadata, and host spin extraction falls back to magnetic moment vectors, so
  spin-polarized workflows keep serializing the expected ``SPIN=`` tokens.

Magnetic fields
~~~~~~~~~~~~~~~

- Magnetic structures are built with the propagation-vector formalism from
  Fourier components over the host atoms; MCIF-derived structures seed them.
- Dipolar local fields and field distributions, dipolar tensors and nuclear
  dipolar linewidths are evaluated at muon sites, with symmetry-equivalent
  sites and muon-induced distortion corrections available; optional
  ``muesr`` / ``muLFC`` backends are used where installed, with clear errors
  otherwise (see :doc:`/user_guide/magnetic_fields`).
- The contact field follows the backend's contact shell, averaged once over
  every component of the order, and a shell that splits a tie of ions with
  different moments is warned of, in the settings and on each result.

Hyperfine coupling
~~~~~~~~~~~~~~~~~~

- Hyperfine jobs start from the same completed structural muon relaxations as
  quantum corrections, under the same eligibility rules, and are row-driven:
  each eligible relaxed site runs one CASTEP job whose status is the row's.
- Each job writes ``TASK : MAGRES``, ``MAGRES_TASK : HYPERFINE``,
  ``SPIN_POLARIZED : TRUE`` and the
  ``H:mu`` ``SPECIES_MASS`` / ``SPECIES_GAMMA`` blocks; muonium sites run
  neutral with ``SPIN=1`` seeded on the muon. Row settings cannot override the
  workflow-controlled keywords.
- A completed job reports the muon's hyperfine tensor in the physical sign
  convention (CASTEP's is the opposite), its isotropic and dipolar parts in
  MHz, and the contact field in tesla from CASTEP's PAW-reconstructed
  ``.magres`` output. A missing or unreadable ``.magres`` fails the job.
- A result's coupling, in Å⁻³ per μB, can be written into every Magnetic
  Fields form whose selected muon site is the result's site, divided by the
  ``1/r^3``-weighted mean Mulliken moment of that form's contact shell from the
  source relaxation. A form's default site counts before the form is first
  edited. Overwriting a different nonzero coupling is confirmed first; nothing
  changes when no form shows the site. A shell that splits a tie of different
  moments is warned of.

Quantum corrections
~~~~~~~~~~~~~~~~~~~

- Quantum phonon calculations start only from completed structural muon
  relaxation results. UEP candidates, generated sites, pristine relaxations,
  failed jobs and manual sites without relaxation provenance are not valid
  sources.
- The workflow is row-driven: each eligible relaxed site runs one CASTEP
  phonon job. The table shows each row's ``Farms``, its tooltip gives
  ``Displacements`` (``3 × atom count``), and the row's status is its job's status,
  ``ready`` before it has one. A row's parameters are editable while it has no
  job, its job is ``defined``, or its job failed, stopped or was cancelled
  (the next run rebuilds the inputs), and read-only otherwise with a one-line
  reason.
- Each job writes ``TASK : PHONON``, ``CONTINUATION : DEFAULT`` (a new run
  without a checkpoint, a resumed one with it), ``PHONON_KPOINT_MP_GRID 1 1 1``,
  ``PHONON_METHOD : FINITEDISPLACEMENT``, ``NONSCF_EIGENVALUE_TOL`` and explicit
  ``H:mu`` ``SPECIES_MASS`` / ``SPECIES_GAMMA`` blocks, which a fresh run reads
  from its own ``.cell``; ``num_farms`` greater than one adds ``NUM_FARMS``.
  Quantum Corrections and Energy Barriers allow 1 to 999 farms and read a
  higher saved count as 999. Submission requires at least one MPI rank per farm.
- Finite displacement is the only phonon method; the configuration offers no
  method or pseudopotential choice. A row an older version configured for DFPT
  or linear response is submitted as finite displacement with a one-line
  notice naming it.
- Only completed phonon jobs produce persisted result rows. ``.phonon`` files
  are expected outputs and are retrieved from cluster runs; with task farming
  active, ``*_farm001.castep`` is accepted as the primary CASTEP output. The
  muon mass CASTEP reports in the ``.phonon`` header is checked on every run.
- A phonon job can run on any execution target. Projects that hold the
  ``castep_quantum_singlepoint`` jobs of the earlier two-job design keep them as
  records: a row with only such a job is ready and writes its phonon job to a
  directory of its own, and a row whose singlepoint is still active is refused
  submission until it finishes or is cancelled.
- Parsed results persist the selected muon-dominated modes, per-mode and total
  zero-point energy, witness metrics, output files and source relaxation
  provenance. The page lists each site once, with its result and—once at least
  two comparable sites have results—its zero-point-corrected relative energy,
  ``Δ(E + ZPE)``. ``Open analysis`` on a selected site
  opens an interactive window with a
  ``Phonon modes`` tab (all Gamma-point modes, the muon-dominated subset
  highlighted, one selected mode synchronized to a muonated-structure viewer
  with amplitude-controlled playback) and a ``Muon coupling`` tab
  (the muon's nearest atoms with distance and ``|c| = -w2``, sortable by any
  column, covariance and correlation tensors for the selected atom, and any
  other pair on request).
  Path-integral molecular dynamics is out of scope.

Energy barriers
~~~~~~~~~~~~~~~

- The workflow is one page built around the hop, with no tabs: the ``Hops``
  table across the top, the structure viewer below it, and a step card for the
  current hop beside the viewer. ``Add hops…`` opens a dialog with Site
  catalogue endpoint pickers (``Initial`` and ``Final``, single-select
  equilibrium stopping sites, kept as soon as they are picked), optional
  ``Max length``, and a path-symmetry note.
- Path generation is explicit and pair-scoped: selecting the same site for both
  endpoints generates symmetry-equivalent same-site hops while excluding
  zero-length self-maps. Two hops are equivalent only when one symmetry
  operation maps both endpoints of one onto those of the other, respecting a
  collinear magnetic order on the host (operations preserving or globally
  flipping the spin pattern).
- The ``Choose transition state`` window, opened from the step card, embeds an
  interactive 3D symmetry-guided saddle
  explorer (0D/1D/2D symmetry loci, Wyckoff and corridor midpoints, live
  clearance and optional UEP profiles, snap to maximum clearance or UEP saddle,
  and saving host-cell transition states) above a ``Saved transition states``
  table with direct hand-offs to ``Muon Sites > Relaxations`` (symmetry-preserving
  or muon-fixed staging), ``Quantum Corrections`` (Muon-only Hessian), phonon
  mode analysis, transverse imaginary-mode off-ridge nudging, reclassification
  as an equilibrium stopping site, and the Site catalogue. ``Link to this hop``
  links a saved transition state to the hop the window shows. Candidate loci
  are discovered only while the window is open, for its hop; a failed discovery
  is not remembered and offers ``Retry``. Each candidate keeps every method
  that found it and is judged by the pristine-host operations that leave it in
  place, each taken once as the map fixing the unwrapped candidate and applied
  to the hop's unwrapped sites: ``Zero force at midpoint``, ``Exchange axis``,
  ``Exchange plane``, ``Line through both sites``, ``Plane through both
  sites``, ``Geometric seed``, ``Symmetry undetermined`` or ``Not a direct
  saddle`` (an operation moves the pair of sites, or the candidate is on a site
  or beyond one on a line both share). A card under the list gives the
  selected candidate's verdict and sentence, and a moved candidate is judged
  again where it is. Candidates are ordered clear of the host first (at least
  0.8 Å from every host atom; closer candidates rank last but stay listed),
  then by verdict, then by distance to the finite hop segment. Geometric
  Voronoi and Wyckoff seeds sit under a collapsed ``Details`` toggle, and a
  line above the list counts the sampled positions judged an exchange point
  (zero force along the hop) and those on a line or plane through both sites,
  or says only the identity was found or the symmetry could not be determined.
- Each ``Hops`` row shows ``Hop`` (name and length), ``Status``, signed
  ``Forward``, ``Fwd + ΔZPE`` and ``Reverse``, ``Method`` (``NEB`` or
  ``direct``), per-row ``Configure…`` and per-row ``x`` removal (plus
  ``Remove selected``, row menu, and Delete/Backspace); the linked saddle or
  seed and the farm count are on the card and in the row tooltip. The step
  card shows the direct saddle route (``Candidate``, ``Relaxation``,
  ``Saddle Hessian``, ``Result``) and the NEB route (``Seed``, ``Band``, with
  the band's reaction profile), each step with its own status and actions.
  Users can link a shared
  transition state across hops (or keep ``Auto (IDPP)``), view classical and
  Ito *et al.* ZPE-corrected barriers (including signed negative ``Fwd + ΔZPE``
  and comparability/scope caveats) directly from a relaxed transition state
  (``direct``) or a completed NEB band, seed climbing-image NEB
  ``POSITIONS_FRAC_INTERMEDIATE`` from the linked transition state with
  snapshotted submission provenance, inspect imaginary-mode vs hop/band tangent
  alignment, and promote a strict interior NEB peak to a transition state
  preserving its distorted supercell geometry (see
  :doc:`/user_guide/energy_barriers`).

Structure import and MCIF magnetic extraction
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- Supported inputs are CIF (``.cif``), MCIF (``.mcif``) and CASTEP CELL
  (``.cell``). Import parses CIF and MCIF with ASE and CELL files with the
  geometry-only mode of ``mufinder.castep_io.cell_parser``, copies the source file
  into ``imports/``, creates the structure entity (optionally as the active
  host) and appends a provenance record. Unsupported extensions, invalid
  content and missing files produce explicit user-visible errors.
- MCIF extraction parses propagation vectors from the known scalar tags and
  ``_magnetic_propagation_vector_kxkykz`` triplets, preserving several vectors
  in reciprocal-lattice units up to the three-vector basis of the magnetic
  model and mirroring the first to the legacy ``propagation_vector`` property;
  parses atom labels from ``_atom_site_label`` and moment vectors from dotted
  and underscored ``_atom_site_moment`` loops, including uncertainty and
  fraction notation; maps moment labels onto host atom indices by exact label
  or a unique ``label_...`` expansion; attaches the metadata to structure
  properties; populates the project-level magnetic structure when the import
  becomes the active host; derives per-atom scalar spins for editing and
  visualization; and promotes the moments to propagation-vector components with
  phase-corrected Fourier coefficients so the evaluated unit-cell moments
  reproduce the imported labelled moments.
- Generated ``.cell`` files include inline ``SPIN=<value>`` tokens on
  ``POSITIONS_FRAC`` rows when spin polarization is enabled and omit them
  otherwise.

Assumptions and known risks
---------------------------

Assumptions: single-user desktop operation, with CASTEP as the primary backend
in the current release window.

Known risks: parser variation across CASTEP and MCIF inputs; HPC connection
instability and recovery complexity; scale limits of entity-per-file storage
as projects grow; normalization of magnetic metadata from diverse MCIF
dialects.

Engineering requirements and definition of done
-----------------------------------------------

Every feature and bug fix must satisfy these requirements, which CI enforces
(:doc:`/quality_and_automation`):

1. Tests in ``tests/`` cover the normal execution paths, input validation and
   failure modes, and persistence behaviour where the feature writes or reads
   project data.
2. Documentation in ``docs/`` describes the user-facing behaviour, the inputs,
   outputs and constraints, and any workflow dependencies the feature
   introduces.
3. The change is not complete until both the test and documentation gates pass
   in automation.

A feature is done only when the implementation is merged, its tests are
present and passing, the coverage threshold is maintained, the Sphinx
documentation builds cleanly, and the documentation reflects the final
implemented behaviour.
