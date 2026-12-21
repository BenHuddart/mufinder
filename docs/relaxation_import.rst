CASTEP Relaxation Import
========================

This page is the contract for importing muon geometry optimisations that CASTEP
ran outside MuFinder, so that their relaxed muoniated structures can be sources
for Quantum Corrections and Energy Barriers. How to run the importer, the dialog,
the files it writes and how to remove an import are in
:doc:`/user_guide/relaxation_import`; this page covers what the importer checks,
what it builds and the rules it keeps.

Only geometry optimisations with a muon in them are imported. Runs of the host
alone and runs of other CASTEP tasks are listed with the reason and not imported.
The relaxed structure is what the import is for: recovered parameters are shown
and inherited downstream, but no shortfall in recovering them blocks an import.

The readers are ``castep_io.param_parser`` and ``castep_io.run_parameters``;
supercell inference is ``science.supercell_matching``. In ``services``,
``relaxation_import`` scans a folder and writes nothing,
``relaxation_import_commit`` copies files and builds entities and provenance, and
``relaxation_import_removal`` removes a batch. In ``app``,
``relaxation_import_dialog`` holds the scan thread and the review dialog, and
``workflow_controllers.imported_relaxations`` attaches rows to the definition.

Research data boundary
----------------------

No research data, and no reference to it, belongs in this repository: no paths to
research directories; no project, sample or material names in prose, code,
docstrings, test identifiers, comments, ``.gitignore`` entries or launch
configurations; and no copied output files.

Every test fixture for the importer is hand-authored and synthetic: a minimal file
written to a documented file shape, never a trimmed copy of a real run.

The scan
--------

``scan_relaxation_folder`` turns a folder into a ``RelaxationFolderScan``. It
changes no document and writes no file, and it never raises for one bad run: each
``DetectedRun`` carries its own warnings and blockers. A blocker means the run
cannot be imported; a warning is shown and does not stop the import.

Finding runs and their files
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- A run is a ``<seed>.castep`` anywhere under the folder. The search follows no
  symbolic links to directories. A folder it cannot open is reported, not passed
  over.
- The search skips individual farm logs (``<seed>_farmNNN.castep``).
- ``.castep`` files with the same name and bytes are copies of one run and are
  listed once; the copy kept is the one with most of the run's files beside it.
- The ``.cell``, ``-out.cell`` and ``.param`` are taken from beside the
  ``.castep``, then from the closest directory holding that name, counted in
  directories apart. A file beside another ``.castep`` of the same seed belongs to
  that run. Two different files equally close are refused rather than chosen
  between (byte-identical copies are accepted), and a file that would fill one
  role for several runs fills it for none. Notes name any file read from another
  folder.
- A seed carries no meaning beyond the row label and job folder. A seed that
  cannot name a folder (empty, not printable, or with a leading or trailing space
  or dot) is a blocker.

What is checked
~~~~~~~~~~~~~~~

A run is blocked when:

- its ``.castep`` cannot be parsed or the calculation did not complete;
- its ``.cell`` or ``-out.cell`` is missing, refused by pairing or unreadable, or
  the two do not hold the same atoms (``H:mu`` and ``H`` count as one);
- its input cell is not an integer supercell of the active host, or its atom
  count or composition is not the host's repeated ``det(S)`` times plus a muon;
- the relaxed cell holds no muon although the input cell does.

Three reasons replace every other blocker and warning, since the rest would only
be consequences: a seed that cannot name a folder; no muon in the structure
(``No muon in this structure.``); and a ``task`` other than a geometry
optimisation (``This is a <TASK> run, not a geometry optimisation.``).

The muon is the last ``H:mu`` in the cell or, failing that, a bare ``H`` when the
cell holds exactly one. A cell that is exactly the host tiled, with nothing added,
holds no muon even when the host's own ``H`` would otherwise qualify. A muon
labelled as a bare ``H`` in the relaxed cell is relabelled ``H:mu`` on import,
with a warning.

Supercell and host match
~~~~~~~~~~~~~~~~~~~~~~~~

The supercell matrix is recorded nowhere in a run, so it is inferred as
``S = round(L_input @ inv(L_host))`` from the **input** cell. ``S`` is accepted
when its residual from the nearest integer matrix is at most
``IMPORT_SUPERCELL_TOLERANCE`` (``1e-3``) and ``det(S) > 0``. The tolerance is far
tighter than the one structure comparison uses, because an input cell is built as
an exact supercell of its host and differs from one only by rounding.

A matching lattice is not proof on its own, so the atom count and composition are
checked too. Positions are not compared. A scan without host species skips the
count and composition checks, and one without a host lattice infers no matrix.
MuFinder never builds a host from an input cell; the import action refuses before
the folder dialog opens when there is no project or no active host.

Charge state
~~~~~~~~~~~~

Charge alone sets the charge state; spin polarisation is not consulted. The total
charge comes from the ``.castep`` echo, or from the ``.param`` when the echo gives
none: ``+1`` is a positive muon and ``0`` is muonium. When neither gives one of
those values (including a ``.param`` with no ``charge`` line and no charge in the
echo), a warning says so and the run is imported as a positive muon.

Parameter recovery
------------------

The ``.castep`` parameter echo is the only record of what ran; a ``.param`` beside
it may never have been the file submitted. ``merge_parameters`` takes each keyword
from the ``.castep``, then the ``.param``, then the input ``.cell`` (only its
k-point grid), and records a ``ParameterConflict`` wherever two sources gave
different values. The dialog shows the conflicts before anything is imported,
with the ``.castep`` value as the one kept.

- ``param_parser`` reads a ``.param``. Enum values are folded as CASTEP folds
  them: uppercase, then only the value aliases CASTEP itself rewrites (for
  ``task``: ``GEOM``, ``GEOMOPT``, ``SPE`` and the rest). A value matching nothing
  is left as written. An unreadable ``.param`` is a warning.
- ``run_parameters`` reads the echo, including the Density Mixing Parameters
  block. Echo lines are descriptive labels, not keywords, so a fixed table maps
  label to keyword and value; a label outside it is an unmapped observation,
  never a guess. A value the echo did not print stays absent. A multi-restart
  output is read from its last echo.
- Some echo strings stand for several values (``LDA`` and ``LDA_PZ``; ``SHF`` and
  ``SX``). The observation reports the most canonical value and lists the others
  in ``ambiguous_with``.

How much the readers map depends on the keyword catalog found at runtime
(:doc:`/castep_keyword_catalog`). On the bundled starter catalog the scan warns
that recovery is less complete and points to ``Setup > CASTEP``; it never refuses.
``cut_off_energy`` and ``kpoint_mp_grid``, the values downstream jobs inherit, are
in both catalogs. The catalog's origin is recorded in the import's provenance.

``resolve_recovered_parameters`` turns the merged set into the parameters the run
used. It keeps only keywords the runtime schema knows as ``param`` keywords and
resolves mutually exclusive ones rather than keeping both: the echoed
``CUT_OFF_ENERGY`` wins over a ``BASIS_PRECISION`` from the ``.param``, and the
loser is named in a warning. The read-only definition row and the rendered
``.param`` share this resolution.

The echo can supply ``GEOM_MAX_ITER`` without ``GEOM_CONVERGENCE_WIN``. Only a
catalog that recognises the window can recover an explicit value from the
``.param``. If the limit is below the available window (default 2), or the
window is invalid, the rendered ``.param`` omits both settings. The row keeps
the values recovered under the current catalog. The import reports the
omission and records it in the run's provenance so downstream calculations
can still inherit the other settings.

What an import writes
---------------------

Before staging any files, MuFinder checks that the destination does not
overlap a disputed output folder or create a missing alternative spelling.
The app also refuses an unsafe or ambiguous output path on the active
relaxation definition that would receive the rows.

The commit runs in two steps. ``stage_relaxation_import`` is the file step: it
reads each run's relaxed cell, picks its label and job folder and copies and
renders the files, touching no document, so the app runs it off the GUI thread
behind ``run_blocking_call``. ``build_relaxation_import`` then builds every
entity of the batch on the GUI thread before adding any to the document.
``commit_relaxation_import`` runs both in one call.

A copy or write that fails, or a cancellation (checked before each file is
copied), removes every file and folder the step created, children first, and raises ``RelaxationImportFailed`` or
``RelaxationImportCancelled``; both name anything the system refused to remove
(``left_behind``). Nothing that existed before the step is touched.
``discard_staged_import`` removes a staged import that goes no further. A
selected run whose relaxed cell can no longer be read at this step is skipped,
with the reason in provenance, and the rest are imported; a run file that is no
longer there is not copied.

Job folder
~~~~~~~~~~

Each run gets ``files/muon_relaxation/<charge_prefix>/<seed>/``; when that folder
exists, ``free_job_seed`` gives the seed a numeric suffix and the files are named
to match, so no two runs share a folder. The folder holds byte-exact copies of the
``.castep`` and ``-out.cell``, the original ``.cell`` and ``.param`` in
``original_inputs/`` with a SHA-256 manifest (``source_manifest.json``), and a
rendered ``.cell`` and ``.param``.

Downstream jobs read the source relaxation's k-point grid, cut-off energy,
functional and spin treatment from that folder's ``<seed>.cell`` and
``<seed>.param`` (``source_relaxation_parameter_values``), not from the document.
An input tree often states neither the cutoff (only ``BASIS_PRECISION``) nor the
grid, so the seed files are rendered from the recovered parameters:

- ``<seed>.cell``: the relaxed cell's lattice with the **initial** atomic
  positions from the input cell (the relaxed positions if it cannot be re-read),
  the muon labelled ``H:mu``, the recovered k-point grid, ``FIX_ALL_CELL`` and the
  muon's ``SPECIES_MASS`` and ``SPECIES_GAMMA``.
- ``<seed>.param``: ``TASK : GEOMETRYOPTIMIZATION`` and the ``CHARGE`` of the
  charge state, then the resolved recovered keywords (k-point and cell keywords
  excluded).

A seed file that cannot be rendered is left out with a warning saying what
downstream jobs will not inherit; a write that fails undoes the import like a
failed copy.

Entities
~~~~~~~~

Each run becomes one chain that passes
:func:`mufinder.workflow.quantum.quantum_source_eligibility` and its caller, so it
is eligible downstream with no change to those workflows:

``Job``
   ``MUON_RELAXATION``, ``COMPLETED``, the calc type of its charge state (which
   places its folder under the charge prefix), ``execution_target`` ``"local"``,
   tagged ``imported``.

``CalculationRun``
   ``COMPLETED`` with ``job_id`` and ``result_id``, ``convergence_achieved`` from
   the geometry-optimisation marker and ``completed_at`` the import time.

``Result``
   ``completed``, ``total_energy``, ``geom_converged`` and ``imported``; the
   relaxed lattice lengths; the muon's final fractional position in the supercell
   and host frames; the unconstrained muon force when the output gives it; and
   the copied ``.castep`` and ``-out.cell`` and the rendered seed files as
   ``output_files`` (the archived inputs are only in the manifest).

``Structure``
   The relaxed cell with the muon as ``H:mu``. ``origin`` and
   ``properties["source_workflow_stage"]`` are ``"muon_relaxation"``, as the gate
   requires, so the import marker is ``properties["import_source"]``: kind
   ``castep_folder``, batch id, seed, path under the folder and CASTEP version.
   ``parent_structure_id`` is the active host, without which a downstream
   submission fails its host check (``resolve_underlying_host``).

``MuonSite``
   ``status`` ``"relaxed"``, ``generation_method`` ``"imported"``, the host as
   ``source_structure_id``, the batch id in ``properties``, the absolute total
   energy, and the initial (input cell) and relaxed (output cell) muon positions,
   both folded into the host frame as a native completion stores them.

Every position an imported row or site records is in the host frame.

Provenance
~~~~~~~~~~

One ``import_castep_relaxations`` record per batch, with a Journal entry: batch
id, source folder, keyword catalog origin, and for each run its seed, path under
the folder, label, charge state, CASTEP version, supercell matrix, the source of
each recovered keyword, conflicts, unmapped echo labels, warnings and files; and
each selected run that was skipped, with why. File digests are in the manifest,
not the record.

The record is returned, not appended to ``document.provenance``:
``provenance.jsonl`` is written only through ``ProjectService.append_provenance``,
and the controller appends it only after the rows are attached. Removal works the
same way.

Imported rows
-------------

``ImportedRelaxationsController.merge_imported_relaxation_rows`` attaches a
batch's rows to the active muon-relaxation definition, creating and activating
one when there is none. The table shows rows where the widget's form state and the
definition agree on the row key ``{charge_prefix}:{label}`` and on a row signature
over normalised values, so:

- the rows are pushed into the widget first (translating
  ``initial_fractional_position`` to the widget's ``fractional_position``), read
  back, and the definition stores what came back; if the widget does not take a
  row, the definition does not get it;
- the active definition is changed in place (rows, job mapping, seed mapping,
  input site ids), since re-registering it would lose existing rows' jobs;
- labels are ``Imported <seed>``, suffixed ``(2)``, ``(3)``… against labels
  already in the definition, so no job mapping is overwritten.

``MuonRelaxationRow`` carries ``imported`` and ``import_batch_id``, through the
widget state, the configuration codecs and the row signature, so the marker
survives a reconfigure, a save and a reload. Both fields have a ledger entry in
:doc:`/compatibility_policy`.

An imported row's parameters are what its run used and nothing else:

- ``row_parameter_values`` is the resolved recovery plus ``KPOINT_MP_GRID``,
  without ``TASK``, ``CHARGE``, ``FIX_ALL_CELL`` and ``WRITE_CELL_STRUCTURE``,
  which the dialog shows as locked values;
- a read-only row is never compared with project defaults or the suggested
  k-point grid, so a default that later equals an imported value does not strip
  it, and the signature stays stable;
- keyword names the runtime catalog does not know are kept (``keep_unknown``), and
  ``added_advanced`` is stored empty, so the row does not depend on the catalog of
  the machine that opens it;
- the parameter dialog opens read-only and pre-fills no k-point spacing.

An imported row cannot be edited, submitted, continued, removed from the table or
included in a batch parameter edit. Job expansion drops imported rows
(``_without_imported_rows``) and configuration validation passes over them, so an
imported value the current schema rejects cannot block native rows. Guards on the
job's ``imported`` tag (``job_is_imported``) keep the shared reset, resubmission,
start-again clean-up and continuation paths from touching an imported job or its
folder, whatever its status.

Scan lifecycle
--------------

The scan runs on a worker thread (``start_relaxation_scan``) and reports progress
in the status bar. The controller records the open document and the active host's
id, lattice and species when the scan starts. When the scan ends with no project
open, a different document open, or that host changed, the result is discarded
with a ``Scan discarded`` message and nothing is written.

Closing the window holds a scan that ends while the save question is open
(``hold_for_close``) and resumes it if the close is cancelled
(``resume_after_cancelled_close``). Once the close goes ahead,
``stop_for_close`` asks the scan to stop and waits for its thread behind a
``Stopping the folder scan…`` dialog with no time limit. The scan checks for a
stop before each folder and run and between pieces of each ``.castep`` it reads
(``castep_io.stoppable_read``), so the wait lasts one piece, not one file.

Removal
-------

``File > Remove imported relaxations…`` removes one batch, chosen by position in
the list (``import_batches``), since one folder may be imported more than once.
``batch_contents`` splits the batch into what a removal takes and the sites it
leaves, with why; the list's count, the confirmation and the removal agree.

Removal refuses, removing nothing, while anything references an imported site,
run, job or structure, because the job folder holds the only copy of its results.
The referrers are any calculation definition's ``input_site_ids`` and
``input_structure_ids`` (Quantum Corrections, transition states, NEB), comparison
tables' ``dft_structure_ids`` and ``experimental_structure_id``, and the Energy
Barriers form's ``generated_sources``.

The muon-relaxation definition holding the rows is not a referrer. Relaxation-
analysis workspaces do not block removal: the relaxations leave every workspace
holding them, with applied groupings and summary pins cleared.

On POSIX a literal backslash in the final seed is part of both the folder
and file names. The native record must match both exactly, separated by
a forward slash.

An imported Windows result on POSIX can identify the folder by a single
backslash separating the final seed from its file name. The file must be
an existing regular file named for that seed (``.castep``, ``-out.cell``,
``.cell`` or ``.param``). A link or a competing literal name cannot supply
this evidence. Removal checks the evidence again after confirmation.

A target's folder is deleted only when it is a real folder strictly inside its
charge folder under ``files/``, is the folder its result recorded writing to, and
no other job uses it; ``job_directory_refusal`` is the shared last check (see
``mufinder.services.job_paths`` in :doc:`/architecture`). Otherwise:

- a folder another import of the same files also uses stays, and the last batch
  using it deletes it;
- a saved seed that leads out of its place leaves that location untouched, and
  the records go;
- a job the project no longer holds has its site, run, result and structure
  records removed and no file touched;
- any other refusal (a link, another job's folder) refuses the whole removal.

The plan is re-checked at removal: a plan with blockers removes nothing, and a
job that is no longer tagged ``imported`` is left alone. Otherwise the rows,
mapping entries, jobs, runs, results, structures, sites and folders go together,
with a ``remove_imported_relaxations`` provenance record and Journal entry.

Limits
------

- Unconverged runs are imported as ``COMPLETED`` with ``convergence_achieved``
  false; nothing is imported as ``FAILED``.
- ``CalculationRun.definition_id`` and ``started_at`` are not set, and
  ``completed_at`` is the import time.
- The result holds only the keys listed above, not the full standard payload
  (forces, stress, SCF cycles, wall time).
- Mulliken moments are not copied onto the imported structure, and a
  ``HUBBARD_U`` block is not recorded in provenance.
- Values listed in ``ambiguous_with`` are not recorded in provenance.
- A variable-cell relaxation is not detected: the matrix comes from the input
  cell and the structure takes the relaxed cell's lattice, with no warning.
- Importing the same folder again creates new entries; earlier imports are not
  detected.
- Spin-polarised, muonium and ``HUBBARD_U`` file shapes are tested only against
  synthetic fixtures written from CASTEP's public documentation.
