Importing CASTEP Relaxations
============================

MuFinder can import muon structural relaxations that CASTEP ran outside the
application, by hand or through another tool, so that those relaxed muoniated
structures can be used as inputs for Quantum Corrections and Energy Barriers
calculations. Only geometry optimisations with a muon in them are imported. The
design behind the importer is described in :doc:`/relaxation_import`.

Before you start
----------------

The importer needs:

- **An open project with an active host structure** that matches the
  calculations. The importer refuses to start until a host is loaded.
- **A folder holding the runs.** MuFinder searches it and every folder under it,
  so the runs can be kept however you like.

Each run needs these files, written by CASTEP with one seed name:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - File
     - What it gives
   * - ``<seed>.castep``
     - The run itself: whether it finished and converged, its total energy and
       the parameters it used.
   * - ``<seed>.cell``
     - The starting structure, which fixes the supercell and the muon's initial
       position.
   * - ``<seed>-out.cell``
     - The relaxed structure. CASTEP writes it when ``WRITE_CELL_STRUCTURE`` is
       on.
   * - ``<seed>.param`` (optional)
     - Parameters the ``.castep`` does not report.

MuFinder looks for the ``.cell``, ``-out.cell`` and ``.param`` beside the
``.castep`` first, then takes the closest file of that name elsewhere under the
folder, so a tree that keeps inputs and results apart also works. A file beside
another ``.castep`` of the same seed belongs to that run. ``Notes`` names any file
read from another folder. MuFinder does not guess: when two different files of
one name are equally close, or one file would serve several runs, the run is
listed as not importable, and the reason names the file.

Using the importer
------------------

1. **Load the host.** Open the project and make sure it has an active host
   structure that matches the calculations (see
   :doc:`/user_guide/host_structure`).
2. **Choose the folder.** Choose ``File > Import CASTEP relaxations…`` and, in
   the folder dialog ``Select a folder containing CASTEP relaxations``, select
   the folder. MuFinder scans it on a background thread and reports progress in
   the status bar. The scan belongs to the project and host it started with: if
   another project is opened or created, or the project's host structure changes,
   before it finishes, a ``Scan discarded`` message says why, nothing is imported,
   and the import can be started again from the project you want. Closing
   MuFinder during a scan stops the scan part-way, even inside a large output
   file, and imports nothing; while it stops, a
   ``Stopping the folder scan…`` dialog shows. If you cancel the close instead,
   the scan carries on and its review opens once it ends.
3. **Review the runs.** In the ``Import CASTEP relaxations`` dialog (see `The
   import dialog`_), check which runs are ticked. ``Select converged`` and
   ``Select none`` adjust the ticks.
4. **Import.** Click the import button, which counts the ticked runs
   (``Import 2 relaxations``). MuFinder copies their files into the project in
   the background; when that takes more than a moment, a busy dialog
   ``Copying 2 relaxations into the project…`` appears, and its ``Cancel``
   stops the copy before the next file. The imported runs then appear as
   read-only ``Imported <seed>`` rows in the ``Relaxation jobs`` table on the
   ``Muon Sites > Relaxations`` page.
5. **Use them downstream.** The imported rows can be used as sources in Quantum
   Corrections and as endpoints in Energy Barriers.

To undo an import, see `Removing an import`_.

The import dialog
-----------------

.. figure:: ../_generated/screenshots/relaxation_import_dialog.webp
   :alt: The Import CASTEP Relaxations dialog listing three CoF2 muon runs, two
         converged and ticked and one completed but unconverged.

   A hand-authored folder of three CoF₂ positive-muon relaxations, for the host
   of :doc:`/user_guide/examples/cof2`.

The dialog lists each ``.castep`` found with the columns ``Import``, ``Run``,
``Charge``, ``Status``, ``Supercell``, ``Energy (eV)``, and ``Notes``. ``Run`` is
the file's path under the chosen folder, without its suffix, shortened in the
middle when it is long, with the whole path in its tooltip. Converged runs are
pre-ticked; runs that cannot be imported are shown unticked and disabled, with
the reason in ``Notes``. ``Charge`` is empty for a run with no muon. A summary
above the table reports parameter disagreements, undetermined charge states and
anything the search could not read.

Below the table are ``Cancel`` and the import button, which names how many runs
are ticked (``Import 1 relaxation``, ``Import 3 relaxations``) and is off while
none is. Enter imports and Escape cancels.

An import is all or nothing. If a run's file cannot be read from the chosen
folder, or a file cannot be written into the project (for example because the
disk is full), MuFinder removes every file and folder it had created for this
import, says which it was (``Could not read 'results/Host_2.castep' from the
chosen folder: permission denied.`` or ``Could not write the imported files
into the project: no space left on device.``) and imports nothing. Files and
folders already in the project, including those of earlier imports, are not
touched. Cancelling the copy does the same, and says ``Nothing was imported.``
If the system refuses to remove something the import created, for example
because a folder was made read-only during the copy, the message lists what is
still in the project (the first five, with the count when there are more), so
it can be deleted by hand.

What can be imported
--------------------

- A run with no muon in its structure, such as a pristine reference or any other
  host-only run, is listed as ``No muon in this structure.`` and cannot be
  ticked. A muon is an ``H:mu`` atom, or a bare ``H`` when the cell holds exactly
  one that the host does not account for.
- A run of another CASTEP task, such as a single point or a phonon calculation,
  is listed with the task it ran and cannot be ticked.
- A run whose file name starts or ends with a space or a dot cannot name a job
  folder, so it is listed with that reason. Rename its files to import it.
- A run also cannot be imported when its CASTEP calculation did not complete, its
  ``.cell`` or ``-out.cell`` is missing or cannot be parsed, the two do not hold
  the same atoms, or its lattice is not an integer supercell of the host. An input cell with a keyword outside the
  loaded keyword catalogue, such as ``EXTERNAL_PRESSURE``, still imports: its
  geometry is read, ``Notes`` says so, and a k-point grid that only the cell
  states, and the ``.castep`` does not report, is not imported.
- An unreadable ``.param`` is noted in ``Notes`` and does not stop the import: the
  ``.castep`` records what ran, and a ``.param`` only fills in what it leaves out.
- A completed but unconverged run can be ticked. It is imported as completed,
  with geometry convergence recorded as not achieved; nothing is imported as
  failed.
- The charge state comes from the total charge the ``.castep`` reports, or the
  ``.param`` if it does not: ``+1`` is a positive muon and ``0`` is muonium. An
  undetermined charge state, or a muon labelled with a bare ``H`` rather than
  ``H:mu``, is reported in the dialog but does not prevent the import.
- When the project has no active muon-relaxation definition, the import creates
  one and makes it active.
- Each imported row is labelled ``Imported <seed>``, with a suffix when that label
  is already in use: ``Imported <seed> (2)``. The table's ``Label`` column widens to fit it as far
  as the window allows; a long label claims only about 240 px of a narrow window
  and is shortened with ``…``. Its tooltip gives it whole.
- A ``.castep`` that repeats another of the same name byte for byte, as a copied
  results folder does, counts once. The search skips individual farm logs
  (``<seed>_farmNNN.castep``).
- A folder the search cannot open, because it is locked or its path is too long
  for the system, is reported rather than passed over, since runs may be inside
  it. If nothing else was found, the message says so instead of reporting no
  outputs.
- Importing the same folder again creates new entries; runs already imported
  are not detected and skipped.

Working with imported rows
--------------------------

An imported row is read-only. It cannot be submitted, continued, edited in
place, or included in a batch parameter edit, and no run again or directory
cleanup deletes its files. Its parameter dialog shows the values the
run used, recovered from its ``.castep`` output, and downstream phonon and NEB
jobs inherit that run's cut-off energy and k-point grid.

What MuFinder writes
--------------------

Each imported run gets its own folder in the project:

::

    files/muon_relaxation/<charge_prefix>/<seed>/
        <seed>.cell               rendered: true initial structure plus the
        <seed>.param              effective parameters read from the .castep
        <seed>.castep             byte-exact copy
        <seed>-out.cell           byte-exact copy
        original_inputs/          byte-exact inputs + SHA-256 manifest

The seed name is kept. When a folder of that name already exists, because runs in
different folders share a seed or a folder is imported twice, the new job's seed
gets a numeric suffix (``<seed>_2``) and its files are named to match, so no run
overwrites another (if appending ``_2``, ``_3``, … would exceed the 128-character
CASTEP seed limit, MuFinder deterministically compacts the stem with a short hash
while keeping the numeric suffix). ``original_inputs/`` keeps the input files' own names.

The same holds the other way round. A native row whose folder name matches an
imported run's, such as ``Site 1`` beside an imported ``positivemuon_Site_1``, gets
a folder of its own when it is submitted (``positivemuon_Site_1_2``) and the
imported run's files are untouched. :doc:`/getting_started/running_jobs` says what
happens in a project that already holds both in one folder.

The ``.cell`` and ``.param`` files are rendered from the ``.castep`` record:
they describe the same atoms, with the k-point grid and cutoff that actually
ran. The rendered ``.cell`` contains the **initial** structure, not the relaxed
one, so that initial-versus-relaxed comparisons stay truthful.

A short geometry iteration limit can require a convergence window that the
output does not report or the loaded catalogue does not support. If the
window is negative or MuFinder cannot reconstruct a valid pair,
``Import complete`` warns that the rendered
``.param`` omits ``GEOM_MAX_ITER`` and ``GEOM_CONVERGENCE_WIN``. You can still
inspect the recovered limit on the read-only row. Downstream jobs can still
inherit the cutoff and functional, and ``original_inputs/`` keeps any supplied
``.param`` unchanged.

Removing an import
------------------

1. Choose ``File > Remove imported relaxations…``.
2. In the ``Remove imported relaxations`` dialog, pick the ``Import batch`` to
   remove and click ``Remove…``. Each batch is named by its source folder and when
   it was imported, with the number of relaxations removing it would remove, or
   ``nothing to remove``.
3. Read the confirmation, which names what will be deleted. Its buttons are
   ``Remove <N> relaxations`` and ``Cancel``, and ``Cancel`` is the default. The
   number is the same as in the list.

A relaxation whose job the project no longer holds, as after a job file was deleted
by hand, is removed with its records only: without the job MuFinder cannot tell
which folder is its own, so its files stay on disk, and the confirmation says so.
A site of the batch with no relaxation run, or whose job is no longer an imported
one, stays in the project; the confirmation says which and why, and a batch with
nothing else in it says ``Nothing to remove``. The confirmation names up to three
relaxations for each reason, in the order of their rows, and lists every one under
``Details`` when there are more. When some relaxations have no folder of their own,
its first sentence says how many job directories are deleted.

A folder imported twice by an earlier version holds both batches' files in one job
folder. Removing one of those batches removes its rows and records and keeps the
files, and the confirmation says so; the folder is deleted when the last batch using
it is removed.

MuFinder refuses while anything still references an imported site, its run or
its structure; the message lists what still uses them. A relaxation whose saved
location is not its own folder, because it leads out of its charge folder or out of the
project, comes out with its records and leaves that location untouched, and the
confirmation says its files stay. MuFinder also refuses, and nothing goes, unless each
other folder is a real folder rather than a link, is the one the import recorded writing
to, and is used by no job other than another import of the same files. Otherwise it deletes the
rows, mapping entries, jobs, runs, results, structures, sites and copied files
as one unit, and records the removal in the project provenance and Journal. The window
stays responsive while the folders are deleted, with a busy dialog when that takes a
while. A folder briefly locked by OneDrive or an antivirus scanner is tried again for
about two seconds; one that still cannot be deleted is named in a box. When some
of a batch's folders go and others stay, the status bar counts them
(``Removed 3 imported relaxations; deleted 2 folders; kept 1``), a box says why with
the names under ``Details``, and the Journal names each one.

A row of your own whose job folder is also used by an imported relaxation or another
job, or whose saved location is not its own folder, comes out without touching that
folder. MuFinder does not offer to delete or move it: the status bar counts it as kept,
and a box says why with the name under ``Details``. A folder that is a link keeps the
row until you remove the link.

The reference check covers quantum-corrections and energy-barrier definitions
and comparison tables. Remove those references first: an imported relaxation
owns the only copy of its results, so removal refuses rather than leave a
dangling reference.

Relaxation-analysis workspaces do not block removal. If any imported relaxation
in the batch belongs to an analysis workspace, removing the batch takes it out
of every workspace holding it, clears any applied grouping and tolerance scan
(keeping the clustering method and tolerances), and removes any ``Muon Sites``
summary pin taken from that workspace. The confirmation names each grouped
analysis this clears and says when its sites are unpinned.

Limitations
-----------

- Only muon geometry optimisations are imported; other calculations are not.
- Imported rows are read-only and cannot be re-run, continued or edited.
- A run's lattice must be an integer supercell of the active host to within a
  tenth of a percent, so a run built on a different relaxed host lattice is
  refused.
- Re-importing a folder does not detect runs already imported.
- An import cannot be removed while downstream calculations or comparison tables
  still reference it.
