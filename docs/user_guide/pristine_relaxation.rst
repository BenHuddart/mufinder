Pristine Relaxation
===================

The optional ``Pristine Relaxation`` stage relaxes the host structure, or a
supercell of it, without a muon. It answers two questions before the muon
calculations start: do the functional and settings reproduce the experimental
structure, and what is the relaxed reference for later displacement analysis? For
a row that starts from the experimental structure, the lattice changes on the page
give the first answer at a glance. A comparison table adds the atomic displacements,
the space group and the differences between several relaxations.

Before you start
----------------

Pristine Relaxation needs:

- **A host structure.** Load one first.
- **A supercell, if you want one.** Each row relaxes the host unit cell or a
  supercell saved in the :doc:`/user_guide/supercells`.
- **Project defaults, ideally.** Generated jobs take the project default XC
  functional, cutoff energy and k-point grid, so adopt them first in
  :doc:`/user_guide/convergence_testing`.
- **A working CASTEP setup.** Configure a local CASTEP executable or a cluster
  under ``Setup``, and load a keyword catalog (:doc:`/castep_keyword_catalog`).

Running the workflow
--------------------

1. **Open the page.** Select ``Pristine Relaxation`` in the navigator.
2. **Add a row.** Click ``Add job``. Each row is one relaxation job, labelled
   ``relax_1``, ``relax_2`` and so on.
3. **Choose the cell.** In the row's ``Supercell`` drop-down, pick ``Unit
   cell`` or a saved supercell, or choose ``Manage supercells…`` to open the
   :doc:`/user_guide/supercells`.
4. **Decide whether the cell may change.** The ``Fix cell`` checkbox is clear
   by default, so the lattice relaxes as well as the atoms. Tick it to relax the
   atomic positions in the starting cell, which a relaxation needs if it is to be
   the comparison host in :ref:`displacement-analysis`.
5. **Check the parameters.** Click the row's ``Configure…`` button, or select
   rows and click ``Configure selected parameters…``. The shared parameter
   dialog (see :doc:`/user_guide/parameter_dialog`) lists ``Basis Precision`` / ``Cutoff Energy``, ``SCF Energy
   Tolerance`` and ``K-Point MP Grid`` first.
6. **Run the jobs.** Set the ``Job name prefix`` (``pristine_relax`` by
   default) and click ``Run all locally`` or ``Run all on cluster``. With rows
   selected the buttons read ``Run selected locally`` / ``Run selected on
   cluster``. Follow the jobs in the ``Status`` column and in the job
   dashboard (see :doc:`/getting_started/running_jobs`).
7. **Read the relaxed lattice.** When a job completes, its ``a (Ang)``,
   ``b (Ang)`` and ``c (Ang)`` cells show each relaxed length and its change
   against the host, for example ``4.7091 (+0.30 %)``. A job whose CASTEP output
   reports incomplete geometry convergence is marked failed. The
   :doc:`/user_guide/journal` records each completed relaxation as a
   ``Pristine relaxation finished`` finding, with the numbers a comparison
   table of the relaxed cell against its start would show.
8. **Compare with experiment.** Click ``Generate comparison table…`` (see
   `The comparison table`_), or use a completed fixed-cell relaxation as the
   comparison host in :ref:`displacement-analysis`.

The Pristine Relaxation page
----------------------------

.. figure:: ../_generated/screenshots/pristine_relaxation_page.webp
   :alt: The Pristine Relaxation page with one completed variable-cell relaxation,
         its relaxed lattice lengths and their changes against the host.

   A pristine relaxation of CoF₂, from a synthetic CASTEP output
   (:doc:`/user_guide/examples/cof2`).

In a new project the ``Relaxation Jobs`` group holds a hint to add a job. Once
there is a job, its table has one row per job. Its columns follow the rule
every table shares (:doc:`/user_guide/overview`): ``Label`` takes the spare
width, and the lattice lengths are right-aligned; drag a header's edge to set
a column's width.

``Label``
   The job's name. A row that is ready, or whose job failed, stopped or was
   cancelled, can be renamed, and its job moves with it: the row goes on
   showing the job, removing the row removes the job, and the old label is
   free for another row. The job keeps its own name and folder. A row with a
   job cannot be left without a label: a blank label is refused with a box
   that says so. Each row's label is its own: a label another row already has,
   or one that normalises to the same CASTEP seed name (such as ``relax 1``
   beside ``relax_1``), is refused when typed, with a box naming the colliding
   label, and the row keeps its label, with the keyboard focus back on it. So
   is a label an existing job still holds or collides with although no row
   shows it: the box names the existing job's label. ``Add job`` counts on past
   any label or normalised seed name in use or held. The combined CASTEP job
   name (``Job name prefix`` plus row label) is limited to 128 characters so
   job folders and CASTEP output files stay within file-system limits; an
   overlong label is refused when typed and an overlong prefix shows a warning
   under ``Job name prefix`` and blocks submission until shortened.
``Supercell``
   ``Unit cell`` or a saved supercell, plus ``Manage supercells…``. A name too
   long for the column ends in ``…``. The drop-down's tooltip gives the full name
   and, when the row's cell changes the project k-point grid, the grid the project
   default gives the row.
``Fix cell``
   Ticked, the cell stays fixed; clear, it relaxes. MuFinder writes a fixed cell
   as ``FIX_ALL_CELL``.
``Status``
   The job's status, starting at ``ready``.
``a (Ang)``, ``b (Ang)``, ``c (Ang)``
   The relaxed lattice lengths once the job has completed, to five significant
   figures, each with its percent change against the host. The host is the
   structure the row relaxed from; a supercell row compares against the host
   tiled to the row's cell, so its lengths are those of the whole supercell. If
   that structure has since been removed from the project, the cell shows the
   length alone.
``Parameters``
   ``Configure…``, which opens the shared CASTEP parameter dialog for the
   row. Once a row is queued, running or completed, its button reads
   ``Configured…`` and opens ``Inspect relaxation parameters`` read-only with
   the parameters that job actually ran with, even if project defaults or the
   host lattice change later.

``Generate comparison table…`` sits beside ``Add job`` under the table.

Promoting a completed pristine-relaxed structure to the active host keeps
``Pristine Relaxation`` anchored to its unrelaxed parent host, so completed
rows, their supercells and their lattice changes stay intact. Switching to a
different imported host tracks that host's own pristine-relaxation definitions
and writes same-labelled rows into separate output folders.

Generated jobs take the project default XC functional, cutoff energy and
k-point grid. While the project has no default cutoff, rows without their own
basis choice write ``BASIS_PRECISION : FINE``; clearing the project default
cutoff restores ``FINE`` for those rows, and a row's own ``Basis Precision`` or
``Cutoff Energy`` wins over the project default. For a row with no k-point
override while the project has no adopted k-point grid, both ``K-Point MP
Grid`` and ``K-Point MP Spacing`` open unselected in ``Configure…``; leaving
both unselected writes neither k-point keyword to the ``.cell`` file, so CASTEP
chooses its own k-point sampling. For a supercell row MuFinder rescales the grid to keep the
reciprocal-space sampling density of the reference lattice the grid was
converged on: each component scales with the change in the matching reciprocal
axis and always rounds up, so the cell is never undersampled. For example, a
``4x4x4`` default becomes ``2x2x2`` for diagonal ``2x2x2`` and ``2x2x3``
supercells. When you run such rows the status bar adds how many of them were
rescaled to its report of the submission, ``K-point grid rescaled for 4 rows``.

``Generate Symmetry`` is on by default, so the ``.cell`` file carries
``SYMMETRY_GENERATE``. Unchecking it in the parameter dialog leaves the keyword
out for that row, and the choice is saved with the project.

A job that ran out of steps, or whose parameters you want to change, can carry on
from its checkpoint instead of starting over (see :ref:`continue-relaxation`). A
completed job's relaxed cell can be saved as a file with ``Export relaxed structure``
in its row menu (see :ref:`export-relaxed-structures`).

.. _relaxation-row-removal:

Removing rows
~~~~~~~~~~~~~

Remove a row with its ``x`` button, the row menu's ``Remove``, ``Remove
selected`` or the ``Delete`` key (``Backspace`` on macOS). Removing a row
removes its job from the project, and the confirmation says when a job is
still queued or running and will be cancelled; such a job stays on the Job
Dashboard until its cancellation is confirmed (see :ref:`removed-row-jobs`). With several rows selected, a
row's ``x`` first asks whether to remove ``All <N> selected rows`` or ``This row
only``; that question is the confirmation, and for each choice that would
cancel a queued or running job it says how many (``With 'All 3 selected rows',
1 job is queued or running and will be cancelled.``). When the job's folder holds
files, the removal also asks what to do with them: ``Delete files`` deletes
them, ``Move files`` moves them into a ``removed_from_workflow`` folder, and
``Cancel`` (the default, which Enter and Escape choose) keeps the row and its
job. A row that ran in more than one job, before and after a change to its
settings, asks about each job's folder. For several rows the question is asked
for each folder and says which of the rows being removed it is about (``1 of
3 being removed``, rows without a label counted). When more than one folder may
be asked about, one row's or several, the question adds ``Delete all`` and
``Move all``, which answer for that folder and every one still to be asked
about. Every question
is answered before anything changes: only then are jobs cancelled, files
deleted or moved and rows removed, and ``Cancel`` at any question leaves every
row, job and file as it was, running jobs still running.
A queued or running job's folder is checked before the job is cancelled: a
folder MuFinder has no permission to delete or move (a read-only folder, for
one) keeps its row, with a warning that says why, and its job keeps running;
the other rows still go. If
the files still cannot be deleted or moved once the job is cancelled (a file
another program holds open), the row stays with a warning and shows its job
cancelled. The status bar counts every row removed. A folder another job also
uses is not offered: the row goes, the folder stays and a box says why.
Two rows with one label can come only from a saved form. They share one job,
so one of them alone is not removed: a box asks to rename one of them, or to
remove them together, which removes the job once. The job belongs to the row
whose settings it ran with: while that row keeps the label, the other can be
renamed even when the job has completed or is running, and the job stays with
the row that kept the label. The renamed row is then ``ready`` and can be
removed on its own.

The status bar counts the rows removed and the folders deleted or moved, and
the table keeps the keyboard focus, on the row after the removed ones. When the
saved project held the rows, MuFinder saves it again straight away, so the rows
stay removed when the project is reopened.

What MuFinder writes
--------------------

Each job runs in its own folder under the project's
``files/pristine_relaxation`` folder. On completion MuFinder retrieves the
``<seed>.castep`` and ``<seed>-out.cell`` outputs and reads the relaxed
geometry (lattice, species and fractional coordinates) and the run's per-atom
``SPIN=`` values from ``-out.cell``. Each successful job adds one relaxed
structure to the project, and continuing a job updates that structure in place.
The structure keeps the run's spins, so a spin-polarised calculation started
from it, such as UEP, site generation or a muon relaxation on the relaxed host,
starts from the same moments. These are the structures a comparison table
compares with the experimental host, and those from fixed-cell jobs can be the
comparison host in :ref:`displacement-analysis`.

.. _pristine-comparison-table:

The comparison table
--------------------

A comparison table checks how well one or more relaxed structures reproduce the
unrelaxed host structure (if a relaxed pristine structure has been promoted to
the active host, the table compares against its unrelaxed parent host). It reads
the lattice parameters, the displacements of the matched atoms and the space
groups, and it works across supercells: the atoms of a supercell relaxation are
compared with the host tiled to the same cell, and its lattice parameters are
read per host cell. :doc:`/user_guide/comparison_table` gives the method.

Generating a table
~~~~~~~~~~~~~~~~~~

The table needs a loaded host structure and at least one completed pristine
relaxation; MuFinder reports which of the two is missing when you click the
button.

1. **Start the comparison.** Click ``Generate comparison table…``.
2. **Choose the relaxations.** The ``Generate comparison table`` dialog lists
   the completed pristine-relaxation jobs with ``Include`` ticked for each; clear
   any you want to leave out (by clicking the checkbox or pressing Space on a
   selected row). Each row is read-only and shows the job's ``Label``,
   ``Supercell``, ``Cell`` (``Free`` or ``Fixed``), ``Total Energy (eV)``, and
   relaxed ``a (Ang)``, ``b (Ang)`` and ``c (Ang)`` lengths with their signed
   percent changes against the source host. Leaving nothing ticked is refused.
3. **Name the table.** Edit the ``Comparison table label`` if needed (it
   defaults to ``Comparison <N>``) and click ``OK``.

   .. figure:: ../_generated/screenshots/comparison_job_dialog.webp
      :alt: The Generate Comparison Table dialog with one completed CoF2
            pristine relaxation ticked and its relaxed lattice lengths.

      ``Generate comparison table`` with the CoF₂ pristine relaxation ticked.
4. **Read the table.** MuFinder opens the new table, listed under ``Pristine
   Relaxation`` in the project navigator, and saves it immediately with the
   project.
5. **Rename or delete it.** The title at the top of an existing table stays
   editable: editing it updates the table's label in the navigator and is
   saved with the project. Click ``Delete…`` at the top right of the table, or
   right-click the table's row in the project navigator and choose ``Delete
   comparison table…``, to delete the table after a confirmation prompt naming
   the table (with ``Cancel`` as the default); deletion is saved immediately with
   the project.
6. **Export it (optional).** Click ``Export CSV…`` to save the displayed values
   for external analysis or record-keeping.

Reading a table
~~~~~~~~~~~~~~~

.. figure:: ../_generated/screenshots/comparison_table.webp
   :alt: A comparison table of the CoF2 host against one relaxed cell, grouped into
         lattice, displacement and symmetry metrics.

   The CoF₂ host of :doc:`/user_guide/examples/cof2` compared with a synthetic
   pristine relaxation.

The table has a ``Metric`` column, an ``Experimental`` column for the reference
structure, and one column per selected DFT structure, headed ``DFT (<job
label>)``. Rows are grouped into three categories:

- ``Lattice parameters``: ``a``, ``b``, ``c`` (Å), ``α``, ``β``, ``γ`` (°) and
  the cell volume ``V`` (Å³) of the host cell. Each DFT cell shows the value
  with its change against experiment, such as ``4.7091 (+0.30 %)``. A DFT
  column that is a supercell of the host is shown per host cell, so it reads
  like the ``Experimental`` column (see :ref:`comparison-supercell-columns`).
- ``Atomic displacements``: the ``RMSD`` and the ``Max displacement`` of the
  matched atoms (Å).
- ``Symmetry``: the ``Space group`` of each structure, such as
  ``P4₂/mnm (136)``, and whether the DFT structure keeps the experimental one
  (``Same space group``).

Hovering over a metric name shows a one-line description, and ``About these
metrics`` above the table opens :doc:`/user_guide/comparison_table`. When two or
more DFT columns have a numeric value for a metric, the column closest to
experiment is shown in bold green; because every column is read per host cell, a
supercell column can be the closest. A warning banner above the table lists
problems found while comparing, such as a failed supercell detection or a partial
atom matching, and notes each supercell column, for example ``DFT (CoF2 2x2x2): 2
× 2 × 2 supercell; its lattice parameters are shown per host cell.``

The collapsible ``DFT parameter differences`` section compares each column's
rendered ``.cell`` (excluding geometry blocks) and ``.param`` inputs—falling
back to the row's stored configuration and cell constraint when disk files are
absent—and lists only the parameters that differ across the table's DFT columns,
labelled with their readable names and units (showing ``–`` where a job leaves a
parameter unset, or when none of the compared jobs has readable input files on
disk and a row stores no value for it, and ``Unavailable`` when a job's input
file is absent while another job's file is read from disk). A selected job whose
relaxed structure has been removed from
the project gets no column and is left out of this comparison.

Read a table in this order:

1. Check the warnings for failed supercell detection or partial atom matching.
2. Read the lattice changes: a well-converged relaxation usually lands within a
   percent or two of experiment.
3. Read the RMSD and maximum displacement for the internal coordinates; a
   maximum displacement much larger than the RMSD points to one site that moved.
4. Check that the space group is kept. A change of space group means the
   relaxation broke the experimental symmetry.

A saved table shows the values computed when it was generated; opening it
does not recompute them, so generate the table again to read it with the
method on :doc:`/user_guide/comparison_table`. A saved table that holds metrics
outside this list opens with the rows it shares with the list and leaves the
others out; generating the table again fills in every row.

The page's lattice changes and the table
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The ``a (Ang)``, ``b (Ang)`` and ``c (Ang)`` cells on the page and the lattice rows
of a table can show different numbers for the same job, because they answer
different questions:

- **The reference.** A row compares against the structure it relaxed from, and a
  table against the unrelaxed host structure (walking back from a promoted
  relaxed host to its unrelaxed parent).
- **The cell.** A supercell row shows the lengths of the whole supercell, and a
  table shows them per host cell.

Generate a table when you need the angles and volume, the atomic displacements,
the space group, the parameter differences between jobs, or a CSV file.

Limitations
-----------

- ``Analyse displacements`` cannot use a free-cell pristine relaxation as the
  comparison host.
- Space-group comparison depends on ``spglib`` and on the symmetry tolerance.
- Large supercells increase the cost of the element-resolved Hungarian
  assignment.
