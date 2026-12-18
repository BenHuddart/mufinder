Generation
==========

``Muon Sites -> Generation`` is where you choose the starting positions for
muon structural relaxations, and ``Muon Sites -> Relaxations`` is where you
configure and run those relaxations. On the Generation page you create one row
per candidate position, by random sampling, by attaching a muon to a chosen
element, by typing coordinates, or by taking the sites of a UEP search. You then
stage the rows as CASTEP relaxation jobs. Every generated row enters the same
downstream relaxation workflow, whichever method created it.

Each generated site represents a separate relaxation input containing one
muon. When this page refers to a ``muon-muon`` distance, it means the spacing
between different generated starting positions in the host cell. It is a
diversity constraint used to avoid launching several relaxations from starts
that are likely to collapse to the same final site; it does not model multiple
muons in the same physical structure.

Before you start
----------------

Generation needs:

- **A host structure.** Load one first; positions are generated in the active
  host unit cell, which the navigator's ``Host Structure`` row names. Rows
  generated for a different host structure than the active one are dimmed and
  marked ``(stale)``; regenerate them or switch the active host back.
- **For UEP sites, a finished UEP batch search.** See
  :doc:`/user_guide/uep_workflow`.
- **For running the relaxations, a working CASTEP setup.** Configure a local
  CASTEP executable or a cluster under ``Setup``, and load a keyword catalog
  (:doc:`/castep_keyword_catalog`). Converged defaults from
  :doc:`/user_guide/convergence_testing` are inherited by the relaxation rows.

Running the workflow
--------------------

1. **Choose a method.** Open ``Muon Sites -> Generation`` and choose a
   ``Method`` in ``Generation Setup``: ``Random generation``, ``Attach muon to
   element``, ``Custom coordinates``, or ``UEP sites``.
2. **Set its parameters and generate.** Fill in the method's fields (see
   `Generation methods`_) and click ``Generate sites``. The progress bar under
   the buttons follows the generation, and the new rows appear in the table.
3. **Check the rows.** Select rows in the table to overlay their positions on
   the host structure in the ``Preview Muon Sites`` viewer.
4. **Optionally tidy the rows.** Click ``Cluster positions…`` to give
   symmetry-equivalent starts one common representative, or ``Remove
   selected`` to delete rows you do not want (see `Tidying generated rows`_).
5. **Stage relaxation jobs.** Click ``Create relaxation jobs…`` to stage every
   unstaged start for the active host, or select specific rows and click
   ``Create jobs from selected…``. In ``Choose charge state``, pick
   ``Positive muon`` (the default), ``Muonium`` or ``Both charge states`` (see
   `Creating relaxation jobs`_).
6. **Run the relaxations.** Open ``Muon Sites > Relaxations``, check each
   row's supercell and parameters, and run the rows (see `Muon Relaxations`_).
   Job submission and the ``Job Dashboard`` are described in
   :doc:`/getting_started/running_jobs`.

The Generation page
-------------------

.. figure:: ../_generated/screenshots/site_generation_page.webp
   :alt: The Generation page with element-attached and random candidate sites
         selected and marked in the preview.

   F-attached and random candidate sites in CoF₂ (:doc:`/user_guide/examples/cof2`),
   selected in the table.

The page has the ``Generation Setup`` group on the left, with the ``Method``
drop-down and the fields for the chosen method, the buttons ``Generate sites``,
``Cluster positions…``, ``Remove selected`` and ``Create relaxation jobs…``
(which switches to ``Create jobs from selected…`` when rows are selected), a
progress bar that appears while background generation is running, and the
generated-site table. The ``Preview Muon Sites`` viewer on the right (see
:doc:`/user_guide/structure_viewer`) shows the host structure with the selected
positions overlaid. The table has the columns ``Site``, ``Method``
(``Random``, ``Near element``, ``Manual`` or ``UEP site``), ``State``
(``Generated``, ``Staged (μ⁺)``, ``Staged (Mu)``, ``Staged (μ⁺, Mu)`` or
``Relaxed``) and the fractional coordinates ``fX``, ``fY`` and ``fZ``. The
active host the page generates in is named on the navigator's ``Host Structure``
row.

The rows are grouped by the ``Generate sites`` run that made them, oldest run
first. Each run has a header row that states its parameters in one line, for
example ``Random, 6 starts, ≥ 1.79 Å apart, ≥ 1.0 Å from atoms, P4₂/mnm (16
ops)``; its tooltip is the run's full description. Right-click a header row and
choose ``Copy description`` to copy a sentence for a methods section (see `What
MuFinder records about a generation run`_). Header rows are not selected with
the rows under them. Starts without a generation-run record are grouped under
an ``Earlier starts`` header, one per method and set of inputs, built from what
each site kept.

Within a run the rows are ordered with natural numeric sorting, so ``Random Site 2`` appears
before ``Random Site 10``. With no rows selected, ``Create relaxation jobs…``
stages all unstaged (``Generated``) starts belonging to the active host, and is
disabled when none remain. Selected rows can be clustered around an anchor with
``Cluster positions…``, staged with ``Create jobs from selected…``, or removed
with ``Remove selected`` or the ``Delete`` key (``Backspace`` on macOS) while
the table has focus. Removing generated rows asks for confirmation before
deleting them and notes if any selected staged rows will be kept; if only
staged rows are selected, MuFinder explains that they are in use on
``Muon Relaxations`` and must have their relaxation rows removed first to
unstage them. Press ``Escape`` to clear the selection.

Random and element-attached generation run in the background. The progress bar
appears while trial positions are being packed and hides again once generation
finishes, is cancelled, or fails. In number-of-positions mode its maximum is the
requested number of sites. In separation mode the maximum is a prediction of the
likely number of accepted sites that only scales the bar, so the label shows a
running count such as ``Generated 6 sites`` rather than a target like
``Generated 6/13 sites``. Generated rows are added to the project only after
generation completes successfully. If fewer sites are generated than requested,
the Journal records an ``Attention`` entry suggesting more attempts, smaller
distance limits, or a larger cell.

While a run is in progress, ``Cancel generation`` appears beside ``Generate
sites``. After you confirm, the run stops and adds no sites. Closing the window
cancels a running generation the same way. While a run is in progress, ``Remove
selected`` and ``Cluster positions…`` are disabled. Choosing another active
host, loading a new one, or pressing ``Delete`` or ``Backspace`` to remove sites
is refused: a ``Generation in progress`` message asks you to wait for the run to
finish, or cancel it, first.
If the host changes anyway before the run finishes (a pristine relaxation that
completes refreshes its relaxed structure, for example), the run's sites are
not added and a message asks you to generate them again for the new host.

Generation stops with an explicit error, shown in the generation tab, when the
distance constraints cannot be satisfied or the requested element is not in the
host structure. Any other error during a run stops it the same way: a
``Generation failed`` message gives the reason, no sites are added and nothing
is recorded in the Journal. The next run starts normally.

Generation methods
------------------

Random initial positions
~~~~~~~~~~~~~~~~~~~~~~~~

Choose ``Random generation``. MuFinder samples trial positions inside the
active host cell and accepts a trial position only when the proposed muon and,
by default, all of its symmetry-equivalent positions satisfy the configured
distance constraints. The algorithm is described under `Method`_.

The random setup sets ``Min muon-atom distance (Å)`` (default 1.0 Å), puts
``Max attempts`` (default 20000) under a collapsible ``Advanced`` disclosure
(collapsed by default, and expanded automatically when a saved project uses a
non-default limit), and offers two mutually exclusive modes selected by radio
buttons attached directly to the corresponding input fields.
The active row uses the MuFinder theme accent and enables only the field that
currently controls the calculation, so it is clear whether MuFinder is using
the entered separation or calculating one from the requested number of initial
positions.

Muon-muon separation mode
^^^^^^^^^^^^^^^^^^^^^^^^^

``Muon-muon separation (Å)`` is the default mode (default 0.8 Å). You choose
the minimum allowed distance between candidate starting positions directly.

1. Select the ``Muon-muon separation (Å)`` radio button and enter the
   separation.
2. Set ``Min muon-atom distance (Å)`` (and expand ``Advanced`` if you need to
   change ``Max attempts``).
3. Click ``Generate sites``.

MuFinder keeps trying random positions until the attempt limit is reached,
accepting every position that satisfies:

- the minimum periodic muon-muon distance from previously accepted candidates;
- the minimum periodic muon-atom distance from all host atoms;
- the same muon-muon and muon-atom constraints for the full symmetry-equivalent
  orbit of the trial position when symmetry handling is enabled.

Each periodic distance is to the nearest periodic image, found with the cell's
metric, so the limits hold in hexagonal, primitive-centred, monoclinic and
other non-orthogonal cells as well as in orthogonal ones.

This mode is useful when the desired candidate-start density is known, when you
want to reproduce a known random-start setup, when you want to compare sampling
density between related cells, or when you want to explore how a fixed
diversity spacing changes the number of generated starts in different
supercells. Because the attempt limit is the stop criterion, the exact number
of accepted candidates is an output of the method rather than an input.

Number-of-positions mode
^^^^^^^^^^^^^^^^^^^^^^^^

``Number of initial positions`` mode (default 24) is useful when you want a
target number of structural relaxations, for example to match a computational
budget or to generate a comparable number of positions across several hosts.

1. Select the ``Number of initial positions`` radio button and enter the
   count.
2. Set ``Min muon-atom distance (Å)`` (and expand ``Advanced`` if you need to
   change ``Max attempts``).
3. Click ``Generate sites``.

MuFinder estimates the muon-muon separation expected to produce that many
accepted random starts (the estimate is described under `Method`_). While
count mode is selected, changing the requested number of initial positions
updates the disabled ``Muon-muon separation (Å)`` field immediately as an
estimated readout. The generated positions then use the normal symmetry-aware
random placement algorithm with that spacing and the requested count as the
stopping criterion. If the estimated spacing is slightly too restrictive for
the finite attempt budget, MuFinder retries up to six times, reducing the
spacing by 10% each time, before reporting that the target count could not be
reached.

When count mode finishes, the ``Muon-muon separation (Å)`` field is updated to
the estimated spacing that was actually used for the generated sites, which
makes it easy to rerun the same setup in separation mode if desired.

Each generated site remembers whether it came from ``count`` or ``separation``
mode, the muon-muon spacing actually used, the requested target count (count
mode), the estimated spacing from the volume model, the muon-atom distance and
the symmetry-equivalent-position setting. The run records all of these too,
with the random seed (see `What MuFinder records about a generation run`_).

The estimated spacing is a heuristic, not a guarantee about the true topology of
the potential-energy surface. It depends on the free-volume approximation, the
symmetry multiplicity detected for the host, and the finite random attempt
budget. Final site assignment still requires structural relaxation followed by
clustering or comparison of the relaxed endpoints.

Element-attached positions
~~~~~~~~~~~~~~~~~~~~~~~~~~

Use this when physical intuition suggests that the muon or muonium-like state is
associated with a particular species.

1. Choose ``Attach muon to element`` as the ``Method``.
2. Pick the species in the ``Element`` drop-down, which lists the element
   symbols present in the active host structure.
3. Set ``Muons per atom`` (default 1), ``Muon-element distance (Å)`` (default
   1.0 Å) and ``Min muon-atom distance (Å)`` (default 1.0 Å).
4. Click ``Generate sites``.

MuFinder takes one atom of the selected element from each set of
symmetry-equivalent atoms in the active host (spglib's equivalent atoms), since
starts on equivalent atoms are symmetry images of one another. For each such
atom, MuFinder places ``Muons per atom`` generated starts at the
``Muon-element distance (Å)`` along directions derived from the local
neighbour geometry. In CoF₂, for example, all four F atoms are equivalent, so
attaching to F gives ``Muons per atom`` starts in total. Directions are ranked by clearance from the
surrounding host structure and filtered by ``Min muon-atom distance (Å)``, and
the best ranked directions are retained for each of those atoms. If the host's
symmetry cannot be detected, every atom of the element gets starts. Each is a
separate one-muon relaxation start; this setup has no muon-muon
spacing field. The method is a deterministic seeding heuristic that gives
chemically sensible starts near the selected species. The generated positions
are still only initial guesses and must be validated by relaxation.

Manual positions
~~~~~~~~~~~~~~~~

1. Choose ``Custom coordinates`` as the ``Method``.
2. Choose the ``Coordinate system``, ``fractional`` or ``cartesian``.
3. Enter the three coordinates. Fractional entry uses the ``fX``, ``fY`` and
   ``fZ`` labels also used in the host-structure and generated-site tables;
   Cartesian entry switches the fields to ``X (Å)``, ``Y (Å)`` and ``Z (Å)``.
   The viewer previews the current position over the host structure before it
   is committed.
4. Click ``Generate sites``. Each click adds one ``Manual Site`` row. If the
   entered position lies closer than 1.0 Å to any host atom (nearest periodic
   image), MuFinder names the closest atom and distance and asks you to confirm
   with ``Add site anyway`` or cancel.

MuFinder keeps the position as fractional coordinates in the active host cell,
with Cartesian coordinates stored for display and downstream setup.

UEP site sources
~~~~~~~~~~~~~~~~

UEP analysis does not promote sites directly from the UEP wizard. After
running a UEP batch search, whose minima are grouped when it ends (see
:doc:`/user_guide/uep_workflow`):

1. Choose ``UEP sites`` as the ``Method``.
2. In the table, select the rows to add; the viewer previews their
   positions over the host structure.
3. Click ``Generate sites``.

The table lists one row per group of the saved search, with the columns
``Source`` (the source job), ``Site``, ``Size``, ``E (eV)`` (the classical
energy) and ``fX``, ``fY``, ``fZ``.

Each row uses the position of the group's representative in the asymmetric unit,
not an averaged position or geometric centroid. The representative is the
member of the group with the lowest classical UEP energy. Individual
non-representative members are kept in the stored UEP search and are omitted
from the generation table to keep the list compact.

Generating stores the selected rows as normal generated sites for full
structural relaxation. MuFinder also keeps the source job, site number,
representative member index, classification, energies, and grouping settings
with each site, and prevents the same UEP site from being added twice. A new site
is labelled ``UEP site <n>``; existing starts keep their stored label and
metadata.

Tidying generated rows
----------------------

Clustering initial positions around an anchor
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

After one or more generated rows exist, selected rows can be normalized with
``Cluster positions…``. This action does not create or delete rows. Instead,
it rewrites the selected rows so that each selected muon is represented by the
symmetry-equivalent fractional coordinate closest to an anchor you choose.

In a symmetric host cell, two initial muon coordinates may be different
fractional representatives of the same physical site. If those representatives
are launched as separate geometry optimizations, they can relax to different
realizations of the same symmetry-equivalent final site, which is awkward when
comparing relaxed structures, assigning final-site labels, or preparing a
compact relaxation campaign. Clustering the initial positions around one anchor
makes the table use a consistent representative of each symmetry orbit before
jobs are staged.

1. Select one or more rows in the generated-site table.
2. Click ``Cluster positions…``.
3. In the ``Cluster positions`` dialog, choose ``Manual anchor`` and enter the
   fractional anchor (``fX``, ``fY``, ``fZ``), or choose one of the selected
   muon rows from the ``Anchor`` drop-down to use its current fractional
   position as the anchor.
4. Confirm with the dialog's ``Cluster positions`` button.

For each selected row, MuFinder asks spglib for the symmetry operations of the
active host structure, applies those operations to the row's current fractional
position, wraps the resulting orbit into the unit cell, and picks the orbit
member whose nearest periodic image is closest to the anchor. The row's fractional
and Cartesian coordinates are updated in the generated table. The site's
generation run records the anchor and the positions the starts had before the
move, so the starts the run made are never lost, and the
:doc:`/user_guide/journal` records the step.

This is most useful when random generation has produced several candidates from
related symmetry orbits, when UEP sites or manually entered
positions are physically equivalent but appear in different parts of the unit
cell, or when you want to compare subsequent relaxations without first
disentangling equivalent-image choices in the output structures.

``Cluster positions…`` is only a coordinate-representation cleanup. It does
not cluster relaxed endpoints, merge generated rows, decide which final sites
are physically distinct, or replace post-relaxation analysis. If the active host
has P1 symmetry (no non-trivial symmetry operations, or symmetry could not be
detected), MuFinder informs you instead of opening the dialog. Inside the
dialog, if two or more symmetry-equivalent copies of a movable selected start
lie at equal distance (within ``10⁻⁴ Å``) from the chosen anchor, an inline
warning alerts you as you edit the anchor so you can move it slightly to avoid
an arbitrary tie-break.

Creating relaxation jobs
------------------------

The staging button follows the selection in the generated-site table:

- **No rows selected:** ``Create relaxation jobs…`` stages every unstaged
  (``Generated``) start belonging to the active host. It is disabled when no
  unstaged starts exist for the active host.
- **One or more rows selected:** ``Create jobs from selected…`` stages the
  selected rows, including starts already staged in another charge state.

The ``Choose charge state`` dialog asks which charge state to create:
``Positive muon`` (the default), ``Muonium``, or ``Both charge states``.
Staging creates fixed-cell geometry-optimization rows in the matching
charge-state tab under ``Muon Sites > Relaxations`` and updates the site's
``State`` column to ``Staged (μ⁺)``, ``Staged (Mu)``, or ``Staged (μ⁺, Mu)``.
The initial position is carried forward as fractional coordinates in the single
host unit cell. Choosing both charge states creates one row in each tab for
every staged initial position.

Staging a start into a charge state where it does not yet have a relaxation
row — for example, staging a ``Staged (μ⁺)`` start into ``Muonium`` — adds the
new row directly without a warning and updates its state to ``Staged (μ⁺, Mu)``.
If one or more requested ``(site, charge state)`` pairs already have a row on
``Muon Relaxations``, MuFinder opens an ``Already staged`` prompt offering:

- **Skip existing** *(default and Escape)* — stages only the missing
  ``(site, charge state)`` pairs, or leaves the relaxations table unchanged
  with a status message if every requested pair is already staged.
- **Create duplicate rows** — explicitly creates duplicate relaxation rows
  alongside the existing ones (disambiguating labels with a numeric suffix).

Once relaxed, each charge state's relaxation reaches Quantum Corrections,
Energy Barriers and the ``Muon Sites`` summary on its own: the site records the
relaxation of the charge state it was first relaxed in, even after that
relaxation is started again, and the other charge state's relaxation is read
from its row in the ``Relaxations`` page.

.. figure:: ../_generated/screenshots/charge_state_dialog.webp
   :alt: The Choose Charge State dialog for ten selected initial positions,
         with Both charge states chosen.

   ``Choose charge state`` for the ten CoF₂ starts, which the example stages
   in both charge states.

MuFinder writes CASTEP ``charge`` as ``+1`` for positive muon and ``0`` for
muonium, and keeps ``fix_all_cell`` enabled for these jobs. Job names and
output directories are separated by charge state, for example
``files/muon_relaxation/positivemuon/positivemuon_<label>`` and
``files/muon_relaxation/muonium/muonium_<label>``. If a selected submission
contains both charge states, MuFinder submits them as two batches so each group
gets an unambiguous runtime-configuration dialog and remote working directory.

.. _muon-relaxations:

Muon Relaxations
----------------

.. figure:: ../_generated/screenshots/muon_relaxations_page.webp
   :alt: The Structural Relaxations page, Positive muon tab, with ten completed
         relaxations in a 2x2x2 CoF2 supercell, their initial and final positions
         and energies.

   Positive-muon relaxations in CoF₂, from synthetic outputs (see
   :doc:`/user_guide/examples/cof2`).

The ``Muon Sites > Relaxations`` page (titled ``Structural Relaxations``) is
where you configure and run the full CASTEP geometry optimizations, one muon or
muonium start per row. Before any rows are staged, an empty-state hint directs
you to generate starting positions under ``Muon Sites > Generation`` and choose
``Create relaxation jobs…``.

Charge states and supercell inheritance
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Rows are organized into ``Positive muon`` and ``Muonium`` tabs. The charge
state is chosen when jobs are staged rather than edited in the table, leaving
more table width for labels and supercell names.

Newly staged rows default their ``Supercell`` column to the last supercell
matrix used on ``Muon Relaxations`` for the active host (stored per host in the
project's form state, falling back to the last existing row on that host, and
to ``Unit cell`` on a fresh host). Changing a row's supercell in the table or
through ``Manage supercells…`` updates that remembered default for the active
host, while keeping every row independently editable until its job is queued or
completed.

Rows can share a displayed site label (or labels that normalise to the same
CASTEP seed name) when they live in different charge-state tabs, because each
tab writes under its own charge prefix and folder, but not within one tab: a
label another row of the tab already has, or an existing job of the tab still
holds — including punctuation or whitespace variants that normalise to the same
CASTEP seed name, such as ``Site 2`` beside ``Site_2`` — is refused when typed,
with a box naming the colliding label, as on Pristine Relaxation. Labels whose
CASTEP seed name (charge prefix plus label) would exceed 128 characters are
likewise refused when typed so job folders and CASTEP files stay within
file-system limits. A staged site
whose label or normalised seed name is in use or held there gets a number after
it (``Site 1 2``). Renaming a row moves its job with it, as on Pristine
Relaxation; the same label in the other tab keeps its own job. Selecting a positive-muon row does not also submit the matching muonium
row. The navigator's
``Host Structure`` row names the project's active host; rows configured on
another host keep the cell they were configured with.

.. figure:: ../_generated/screenshots/muonium_relaxations_page.webp
   :alt: The Structural Relaxations page, Muonium tab, with the same ten
         CoF2 starts relaxed as muonium in the supercell.

   The ``Muonium`` tab of the same project, the same starts staged with
   ``Both charge states``.

Running the relaxations
~~~~~~~~~~~~~~~~~~~~~~~

1. **Open the tab for the charge state** you staged, ``Positive muon`` or
   ``Muonium``.
2. **Check the supercell and parameters.** Pick a saved supercell (or
   ``Unit cell``) in each row's ``Supercell`` drop-down, or choose
   ``Manage supercells…`` to create one. Click ``Configure…`` in a row's
   ``Parameters`` column for one row, or select rows and click ``Configure
   selected parameters…`` for several (see
   :doc:`/user_guide/parameter_dialog`). The ``task``, ``charge``,
   ``fix_all_cell``, and ``write_cell_structure`` settings are locked by
   MuFinder: the tab always writes geometry-optimization jobs, keeps the host
   cell fixed, writes the relaxed ``-out.cell`` file needed for result
   ingestion, and derives the CASTEP total charge from the row's charge-state
   tab. Project-default XC functional, cutoff energy and k-point settings are
   inherited unless a row sets its own value: while the project has no default
   cutoff, rows without their own basis choice write
   ``BASIS_PRECISION : FINE`` (including after the project cutoff is cleared),
   and a row's own ``Basis Precision`` wins over the project default cutoff.
   Supercell rows automatically receive an equivalent-density
   ``KPOINT_MP_GRID`` suggestion when a project default grid is available.
   Muonium is open-shell, so muonium rows run spin-polarised by default and
   their dialog opens with ``Spin Polarized`` set to ``True``; setting it to
   ``False`` turns spin polarisation off for that row. Positive-muon rows
   default to ``Unspecified`` (omitted from the ``.param`` file so CASTEP's
   default applies). You can also choose a ``Muon constraint`` mode in the same
   dialog for symmetry-constrained or fixed-muon relaxations (see
   `Constrained muon relaxations`_).
3. **Run the rows.** Submit them locally or on a cluster with the run buttons
   (:doc:`/getting_started/running_jobs`). A running relaxation shows its
   geometry-optimisation progress.
4. **Read the results.** The table shows the staged host-cell fractional
   coordinates under ``Initial`` and, once completed, the relaxed muon
   coordinates under ``Final`` and the energy under ``Total Energy (eV)``.
   Final coordinates are folded back into the single host unit cell when the
   CASTEP job was run in a supercell.
5. **Create an analysis workspace.** Select one or more ``completed`` rows on
   the active charge-state tab and click ``Create analysis workspace from
   selection`` to group and compare them (see
   :doc:`/user_guide/structural_relaxation_analysis`). The button stays
   disabled until at least one selected row on the active tab has completed.

.. _constrained-muon-relaxations:

Constrained muon relaxations
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Each row's parameter dialog (``Configure…`` or ``Configure selected
parameters…``) includes a ``Muon constraint`` drop-down above the CASTEP
parameter table, together with a live locus summary for the selected row or
rows:

- **Free** *(default)* — unconstrained equilibrium relaxation. Both the muon
  and the host lattice relax freely, and any user-authored ``IONIC_CONSTRAINTS``
  or ``FIX_COM`` settings on the row are kept unchanged.
- **Constrain to symmetry element** — restricts the muon to its host-supercell
  symmetry locus (a ``0D`` point, ``1D`` line, or ``2D`` plane) while allowing
  the muon to move freely along that element and the host ions to relax around
  it. MuFinder detects the supercell's stabiliser operations at the site,
  preserving collinear host magnetic moments when present and refusing global
  spin-flipping operations for spin-polarised open-shell muonium. It
  orbit-averages both host and muon coordinates onto the retained symmetry
  subgroup, emits 1 to 3 orthonormal Cartesian linear ``IONIC_CONSTRAINTS`` on
  ``H:mu`` plus three unweighted host-centroid anchor constraints, and sets
  ``FIX_COM : FALSE``. General ``3D`` positions (0 symmetry constraints, or
  sites whose magnetic/spin symmetry leaves no stabilising element) are rejected
  with a message recommending ``Fix muon position`` or ``Free``.
- **Fix muon position** — fixes all three Cartesian coordinates of ``H:mu``
  while letting the surrounding host ions relax, accompanied by the same three
  unweighted host-centroid anchor constraints and ``FIX_COM : FALSE``. This is
  useful for probing transition-state candidates or energy landscapes at
  general ``3D`` positions.

Constrained rows show a compact indicator badge beside the row label
(``Sym 0D``, ``Sym 1D``, ``Sym 2D``, or ``Fix``) and display the constraint mode
and locus summary in their tooltips. When a constrained relaxation completes,
MuFinder records and displays two diagnostics in the row tooltips (and passes
them on to downstream workflows):

- **Pre-constraint residual force** :math:`|F_\mu|` **(eV/Å)** — parsed from
  CASTEP's unconstrained force table and compared against the run's effective
  ``GEOM_FORCE_TOL``. When CASTEP prints only ``(cons'd)`` projected force
  components, MuFinder records no value and displays ``n/a`` rather than
  mistaking a projected zero for a stationary point.
- **Host-frame excursion diagnostics** — the relaxed muon position is referenced
  to the unweighted host-ion centroid so any rigid cell drift under
  ``FIX_COM : FALSE`` is separated from physical muon motion. Tooltips report
  the host-frame muon excursion, host centroid shift, and maximum host-ion
  displacement in Å.

**Constraint lock in Continue relaxation…** Continuing a terminal
relaxation from a checkpoint via ``Continue relaxation…`` locks
``Muon constraint`` (and locks ``FIX_COM`` and ``IONIC_CONSTRAINTS`` on
workflow-constrained rows) so the stored constraint normals and symmetrised
seed geometry stay intact across parameter edits. To change ``Muon constraint``,
configure a fresh run instead.

.. _muon-relaxation-row-removal:

Removing rows
~~~~~~~~~~~~~

Rows are removed as on the Pristine Relaxation page, with the same questions
about each job's files (see :ref:`relaxation-row-removal`). Removing one
charge-state row of a ``Staged (μ⁺, Mu)`` site immediately updates its state on
the ``Generation`` page to the remaining charge state; once no row in either
charge-state tab lists the site, it returns to ``Generated`` and MuFinder
records an unstage entry in the :doc:`/user_guide/journal`. Imported rows are
removed with ``File > Remove imported relaxations…`` instead (see
:doc:`/user_guide/relaxation_import`).

A relaxation whose row is removed also leaves every analysis workspace that
holds it, as ``Remove from analysis`` takes it out (see
:ref:`removing-relaxations-from-a-workspace`): the workspace's applied grouping
is cleared, its clustering method and tolerances are kept, and a ``Muon Sites``
summary pin taken from it is removed. The confirmation names each grouped
analysis this clears and says when its sites are unpinned, for example
``The grouping of analysis 'Positive muon analysis' will be cleared and its
sites unpinned from the Muon Sites summary.`` When no grouped analysis holds
the relaxation, the confirmation has no such sentence. Starting a member
relaxation again (``Start again``) or continuing it (``Continue relaxation…``)
follows the same rule, naming any affected grouped analysis in the run-again
confirmation or inside the ``Continue relaxation`` dialog.

What MuFinder writes
~~~~~~~~~~~~~~~~~~~~

Input files are written when you submit, not when rows are first staged. The
seed name is the charge prefix plus a filesystem-safe version of the row label,
so spaces and punctuation are normalized to underscores. For example,
``Random Site 1`` becomes ``positivemuon_Random_Site_1`` for a positive-muon
row and ``muonium_Random_Site_1`` for a muonium row. MuFinder rejects
configurations whose normalized seed names would collide within the same
charge-state directory.

Saving
~~~~~~

Generating sites, ``Cluster positions…``, removing generated sites and staging
them as relaxation rows save the project straight away, as does creating the
job records and input files when you submit. Saving a relaxation configuration
updates the project in memory; it is written by ``Save project``, the next
autosave or closing the window.

What MuFinder records about a generation run
--------------------------------------------

Every click of ``Generate sites`` records a generation run with the project, so
the starts can be quoted and reproduced. The run holds:

- **The method and every input.** Random: the muon-muon separation used (and,
  in count mode, the requested count and the estimated separation), the
  muon-atom distance, the attempt limit and whether symmetry-equivalent
  positions were excluded. Attached: the element, muons per atom, the
  muon-element distance, the muon-atom distance and the 2.6 Å neighbour cutoff
  used to find directions. Custom: the coordinate system and coordinates. UEP:
  the source UEP jobs and their grouping settings.
- **The random seed.** A random run draws a seed when none is given and records
  it, so the same seed and inputs give the same starts. The seed is shown in
  the Journal entry and in the run's description, not on the Generation page.
- **The symmetry.** The tolerance spglib used (0.001 Å), the space group it
  detected (symbol and number) and its number of symmetry operations. A host
  whose symmetry could not be detected is recorded as such, so a fall-back to
  P1 is never silent.
- **The outcome.** The starts made, how many of them are symmetry-distinct,
  the smallest separation between two starts, the attempts used and, in count
  mode, how many times the separation was reduced to fit.
- **The source structure** and when the run was made, and any ``Cluster
  positions…`` steps applied to its starts afterwards (the anchor and the
  starts' positions before the move).

``Copy description`` on a run's header row turns the record into a sentence.
For six random starts in CoF₂ it reads, for example:

    MuFinder generated 6 initial muon positions at random in CoF2, each at
    least 1.79 Å from the other starts and their symmetry images and at least
    1.0 Å from every host atom. The separation was estimated as 1.99 Å from the
    requested 6 starts and reduced to 1.79 Å after 1 retry so that they fitted.
    20314 trial positions were drawn (limit 20000 per try). Symmetry images
    were taken from the 16 symmetry operations of the host cell (space group
    P4₂/mnm), detected by spglib at a tolerance of 0.001 Å. The random seed
    was 418273.

The trial count includes every try: a count-mode try that falls short has
drawn its whole limit. For a supercell host the operation count includes the
supercell's lattice translations, as the generator uses them.

The Journal's generation entry prints the header line followed by the seed.

.. admonition:: Quoting the method

   When reporting initial muon-site generation in a paper or supplementary
   material, quote:

   - the generation method and distance cutoffs (minimum periodic muon-muon and
     muon-atom separations, element bond distance and 2.6 Å neighbour cutoff,
     or the source UEP job and grouping tolerance);
   - the random seed recorded for each random run (shown in the Journal entry
     and in the run's copied description);
   - the host space group, number of symmetry operations, and ``spglib``
     symmetry tolerance (``0.001 Å``, or any fallback to ``P1``).

   Right-click any run header row on ``Muon Sites > Generation`` and choose
   ``Copy description`` to copy a ready-to-quote methods sentence containing
   all of these values.

Method
------

Random placement
~~~~~~~~~~~~~~~~

Random generation follows the symmetry-aware initial-position algorithm
described in the MuFinder CPC paper:

- B. M. Huddart *et al.*, ``MuFinder: A program to determine and analyse muon
  stopping sites``, *Computer Physics Communications* **280**, 108488 (2022),
  DOI: ``10.1016/j.cpc.2022.108488``.

Only the trial position itself is checked. Host atoms and the accepted orbits
are symmetry-invariant and so are distances, so a trial that satisfies both
limits satisfies them for its whole orbit; MuFinder builds the
symmetry-equivalent orbit only for trials it accepts. Each check is one
vectorised pass against all host atoms and accepted positions. Folding each
fractional component into half a cell never gives a distance shorter than the
nearest image, so a fold inside the limit rejects the trial at once, and the
search of the 27 neighbouring cells for the nearest image runs only for trials
no fold rejects. This keeps the default 20000-attempt budget practical even for
high-symmetry supercells.

Estimating the separation from a count
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Number-of-positions mode estimates the separation from an excluded-volume
model. For a trial muon-muon separation :math:`d_{\mu\mu}`, MuFinder treats
:math:`r_\mu = d_{\mu\mu}/2` as the radius of the volume reserved by one
candidate. It estimates the free cell volume outside host-atom exclusion
spheres with effective radius

.. math::

   r_{\mathrm{host}} = \max(d_{\mu\mathrm{atom}} - r_\mu, 0),

where :math:`d_{\mu\mathrm{atom}}` is the minimum muon-atom distance. The
expected number of random starts is then

.. math::

   N_{\mathrm{expected}} =
   f_{\mathrm{fill}}
   \frac{V_{\mathrm{free}}}
        {M_{\mathrm{sym}}\,(4\pi r_\mu^3 / 3)}.

Here:

- :math:`V_{\mathrm{free}}` is the estimated cell volume not excluded by host
  atoms;
- :math:`M_{\mathrm{sym}}` is the number of symmetry operations used to reserve
  symmetry-equivalent positions. It is ``1`` if symmetry-equivalent random
  positions are not being considered or symmetry detection is unavailable;
- :math:`f_{\mathrm{fill}} = 0.350` is an empirical random-filling factor that
  accounts for the fact that sequential random filling with excluded volumes
  does not pack space perfectly.

MuFinder numerically inverts this relationship to find the spacing expected to
match the requested count.

Related methods
~~~~~~~~~~~~~~~

For broader context on interstitial-site generation and defect-style candidate
enumeration, see the ``pymatgen-analysis-defects`` interstitial-generator
documentation and the ``pymuon-suite`` AIRSS and UEP workflow material
referenced in :doc:`/user_guide/uep_workflow`.

Limitations
-----------

- Generated positions are starting points only; final site assignment requires
  structural relaxation followed by clustering or comparison of the relaxed
  endpoints.
- The Generation page has no seed field. To reproduce a random run, read its
  seed from the Journal or the run's description; generating again with that
  seed and the same inputs gives the same starts.
- ``Cluster positions…`` only changes which symmetry-equivalent coordinate a
  row uses; it does not merge rows or judge which final sites are distinct.
- Host symmetry is detected with spglib at a tolerance of 0.001 Å, loose enough
  for coordinates written to four decimals, as in most CIF files. Labelled
  species read as their element, so ``Co:1`` counts as Co and ``Fe1`` as Fe.
  When the symmetry still cannot be detected, for example because a species
  names no element, generation treats the host as having no symmetry (P1) and
  the :doc:`/user_guide/journal` records an ``Attention`` entry saying why.

For developers
--------------

Generated-site metadata records ``selection_mode`` as ``count`` or
``separation`` alongside the spacing and distances listed above. Each site's
``source_generation_batch_id`` names the ``GenerationRun`` that made it, which
the project keeps under ``entities/generation_runs``; the
``generate_candidates`` provenance record carries a copy of the run. The package
layers, shared helpers and controller contract used by the generation and
relaxation workflows are described in :doc:`/architecture`.

UEP coordinate checks
---------------------

UEP group representatives are converted to host-cell coordinates before they
appear in the generation picker. Searches on a relaxed host cell retain that
cell's fractional coordinates; searches on a supercell source are folded into
the active host cell. Generated sites use the active host's lattice for their
Cartesian coordinates and belong to the active host.

Saved UEP starts without a verified host-cell coordinate record show a warning
in Generation and, when selected, Magnetic Fields. If the search used a
supercell, check or regenerate the start before relaxation or field
calculations. Their stored positions are kept: clustering may have moved the
fractional position without updating the Cartesian one, so the latter cannot
safely repair an ambiguous saved start.
