Journal
=======

The ``Journal`` is a curated, day-grouped narrative of what happened in a
project: what was imported, configured, submitted and finished, and what was
found. Use it to
reconstruct the history of a project, for example when writing up a study. It
is the user-facing view of the project's structured provenance stream.

Before you start
----------------

Open a project. The Journal fills in as you work, so it is empty on a new
project. A workflow's configuration is recorded when it changes: pressing a
Run button on a page whose rows are as they were adds no entry.

Reading and exporting the Journal
---------------------------------

1. **Open it.** Select ``Journal`` near the top of the project navigator, or
   click ``Open Journal`` on the :doc:`/user_guide/project_home`.
2. **Read the entries.** The newest entry is first. Entries are grouped by
   local calendar day under date headers, one compact card each (see
   `The Journal page`_).
3. **Show only the findings.** Tick ``Findings only`` to see only the results
   that conclude a step of a study (see `Findings`_). Untick it to see every
   entry again. Ticking or unticking it goes to the top of the page. The switch
   is not saved in the project, and opening another project unticks it.
4. **Expand an entry.** Click a card's top line, or press ``Enter`` or ``Space``
   while it has focus, to show what was logged (see `Expanded cards`_). Do the
   same again to close it.
5. **Go to the work.** On an expanded card, click ``Open in <page>`` to open
   the page the entry belongs to.
6. **Export.** Click ``Export…``, choose where to save the file and pick its
   type in the save dialog: ``Text files (*.txt)`` or ``Markdown files (*.md)``.
   A name typed with ``.txt`` or ``.md`` decides the type, and a name typed
   without either gets the extension of the type picked. The suggested filename
   is ``<project-name>-journal.txt``; characters other than letters, digits,
   ``-`` and ``_`` in the project name are replaced by underscores. The file
   holds what the page shows, so with ``Findings only`` ticked it holds only the
   findings. It lists the entries oldest first, each by its curated summary,
   not the details of an expanded card or the raw provenance records.
   ``Export…`` is unavailable while the page shows no entries.

The Journal page
----------------

.. figure:: ../_generated/screenshots/journal_page.webp
   :alt: The Journal, newest first: magnetic field and zero-point energy findings,
         Phonon calculation launched and Quantum Corrections configured, and
         grouped muon sites under today's date.

   The newest entries of the CoF₂ project (:doc:`/user_guide/examples/cof2`): its
   findings, the Quantum Corrections run and the grouping of its relaxed sites.

Entries are grouped by local calendar day under human-readable date headers
such as ``Tuesday 21 April 2026``. The newest day is at the top, and within a
day the newest entry comes first. An entry recorded while the page is open
appears at the top of its day; if you have scrolled down, the cards you are
reading stay where they are.

Each entry is a card of two lines. The first has a stamp dot, the title, the
page the entry belongs to, if any, and the local time. A page is named as the
project navigator names it, after its section when it is inside one
(``Convergence Testing > Cutoff Energy``, ``Muon Sites > Relaxations``); a
top-level page has its own name (``Energy Barriers``). The project default XC
functional belongs to ``Convergence Testing``, and a comparison table to
``Pristine Relaxation``. The second is a one-line summary, cut
short with ``…`` when it does not fit; expanding the card shows all of it.

The dot and the card's edge say what kind of entry it is. Holding the pointer
over the dot names the kind.

.. list-table::
   :header-rows: 1
   :widths: 25 20 55

   * - Stamp
     - Colour
     - Marks
   * - ``Milestone``
     - Neutral
     - Routine steps: imports, configurations, launches
   * - ``Completed``
     - Gold
     - Adopted defaults, findings (`Findings`_), new comparison tables, finished
       calculations
   * - ``Attention``
     - Amber
     - Something to check: a stopped or cancelled calculation, a generation
       that fell short, an import with skipped runs or conflicts
   * - ``Failed``
     - Red
     - A failed calculation; red is used for nothing else

Expanded cards
~~~~~~~~~~~~~~

.. figure:: ../_generated/screenshots/journal_expanded_card.webp
   :alt: An expanded Journal card for a muon relaxation batch, with the supercell,
         one row per site, the exact time and an Open in Muon Sites > Relaxations
         button.

   An expanded batch card of the CoF₂ project (:doc:`/user_guide/examples/cof2`).

An expanded card shows the entry's whole title and summary, the logged details
below, and the exact time with its time zone.

- **Configurations** show the supercell and the shared parameters that were
  recorded: spin, functional, cutoff and k-point grid. A parameter left at the
  project default is not in the record, and one that differs between rows is not
  shared, so neither appears. A convergence sweep gives its range, and a row list
  gives its count and first three names, each as its page shows it (see
  `Names`_).
- **Batches** show the parameters their rows share, as above, and one row per
  calculation with its status and warnings. A Pristine Relaxation or muon
  relaxation batch also gives each calculation's ``Max force (eV/Å)`` and, when
  two or more of its calculations have a total energy, ``ΔE (meV)``, relative to
  the lowest total energy in that batch. Other batches (convergence, UEP,
  Hyperfine Coupling, phonon and NEB calculations) have no energy or force
  columns, since their energies compare nothing. A failed calculation's reason
  is listed above the table.
- **Adopted defaults** show the tolerances they met and the functional.
- **Muon site generation** shows the run's inputs and random seed in a full
  sentence, ready for a methods section.
- **Imported relaxations** show the source folder, each skipped run with its reason,
  and each parameter conflict with how it was resolved.
- **Findings** show their numbers; see `Findings`_.

``Open in <page>`` opens the entry's page, ``Open in Host Structure``
an imported structure's page, and ``Open in '<table>'`` a comparison table. The
button is not shown when the page no longer exists, as for a deleted comparison
table.

Batch cards
~~~~~~~~~~~

One submission gives one card, titled by its workflow:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Workflow
     - Title
   * - Cutoff Energy
     - ``Cutoff convergence launched``
   * - K-Point Grid
     - ``K-point convergence launched``
   * - Pristine Relaxation
     - ``Pristine relaxation launched``
   * - UEP
     - ``UEP calculation launched``
   * - Muon relaxations
     - ``Muon relaxations launched: positive muon``
   * - Hyperfine Coupling
     - ``Hyperfine calculations launched``
   * - Quantum Corrections
     - ``Phonon calculations launched``
   * - Energy Barriers
     - ``NEB calculations launched``
   * - Several workflows in one submission
     - ``Calculations launched``

The noun is singular for a batch of one job (``Pristine relaxation launched``)
and plural for more (``Pristine relaxations launched``). A Quantum Corrections
or Energy Barriers batch recorded before job types were kept, which may have
run single-point or LST/QST jobs, keeps ``Calculations launched``. The card stays on the
day the batch was launched and says how the batch stands: ``3 of 10 completed`` while jobs are still running,
``10 of 10 completed`` or ``8 completed, 2 failed`` once they have all finished.

- A failed, stopped or cancelled job also keeps its own card, on the day it
  happened and with its reason, so a problem stands out.
- A batch that finishes on a later day adds a short line under that day, such as
  ``Finished: 10 of 10 completed``, saying which launch it belongs to.
- Resets and continuations keep their own cards, and a continuation's new run is
  a submission of its own. A completion with no submission on record, as in an
  older project, also has its own card.
- Dismissing several calculations gives one card (``Calculations dismissed``);
  dismissals in a row on one day read as one action.

Entries use the names the rest of MuFinder shows. A calculation is named by
its workflow and its row in that workflow's table (``pristine relaxation
relax_1``, ``muonium relaxation Random Site 1``, ``phonon calculation for
24d · site 1``, ``hyperfine calculation for 24d · site 1``); a
calculation whose record names no row, such as a
convergence point, is named by its job name. A phonon or hyperfine calculation
names its site, and an NEB calculation its path, as described under `Names`_.
Where it ran is ``this
computer`` or the cluster's name, and a generation method is named as the
``Generate sites`` method picker names it.

Findings
~~~~~~~~

Each result that concludes a step of a study gives one entry, with the measured
numbers in its summary line and in full on the expanded card. These are the
entries ``Findings only`` shows.

.. list-table::
   :header-rows: 1
   :widths: 24 34 42

   * - Entry
     - Written when
     - Example summary and details
   * - ``Pristine relaxation finished``
     - A Pristine Relaxation job completes with a relaxed structure
     - ``Relaxed cell: a +0.30 %, b +0.30 %, c +0.25 %; space group
       unchanged``, or ``space group P4₂/mnm (136) → Pnnm (58)`` when the
       symmetry changed. A lattice parameter whose change rounds to
       ``+0.00 %`` is left out (``lattice unchanged`` when none changed), and a
       fixed-cell relaxation says ``cell fixed``. When the Pristine Relaxation
       page had more than one row when the job was launched, the summary names
       the row (``Relaxed cell of relax_2: …``). The row (``Pristine relaxation relax_1``), each
       lattice parameter and the volume that changed, before and after
       (``Cell unchanged`` when none did), the RMSD and the largest
       displacement. The lattice numbers are those a comparison table of the
       relaxed structure against the structure it started from shows, rounded
       as the table rounds them; a lattice line whose value reads the same
       before and after is left out. The RMSD and the largest displacement
       are given to three significant figures, trailing zeros kept
       (``0.0100``).
   * - ``UEP minima found``
     - A UEP batch search that found minima is grouped
     - ``UEP: 3 distinct sites; lowest at (0.000, 0.500, 0.000)``. Each site's
       position, starts and ``ΔE (meV)``, and how the search was grouped.
   * - ``Relaxed sites grouped``
     - A grouping is applied to an analysis workspace
     - ``Positive muon: 4 distinct sites; lowest 4c, next site 2 +112 meV``. Each
       site's position and ``ΔE (meV)``, the method, its tolerances and the space
       group. A site is named by its Wyckoff label, or as ``site <n>`` without one.
   * - ``Magnetic field calculated``
     - A Magnetic Fields calculation gives new values
     - ``Field at 4c: 0.4200 T (dipolar + contact)``, a range over equivalent sites
       that differ, or the RMS of an incommensurate distribution. Each site's
       ``|B|`` and field vector, or RMS and mean field; the applied field, the
       contact coupling and its shell, the supercell, and a distribution's phase
       samples and seed. ``|B|`` and the RMS are given to four significant
       figures with trailing zeros kept (``0.2000``, ``3.200``; ``12350`` for a
       field of four or more whole digits), the same in the summary and the
       table. Every non-zero component of a vector has the decimals of the size
       beside it, and a component that rounds to zero reads ``0``:
       ``(0, 0, 0.1996)``, ``(-0.3000, 0.4000, 0)``. An applied field reads as
       it was entered (``(0, 0, 0.01)``).
   * - ``Polarisation simulated``
     - A polarisation simulation gives new traces
     - ``ZF polycrystal simulation from 2 sites``. Its title, its field sources with
       their weights, its end time and damping.
   * - ``Zero-point energy calculated``
     - A Quantum Corrections phonon job completes
     - ``ZPE at 8g · site 1: 0.558 eV; ordering unchanged``. The charge state, muon modes,
       zero-point widths and the mode-mixing witness ``w1``, named and rounded
       as the Quantum Corrections table gives it. With two or more comparable sites, a table of
       ``ΔE``, ``ZPE`` and ``Δ(E + ZPE)``. A phonon warning, such as the muon-mass
       check, stamps the entry ``Attention``.
   * - ``Hyperfine coupling calculated``
     - A Hyperfine Coupling magres job completes with a coupling
     - ``Hyperfine coupling at 24d · site 1: A_iso 512.34 MHz, contact field
       0.4712 T``. The charge state and the dipolar principal values. The numbers
       are rounded as the ``Hyperfine Jobs`` table rounds them.
   * - ``Energy barrier calculated``
     - An Energy Barriers NEB job completes
     - ``Barrier 8g · site 1 → 16m · site 2: 495 meV``. The charge state, reverse barrier, endpoint
       ``ΔE``, images and path length.

``ordering unchanged`` says that adding the zero-point energy does not reorder
the sites of the same charge state and cell ranked in Quantum Corrections so far;
it is left out while there is only one such site. The table follows that ranking
as it stood when the job completed: a zero-point energy that cannot be tied to the
site's current relaxation is marked ``(earlier)`` or ``(unconfirmed)`` or listed
under ``Not ranked``, and a ``⚠`` marks a site stored with a warning.

A field or simulation calculated at an unrelaxed UEP site says it is an estimate.

A fractional position on a card is wrapped into the cell after rounding, so a
coordinate that rounds to ``1.000`` reads ``0.000``. The position stored in the
project is not changed.

An entry keeps what it was written with: a later calculation adds a new entry
rather than changing an old one. Each finding keeps a fingerprint of its inputs,
and a UEP grouping, a site grouping, a magnetic field, a hyperfine coupling
and a pristine relaxation also of what they found.
A finding whose fingerprint matches the latest entry about the same thing (the
same UEP job, workspace, Magnetic Fields page, simulation, row or relaxation) on the same
day adds no entry; on a later day it does. Some repeats add no entry on any
day: a Magnetic Fields calculation that gives the values already stored, and a
UEP grouping tolerance that gives the same groups. Going back to an earlier
result adds an entry, and every polarisation simulation has its own.

Names
~~~~~

An entry names a row as the page it comes from shows it, and a relaxed muon
site as that page shows it:

- A phonon or hyperfine calculation, a zero-point energy and a hyperfine
  coupling name the site as the Site catalogue does (``24d · site 1``); a site
  the catalogue has no record of, such as a manual site never grouped, keeps
  its own label (``Manual Site 1``). An energy barrier names its ends as Energy Barriers
  names a hop (``8g · site 1 → 16m · site 2``).
- A magnetic field calculated at a pinned cluster takes the cluster's summary
  name (``24d · cluster 1``), and a field at a cluster that is not pinned
  keeps the name the Magnetic Fields page lists it by.
- A phonon or hyperfine calculation and a hyperfine coupling of a site relaxed
  in its second charge state add that charge state (``Manual Site 1
  (muonium)``), so the site's two rows read apart.
- A Quantum Corrections or Hyperfine Coupling configuration lists its sites by
  those names, and an Energy Barriers configuration, an NEB batch and its
  calculations name a path as Energy Barriers names it
  (``8g · site 1 → 16m · site 2``).
- A UEP calculation and its batch search are named by their row on the UEP
  page (``Batch search of source_01``).

An entry keeps the names it was written with: renaming a site in the Site
catalogue, pinning, re-pinning or regrouping later leaves older entries as
they read. An entry recorded before these names were kept gives the names it
was recorded with.

What the Journal includes
~~~~~~~~~~~~~~~~~~~~~~~~~

The Journal highlights the major workflow milestones that are most useful for
reconstructing what happened during a project, including:

- structure import, and a change of the active host structure (naming the
  structure)
- workflow configuration for convergence, pristine relaxation, UEP, muon
  relaxations (the number of relaxations in each charge state, for example
  ``Prepared 14 muon relaxations (7 positive muon, 7 muonium).``), Hyperfine
  Coupling, Quantum Corrections and Energy Barriers. A pristine relaxation or
  UEP configuration says how many calculations it prepared (``UEP configured``,
  ``Prepared 1 UEP calculation.``)
- adopted project defaults, including the convergence criterion they met
  (for example ``energy within 0.001 eV/atom and max force within 0.05 eV/Å
  of the finest cutoff``), the functional a cutoff or k-point default was
  converged with, any change to the project default XC functional, and
  defaults entered or cleared by hand
- muon candidate generation, with the run's parameters in one line and its
  random seed (for example ``Random, 6 starts, ≥ 1.79 Å apart, ≥ 1.0 Å from
  atoms, P4₂/mnm (16 ops), seed 418273.``), an ``Attention`` entry when fewer
  sites were generated than requested, and one when the host's symmetry could
  not be detected so generation treated it as having none; UEP promotion
- ``Cluster positions…`` (the anchor and the starts moved), staging generated
  sites for relaxation, and removing generated sites
- creating a relaxation analysis workspace
- findings: what a pristine relaxation did to the cell, UEP minima, grouped
  sites, magnetic fields, polarisation simulations, zero-point energies,
  hyperfine couplings and energy barriers (see `Findings`_)
- calculation submission milestones titled by workflow (see `Batch cards`_),
  with each batch's outcome, and continuation
  runs. A muon-relaxation batch names its charge state (``Muon relaxations
  launched: muonium``), so a positive-muon run and a muonium run of the same
  sites read differently
- failed, stopped and cancelled calculations with their reason, resets, and
  calculations dismissed from the Job Dashboard. A muon relaxation's outcome
  names its charge state (``Muonium relaxation failed``); where a calculation
  with its own card has a total energy, it is given to 0.1 meV and its largest
  force to three significant figures
- comparison-table creation
- import of CASTEP relaxations run outside MuFinder, and removal of imported
  relaxations

What the Journal omits
~~~~~~~~~~~~~~~~~~~~~~

The Journal is a curated narrative rather than a raw event ledger. It
intentionally omits:

- intermediate job states such as ``queued``, ``running``, and ``retrieving``
- inferred or backfilled history for older projects that lack the newer
  provenance milestones
- a UEP batch search saved before searches were grouped when they end, until it
  is searched again
- dipolar-tensor and nuclear-relaxation calculations on the Magnetic Fields page

Limitations
-----------

The Journal reflects only what has been explicitly recorded as the work
happened. History is not inferred for older projects, which may therefore
appear sparse until new work is recorded.

For developers
--------------

The Journal is built from the project's ``provenance.jsonl`` stream; see
:doc:`/architecture`.
