Hyperfine Coupling
==================

Hyperfine Coupling computes how strongly each relaxed muon site couples to the
electron spin density around it. For a muon in a magnetic host it gives the
contact field, the part of the local field that a classical dipolar sum cannot
supply. For muonium and other paramagnetic states it gives the isotropic and
anisotropic hyperfine constants. Like Quantum Corrections, it starts from muon
sites that MuFinder has already relaxed. The physics behind each number, with
two worked cases, is on :doc:`/user_guide/hyperfine_coupling_theory`.

Scientific intent
-----------------

Each site runs as one spin-polarised CASTEP ``TASK : MAGRES`` job with
``MAGRES_TASK : HYPERFINE``. CASTEP reconstructs the all-electron spin density
at the muon with its projector-augmented-wave (PAW) projectors and reports the
muon's hyperfine tensor. MuFinder reads that tensor and reports:

- the isotropic (Fermi contact) coupling :math:`A_\mathrm{iso}` in MHz, and the
  contact field :math:`B_c` in tesla that it corresponds to;
- the principal values of the anisotropic (dipolar) part of the tensor, in MHz.

CASTEP's ``.magres`` output already incorporates the PAW all-electron core
reconstruction at the muon, so MuFinder uses it directly without writing or
retrieving a formatted density file (``.den_fmt``). See
:doc:`/user_guide/hyperfine_coupling_theory` for the PAW-versus-pseudo
comparison and benchmark numbers in Fe and vacuum muonium.

Before you start
----------------

Hyperfine Coupling needs:

- **Relaxed muon sites.** Run the structural relaxations under
  ``Muon Sites > Relaxations`` and let them complete. The page lists the sites
  you choose for it with ``Add sites…``, from the same eligible relaxed sites
  as Quantum Corrections.
- **A spin-polarised description of the host.** For a magnetic host, the
  relaxed structure carries the per-atom spins its relaxation started from,
  and the hyperfine job starts from them too. To hand a coupling to Magnetic
  Fields, the source relaxation must itself have been spin polarised, because
  the moments come from its Mulliken populations (see
  `Using the coupling in Magnetic Fields`_).
- **A working CASTEP setup.** Configure a local CASTEP executable or a cluster
  under ``Setup``, and load a keyword catalogue (:doc:`/castep_keyword_catalog`).

Running the workflow
--------------------

1. **Open the page and add sites.** Select ``Hyperfine Coupling`` in the
   workflow navigator; it sits before ``Magnetic Fields``. Click ``Add sites…``
   in the controls bar below the table: the Site catalogue opens to choose sites
   (see :ref:`choosing-sites`), with every pinned site the page can use already
   ticked. Click ``Add N sites``; the ``Hyperfine jobs`` table lists them with
   ``Status`` = ``ready`` and dashes (``–``) in the result columns.
2. **Configure before submitting.** Click a row's ``Configure…`` button, or
   select several rows and click ``Configure selected parameters…``. The
   settings start from the source relaxation (see `Configuration dialog`_ and
   :doc:`/user_guide/parameter_dialog`) and
   are locked only while the row's job is queued or running.
3. **Submit.** Select the rows and click ``Run selected locally`` or
   ``Run selected on cluster`` in ``Run jobs``; with nothing selected the
   buttons submit every ready row. The row's ``Status`` then follows the job.
4. **Review the result.** When the job completes and its ``.magres`` file
   parses, its ``A_iso (MHz)``, ``B_c (T)`` and ``Dipolar (MHz)`` columns fill
   in on the same row (see `Outputs and interpretation`_). Warnings — such as a
   source relaxation without Mulliken spins — mark the row with ``⚠`` and appear
   in the row's tooltip. The :doc:`/user_guide/journal`
   records the result as a ``Hyperfine coupling calculated`` finding, with the
   numbers the row shows.
5. **Optionally hand the coupling to Magnetic Fields.** Select one completed row
   and click ``Use in Magnetic Fields`` (see `Using the coupling in Magnetic
   Fields`_).

A queued or running row's parameters are locked; ``Configure…`` then opens
them read-only and says why. A row whose job failed, stopped or was cancelled
stays editable, and running it again, from the page or with the Job
Dashboard's ``Resubmit…``, rebuilds its inputs from the row.

.. _hyperfine-run-completed-row-again:

**Running a completed row again with other parameters.** A completed row stays
configurable, so it can run again with, say, a denser k-point mesh or a higher
cutoff. ``Configure…`` opens with the row's current parameters:

- Accepting the dialog unchanged asks nothing and changes nothing, not even
  the saved project.
- Accepting other parameters first asks ``Change parameters``, naming the site
  (or how many completed sites a selection holds) whose hyperfine result
  running again replaces. ``Cancel`` is the default and keeps the row as it
  was.
- Once you confirm, only the row's parameters change. Its status reads
  ``edited``, and the row keeps its inline result until it runs again. Setting
  the parameters back makes it ``completed`` again.
- Running an ``edited`` row starts its job again: once the submission dialog
  is accepted, its result is cleared and its folder is emptied, and the new
  run's numbers appear on the row when it completes. Cancelling the submission
  dialog leaves the result and files as they were. If the new run fails, the
  row reads ``failed`` with dashes in its result columns, like any failed row.
- Running a ``completed`` row whose parameters are unchanged runs nothing: when
  every selected site is such a row, a ``Nothing to run`` notice says to change
  one of its parameters with ``Configure…`` first.

A coupling already copied into a Magnetic Fields form with ``Use in Magnetic
Fields`` is that form's own input: it stays as it is, with the form's field
results, when the row is changed or runs again. To use the new result, select
the completed row and click ``Use in Magnetic Fields`` again.

A row is ``edited`` when a parameter it stores is written differently from the
inputs its job ran with, or the run had a parameter from ``Add parameter`` that
the row no longer writes. A default that changed since, or a source relaxation
whose files are gone, does not make a row ``edited``. When the ``.cell`` or
``.param`` of a completed job is missing, the row cannot be compared with its
run and ``Configure…`` opens it read-only, saying so.

The workflow page
-----------------

.. figure:: ../_generated/screenshots/fe_hyperfine_coupling_page.webp
   :alt: The Hyperfine Coupling page for a muon in bcc iron, with the tetrahedral
         and octahedral sites as jobs and the tetrahedral site's completed
         result selected.

   A positive muon in bcc iron (:doc:`/user_guide/examples/fe`): the
   tetrahedral (12d) site's magres job has completed and the octahedral (6b)
   site is ready to submit. The result is the run worked through on
   :doc:`/user_guide/hyperfine_coupling_theory`; selecting it enables
   ``Use in Magnetic Fields``.

``Hyperfine jobs`` lists the sites chosen for the page with ``Add sites…``,
every site the page has a job for, and any completed hyperfine result whose
source relaxation is no longer eligible (as a read-only row). With no rows the
table gives way to ``No sites yet. Choose Add sites… to pick relaxed sites.``
Hover a column header for its definition, or a row for its source relaxation
job, any warnings, or stale/read-only notes:

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - Column
     - Meaning
   * - ``Site``
     - The site's name in the Site catalogue, such as ``12d · site 1``; rename
       it there.
   * - ``Charge``
     - ``positive muon`` or ``muonium``.
   * - ``Status``
     - ``ready`` before the row has a job, then its magres job's status, or
       ``edited`` for a completed row whose parameters changed since its result.
   * - ``A_iso (MHz)``
     - The isotropic coupling from CASTEP's reconstructed tensor, in the
       physical sign convention, to two decimals (``–`` before completion;
       marked with ``⚠`` when the result carries a warning).
   * - ``B_c (T)``
     - The contact field that :math:`A_\mathrm{iso}` corresponds to, to four
       decimals (``–`` before completion).
   * - ``Dipolar (MHz)``
     - The three principal values of the traceless anisotropic part, in
       ascending order (``–`` before completion).
   * - ``Parameters``
     - ``Configure…`` (or ``Configured…``); disabled on stale rows and on
       read-only results with no eligible site.
   * - Remove (``x``)
     - Removes the row (and any magres job it has) from the page after
       confirming.

The controls bar below the table holds ``Add sites…`` and ``Use in Magnetic
Fields`` on the left, and the selection count, ``Remove selected`` and
``Configure selected parameters…`` on the right. ``Use in Magnetic Fields`` is
enabled when exactly one completed row is selected and that result has
contact-shell moments; otherwise its tooltip says why. Following a
``Site catalogue`` ``Used in`` link to a completed row selects that row in
``Hyperfine jobs`` and enables ``Use in Magnetic Fields`` directly. Right-click
selected rows to run, cancel, inspect a failure, configure or remove them. A
row whose job failed, stopped or was cancelled runs again from the same menu or
the buttons in ``Run jobs`` at the bottom of the page.

Clicking a row's remove control, ``Remove selected``, ``Remove`` in the row
menu, Delete or Backspace removes any selected row from the page after
confirming — whether unsubmitted or backed by an active, completed, failed or
cancelled magres job. Removing a row with an active job cancels it first;
removing a row with files on disk asks whether to delete or move its job folder
(cancelling leaves the row, its job and its files untouched). A non-stale site
stays in the Site catalogue and can be added again. A stale site the catalogue
kept only for this row and no other page uses, such as one whose analysis was
regrouped without it or an ungrouped site whose relaxation was started again,
leaves with its name and notes, and the confirmation names it (with its charge
state when the same site name appears in both charge states on the page). A
stale site whose analysis still groups it, or one another page uses, stays in
the Site catalogue (shown greyed out in ``Add sites…`` once ``Can be used
here`` is unticked, until it is eligible again). A chosen site that goes stale
before it runs stays greyed with the reason as its status and tooltip: it cannot
run or be configured, and it can be removed.

A Run checks that the sites it runs belong to the project's active host; sites
on the page that the Run leaves out are not checked. Sites on one other host
ask to switch the active host to it. A Run over sites on more than one host
starts nothing: a message names the hosts and asks you to run each host's
sites separately. Select one host's rows and choose ``Run selected locally``
or ``Run selected on cluster``.

Configuration dialog
--------------------

The dialog shows the shared parameters first, ``basis_precision``,
``cut_off_energy``, ``elec_energy_tol`` and ``kpoint_mp_grid``, then the rest
of the CASTEP keywords the catalogue allows for a ``MAGRES`` task. The defaults
come from the source relaxation, with ``elec_energy_tol`` tightened to
``1e-9 eV``: the spin density at the muon is a small difference of two large
densities and needs a well-converged ground state. The dialog is titled
``Configure hyperfine coupling parameters`` (``Inspect hyperfine coupling
parameters`` for a queued or running row, or a completed row whose input files
are missing).

The workflow controls ``TASK``, ``MAGRES_TASK``, ``SPIN_POLARIZED`` (in either
spelling), ``WRITE_FORMATTED_DENSITY`` (kept off so no ``.den_fmt`` is written)
and ``CHARGE`` (from the source's charge state) itself: the dialog does not
offer them, and the source relaxation's values for them are not carried over.
The k-point mesh matters
more here than for a relaxation, especially in metals: Onuorah *et al.* found
the contact field converged only with meshes equivalent to 16 × 16 × 16 for
the bcc Fe unit cell.

What MuFinder writes
--------------------

Each job is a fresh CASTEP run with:

- ``TASK : MAGRES`` and ``MAGRES_TASK : HYPERFINE``;
- ``SPIN_POLARIZED : TRUE`` (CASTEP stops a hyperfine run that is not spin
  polarised);
- ``CHARGE : 1`` for a diamagnetic muon and ``CHARGE : 0`` for muonium, with
  ``SPIN=1`` seeded on the muon of a muonium site so the run stays open-shell;
- ``SPECIES_MASS`` and ``SPECIES_GAMMA`` for ``H:mu``. The gyromagnetic ratio is
  the CODATA muon value, so CASTEP scales the muon's tensor by the muon's
  gyromagnetic ratio rather than the proton's.

The job writes ``<seed>.magres``, which holds the hyperfine tensors; it is
retrieved from a cluster alongside the ``.castep`` output. No formatted density
(``.den_fmt``) is written or retrieved.

A job without a readable ``.magres`` from its own run fails. When CASTEP
stopped before writing one, for example because the ground state did not
converge, the Job Dashboard shows CASTEP's error; otherwise it shows
``Expected CASTEP magres output was not found``, ``Failed to read CASTEP magres
output``, or, for a ``.magres`` older than the run, that the file predates
this run.

Outputs and interpretation
--------------------------

MuFinder converts CASTEP's tensor before showing it:

- **Sign.** CASTEP's hyperfine tensor has the opposite sign to the physical
  convention: it reports about -4630 MHz for muonium in vacuum, whose coupling
  is +4463 MHz. MuFinder multiplies the tensor by -1, so a positive
  :math:`A_\mathrm{iso}` means majority spin density at the muon.
- **Contact field.** :math:`B_c = A_\mathrm{iso} / (g_e\,\gamma_\mu/2\pi)`, with
  :math:`g_e = 2.0023` and :math:`\gamma_\mu/2\pi = 135.54` MHz/T, so 1 T of
  contact field is 271.4 MHz.

In a magnetic host the dipolar part of CASTEP's tensor is the dipolar field of
the spin density inside the periodic supercell. Magnetic Fields computes the
dipolar field of the host's moments with a lattice sum over the whole crystal,
so only the contact part is handed over.

The numbers are for a static muon at its relaxed position. The muon's
zero-point motion averages the spin density over its wavefunction, which
reduces :math:`|B_c|`: for the tetrahedral site in Fe, Onuorah *et al.* (2019)
find -1.25 T for a static muon and -1.07 T with zero-point motion included.
MuFinder does not apply that correction.

Using the coupling in Magnetic Fields
-------------------------------------

Magnetic Fields writes the contact field as a ``Hyperfine coupling`` times the
:math:`1/r^3`-weighted mean moment of the muon's nearest magnetic ions, its
contact shell (see :ref:`Choose the contact shell
<magnetic-fields-contact-shell>`). ``Use in Magnetic Fields`` turns the computed
spin density into that coupling by dividing it by the same weighted mean of the
DFT moments, taken from the Mulliken spin populations of the site's source
relaxation. An ion counts as magnetic when its Mulliken moment is at least
0.1 μB.

Each row in the ``Field calculations`` table on :doc:`magnetic_fields` has its
own muon site and its own contact shell. ``Use in Magnetic Fields`` fills the
``Hyperfine coupling`` of every active-host calculation row whose stopping site
is this result's site, in ``Å⁻³``, computed with that row's
``Contact neighbours (nnn)`` and ``Contact radius``. When no calculation row
uses the site yet, MuFinder creates a matching row on ``Magnetic Fields`` with
the computed coupling, opens the page, and selects the new row. If an existing
row already holds a different nonzero coupling (compared at full stored
precision), a ``Replace hyperfine coupling`` dialog lists each row's current
and new value and asks before overwriting; ``Cancel`` is the default. A zero
coupling, a row's default, is filled without asking. A row whose contact shell
cannot give a coupling (for example a shell that reaches past the relaxed
supercell) is skipped and named. A row whose shell splits ions with different
Mulliken moments that tie for its last place is filled from the first of the
tied ions, and the closing summary repeats the warning the Magnetic Fields page
gives for such a shell (see :ref:`Choose the contact shell
<magnetic-fields-contact-shell>`), with the ions numbered in the relaxed
supercell's order. Updating a completed row's coupling marks the row out of
date (``edited``) while keeping its previous field results, dipolar tensors,
and nuclear results until you recalculate it. A coupling a row already holds
stays as it is when its Hyperfine Coupling row runs again (see :ref:`Running a
completed row again <hyperfine-run-completed-row-again>`).

Because the coupling is per unit of DFT moment, Magnetic Fields rescales the
contact field by the moments of its own magnetic structure. When DFT
overestimates the moments, as in itinerant magnets such as MnSi, entering the
measured moments there gives a contact field closer to experiment, the
correction Onuorah *et al.* discuss.

``Use in Magnetic Fields`` is disabled, with the reason in its tooltip, when
the source relaxation has no Mulliken spin populations.

Scope and limitations
---------------------

- Collinear spins only: CASTEP's hyperfine calculation stops for non-collinear
  magnetism and spin-orbit coupling.
- Static muon: no zero-point averaging of the spin density.
- Semilocal functionals can misplace the magnetic moments of itinerant or
  correlated magnets, and the contact field follows the moments. DFT+U changes
  both.
- For metals, CASTEP can report fractional occupancy and explain that
  magnetic shielding is unavailable for metallic systems. This message
  concerns shielding alone. Hover over the row or expand the job in the
  Journal to read the full message, including after reopening the project.
  It adds no ``⚠`` to ``A_iso`` and does not affect ``Use in Magnetic Fields``.
  A fractional occupancy warning without that explanation still marks
  ``A_iso``, as do other warnings such as missing Mulliken spins.

References
----------

- I. J. Onuorah, P. Bonfà and R. De Renzi, Muon contact hyperfine field in
  metals: A DFT calculation, Phys. Rev. B **97**, 174414 (2018),
  `doi:10.1103/PhysRevB.97.174414 <https://doi.org/10.1103/PhysRevB.97.174414>`_.
- I. J. Onuorah, P. Bonfà, R. De Renzi, L. Monacelli, F. Mauri, M. Calandra and
  I. Errea, Quantum effects in muon spin spectroscopy within the stochastic
  self-consistent harmonic approximation, Phys. Rev. Mater. **3**, 073804 (2019),
  `doi:10.1103/PhysRevMaterials.3.073804 <https://doi.org/10.1103/PhysRevMaterials.3.073804>`_.
- I. J. Onuorah *et al.*, Automated computational workflows for muon spin
  spectroscopy, Digital Discovery (2025),
  `doi:10.1039/d4dd00314d <https://doi.org/10.1039/d4dd00314d>`_.
- S. J. Blundell *et al.*, Electronic structure calculations for muon
  spectroscopy, Electron. Struct. (2025),
  `doi:10.1088/2516-1075/adcb7c <https://doi.org/10.1088/2516-1075/adcb7c>`_.
