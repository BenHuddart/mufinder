Quantum Corrections
===================

Does the muon's zero-point motion change which site it occupies, or let it
escape? The muon is light enough that its zero-point energy (ZPE) is comparable
to the energy differences between sites and the barriers between them. Two sites
whose classical energies differ by less than their ZPE difference can swap order,
and a site whose ZPE along a hop exceeds the barrier does not hold the muon.
Gamma-point phonons of each pinned site give its ZPE, how far the muon spreads,
and whether a harmonic estimate can be trusted. It is a follow-on workflow for
muon sites that MuFinder has already relaxed (equilibrium stopping sites and
relaxed transition states), and also supports opt-in ``Muon only`` partial
Hessian pre-screens on unrelaxed transition states. Unrelaxed candidates from
site generation or UEP screening remain excluded. The physics behind every
number, and a worked example on solid nitrogen, are on
:doc:`/user_guide/quantum_corrections_theory`.

Scientific intent
-----------------

MuFinder computes Gamma-point finite-displacement phonons of each muonated
supercell, with the muon mass applied through ``SPECIES_MASS``, in one of two
modes:

- **Full cell** displaces every ion in the supercell and treats the three modes
  with the largest muon participation as the muon's own vibrations. Each
  contributes a ZPE of ``(1/2) hbar omega`` and a width, their summed
  participation gives the mode-mixing witness ``w1`` (zero when the muon modes
  do not mix with host modes), and the analysis window adds the muon–nucleus
  correlation ``w2``.
- **Muon only** holds the host lattice ions fixed and displaces only the muon
  (3 displacements instead of ``3 x atom count``). It evaluates the 3 × 3 local
  muon dynamical matrix directly for fast transition-state saddle verification
  and transverse ZPE estimates at a barrier (Ito, Higemoto, and Shimomura 2023).
  Because host ions do not move, host-lattice entanglement (``w1`` and ``w2``)
  and host-mode stability are not evaluated.

These are harmonic numbers, and how far to trust them depends on the site.
When ``w1`` is close to zero and the muon modes stand apart from the host
modes, they describe a muon moving on its own in a near-harmonic well. When
``w1`` is clearly negative or a muon mode is hybridised with host modes, the
muon is entangled with the host and single-particle pictures fail; if its well
is also strongly anharmonic, only path-integral molecular dynamics, which is
outside MuFinder, is reliable, and the harmonic ZPE is a starting estimate (see
:ref:`quantum-corrections-choosing` and `Scope and limitations`_). In every case
ZPEs are most reliable as comparisons between sites or charge states computed
with the same settings.

Before you start
----------------

Quantum Corrections needs:

- **Relaxed muon sites or transition states.** Run the structural relaxations
  under ``Muon Sites > Relaxations`` and let them complete. Every relaxed
  stopping site or transition state can be added in either ``Full cell`` or
  ``Muon only`` mode (see `Source eligibility`_). Relaxations brought in through
  :doc:`/user_guide/relaxation_import` are eligible too. Unrelaxed transition
  states can also be added for a fast ``Muon only`` curvature pre-screen, and
  converged NEB peaks saved from ``Energy Barriers`` for a ``Muon only`` Hessian
  without a relaxation of their own.
- **A decision about which sites matter.** A phonon calculation is expensive
  (roughly three displacements per atom with finite displacement), so the page
  lists only the sites you add to it. The distinct sites pinned to the
  ``Muon Sites`` summary are offered first: cluster the relaxed sites under
  ``Muon Sites > Analysis`` (:doc:`/user_guide/structural_relaxation_analysis`)
  and choose ``Pin to summary``. A pinned site stands for its cluster's
  representative relaxation.
- **A working CASTEP setup.** Configure a local CASTEP executable or a cluster
  under ``Setup``, and load a keyword catalogue (:doc:`/castep_keyword_catalog`).

Running the workflow
--------------------

Each relaxed site runs as **one CASTEP phonon job**: a fresh ``TASK : PHONON``
run converges the ground state and then computes the Gamma-point phonons, so a
row is submitted once.

The page holds one ``Phonon jobs`` table above a ``Run jobs`` bar.

1. **Add sites.** Select ``Quantum Corrections`` in the workflow navigator and
   click ``Add sites…`` below the table. The Site catalogue opens to choose
   sites (see :ref:`choosing-sites`), accepting equilibrium stopping sites and
   transition states (including unrelaxed transition states), with every pinned
   site the page can use already ticked. Click ``Add N sites``: the table lists
   them with ``Status`` = ``ready``. Equilibrium stopping sites default to
   ``Full cell`` mode and transition states default to ``Muon only``.
2. **Configure and run.**

   - Click a row's ``Configure…`` button to edit that row alone, or select rows
     and click ``Configure selected parameters…`` (or right-click ``Configure…``).
     Choose ``Mode`` (``Full cell`` or ``Muon only``; locked to ``Muon only``
     on unrelaxed transition states), check the electronic settings (see
     `Configuration dialog`_), and set ``Farms`` if you want task farming; sites
     with different farm counts keep theirs unless you change it. The settings
     stay editable until the site's job is submitted.
   - Under ``Run jobs``, ``Run selected locally`` and ``Run selected on cluster``
     submit the selected sites. With nothing selected the buttons read
     ``Run all locally`` / ``Run all on cluster`` and submit every ready site.
     Submitting an unrelaxed transition state asks for confirmation first,
     warning that non-zero forces on an unrelaxed host yield an approximate
     rigid-host curvature estimate rather than a confirmed stationary saddle
     point and that CASTEP may refuse the run if residual forces are too large.
     A converged NEB peak asks ``Run muon-only Hessian at NEB peak?`` instead,
     whose ``Run Hessian`` starts it. It gives the force tolerance the band
     converged to, when the saved peak records one, and says to check the result
     for one unstable mode along the reaction coordinate.
     The row's ``Status`` then follows the job through the queue. Any execution
     target will do: the job needs no files from an earlier run.
   - The ``Energy Barriers`` step card's ``Run missing Hessians…`` adds and
     submits rows here for a hop's saddle and endpoints that have none, as one
     Run with this page's own checks and questions. Those rows are
     ``Muon only``, stopping sites included; a site the page lists already, or
     that has a phonon job, is left as it is.

3. **Inspect results.** When the phonon job completes and its ``.phonon`` file
   parses, the site's row fills in with ``ZPE``, ``Δ(E + ZPE)`` (once at least
   two comparable equilibrium sites have current results), the widths, ``w1``
   (``–`` for ``Muon only`` runs), and—for transition states—the ``Hessian``
   saddle verdict (:doc:`/user_guide/quantum_corrections_theory` explains what
   they mean). Check the jobs dashboard for warnings, in particular the
   muon-mass warning (see `Muon mass`_). If CASTEP aborts before writing
   ``.phonon`` because of large residual forces, the failure message surfaces
   CASTEP's error and advises relaxing the structure before re-running.

   .. figure:: ../_generated/screenshots/n2_quantum_corrections_page.webp
      :alt: The Quantum Corrections page with its Phonon jobs table and Run jobs
            bar showing the pinned alpha-N2 site with its phonon job completed:
            ZPE 0.576 eV, widths 0.23, 0.21 and 0.21 Angstrom, and w1 -0.138.

      The pinned site of :doc:`/user_guide/examples/alpha_n2` with its completed
      phonon job.

   Select one completed site and click ``Open analysis`` to inspect its modes
   and atom-pair coupling (see `Phonon analysis window`_). Use ``Energy Barriers``
   in the workflow navigator to compare a site's ZPE with the barriers around it.

**Changing your mind or recovering from a failure.** While a row's phonon job
is running its parameters are locked; ``Configure…`` then opens the row
read-only and says why in one line. A row whose phonon job failed,
stopped or was cancelled stays editable, farm count included, and running it
again, from this page or with the Job Dashboard's ``Resubmit…``, rebuilds its
inputs from the row. The job writes ``CONTINUATION : DEFAULT``, so when its
folder holds a ``.check`` checkpoint MuFinder asks first (see
:ref:`resubmit-continue-or-start-again`):

- **Continue** keeps the job's folders, locally and on the cluster, and
  resumes from the checkpoint with the rebuilt inputs.
- **Start again** cleans the job directory, and the rerun is a fresh phonon
  job. On the job's own cluster its remote folder is deleted once the previous
  run has finished (see :doc:`/getting_started/running_jobs`).

For a continued phonon job MuFinder allows changes only to the maximum
number of SCF cycles, mixing scheme, charge mixing amplitude and mixing
history length. A new value in the CASTEP output does not show that completed
work was repeated. In tests with CASTEP 26.11, each of these four changes
appeared in the output, yet CASTEP recovered the completed matrices and wrote
a ``.phonon`` file identical to the original. These tests do not establish
how a change affects unfinished displacements.

MuFinder requires a fresh run for other changes, including a different farm
count or a removed setting. The question names the settings and makes
``Cancel`` the default. If no job can continue, the choices are ``Start again``
and ``Cancel``. A row on an unrelaxed transition state
takes the cutoff, k-points and functional from the project's defaults, so a
default changed since its run counts as a change too. The job's ``.cell`` and
``.param`` must be readable for the comparison; when they are not, the job
cannot continue either.

With no checkpoint the row runs again from the beginning without a question.
Cancel an active job before running it again. A job staged but never
submitted (its row reads ``ready``) stays editable, because submitting the row
rewrites its input files from the stored configuration. Dismissing a job from the Job Dashboard does not change its row.

**Running a completed row again with other parameters.** A completed row stays
configurable, so it can run again with, say, another displacement or a tighter
tolerance. ``Configure…`` opens with the row's current parameters:

- Accepting the dialog unchanged asks nothing and changes nothing, not even
  the saved project. A changed
  farm count alone is stored without a question. MuFinder keeps the existing
  result and uses the new count on the next run.
- Accepting other parameters first asks ``Change parameters``, naming the site
  (or how many completed sites a selection holds) whose phonon result running
  again replaces. ``Cancel`` is the default and keeps the row as it was.
- Once you confirm, only the row's parameters change. Its status reads
  ``edited``, and it keeps showing its result, ``Δ(E + ZPE)`` and ranking
  included, as does its analysis window, until it runs again. Setting the
  parameters back makes it ``completed`` again.
- Running an ``edited`` row (``Run all`` includes it) starts its job again:
  once the submission dialog is accepted, its result is removed, its folder is
  cleared as for **Start again** above (or a fresh seed directory is allocated
  whenever ``Mode`` or the source geometry changed, so CASTEP never resumes an
  incompatible ``.check`` file), its open analysis window closes, and the new
  run's result appears when it completes. Cancelling the submission dialog
  leaves the result and files as they were. If the new run fails, the row reads
  ``failed`` with no result, like any failed row.
- A completed row whose source geometry has moved on (for example, a transition
  state that was relaxed or nudged after an unrelaxed pre-screen, or a site
  whose relaxation was continued) also reads ``edited`` with an ``(earlier)``
  mark, so it can be re-run directly in a fresh seed directory without changing
  parameters first.
- Running a ``completed`` row whose parameters, mode, and source geometry are
  unchanged runs nothing: when every selected site is such a row, a
  ``Nothing to run`` notice says to change one of its parameters with
  ``Configure…`` first.

A row is ``edited`` when a parameter it stores is written differently from the
inputs its job ran with, or the run had a parameter from ``Add parameter`` that
the row no longer writes. A default that changed since, a keyword an older
version wrote by itself, or a source relaxation whose files are gone, does not
make a row ``edited``. When the ``.cell`` or ``.param`` of a completed job is
missing, the row cannot be compared with its run and ``Configure…`` opens it
read-only.

A project holding the singlepoint jobs that older versions ran before each
phonon job loads them as records; see
:ref:`singlepoint records <quantum-singlepoint-records>`.

The workflow page
-----------------

The figure under `Running the workflow`_ shows the page with one site and its
completed result.

The ``Phonon jobs`` table lists the sites chosen for the page with
``Add sites…``, and every site the page has a job for, so a submitted row never
drops out of the table. The choice is saved with the project. With no site the
table gives way to ``No sites yet. Choose Add sites… to pick relaxed sites.``

Every row on the page can be removed: click its ``✕`` button, click
``Remove selected``, right-click and choose ``Remove``, or press Delete /
Backspace. MuFinder always confirms first, naming how many queued or running
jobs will be cancelled, how many submitted jobs will be deleted, and which stale
sites leave the Site catalogue. For rows with files on disk, MuFinder asks
whether to delete or move their folders before changing anything. Removing a row
whose phonon result is open in an analysis window closes that window at once. A
non-stale site stays in the Site catalogue and can be added again. A stale site
the catalogue kept only for this row and no other page uses, such as one whose
analysis was regrouped without it or an ungrouped site whose relaxation was
started again, leaves with its name and notes, and the question names it (with
its charge state when the same site name appears in both charge states on the
page). A stale site whose analysis still groups it, such as a clustered site
whose representative relaxation was started again while its analysis grouping
still exists, or one another page uses, stays in the Site catalogue (shown
greyed out in ``Add sites…`` once ``Can be used here`` is unticked, until it is
eligible again). A chosen site that goes stale before it runs, because its
relaxation was started again or removed or its analysis regrouped, stays greyed
with the reason as its status and tooltip: it cannot run or be configured (the
run buttons say the row is stale), and it can be removed.

A Run checks that the sites it runs belong to the project's active host; sites
on the page that the Run leaves out are not checked. Sites on one other host
ask to switch the active host to it. A Run over sites on more than one host
starts nothing: a message names the hosts and asks you to run each host's
sites separately. Select one host's rows and choose ``Run selected locally``
or ``Run selected on cluster``.

Every site has one row. A site without a result shows ``–`` in the result columns.
A completed result with no eligible site, for example because the relaxation was
started again or removed, keeps a read-only row after the sites with its
recovered site name and charge state, ``ZPE``, widths and ``w1``. Its
``Parameters`` control is disabled, its tooltip notes that no eligible site
stands behind the result, ``Open analysis`` still opens it, and it can be
removed like any other row. It has no energy to rank, so it takes no part in
``Δ(E + ZPE)``, and ``Run`` never submits it.

``Site``
   The site's name in the Site catalogue: for a clustered site the Wyckoff
   label and rank, such as ``8c · site 1``, otherwise the relaxed site's label.
   Rename it in the Site catalogue.
``Charge``
   The charge state of the source relaxation: ``positive muon`` or
   ``muonium``.
``Mode``
   ``Full cell`` (every ion displaced) or ``Muon only`` (host ions held fixed,
   3 displacements). Equilibrium stopping sites default to ``Full cell``;
   transition states default to ``Muon only``, and unrelaxed transition states
   are locked to ``Muon only``.
``Status``
   ``ready`` before the row has a job, then the phonon job's status. A row of
   an older project whose singlepoint is still in progress shows that job's
   status (see :ref:`singlepoint records <quantum-singlepoint-records>`). A site
   shows its result while this reads ``completed`` or ``edited``.
``ΔE (eV)``
   The site's relaxed total energy relative to the lowest-energy eligible site
   with the same charge state and cell composition. Energies from different
   charge states or supercells are not comparable, so each such group has its
   own zero. In the full list, rows are ordered by charge state, then by
   ``ΔE``.
``ZPE (eV)``
   The total muon zero-point energy, ``½ħω`` summed over the three selected
   muon-dominated Gamma modes.
``Δ(E + ZPE) (eV)``
   The ranking once zero-point energy is counted: the site's relaxed total energy
   plus its muon ZPE, relative to the lowest such sum among the sites with a
   result and no non-positive muon mode, with the same charge state and cell
   composition. Shown once at least two comparable sites have current results; a
   group with fewer than two comparable current results shows ``–``. Until every site in the
   group has a result, its zero can move as more results arrive, and a site with
   ``ΔE`` above 0 can read ``0.000``. A site with ``(earlier)`` or
   ``(unconfirmed)`` beside its ``ZPE`` shows ``–`` here. See
   `Ranking sites with zero-point energy`_.
``Widths (Å)``
   The muon's zero-point width ``sqrt(ħ / (2 m_μ ω))`` along each of those modes,
   lowest frequency first.
``w1``
   The mode-mixing witness ``P - 3``: 0 when the muon's motion is contained in its
   three modes, more negative as it mixes with host modes, down to -3. Shown as
   ``–`` for ``Muon only`` runs because host ions are fixed and entanglement is
   not evaluated.
``Hessian``
   Shown when the table includes at least one transition-state row. Displays the
   honest Gamma-point saddle-point curvature verdict (Morse index, calculation
   scope, stationarity check, and ``(earlier)`` badge if the transition state's
   geometry moved on since the phonon run). See `Transition-state Hessian verdicts`_.
``Farms``
   The configured farm count, ``1`` when task farming is off.
``Parameters``
   ``Configure…`` (or ``Configured…`` once custom parameters are saved) opens
   the configuration dialog for that row alone; disabled on stale rows and
   read-only historical results.
``✕``
   Removes the row and any phonon job it owns after confirmation.

A ``⚠`` beside ``ZPE`` and ``Δ(E + ZPE)`` means the result was stored with a warning,
and the row's tooltip gives it: a selected muon mode with a non-positive frequency
on an equilibrium stopping site (which the total leaves out), or the wrong muon
mass (see `Muon mass`_). For an equilibrium stopping site, do not rank the site by
a flagged ZPE: a non-positive muon mode means the geometry is a saddle, not a
minimum, and its total leaves that mode out. Such a site cannot set its group's
zero: its ``Δ(E + ZPE)`` is read from the zero of the other sites, and can be
negative. If every ranked site in a group has such a mode, the zero is the lowest
of them, and the row's tooltip says so. A wrong muon mass is flagged but keeps its
place in the ranking. On a transition state, a confirmed single imaginary mode
along the reaction coordinate is expected and is reported in the ``Hessian``
column rather than as an equilibrium-minimum warning on ``ZPE``.

Transition-state Hessian verdicts
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For transition-state rows, MuFinder evaluates the Gamma-point Hessian verdict
explicitly from the mode spectrum, phonon scope, relaxation provenance, and
unconstrained muon force ``|F_μ|`` (hover the row for the full diagnostic text):

- ``1 imag (full)`` — confirmed first-order Gamma-point saddle from a ``Full cell``
  run on a relaxed, stationary transition state: one imaginary muon mode and
  all non-acoustic host optical modes positive.
- ``1 imag (muon)`` — one imaginary mode in the 3-DOF ``Muon only`` subspace on
  a relaxed, stationary transition state; host ions were held fixed, so
  full-cell host stability was not probed.
- ``1 imag (unrelaxed estimate)`` — approximate rigid-host curvature estimate
  from an unrelaxed transition-state pre-screen; relax the transition state
  before treating it as a confirmed saddle.
- ``1 imag (NEB peak)`` — one imaginary mode in the ``Muon only`` subspace at
  the climbing image of a converged NEB band. Check that the mode follows the
  reaction coordinate: a converged band alone does not confirm a first-order
  saddle. A result in which a Cartesian component of the muon force exceeds the
  force tolerance the band converged to reads ``1 imag (unrelaxed estimate)``
  instead; 0.05 eV/Å is used when the saved peak records no tolerance.
- ``0 imag ⚠`` — all probed muon modes are positive (local minimum rather than
  a transition state).
- ``2 imag ⚠`` / ``3 imag ⚠`` — higher-order saddle or ridge; nudge along a
  transverse imaginary mode and re-relax.
- ``near-zero mode ⚠`` — at least one probed mode lies within ``|ν| ≤ 5 cm⁻¹``,
  making the curvature sign numerically ambiguous.
- ``non-stationary ⚠`` — unconstrained muon force ``|F_μ|`` exceeds the
  stationarity tolerance, so curvature does not classify a stationary point.
- ``host instability ⚠`` — in ``Full cell`` mode, one or more non-acoustic host
  optical modes are imaginary.
- ``(earlier)`` — appended when the transition state has been relaxed, nudged,
  or modified since the phonon run; re-run the row to validate the current
  geometry.

``ZPE`` reads ``(earlier)`` when the phonon job read an earlier relaxation of the site
than the one it now points at, for example after ``Continue relaxation…``. The sum
would add a new energy to a ZPE from another geometry, so the row shows ``–`` under
``Δ(E + ZPE)`` and takes no part in the ranking until its phonon job runs
again. The Journal's comparison and the project survey follow the same ranking.
MuFinder records the run each phonon job's inputs were written from. A job
without that record is settled by its timestamps only where they prove the answer: a
relaxation that finished before the job was created is the one it read, and one that
finished after its last submission cannot be. Otherwise ``ZPE`` reads
``(unconfirmed)``, and the row is left out in the same way, because nothing shows that
the two numbers belong together.

Energies are shown to three decimals. Hover a column header for its definition,
and a row for what the table has no column for:

- for a chosen site that went stale, why;
- ``Displacements``, ``3 x atom count`` for the relaxed defect cell: an approximate
  count of the finite-displacement calculations the phonon job needs, and
  therefore a guide to choosing ``Farms``;
- the source job, the muon relaxation the row was built from;
- the frequencies of the three muon modes in ascending order. Every Gamma-point
  mode is listed in the analysis window's ``Phonon modes`` tab.

Right-click selected rows to run, cancel, inspect a failure, configure, or
remove them; a row whose job failed, stopped or was cancelled runs again from
the same menu or the ``Run jobs`` buttons. ``Open analysis`` below the table
acts on one selected row with a result.

Ranking sites with zero-point energy
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``Δ(E + ZPE)`` uses the muon's three modes, not every mode of the cell, so it assumes
that the host's own ZPE changes little between sites. In GdRu₂Si₂
(:doc:`/user_guide/examples/gdru2si2`) the host part differs by 3 meV between the
two sites: site 2 is +0.353 eV above site 1 with the muon's modes and +0.350 eV
with all 123. Compare sites computed with the same settings.

Configuration dialog
--------------------

The row configuration dialog follows the shared workflow layout: the common
rows ``Basis precision`` / ``Cutoff energy``, ``SCF energy tolerance``, and
``K-point MP grid`` come first, followed by the Quantum Corrections rows:

.. figure:: ../_generated/screenshots/n2_quantum_configuration_dialog.webp
   :alt: The Quantum Corrections configuration dialog for an alpha-N2 row:
         one farm, the locked PHONON task, the inherited 1200 eV cutoff,
         2 x 2 x 2 k-point grid and PBE functional, and an SCF energy
         tolerance of 1e-10 eV.

   The configuration of the α-N₂ row of :doc:`/user_guide/examples/alpha_n2`,
   inheriting its relaxation's settings, with the SCF tolerance tightened to
   ``1e-10`` eV.

- ``Farms`` — the ``NUM_FARMS`` value, from 1 to 999. A value of 1 disables
  task farming. A project saved with a count above 999 reads it as 999.
- ``Mode`` — ``Full cell`` (every ion displaced) or ``Muon only`` (host ions
  held fixed, 3 displacements). Defaults to ``Full cell`` for equilibrium
  stopping sites and ``Muon only`` for transition states. On unrelaxed
  transition states ``Mode`` is locked to ``Muon only`` with the tooltip
  ``A full-cell phonon calculation requires a relaxed structure.``. When
  ``Muon only`` is selected, manual ``IONIC_CONSTRAINTS``, ``FIX_COM``,
  ``FIX_ALL_IONS``, and ``PHONON_SUM_RULE_METHOD`` overrides are refused because
  MuFinder manages them automatically.

The ``Task`` row is shown locked at ``PHONON``. There is no phonon-method
choice: every row runs finite displacement (see `CASTEP phonon methods`_).
Further CASTEP parameters supported for this workflow (for example
``NONSCF_EIGENVALUE_TOL``) can be added with ``+ Add parameter`` (see
:doc:`/user_guide/parameter_dialog`); ``PHONON_METHOD`` and ``NUM_FARMS`` are
not among them.

**Rows configured by an older version.** A row an older version configured
for ``DFPT`` or ``LINEARRESPONSE`` still loads. Submitting it writes
``PHONON_METHOD : FINITEDISPLACEMENT``, also over a job of the row that an
older version wrote but never ran, and a one-line notice names the row and the
method it was configured with before the submission goes ahead. A row whose
job already has finite displacement in its ``.param`` is not announced again.
A completed job keeps its result, whichever method produced it.

**Defaults.** When the source relaxation's input files are still on disk, each
row inherits that relaxation's ``CUT_OFF_ENERGY``, ``KPOINT_MP_GRID``,
``XC_FUNCTIONAL``, and spin treatment (``SPIN_POLARIZED``), so the phonon
calculation stays comparable with the relaxation that produced the geometry.
The functional and cutoff come from the source ``.param`` and the grid from the
source ``.cell``, so a later change of project default does not affect them.
The spin treatment is taken as CASTEP ran it: the ``.param`` file's
``SPIN_POLARIZED`` (either spelling) when present, otherwise on when the run's
net ``SPIN`` or any per-atom ``SPIN=`` token in its ``.cell`` is non-zero. When
the source ``.param`` cannot be read, a muonium source still defaults to
spin-polarised, matching how its relaxation was written.
``SCF energy tolerance`` defaults to ``1e-9 eV``, tighter than for other
workflows, because phonon forces need a well-converged ground state. An
unrelaxed transition state has no source relaxation, so it inherits the
project's convergence defaults (``CUT_OFF_ENERGY``, ``XC_FUNCTIONAL``, and
``KPOINT_MP_GRID`` rescaled to the supercell) plus spin polarisation for
muonium or magnetic hosts. Values you set in the dialog override the inherited
defaults for that row only.

**When the dialog is editable.**

.. list-table::
   :header-rows: 1

   * - Row state
     - What you can change
   * - ``ready`` (no job, or a job not yet submitted)
     - Everything.
   * - ``failed``, ``stopped`` or ``cancelled``
     - Everything. The next run, from the row or the Job Dashboard, rebuilds
       the job's inputs from the row.
   * - ``completed`` or ``edited``
     - Everything. Changing a completed row's parameters asks first, and
       running it again replaces its result (see `Running the workflow`_).
   * - Anything else, for any selected row
     - Nothing; the dialog opens read-only as ``Inspect quantum corrections
       parameters`` so the stored inputs stay traceable to the submitted job.
       One line says why: cancel an active job to edit it. A completed row
       whose job's input files are missing also opens read-only.

What MuFinder writes
--------------------

Each row's phonon job is written to its own seed directory under
``files/quantum_corrections/<seed>/`` in the project. The seed is
``quantum_<site label>``; for a site relaxed in both charge states, the charge
state the site was not first relaxed in adds its prefix, as in
``quantum_O1_muonium``. If a generated seed (or a fresh ``_phonon`` seed when a
directory already exists) would exceed 128 characters, MuFinder deterministically
compacts it with a short hash of the full name so distinct sites stay unique and
within the CASTEP seed limit:

- ``TASK : PHONON``, ``PHONON_METHOD : FINITEDISPLACEMENT`` and
  ``CONTINUATION : DEFAULT`` (a new run when the directory holds no ``.check``
  file, a continuation of it otherwise);
- ``PHONON_KPOINT_MP_GRID 1 1 1`` (Gamma only, always);
- ``NONSCF_EIGENVALUE_TOL`` = the smaller of ``ELEC_ENERGY_TOL`` and
  ``1e-9 eV``;
- ``NUM_FARMS`` when ``Farms`` is greater than 1;
- ``SPECIES_MASS`` and ``SPECIES_GAMMA`` for ``H:mu``. The mass is the CODATA
  muon mass, 0.1134289257 amu, and the gyromagnetic ratio is the CODATA value, twice the muon magnetic moment over ħ, ≈ 8.516155 × 10⁸ rad s⁻¹ T⁻¹
  (γ\ :sub:`μ` / 2π ≈ 135.53881 MHz T⁻¹), both taken from ``scipy.constants``;
- ``CHARGE`` (``1`` for a positive muon, ``0`` for muonium);
- in ``Muon only`` mode, ``FIX_COM : FALSE`` and a ``%BLOCK IONIC_CONSTRAINTS``
  block in ``.cell`` fixing every host ion while leaving ``H:mu`` free, plus
  ``PHONON_SUM_RULE_METHOD : NONE`` in ``.param`` so CASTEP does not project
  out translational modes from the constrained 3-DOF muon dynamical matrix.

A spin-polarised job uses the source structure's per-atom ``SPIN=`` values
as initial conditions. For a muonium source the job defaults to
``SPIN_POLARIZED : TRUE`` and sets the initial spin on ``H:mu`` to +1.
This seed does not determine the final electronic state.

Source eligibility
------------------

A relaxed site can be added only when all of these hold (a pinned site can be
added when the relaxation that represents its cluster passes the same checks,
in the pin's charge state):

- the relaxation is the one the site records, or a relaxation of the site in
  the other charge state from its row in ``Muon Sites > Relaxations``, so a
  site relaxed as both a positive muon and muonium is listed once per charge
  state;
- that run, and the job that produced it, completed successfully;
- the job is a muon relaxation from ``Muon Sites > Relaxations``, or a
  relaxation brought in through :doc:`/user_guide/relaxation_import`;
- the run produced a parsed relaxed structure;
- the relaxed structure contains an ``H:mu`` atom.

Unrelaxed transition-state sites are also eligible in ``Muon only`` mode for
fast curvature pre-screening; their geometry is bound by a structure
fingerprint so relaxing or nudging the site marks any pre-screen result as
``(earlier)`` and allocates a fresh seed directory on the next run. A converged
NEB peak is eligible in the same way and stays one while its geometry is the
saved peak's (see :doc:`/user_guide/energy_barriers`). UEP
candidates, generated stopping sites, failed relaxations, pristine relaxations,
and manual equilibrium sites without a structural relaxation remain excluded
because their ionic coordinates have not been relaxed for a phonon calculation.

CASTEP phonon methods
---------------------

MuFinder uses finite displacement (``PHONON_METHOD : FINITEDISPLACEMENT``)
at Gamma only (``PHONON_KPOINT_MP_GRID 1 1 1``) for every Quantum Corrections
phonon job.

.. _quantum-corrections-muon-mass:

Muon mass
---------

The phonon job writes the muon ``SPECIES_MASS`` and ``SPECIES_GAMMA`` blocks
into its own ``.cell`` file, and a fresh CASTEP run reads them from there.
Without them CASTEP would give ``H:mu`` the default hydrogen mass, roughly 8.9
times the muon mass; because a harmonic frequency scales as the inverse square
root of the mass, the frequencies and the muon ZPE would come out about a
factor of three too low.

A run can still end up with another mass: when the row's settings override
``SPECIES_MASS``, or when it continued from a checkpoint written without the
muon mass. CASTEP records the mass it actually used in the ``.phonon``
header, so MuFinder compares it against the muon mass on every parsed phonon
run. A mass within 1 % of the muon mass is accepted: rounded values such as
0.1138 amu, common in runs prepared by hand, shift the frequencies by less than
0.2 %. A larger mismatch is raised as a job warning, stored with the result,
and shown as a banner in the analysis window. It cannot be repaired after the fact:
run the row again from the beginning. When the row's settings override
``SPECIES_MASS``, correct the muon's mass in its ``Configure…``. A completed row
runs again only once its parameters differ from its run, so when the mass came
from a continuation, change another parameter as well. Running the row again
then replaces the result (see `Running the workflow`_).

Task farming and execution targets
----------------------------------

When ``Farms`` is greater than one, MuFinder writes ``NUM_FARMS`` into the
phonon ``.param`` file. Use ``Displacements`` in the row's tooltip as a guide
to how much work the farms can share. Request at least one MPI rank per
farm and preferably a multiple of the farm count.

For a farmed run MuFinder prefers ``<seed>_farm001.castep`` for the log and
reads the shared ``<seed>.phonon`` result. A local CASTEP 26.11 Si/H calculation
with two farms on three ranks reported one process per farm. Farm 001 handled the
X and Z displacements and farm 002 handled Y. The run produced one shared
``.phonon`` file and one shared ``.check`` file. See also CASTEP's
`phonon farming guide <https://castep-docs.github.io/castep-docs/documentation/Phonons/Castep_Phonons/Running-Large-Calculations/>`_.

A phonon job is a self-contained CASTEP run, so it can be submitted locally or
to any configured cluster, from the Quantum Corrections page or the Job
Dashboard. A job run again in a directory that still holds its ``.check``
file can continue from that checkpoint; see `Running the workflow`_ for the
question MuFinder asks first.

Outputs and interpretation
--------------------------

Each completed phonon job saves a result with:

- the source relaxed site and the relaxation job it came from;
- the path of the CASTEP ``.phonon`` file and whether it is Gamma-only;
- every Gamma-point eigenvalue in ``cm-1``;
- the three selected modes: index, frequency, muon participation, ZPE, and the
  muon's zero-point width along the mode, ``Δx = sqrt(ħ / (2 m_μ ω))`` in Å
  with ``ω = 2π c ν``;
- the total muon ZPE of those modes in eV;
- the ``w1`` witness;
- warnings, when the muon mass is wrong or a selected mode has a non-positive
  frequency.

The quantities are defined as follows (``e`` is the normalised phonon
eigenvector written in the ``.phonon`` file):

- **Muon participation** of mode *n*: ``|e_mu,n|^2``, the squared norm of the
  muon's three eigenvector components.
- **Selected modes**: the three Gamma modes with the largest muon participation,
  listed in order of frequency.
- **Muon ZPE**: ``sum (1/2) h c nu_n`` over the selected modes, with ``nu_n``
  in ``cm-1``. A selected mode with a non-positive frequency contributes zero
  and raises a warning: an imaginary muon mode means the relaxed geometry is not
  a true minimum, and the ZPE should not be trusted.
- **w1**: ``P - 3``, where ``P`` is the summed participation of the three
  selected modes, following M. Gomilšek et al., *Commun. Phys.* **6**, 142
  (2023), doi:10.1038/s42005-023-01260-7. It is ``0`` when the muon's motion is
  fully contained in the three modes, and becomes more negative as muon motion
  mixes with host modes, down to ``-3``. A stored result that does not record
  the witness definition (``w1_definition``) is shown with ``w1`` recomputed
  from its stored mode participations.
- **Zero-point width** of a selected mode: ``Δx = sqrt(ħ / (2 m_μ ω))``, the
  root-mean-square ground-state displacement of a harmonic oscillator with the
  muon mass at that mode's frequency. A mode with a muon ZPE of 0.17 eV
  (about 2742 ``cm-1``) has a width of about 0.23 Å; a non-positive frequency
  has width zero.

The ZPE is a harmonic, Gamma-point estimate for a local defect, not a full
anharmonic many-body treatment; compare it between sites computed with the
same settings rather than reading it as an absolute value.

Each completed phonon job adds a ``Zero-point energy calculated`` entry to the
:doc:`/user_guide/journal`.

.. _quantum-corrections-analysis-window:

Phonon analysis window
----------------------

``Open analysis`` opens a window for the selected site's completed phonon job,
titled with the site and charge state, such as ``8g · site 1, positive muon``. It
reparses the stored ``.phonon`` file, so the analysis is tied to the archived
CASTEP output rather than to table state. If CASTEP used the wrong muon mass, a
warning banner appears above the tabs. The window has two tabs, ``Phonon modes``
and ``Muon coupling``; it opens on ``Phonon modes`` and computes ``Muon coupling``
the first time it is shown. Each muon mode's width ``Δx`` is in the page's
``Widths (Å)`` column.

A project keeps its analyses when it moves to another folder, computer or
operating system. If the ``.phonon`` file is missing, or several files could be
the one, MuFinder says so and offers ``Locate file…``. The file you pick is
recorded with the result, unless its Gamma-point frequencies differ from the
result's: it then belongs to another run and is refused. A file picked outside
the project stays where it is and does not move with the project.

.. figure:: ../_generated/screenshots/n2_phonon_modes.webp
   :alt: The Phonon Modes tab of the phonon analysis window for the alpha-N2
         site, scrolled to the highest modes: the N2 stretches up to
         2428.7 cm⁻¹, and the three muon modes at 2749.6, 3246.4 and
         3301.1 cm⁻¹ with their participation highlighted, beside the
         supercell with the muon's mode vector.

   The ``Phonon modes`` tab for the α-N₂ site of :doc:`/user_guide/examples/alpha_n2`,
   with the longitudinal muon mode selected.

``Phonon modes``
   Opens with one line, ``Muon ZPE along the principal axes of its well``: the
   muon's zero-point energy along each of the three principal axes of its well, in
   meV, lowest first, each with its axis in the host crystal's axes as Energy
   Barriers names hop directions (``249 meV along [1 -1 0]``). They are the values
   with every other atom held fixed, which the tooltip says; the theory is in
   :ref:`quantum-corrections-principal-zpe`. The axes are those of the site's
   relaxed cell, and an axis has no sense, so ``[1 -1 0]`` is also ``[-1 1 0]``.
   When the phonon run's muon cannot be matched to the relaxed cell's, or the
   project has no host, the axes are the phonon run's own, named in its cell's axes,
   and the tooltip says so. A run whose muon rows of the eigenvectors are not
   complete gives ``–`` and why; its tabs still open.
   Two equal values read as one, ``twice, in the plane normal to`` the third axis.
   An axis along which the muon's curvature is not positive reads ``–`` with
   ``(curvature not positive)``. When the row's ``ZPE`` reads ``(earlier)`` or
   ``(unconfirmed)``, the line carries the same mark and its tooltip says why.
   MuFinder reports these numbers and compares them with nothing.

   Below it the tab lists every Gamma-point mode with its frequency, muon
   participation, and the muon's displacement direction (the participation of the three selected
   muon-dominated modes is highlighted, and negative/imaginary frequencies are
   flagged in warning colour), next to a 3D structure viewer (see
   :doc:`/user_guide/structure_viewer`). Selecting a mode updates the viewer.
   When an imaginary mode (``ν < 0 cm⁻¹``) is selected, an ``Imaginary mode``
   banner reports its imaginary frequency (``<freq>i cm⁻¹``) and the viewer
   animates smoothly along its normalised real curvature eigenvector, so you can
   inspect reaction-coordinate or transverse off-ridge displacements directly.
   ``Amplitude (Å)`` (default ``1.00``) sets the largest displayed atomic
   displacement. ``Play animation`` oscillates the structure about equilibrium
   with the period set by ``Cycle time (s)``; ``Reset`` returns to the
   equilibrium phase; ``Show vectors`` (off by default) overlays the
   full-amplitude mode vectors as fixed reference arrows.

``Muon coupling``
   For ``Muon only`` runs, host lattice ions were held fixed during the partial
   Hessian, so host displacements are zero and muon–host entanglement is not
   evaluated; the tab displays an informative frozen-host notice instead of
   coupling tables. Run Quantum Corrections in ``Full cell`` mode on a relaxed
   structure to compute host-lattice coupling and entanglement witnesses.

   For ``Full cell`` runs, lists the atoms nearest the muon, closest first: each atom's one-based CASTEP
   index, species, distance from the muon in Å (to the nearest periodic image)
   and ``|c|``. Atoms within 0.001 Å of each other in distance go in index order.
   ``Atoms shown`` (default 12) sets how many are listed, up to every atom in the
   cell. The list is ordered by distance at first, and a farther atom can have a
   larger ``|c|`` than a nearer one, including an atom beyond the end of the list.

   Clicking a column header sorts the list by that column, and clicking it again
   reverses the order; an arrow in the header marks the sorted column. Numbers
   sort by value and species alphabetically. ``|c|`` sorts largest first on its
   first click, the other columns smallest first. Sorting only reorders the
   listed atoms: ``Atoms shown`` still picks the nearest ones, and the sort stays
   while the count changes, for as long as the window is open. Numbers sort by
   their full value, so two rows that show the same rounded ``|c|`` can still
   differ in a later digit and keep that order. Atoms with exactly equal values,
   or in the same 0.001 Å distance shell, stay in index order either way. The
   selected atom stays selected; if it leaves the list, the first row is
   selected.

   ``|c| = -w2`` is the size of the pairwise witness
   ``w2 = -|Tr C_ab| / sqrt(Tr C_aa Tr C_bb)``. It lies between ``0`` and ``1``;
   values closer to ``1`` mean the two atoms' zero-point motions are more strongly
   correlated. It complements the result table's ``w1``. ``w2`` is the harmonic
   (phonon-covariance) estimate of the positional entanglement witness
   ``w2 = -|c|`` of Gomilšek *et al.*, where ``c`` is the Pearson correlation of
   the muon and nuclear displacements.

   Selecting a row shows that atom's zero-point displacement covariance tensor
   ``C_ab`` (Å²) and normalised correlation tensor ``rho_ab`` with the muon, to
   three significant figures, built from the stable Gamma-point modes at zero
   temperature (modes with imaginary frequencies are left out). The nearest atom
   is selected first. ``Other pair…`` opens a window that shows ``|c|`` and the
   two tensors for any two atoms, picked as ``Atom A`` and ``Atom B``.

   .. figure:: ../_generated/screenshots/n2_muon_coupling.webp
      :alt: The Muon Coupling tab listing the twelve nitrogens nearest the muon,
            from atom 57 at 1.268 Å with |c| 0.310 and atom 1 at 1.288 Å with |c|
            0.298, with the covariance tensor in square angstrom and the
            correlation tensor of atom 57.

      The nearest atoms of the α-N₂ site's muon, with the nearest selected.

The ``?`` button in the ``Muon coupling`` tab shows the equations used.

Scope and limitations
---------------------

- Phonons are computed at Gamma only, in the harmonic approximation.
- The widths are those of the harmonic muon modes, the harmonic weakly-bound
  limit only for modes the muon alone moves in. MuFinder does not generate or
  import DFT line scans, so the anharmonic single-particle approximations of
  Gomilšek *et al.* are not available (see
  :doc:`/user_guide/quantum_corrections_theory`).
- Path-integral molecular dynamics (PIMD) is out of scope for MuFinder.

References
----------

- CASTEP documentation, *Running phonon calculations*:
  https://castep-docs.github.io/castep-docs/documentation/Phonons/Castep_Phonons/Running-phonon-calculations/
- M. Gomilšek, F. L. Pratt, S. P. Cottrell, S. J. Clark, and T. Lancaster,
  *Many-body quantum muon effects and quadrupolar coupling in solids*,
  Commun. Phys. **6**, 142 (2023), DOI: ``10.1038/s42005-023-01260-7``.
- T. U. Ito, W. Higemoto, and K. Shimomura, Phys. Rev. B **108**, 224301 (2023),
  DOI: ``10.1103/PhysRevB.108.224301``.

For developers
--------------

The check behind `Source eligibility`_ is
:func:`mufinder.workflow.quantum.quantum_source_eligibility`, and the mass check
is :func:`~mufinder.science.quantum_phonons.muon_mass_warning`. Package layers
and the shared workflow infrastructure are described in :doc:`/architecture`.
