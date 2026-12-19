UEP Workflow
============

The ``UEP`` stage finds candidate muon stopping sites cheaply, from a single
CASTEP calculation on the host crystal. You run one CASTEP single-point source
job that writes the host charge density; MuFinder then evaluates the
electrostatic potential that the host would exert on a positive muon, relaxes
many random starting positions on that potential, and groups the resulting
minima into distinct sites. One representative of each site can be committed as a starting
position for full CASTEP relaxations on the ``Muon Sites -> Generation`` page.
The physical picture, the equations and the papers behind the method are in
`Method`_ at the end of this page.

Before you start
----------------

The UEP stage needs:

- **A host structure.** Load one first. Source jobs run on the active host by
  default; when completed, converged pristine relaxations exist for it, an
  inline ``Structure`` selector appears on the UEP page to switch among them.
- **A supercell, if you want one.** Each source job runs on ``Unit cell`` or on
  a supercell saved in the :doc:`/user_guide/supercells`.
- **A neutral host.** The method is for a positively charged muon in an
  unperturbed, neutral crystal; a charged ``.castep`` cell, or a density that
  does not integrate to a neutral cell, is rejected. See `When the method is
  trustworthy`_ before relying on the results.
- **A working CASTEP setup.** Configure a local CASTEP executable or a cluster
  under ``Setup``, and load a keyword catalogue (:doc:`/castep_keyword_catalog`).
  Submission and monitoring are described in :doc:`/getting_started/running_jobs`.

Converged settings are optional but recommended: new rows use the project
default cutoff, k-point grid and XC functional adopted in
:doc:`/user_guide/convergence_testing`.

Files the analysis needs
~~~~~~~~~~~~~~~~~~~~~~~~

A completed UEP source job must provide:

- ``.den_fmt`` for the formatted electron density;
- ``.castep`` for the final host structure and pseudopotential report.

Optional support files:

- ``.cell`` may be used as a fallback source of ``SPECIES_POT`` metadata;
- referenced pseudopotential files may also be consulted when the CASTEP output
  does not contain a usable pseudopotential report.

Because the formatted density is mandatory, MuFinder locks
``write_formatted_density = TRUE`` in the UEP source-job parameter dialog. The
source files are validated when the analysis window opens.

Running the workflow
--------------------

Open ``UEP`` in the project navigator, then:

1. **Pick the source structure (when more than one is available).** Source jobs
   run on the active host by default. When completed, converged pristine
   relaxations exist alongside the active host, a ``Structure`` selector
   appears beside ``Add job`` so you can choose which structure to run on. The
   choice is saved with the project, and the selector updates live when the
   active host changes or a pristine relaxation finishes or is removed. If the
   chosen structure is gone, or is a relaxation of a host that is no longer the
   active host, the page uses the active host.
   Switching ``Structure`` shows each row's status, total energy and
   ``Open analysis`` button for the jobs run on that structure, or ``ready``
   when no UEP source job has been configured on it yet. A queued, running or
   completed row shows the supercell and parameters its job ran with without
   overwriting the shared draft used on other structures; running the same row
   on another structure creates a separate job in its own output folder, and
   ``Open analysis`` refuses an output folder shared with another structure's
   job.
2. **Add a source job.** Click ``Add job`` to add a row to ``UEP Source
   Jobs``. Choose its ``Supercell`` (``Unit cell`` or a saved supercell;
   ``Manage supercells…`` in the drop-down opens the
   :doc:`/user_guide/supercells`).
3. **Check the parameters.** Click ``Configure…`` in the row's ``Parameters``
   column to adjust the CASTEP settings, or select several rows and click
   ``Configure selected parameters…``. The shared parameter dialog (see
   :doc:`/user_guide/parameter_dialog`) lists
   ``Basis precision`` / ``Cutoff energy``, ``SCF energy tolerance`` and
   ``K-point MP grid`` first. A row writes the project default cutoff, or
   ``BASIS_PRECISION : FINE`` while the project has none, and
   ``ELEC_ENERGY_TOL : 1e-06 eV``, unless you choose otherwise in its dialog.
   Once a row's dialog has been accepted, the cutoff it showed, or a Basis
   precision picked over the project cutoff, stays with the row when the
   project default cutoff changes; a row left at ``FINE`` takes a project
   cutoff adopted later. ``Generate symmetry`` is on by default;
   unchecking it leaves ``SYMMETRY_GENERATE`` out of that row's ``.cell`` file.
4. **Run the job.** In the ``Run jobs`` box at the bottom of the page, set the
   ``Job name prefix`` if you like and click ``Run all locally`` or ``Run all on
   cluster`` (the ``Run selected …`` variants appear when rows are selected) and track the
   job through the ``Job Dashboard``.
5. **Open the analysis window.** When the row is ``completed``, click ``Open
   analysis`` in its ``Analysis`` column. The window ``UEP analysis - <job
   label>`` opens with two tabs (see `The analysis window`_).
6. **Run a batch search.** On the ``Batch search`` tab, set the number of starts
   and the two distances and click ``Run batch search``. MuFinder generates random
   starting positions, relaxes each on the potential, computes the harmonic
   zero-point energy of every minimum and groups the minima. The table lists the
   sites as soon as the search ends (see `How sites are grouped`_).
7. **Commit sites for relaxation.** Open ``Muon Sites -> Generation``, choose
   the ``UEP sites`` method and generate sites from the UEP sites
   (see `Using UEP sites for relaxation starts`_).

The UEP page
------------

.. figure:: ../_generated/screenshots/uep_page.webp
   :alt: The UEP page with one completed source job on the CoF2 host and its
         Open analysis button.

   A completed UEP source job on CoF₂, from a model density rather than a
   CASTEP one (see :doc:`/user_guide/examples/cof2`).

The page has a ``UEP source jobs`` group, with the ``Run jobs`` box (the
``Job name prefix`` and the run buttons) under it at the bottom of the page, as
on the relaxation pages. Before any job is added, an empty-state
hint prompts you to add a job; once rows exist, the table shows these columns:
``Label``, ``Supercell``, ``Status``, ``Total energy (eV)``, ``Parameters``,
``Analysis`` (with ``Open analysis``) and an unlabelled column with an ``x``
button that removes the row. When completed, converged pristine relaxations
exist alongside the active host, an inline ``Structure`` selector appears
beside ``Add job``; otherwise it stays hidden and source jobs run on the
active host. A label another row already has, or an existing job on any
source structure still holds — including labels that normalise to the same
CASTEP seed name — is refused when typed, and ``Add job`` skips it, as on
Pristine Relaxation. The combined CASTEP job name (``Job name prefix`` plus row
label) is limited to 128 characters; an overlong label is refused when typed
and an overlong prefix warns inline and blocks submission until shortened.
Renaming a row moves its jobs on every source
structure with it, so the row keeps them and the old label is free. The analysis window computes the potential grid when it needs
it; the project does not store one.

Removing rows
~~~~~~~~~~~~~

Remove a row with its ``x`` button, the row menu's ``Remove``, ``Remove
selected`` or the ``Delete`` key (``Backspace`` on macOS). Removing a row
removes its source job from the project, as on Pristine Relaxation (see
:ref:`relaxation-row-removal`). The confirmation says when a job is still queued
or running and will be cancelled. When the job's folder holds files, the removal
asks what to do with them: ``Delete files`` deletes them, ``Move files`` moves
them into a ``removed_from_workflow`` folder, and ``Cancel`` (the default, which
Enter and Escape choose) keeps the row and its job. Every question is answered
before anything changes, and ``Cancel`` at any question leaves every row, job
and file as it was, running jobs still running. A folder that cannot be deleted
or moved keeps its row, with a warning that says why. The page's rows are one
list for every source structure, so a row is removed with the jobs it ran on
each of them: the removal confirmation counts every queued, running or
submitted job across all source structures even when the row shows ``ready`` on
the structure currently selected, and each job's folder is asked about in turn.

The job's batch search goes with it: ``Muon Sites -> Generation`` and
``Magnetic Fields`` no longer offer its UEP sites, and its analysis window
closes if it is open. Sites already generated from the search stay, a
``Magnetic Fields`` form that saved one of its sites keeps its stored host-cell
position, and the search's ``UEP minima found`` entry in the
:doc:`/user_guide/journal`, which records what was found, stays as well. The status
bar counts the rows removed and the folders deleted or moved, and when
the saved project held the rows MuFinder saves it again straight away.

The analysis window
-------------------

Completed UEP source jobs open ``UEP analysis - <job label>`` with two tabs,
``Batch search`` and ``Potential``, under one ``Gaussian width factor`` that both use.

.. figure:: ../_generated/screenshots/uep_batch_search.webp
   :alt: The Batch Search tab of the UEP analysis window after twelve random
         starts, with the search controls, the search log and the minima grouped
         into one site with its energies.

   A finished batch search in the CoF₂ model density of
   :doc:`/user_guide/examples/cof2`.

The ``Gaussian width factor`` above the tabs sets the width of the ionic Gaussians,
the pseudopotential core radius divided by this factor (default 5). It takes values
from 3 to 10 and applies on ``Enter``. Changing it discards a search's results, after a
confirmation whose default is ``Cancel`` if the search listed sites. A warning shows
beside it when the density grid cannot resolve the Gaussians, when σ·G\ :sub:`max` falls
below 2 for the narrowest one (G\ :sub:`max` is the radius of the sphere inscribed in the
grid's G box), since the potential then rings around the ions. A job saved with a factor
outside the range keeps it, and says so, until you change it, so its stored results stay
as they are. Below 3 the Gaussians are so wide that the potential's minimum can lie far
below any relaxed site, which the warning also says.

The same line warns about the source first. When the ``.castep`` output reports no charge
(it has no ``net charge of system`` line), the line says so and the host is treated as
neutral; the density must still integrate to the ionic charge. An ordinary CASTEP output
reports its charge, so no source warning shows. A charged cell, a density that does not integrate to
a neutral cell, or a species without pseudopotential data stops the window opening, with
a message that says why. The ``Potential`` tab's status line and the window's message
boxes never replace these warnings.

The window offers:

- random-start batch searches on the ``Batch search`` tab. The controls are
  ``Random starts`` (default 12), ``Min muon-muon distance (Å)`` (default 0.8) and
  ``Min muon-atom distance (Å)`` (default 1.0). ``Advanced`` shows ``Max attempts``
  (default 5000), ``Force tolerance (eV/Å)`` (default 1e-5), the gradient norm at
  which a start counts as converged, and ``Optimiser max steps`` (default 300).
  ``Advanced`` is open when a saved window holds other values for these, and a
  saved window keeps its values. ``Run batch search`` relaxes the starts, with one progress bar, and fills the
  table when they finish. Over sites already listed it asks first, and ``Cancel``, the
  default, keeps them. The ``Search log`` gives the starts requested and generated,
  the settings the search ran with, including the ``Gaussian width factor``, how many
  starts ended on minima and on other stationary points, how many failed to converge,
  and the sites found;
- a table on the ``Batch search`` tab of the groups of the latest search, one
  ``Site`` row per site with its ``Start`` rows, its members, under it, and one ``Grouping
  tolerance (Å)`` under the table that regroups them as you type;
- ``Export CIF…`` beside ``Grouping tolerance (Å)``, available while the table lists a
  site. It saves the structure the table's positions are in, the source job's input
  structure even when the job ran on a supercell of it, with one ``Mu`` per ``Site``
  row (``Mu<n>`` for ``Site <n>``) at the position that row shows, in fractional
  coordinates of that cell. Comment lines at the top, in plain ASCII, name the source
  job, the number of starts and the grouping, and the ``_mufinder_relative_energy_eV`` column gives each site's
  classical energy above ``Mu1``. The file is written, and a site on or very near a
  host atom is reported, as in the Muon Sites CIF export (see
  :doc:`/user_guide/structural_relaxation_analysis`, ``Exporting to CIF``);
- exposure of the groups to the ``Muon Sites ->
  Generation`` page, where selected UEP rows can be committed as candidate
  muon-site inputs for structural relaxation.

The Potential tab
~~~~~~~~~~~~~~~~~

.. figure:: ../_generated/screenshots/uep_potential.webp
   :alt: The Potential tab of the UEP analysis window: the CoF₂ model structure with an
         isosurface and a slice plane in one viewer, and the controls beside it.

   The potential of the CoF₂ model density, with one isosurface and one slice plane.

The tab has one viewer, which draws the isosurfaces and the slice planes together, and is
built the first time the tab is shown. The potential is an inverse FFT of the field the
window already holds, so MuFinder computes it on a worker when the tab is first shown and
when the ``Gaussian width factor`` changes (rebuilding the field on a worker first), and no
button asks for it. Closing the window, by its close button or by Escape, asks running
workers to stop and waits briefly for them to finish before closing.

Every level on the tab reads in eV above the lowest point of the grid. The potential's own
zero is its cell average, because the G = 0 term is dropped, so only differences between
its values mean anything. The energies in the ``Batch search`` table and the exported file
stay on that scale. The tab's controls, in order, are:

- ``Isosurface level``: a slider from 0 to the 95th percentile of the grid, which leaves out
  the spikes at the nuclei, with the level's value and colour and ``+`` and ``−`` to add and
  remove surfaces. A higher level can be typed, up to the grid's maximum. A drag draws a
  coarse surface from every few points of the grid, and the surface from the whole grid
  follows once it stops. At a level no surface crosses, such as 0, even where the potential
  is flat at its lowest, the tab draws none and says so. Unchecking a surface in the legend
  hides it without removing it (dimming its numbered tab); editing a hidden surface's level
  or colour shows it again;
- ``Slice planes``: the list of planes. ``Add plane…`` defines one from one selected atom
  plus a normal, three selected atoms, or a best-fit plane through four or more selected
  atoms, using ``Shift``-click in the viewer (see :doc:`/user_guide/structure_viewer`).
  ``Edit…`` or a double-click opens the selected plane, which can also be removed there.
  Unchecking a plane in the list hides it (and stops ``Hide atoms in front of planes`` from
  clipping against it) without removing it; accepting ``Edit…`` on a hidden plane shows it
  again;
- ``Slice saturation``: the colour window of every plane, from 0 to the same 95th percentile
  on the slider and up to the grid's maximum when typed, with a colorbar whose ``≤`` and
  ``≥`` mark limits that clip the potential on a plane;
- ``Export XSF…``: writes the whole grid, on the potential's own scale;
- ``Hide atoms in front of planes``;
- ``Add / remove muon``: muon markers from the batch-search groups or from custom fractional
  coordinates, with a surface at a muon's total energy if asked for.

``−``, ``Remove`` and ``Remove selected muons`` ask first, with ``Cancel`` as the default.
``Delete`` and ``Backspace`` do the same in the list of planes and in the table of muons.

How sites are grouped
~~~~~~~~~~~~~~~~~~~~~

Repeated random starts estimate which minima have the largest attraction basins.
The starts of one site end on different symmetry images of it, so MuFinder groups
the results as soon as the search ends:

- **Only converged minima are grouped.** A failed optimisation or a result on a
  saddle point, maximum or flat point is left out, and the ``Search log`` counts
  them.
- **Symmetry.** The distance between two minima is the shortest minimum-image
  Cartesian distance from one to any member of the other's symmetry orbit under
  the host's space group. If the host's symmetry cannot be detected, the
  ``Search log`` says so and the distance is the plain minimum-image distance.
- **Distance.** Two minima are linked when that distance is under ``Grouping
  tolerance (Å)``, 0.25 Å by default, well under the 0.8 Å minimum muon-muon
  distance of the starts. Links chain, so a group is a connected set of minima
  (single linkage).
- **Energy.** A link also needs the two classical energies to differ by less
  than 1 meV, so nearby but distinct minima stay apart.

Each group is one ``Site`` row, with one ``Start`` row per start that reached it.
Its ``Size`` is its number of members. Its coordinates, ``Classical energy``,
``ZPE`` and ``Total energy`` are those of its representative, the member with the
lowest classical energy, at the image of its orbit with the smallest fractional
coordinates, compared ``fX``, then ``fY``, then ``fZ``. Rows are ordered from the
lowest classical energy. The members stay available under each row and in the
viewer.

Every row's ``fX``, ``fY`` and ``fZ`` are in the cell of the structure the source job
was configured on, the coordinates ``Muon Sites -> Generation`` receives, so in a job
on a supercell they are in the input structure's cell and not the supercell's. The
viewer still draws each muon where it sits in the job's cell, and a custom muon you
type in ``Add / remove muons`` is in the job's cell, as that dialog says.

Grouping, ordering and the choice of representative all use the classical energy,
so the zero-point energy changes none of them, and a lower ``Total energy`` further
down the table is a real difference between the sites. ``Generation`` takes the
representative's ``ZPE`` and ``Total energy``. In ``Add / remove muons`` a ``Site`` row
is a heading with no values, and each ``Start`` row and the muon made from it carry
that start's own. A search saved
without zero-point energies shows those two columns blank, and the ``Search log``
says to run it again.

The tolerance is a length and the energy limit is an energy, so a group does not
depend on which other sites the batch found, and there is no normalisation or
target number of clusters to choose. UEP minima are exact stationary points of one
smooth potential, which is why an absolute tolerance fits them. Sites relaxed with
DFT carry real scatter; :doc:`/user_guide/structural_relaxation_analysis` keeps
hierarchical and k-means clustering for those.

Larger groups usually indicate minima with larger attraction basins and are often
the most physically relevant first-pass candidates.

A search that finds minima adds a ``UEP minima found`` entry to the
:doc:`/user_guide/journal` when it is grouped. A tolerance that changes the groups
adds another once the edit settles; one that gives the same groups adds nothing. A
search that finds none adds no entry: the table stays empty, the progress bar reads
``No minima found`` and the ``Search log`` counts what was left out.

A tolerance outside 0.001 to 10 Å is set to the nearest limit when you leave the
field, and a blank field goes back to the tolerance in use. Other number fields keep
what you typed for their form to refuse.

The ``UEP sites`` source of the Magnetic Fields page takes each site's
lowest-energy start as the optimiser found it, not the image in the asymmetric unit:
in a magnetic host, symmetry images need not have the same field.

A project saved with an earlier clustering of a search is regrouped this way from
its stored results when it opens.


Using UEP sites for relaxation starts
-------------------------------------

The analysis window does not write muon sites directly. After running a batch
search, open ``Muon Sites -> Generation``
and choose the ``UEP sites`` method. That table lists one
representative per group from the stored UEP search, including source job,
site number and size, stationary classification, classical energy ``E (eV)``, and
fractional coordinates.

A row's position is the position of the group's representative in the asymmetric
unit, as the ``Batch search`` table shows it (see `How sites are grouped`_). It is
not a mean position of the group. Individual non-representative members remain
in the stored UEP search but are intentionally hidden from this version
of the generation table to keep the relaxation-start list compact.

Selecting rows in the generation tab previews the corresponding muon positions
over the host structure. Clicking ``Generate sites`` then records the selected
UEP rows as normal generated muon sites for the full structural-relaxation
workflow, labelled ``UEP site <n>``. MuFinder keeps the source job, site number,
representative member
index, grouping settings, energies, and classification with each created site,
and protects against adding the same UEP site twice.

Before staging the generated sites for CASTEP relaxation, you can use
``Cluster positions…`` in the ``Generation`` tab to rewrite selected
generated rows to the symmetry-equivalent representatives closest to a chosen
fractional anchor. This is useful when several generated starts correspond to
the same physical UEP site but sit in different symmetry-equivalent parts of
the unit cell. Choosing a common representative avoids launching relaxations
from different realizations of the same symmetry-equivalent site merely because
the initial coordinates used different members of the symmetry orbit. See
:doc:`/user_guide/site_generation` for the whole generation page.

Saving
------

Search results are saved with the project when the search finishes; the
window's layout and view are saved with ``Save project``.

When the method is trustworthy
------------------------------

The UEP stage is intended for a positively charged muon, not for muonium.
It is most reliable when the implanted muon does not strongly reconstruct the
host lattice or form a strongly directional bond. In practice that means the
approximation is usually more trustworthy for metallic or weakly perturbative
systems than for insulating hosts with strong local bonding.

MuFinder validates and documents the following conditions:

- the host cell must be neutral (a charged ``.castep`` cell, or a density that
  does not integrate to a neutral cell, is rejected). The cell's charge is the
  ``net charge of system`` line of the parameters CASTEP echoes at the top of
  the ``.castep``; when the file holds several appended runs, the last run's
  line is used, since that run wrote the density beside it. An output that
  reports no charge is assumed to be a neutral host, and the density check
  still applies. The density check compares the density's cell average with
  the sum of the pseudopotential ionic charges and accepts a difference of up
  to 10\ :sup:`-4` of that sum, the relative tolerance of the method's
  reference implementation: 8 × 10\ :sup:`-4` e for an 8-electron cell,
  0.01 e for a 100-electron cell. The density is then scaled to the ionic
  charge exactly;
- the workflow requires CASTEP-style plane-wave density input;
- the workflow currently expects ultrasoft-pseudopotential-style ionic metadata;
- if ionic metadata cannot be recovered from the ``.castep`` output, MuFinder
  falls back to ``SPECIES_POT`` references from the ``.cell`` file when
  possible.

Method
------

Theory and attribution
~~~~~~~~~~~~~~~~~~~~~~

The UEP workflow in MuFinder is based on the method described in:

- Simone Sturniolo and Leandro Liborio, ``Computational prediction of muon
  stopping sites: A novel take on the unperturbed electrostatic potential
  method``, *Journal of Chemical Physics* **153**, 044111 (2020).
  DOI: ``10.1063/5.0012381``.
- Leandro Liborio, Simone Sturniolo, and Dominik Jochym, ``Computational
  prediction of muon stopping sites using ab initio random structure searching
  (AIRSS)``, *Journal of Chemical Physics* **148**, 134114 (2018).
  DOI: ``10.1063/1.5024450``.

The physical picture follows these assumptions:

- The host is treated as an unperturbed, neutral crystal and the implanted
  probe is a positively charged muon rather than muonium.
- The muon feels the electrostatic potential generated by the electronic
  density and the ionic charge distribution of the *host* crystal.
- Because the host is periodic and neutral, the potential is evaluated in
  reciprocal space rather than by a slowly convergent real-space Coulomb sum.
- The electronic contribution comes from a single CASTEP formatted density,
  normalised so its cell integral balances the total ionic charge. Its Fourier
  components :math:`\rho(\mathbf{G})` give the reciprocal-space electronic
  potential

  .. math::

     V_e(\mathbf{G}) = \frac{4\pi \rho(\mathbf{G})}{G^2 V},

  where :math:`V` is the volume of the cell in the density file (the supercell
  volume when the source job ran on a supercell).
- The ionic contribution is modelled as a sum of atom-centred Gaussian charge
  distributions whose reciprocal-space density is

  .. math::

     \rho_i(\mathbf{G}) = \sum_a Z_a e^{-i\mathbf{G}\cdot\mathbf{R}_a - \frac{1}{2}\sigma_a^2 G^2},

  where :math:`Z_a` and :math:`\mathbf{R}_a` are the pseudopotential ionic
  charge and Cartesian position of atom :math:`a`, and
  :math:`\sigma_a = r_{c,a} / f_{\mathrm{gw}}` is the pseudopotential core
  radius divided by the ``Gaussian width factor`` :math:`f_{\mathrm{gw}}`. The
  ionic potential :math:`V_i(\mathbf{G})` takes the same reciprocal-space
  Poisson form, and the :math:`\mathbf{G} = \mathbf{0}` term is omitted so the
  cell average of the total potential is zero. Multiplying the Fourier sum
  :math:`\sum_{\mathbf{G}\neq\mathbf{0}} [V_e(\mathbf{G}) + V_i(\mathbf{G})] e^{i\mathbf{G}\cdot\mathbf{r}}`
  by the Coulomb factor :math:`e / (4\pi\varepsilon_0)` converts the
  electrostatic potential of a unit positive charge into eV.
- Stationary points are identified through gradients and Hessians of the total
  electrostatic potential.
- The Hessian eigenvalues distinguish minima from saddles and maxima and
  provide a harmonic zero-point energy estimate for every locally stable
  minimum found during a random search.

Repeated random starts follow the same broad strategy as AIRSS: sampling
initial positions, relaxing each to a stationary point, grouping the endpoints
and selecting representative low-energy sites for follow-up work. The grouping
uses symmetry-orbit distance clustering (see `How sites are grouped`_).

Zero-point energy model
~~~~~~~~~~~~~~~~~~~~~~~

For a locally stable optimised muon site, MuFinder estimates the muon
zero-point energy in the harmonic approximation:

.. math::

   E_{\mathrm{zp}} = \frac{1}{2}\sum_i \hbar \omega_i,
   \qquad
   \omega_i = \sqrt{\lambda_i / m_\mu}.

Here :math:`\lambda_i` are the eigenvalues of the total-potential Hessian at the
optimised site after converting from eV/Å² into SI units, and :math:`m_\mu` is
the muon mass. This is only reported for stable minima. If any Hessian
eigenvalue is negative, the optimised point is a saddle or otherwise unstable
extremum, so MuFinder stores the classical energy and reports the ZPE as
unavailable.

Symmetry and Wyckoff positions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The paper emphasizes that symmetry is often a useful first filter for plausible
muon stopping sites:

- special Wyckoff positions with no free coordinates are stationary points of
  any scalar field that respects the crystal symmetry, including the
  electrostatic potential;
- this makes high-symmetry empty interstitial positions especially natural UEP
  candidates;
- symmetry alone does *not* guarantee that a stationary point is a minimum, so
  MuFinder complements symmetry intuition with gradients, Hessians, and direct
  optimisation of candidate positions.

MuFinder therefore uses random-start batch searches, which optimise each start
and classify the resulting stationary point from its Hessian, so you can
inspect local stability rather than relying on symmetry arguments alone.

References
~~~~~~~~~~

- Simone Sturniolo and Leandro Liborio, ``Computational prediction of muon
  stopping sites: A novel take on the unperturbed electrostatic potential
  method``, *J. Chem. Phys.* **153**, 044111 (2020),
  DOI ``10.1063/5.0012381``.
- Leandro Liborio, Simone Sturniolo, and Dominik Jochym, ``Computational
  prediction of muon stopping sites using ab initio random structure searching
  (AIRSS)``, *J. Chem. Phys.* **148**, 134114 (2018),
  DOI ``10.1063/1.5024450``.

For developers
--------------

The package layers and the shared
workflow infrastructure are described in :doc:`/architecture`.
