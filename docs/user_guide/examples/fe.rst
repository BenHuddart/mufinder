The muon in bcc iron
====================

Iron is the classic host for a ferromagnetic local field. The positive muon
stops in an interstitial site of the body-centred cubic lattice, and the field it
feels there is the sum of four terms that are each easy to state: a dipolar
field from the Fe moments, the Lorentz field, a contact field, and the
demagnetizing field of the sample. This page follows the
:doc:`/user_guide/magnetic_fields` workflow through that sum for the two
interstitial sites that have been proposed for the muon, the octahedral and the
tetrahedral site, and shows why the two terms that depend on the lattice
geometry cancel for a diffusing muon.

.. note::

   No calculation on this page ran CASTEP, and none needed to. The project is a
   host structure and a magnetic model, so every number on the page is computed
   by MuFinder from the stated model with its ``muesr`` field calculation, and
   is pinned by ``tests/science/test_magnetic_fields.py``. The contact field is
   the one input taken from the literature: the ``Hyperfine coupling`` is set so
   that it equals the field measured at low temperature, as described in `The
   contact field`_.

The host
--------

Iron is bcc, space group Im-3m, with a = 2.868 Å and one Fe at (0, 0, 0) and one
at (½, ½, ½) of the conventional cubic cell. It is a ferromagnet with a moment of
2.2 μB per Fe, here along c. The magnetisation is
:math:`\mu_0 M = 2.17` T. The spin of 2.2 ħ/2 on each atom is entered in the
``Host Structure`` panel (see :doc:`/user_guide/host_structure`).

.. figure:: ../../_generated/screenshots/fe_host_structure.webp
   :alt: The Host Structure page with bcc Fe loaded: two Fe in the atom table
         with Spin (ħ/2) 2.2 each, and the cell viewed down a with parallel
         spin arrows on both atoms.

   The bcc Fe cell, with a spin of 2.2 ħ/2 on each atom marking the
   ferromagnetic order.

The same 2.2 μB sets the saved magnetic structure in ``Magnetic structures…``:
one collinear component, ``q = (0, 0, 0)``, applied to all atoms with moment
``[0, 0, 2.2]``.

The two candidate sites
-----------------------

The bcc lattice has two interstitial sites that can hold a light impurity. The
octahedral site (½, 0, 0), Wyckoff position 6b, sits between two Fe along an
axis and has six equivalent positions in the conventional cell. The tetrahedral
site (½, ¼, 0), position 12d, is surrounded by four Fe and has twelve. Neither
is a result of a CASTEP relaxation here, so each is entered via ``Add manual
site…``.

.. figure:: ../../_generated/screenshots/fe_select_muon_site.webp
   :alt: The Add Manual Muon Site dialog with the octahedral site of bcc iron,
         fx 0.5, fy 0, fz 0.

   Adding the octahedral site as a manual fractional position. The tetrahedral
   site is ``(0.5, 0.25, 0)``.

``Include equivalent sites`` is ticked by default in each row's ``Configure…``
dialog so MuFinder evaluates every symmetry-equivalent position of the chosen
site and groups them by unique ``|B|`` with multiplicity weights (``×4`` and
``×2`` for the six octahedral sites; ``×4`` and ``×8`` for the twelve
tetrahedral sites). For a ferromagnet that matters: the sites are equivalent
by the lattice symmetry, but not by the magnetic symmetry, since the moment
along ``c`` picks out one direction.

The field at the muon
---------------------

The field at the muon is

.. math::

   \mathbf{B} = \mathbf{B}_\mathrm{dip} + \mathbf{B}_\mathrm{Lor} +
   \mathbf{B}_\mathrm{cont} + \mathbf{B}_\mathrm{demag},

as described in :doc:`/user_guide/magnetic_fields_theory`. With 2.2 μB per Fe,
:math:`\mu_0 M = 2.17` T. The Lorentz field, :math:`\mu_0 M / 3`, is +0.72 T. A
sample that is a sphere has a demagnetizing field of
:math:`-\mu_0 M / 3 = -0.72` T, which cancels it. The dipolar field is the sum
over the Fe moments around the site, and the contact field comes from the
coupling of the muon to the spin density at its position.

.. figure:: ../../_generated/screenshots/fe_magnetic_fields_page.webp
   :alt: The Magnetic Fields page for bcc iron showing the octahedral and
         tetrahedral rows with their assigned magnetic structure, sphere
         sample, and grouped |B| (T) values.

   The ``Field Calculations`` table for bcc iron with a spherical sample. The
   octahedral row reports ``2.0360 (×4), 0.7420 (×2)`` T and the tetrahedral row
   reports ``0.8473 (×8), 1.6350 (×4)`` T.

Opening a row's results window shows the four field terms for each group. The
Lorentz and demagnetizing terms cancel within 0.0001 T for the 100 Å Lorentz
sphere, leaving the dipolar and contact fields.

The dipolar field and the equivalent sites
------------------------------------------

The dipolar field at an interstitial site is not the same for every equivalent
position. Each site has a symmetry axis, the Fe-Fe axis through the octahedral
site, and its dipolar tensor is traceless and uniaxial about it. The field it
gives depends on the angle between that axis and the moment.

.. figure:: ../../_generated/screenshots/fe_equivalent_sites.webp
   :alt: The non-modal Results window for the octahedral site of bcc iron with
         no demagnetizing sample, showing the two grouped |B| values, per-image
         vectors, and dipolar term breakdown.

   The six octahedral sites without a demagnetizing sample in the row's results
   window. The two whose Fe-Fe axis lies along the moment have a dipolar field
   of +1.85 T; the other four, -0.93 T.

At the octahedral sites the field along the moment is +1.85 T where the Fe-Fe
axis lies along c, two of the six sites, and -0.93 T where it lies along a or
b, the other four. At the tetrahedral sites it is -0.53 T for four of the twelve
and +0.26 T for the other eight. In both cases the weighted mean is zero, as
the traceless tensor requires. These are point-dipole sums, not measured
values: the ``muesr`` documentation's bcc iron example gives +0.265 T and
-0.530 T at the tetrahedral sites for the same model, and the octahedral
values follow from the same sum. A muon that is static at low temperature
sees one of these fields; a muon that hops between equivalent sites sees
their average.

.. figure:: ../../_generated/screenshots/fe_tetrahedral_sites.webp
   :alt: The non-modal Results window for the tetrahedral site of bcc iron with
         a spherical sample, showing the two unique |B| groups (×8 and ×4) and
         term breakdown.

   The tetrahedral site with its twelve equivalent positions and a spherical
   sample in the row's results window.

Which of these fields the muon feels depends on how long it stays on a site.
A muon that is static for the timescale of the measurement sees one of the
sublattice values. A muon that hops between the equivalent sites faster than
the dipolar field can dephase it sees only their average, and the average
dipolar field is zero. Grynszpan *et al.* (1979) measured the diffusion of the
muon in iron. What is left is the
contact field plus the Lorentz and demagnetizing terms, and the latter two
cancel for a spherical sample:

.. list-table::
   :header-rows: 1

   * - Term (T)
     - Octahedral
     - Tetrahedral
   * - Mean dipolar
     - 0
     - 0
   * - Lorentz
     - +0.7245
     - +0.7247
   * - Demagnetizing (sphere)
     - -0.7246
     - -0.7246
   * - Contact
     - -1.1100
     - -1.1100
   * - Mean total
     - -1.1100
     - -1.1098

The two sites give the same mean field, so a field that is averaged over the
sites cannot tell them apart.

The demagnetizing field
-----------------------

The cancellation is a property of a spherical sample. A thin plate magnetised
along its normal has :math:`N = 1` instead of :math:`\tfrac{1}{3}`, and the
demagnetizing field is the full :math:`-\mu_0 M`, so the field at the muon shifts.
``Infinite plate`` defaults to ``Cartesian z``, which is along the cubic ``c``
axis and the moment in this example.

.. figure:: ../../_generated/screenshots/fe_demagnetizing_shapes.webp
   :alt: The Sample editor for bcc iron with an Infinite plate sample whose
         plate normal is Cartesian z and its demagnetizing tensor.

   An infinite plate normal to ``z`` (the cubic ``c`` axis) saved in
   ``Samples…``. The demagnetizing term is -2.1737 T, so the first octahedral
   group's total is -3.4851 T instead of the sphere's -2.0360 T.

The model's moment assumes a single-domain sample. Iron in zero field is
multidomain, with a smaller bulk magnetisation, and for a real sample the
demagnetizing field depends on the measured value. Ticking ``Measured bulk
magnetisation`` in the row's ``Configure…`` dialog takes it from magnetometry
instead.

.. figure:: ../../_generated/screenshots/fe_measured_magnetisation.webp
   :alt: The Configure Magnetic Field Parameters dialog with measured bulk
         magnetisation of 2.0 muB per Fe along z enabled.

   Configuring a measured magnetisation of 2.0 μB per Fe along z, an
   illustrative value rather than a measurement. The sphere's demagnetizing
   term becomes -0.6587 T and the first octahedral group's total -1.9702 T.

The contact field
-----------------

On the Magnetic Fields page the contact field is the ``Hyperfine coupling``
times the moments of the muon's nearest Fe, and the coupling is an input. Low-temperature measurements of the
muon's field in iron give -1.11 T, antiparallel to the magnetisation (Nishida
*et al.* 1977). The nearest two Fe carry 2.2 μB each, so a coupling of
-0.5045455 T/μB in the ``T/μB`` unit gives a contact field of -1.11 T, which is
what the pages above use.

Density functional theory predicts the coupling rather than taking it. For the
tetrahedral site Onuorah *et al.* (2018, 2019) find -1.25 T for a static muon
and -1.07 T once the muon's zero-point motion is included, the latter close to
the measured -1.11 T.

:doc:`/user_guide/hyperfine_coupling` computes the coupling with CASTEP. For
the unrelaxed tetrahedral site in a 2 × 2 × 2 supercell it gives -1.20 T, and
handing it to Magnetic Fields enters -0.070 Å⁻³, or -0.54 T/μB (worked through on
:doc:`/user_guide/hyperfine_coupling_theory`).

The site question
-----------------

Which interstitial site the muon occupies in iron has been argued both ways,
between the octahedral and the tetrahedral site. The low-temperature
measurements of Schmolz *et al.* (1986) are read with the muon at tetrahedral
sites, hopping between them. Density functional theory prefers the tetrahedral
site by 0.18 eV and finds the octahedral site harmonically unstable, though
the muon's zero-point energy stabilises it (Onuorah *et al.* 2019). The
calculations on this page give both sites the same averaged field, so they
cannot settle the question: it takes the unaveraged dipolar fields of a muon
that is static at low temperature, which differ between the two sites, or the
contact field and the energies of the two sites.

Comparing the two calculations
------------------------------

Both sites live side by side as rows in ``Field Calculations``, each with its
own sample, parameters, and persisted results restored when the project is
reopened. Double-click any completed row (or click ``Open results``) to open
its non-modal results window for inspection alongside the table.

.. figure:: ../../_generated/screenshots/fe_magnetic_workspaces.webp
   :alt: The Magnetic Fields page with Octahedral site and Tetrahedral site
         calculation rows and their grouped |B| (T) results side by side.

   The octahedral and tetrahedral calculation rows side by side in ``Field
   Calculations``.

References
----------

- N. Nishida, R. S. Hayano, K. Nagamine, T. Yamazaki, J. H. Brewer,
  D. M. Garner, D. G. Fleming, T. Takeuchi and Y. Ishikawa, Hyperfine field and
  diffusion of μ⁺ in Fe single crystals, Solid State Commun. **22**, 235
  (1977), https://doi.org/10.1016/0038-1098(77)90401-X.
- M. Schmolz, K. Döring, K. Fürderer, M. Gladisch, N. Haas, D. Herlach,
  G. Majer, J. Rosenkranz, W. Schäfer, L. Schimmele, W. Schwarz, A. Seeger and
  E. Yagi, Positive muons in iron: dipolar fields at tetrahedral sites and jump
  frequencies at low temperatures, Hyperfine Interact. **31**, 199 (1986),
  https://doi.org/10.1007/BF02401559.
- I. J. Onuorah, P. Bonfà and R. De Renzi, Muon contact hyperfine field in
  metals: a DFT calculation, Phys. Rev. B **97**, 174414 (2018),
  https://doi.org/10.1103/PhysRevB.97.174414.
- I. J. Onuorah, P. Bonfà, R. De Renzi, L. Monacelli, F. Mauri, M. Calandra and
  I. Errea, Quantum effects in muon spin spectroscopy within the stochastic
  self-consistent harmonic approximation, Phys. Rev. Materials **3**, 073804
  (2019), https://doi.org/10.1103/PhysRevMaterials.3.073804.
- R. Grynszpan, N. Nishida, K. Nagamine, R. S. Hayano, T. Yamazaki,
  J. H. Brewer and D. G. Fleming, Diffusion of positive muons in zone-refined
  iron below room temperature, Solid State Commun. **29**, 143 (1979),
  https://doi.org/10.1016/0038-1098(79)91025-1.
