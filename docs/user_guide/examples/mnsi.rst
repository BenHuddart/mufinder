The muon in the helimagnet MnSi
===============================

MnSi is the textbook helimagnet. Its Mn moments do not point the same way from
one cell to the next but rotate about a propagation vector, in a helix whose
period of about 18 nm is some 40 times the lattice parameter and is not a whole
number of cells. A muon implanted in it therefore does not feel one field, or
even a handful of them, but a continuous distribution. This page follows the
:doc:`/user_guide/magnetic_fields` workflow through that case: the host and the
muon site, the helix built with the structure builder, the distribution of
fields it gives, how the automatic sampling is checked, and the contact
term that fixes where the distribution sits. The physics of the incommensurate
field distribution is in :doc:`/user_guide/magnetic_fields_theory`.

.. note::

   No calculation on this page ran CASTEP, and none needed to. The project is a
   host structure and a magnetic model, so every number on the page is computed
   by MuFinder from the stated model with its ``muesr`` field calculation, and
   is pinned by ``tests/science/test_magnetic_fields.py``. The model is the
   plain helix: the refinement of Dalmas de Réotier *et al.* (2016), which adds
   a second Mn orbit, is not used. The ``Hyperfine coupling`` is the one input
   that is set rather than computed, as described in `The contact term`_.

The host and the muon site
--------------------------

MnSi has the cubic B20 structure, space group P2\ :sub:`1`\ 3, with
a = 4.558 Å. Mn and Si both sit at the 4a positions (x, x, x),
(-x+½, -x, x+½), (-x, x+½, -x+½) and (x+½, -x+½, -x), with x = 0.138 for Mn and
x = 0.845 for Si, so the cell holds four Mn and four Si (see
:doc:`/user_guide/host_structure`). The structure is chiral, and that
chirality fixes the sense of the helix.

.. figure:: ../../_generated/screenshots/mnsi_host_structure.webp
   :alt: The Host Structure page with MnSi loaded: four Mn and four Si in the
         atom table with their fractional positions, and the cubic cell in the
         viewer.

   The B20 cell of MnSi: Mn at 4a with x = 0.138, Si at 4a with x = 0.845.

Amato *et al.* (2014) find the positive muon at another 4a position, with
x = 0.532, so at (0.532, 0.532, 0.532). It is not the result of a CASTEP
relaxation here, so it is entered as a custom fractional position in ``Select
muon site``. With ``Include equivalent sites`` ticked (the default) MuFinder
evaluates all four positions of that orbit and groups them by their ``|B|``
distributions into two entries: one on the propagation axis along ``[111]``
(``×1``, site I) and the other three with identical continuous ``|B|``
distributions (``×3``, sites II, III and IV).

The helix
---------

Below about 29 K MnSi orders in a helix, first established by neutron
diffraction (Ishikawa *et al.*, 1976). The propagation vector is along [111]
with k = 0.035 Å\ :sup:`-1`, a period of about 18 nm, which is
q = (0.0147, 0.0147, 0.0147) in reciprocal lattice units, and the Mn moment is
0.385 μB at 5 K (Dalmas de Réotier *et al.*, 2016). The helix is left-handed, and
the moments turn in the plane perpendicular to [111].

[111] is not a crystal axis, so in the ``Magnetic structure manager`` clicking
``Add component…`` opens ``Add magnetic component`` and takes the vector with
``Enter a vector (r.l.u.)`` as its ``Propagation``. The model stores q in the
first free row of the q basis, ``q1``.

.. figure:: ../../_generated/screenshots/mnsi_preset_helper.webp
   :alt: The Add magnetic component dialog set to a left-handed helix with the
         typed vector q = (0.0147, 0.0147, 0.0147), moment 0.385 μB applied to
         Element: Mn.

   ``Add magnetic component``, with ``Helix`` along the typed q,
   ``Left-handed``, a moment of 0.385 μB and ``Element: Mn`` as the atoms it
   applies to.

The result is one helix component on the four Mn atoms, with structure type
``incommensurate`` and ``q1 = (0.0147, 0.0147, 0.0147)`` shown in the
``Propagation vectors:`` strip beneath the component table.

.. figure:: ../../_generated/screenshots/mnsi_magnetic_structure_builder.webp
   :alt: The Magnetic structure manager with the MnSi helix: one component, a
         0.385 μB left-handed helix along q1 = (0.0147, 0.0147, 0.0147) on
         Element: Mn, the Propagation vectors strip and the Mn spins of a
         2 × 2 × 2 preview.

   The manager with the MnSi helix. Hovering the ``Moment`` cell shows its
   complex Fourier vector pair Re [0.314, -0.157, -0.157], Im [0, -0.272,
   0.272] μB, whose real and imaginary parts are perpendicular to [111] and to
   each other.

The sense of the rotation is the one thing worth checking, because the lattice
is chiral and the two senses give different fields at the muon. Along the
propagation axis a moment of a left-handed helix turns against the screw
sense, which a test checks from the moments of successive Mn along [111]. Sites
II to IV depend on it: the opposite sense gives a continuum from 86 mT to 209 mT
instead of the 90 mT to 207 mT below.

The field at the muon
---------------------

The field is the sum of the dipolar field from the Mn moments, the Lorentz
field and the contact field. The Lorentz field is zero for a helix. The sample
has no demagnetizing field, so the row's ``Sample`` is ``None``. The dipolar
field is a lattice sum, and as the moment direction changes along the helix its
value at the muon depends on the phase of the helix at the muon.

That is why the field is a distribution. The phase of the helix at a given muon
is set by where the muon stopped relative to the origin of the helix, and since
the helix is incommensurate every phase occurs somewhere in the crystal, with
equal weight. Calculating the row therefore samples the phase on a grid and
reports the mean and range of ``|B|`` inline, while the row's results window
lists the grouped distributions, term-by-term statistics, convergence checks,
and ``p(|B|)`` plot.

.. figure:: ../../_generated/screenshots/mnsi_magnetic_fields_page.webp
   :alt: The Magnetic Fields page for the MnSi helix showing the 4a site row
         with its assigned helical magnetic structure and inline distribution
         summary.

   The 4a site row of the MnSi helix on the ``Local fields`` tab of ``Magnetic
   Fields``. Opening the row's results window shows site I (mean 0.0879 T) and
   sites II–IV (mean 0.1541 T), along with the term-by-term RMS breakdown and
   convergence checks. Clicking ``Simulate polarisation…`` simulates the
   zero-field powder :math:`P(t)` and Fourier spectrum on the ``Polarisation``
   tab (shown in :doc:`/user_guide/polarisation`).

Site I, on the axis, sees a circle: its field has the same magnitude at every
phase, 87.9 mT, an isolated line. Sites II to IV see an ellipse, so their
field magnitude runs between two limits, 90.1 mT and 206.6 mT, and spends most of its time
near them.

.. figure:: ../../_generated/screenshots/mnsi_field_distribution.webp
   :alt: The distribution plot of the four sites: a single line at 0.088 T, and
         three coinciding curves from 0.090 T to 0.207 T that rise sharply at
         both ends, with their sum.

   ``Open distribution plot`` with the four rows selected. The line at 88 mT is
   site I, which lies below the continuum's lower edge at 90 mT. The three
   continua coincide, and their sum has the two horns at 90 mT and 207 mT.

This is the two-horned lineshape of the muon spectrum of MnSi, with a separate
line just below it. Amato *et al.* (2014) predict, with no parameter fitted to
the lineshape, the line at 88.0 mT and a continuum from 90.0 mT to 206.5 mT, and
measure 91 mT, 96 mT and 207 mT at 5 K. The table puts the numbers side by side.

.. list-table::
   :header-rows: 1

   * - Edge
     - MuFinder (mT)
     - Predicted (mT)
     - Measured (mT)
   * - Site I (singleton)
     - 87.9
     - 88.0
     - 91
   * - Lower edge of II to IV
     - 90.1
     - 90.0
     - 96
   * - Upper edge of II to IV
     - 206.6
     - 206.5
     - 207

The computed gap between the line and the lower edge is 2.4 mT. The measured gap
is larger, 5 mT, and the plain helix cannot account for it. Dalmas de Réotier
*et al.* (2016) explain it by refining two Mn orbits, with a phase shift of
-2.04° of one of them, which gives the 4.8 mT gap. This example leaves that
refinement out.

Checking the sampling
---------------------

Every sampled distribution carries two convergence checks, listed under the
results table when a row is selected: halving the ``Distribution samples`` and
the number of samples per occupied histogram bin (see :ref:`Convergence Checks
<magnetic-fields-convergence-checks>`). For one wavevector the phase space is
one-dimensional, so MuFinder evaluates a deterministic uniform grid of
:math:`2^{15} = 32{,}768` exact phases binned into 655 histogram bins. For site
II halving the samples shifts the distribution by 0.006 % and each occupied bin
holds 50 samples, so both checks pass automatically. Because the grid is
deterministic, the same calculation gives the same numbers on every run.

The contact term
----------------

The dipolar field alone does not reproduce the lineshape: the same calculation
without the ``Hyperfine coupling`` gives 106.5 mT at site I and 47.8 mT to
104.4 mT at sites II to IV, nowhere near the measured fields. The contact field
is the ``Hyperfine coupling`` times the moments of the muon's nearest Mn. It
is applied in the sampled distribution at every phase, as it is in a
commensurate result, so the distributions above include it.

MuFinder does not compute the coupling. The one Amato *et al.* (2014) find from
transverse-field measurements, -0.9276 mol/emu, is -0.518 T/μB for a moment of
1 μB per Mn, and that gives 92.9 mT at site I and 95.1 mT to 211.5 mT at sites II
to IV, about 5 mT above the predicted edges. The calculation above uses
-0.505 T/μB, 2.5 % smaller, which puts all three edges within 0.15 mT of the
predicted ones. This is one parameter fitted to three numbers, so the
agreement of the edges is partly by construction. The coupling does more than
move the continuum: the contact field at the muon rotates with the helix
phase like the dipolar field, so it changes the semi-axes of the ellipse, and
with it the width. Without the contact term the continuum runs from 47.8 to
104.4 mT, 56.6 mT wide; with it, from 90.1 to 206.6 mT, 116.5 mT wide. What
the coupling does not change is the topology, which the dipolar sum, the
helix sense and the geometry fix: a circle at site I, so an isolated line, and
an ellipse at sites II to IV, so a two-horned continuum.

The contact shell is the three nearest Mn, which tie 1.760 Å from the muon, so
the example sets ``Contact neighbours (nnn)`` to 3 in ``Contact shell…``,
as the literature sums three. At MuFinder's default of two, the shell would
split the tied set: at sites II to IV, where the three moments differ, the
lattice sum would keep an arbitrary two of them, and the page warns of that
(see :ref:`Choose the contact shell <magnetic-fields-contact-shell>`). The
moments are nearly parallel, so the split moves the edges by only 0.2 mT, to
90.3 mT and 206.8 mT.

References
----------

- A. Amato, P. Dalmas de Réotier, D. Andreica, A. Yaouanc, A. Suter, G.
  Lapertot, I. M. Pop, E. Morenzoni, P. Bonfà, F. Bernardini and R. De Renzi,
  Understanding the μSR spectra of MnSi without magnetic polarons, Phys. Rev.
  B **89**, 184425 (2014),
  https://doi.org/10.1103/PhysRevB.89.184425.
- P. Dalmas de Réotier, A. Maisuradze, A. Yaouanc, B. Roessli, A. Amato, D.
  Andreica and G. Lapertot, Determination of the zero-field magnetic structure
  of the helimagnet MnSi at low temperature, Phys. Rev. B **93**, 144419 (2016),
  https://doi.org/10.1103/PhysRevB.93.144419.
- Y. Ishikawa, K. Tajima, D. Bloch and M. Roth, Helical spin structure in
  manganese silicide MnSi, Solid State Commun. **19**, 525 (1976),
  https://doi.org/10.1016/0038-1098(76)90057-0.
