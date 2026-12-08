Magnetic Fields: Theory and Worked Examples
===========================================

This page gives the physics behind the :doc:`/user_guide/magnetic_fields`
page: how a magnetic structure is stored, how the local field at a muon site is
calculated, and worked examples whose numbers are checked by the test suite.
You do not need it to run a calculation; the page guide lists every control.

.. _magnetic-fields-representation:

Magnetic Structure Representation
---------------------------------

MuFinder stores magnetic structures using the propagation-vector formalism. A
magnetic model contains:

- up to three propagation-vector basis directions in reciprocal lattice units;
- user-facing components such as collinear moments, spin-density waves,
  helices, cycloids, and conical helices;
- complex Fourier coefficients for each component, stored as Cartesian moment
  vectors in Bohr magnetons;
- atom selectors describing where each component applies.

For an atom at fractional coordinate ``r`` and a unit-cell offset ``R``, each
component contributes a real moment from the Fourier coefficient ``S(q)`` as::

   m(r + R) = Re[ S(q) exp(-2 pi i q . (r + R)) ]

The complex coefficient therefore encodes both amplitude and phase. A purely
real coefficient gives a collinear cosine modulation. A coefficient with real
and imaginary parts along perpendicular axes gives a rotating structure such as
a helix or cycloid.


.. _magnetic-fields-theory:

Field Calculation Theory
------------------------

For commensurate structures, MuFinder calculates a finite list of local fields
at the requested muon sites (see :ref:`What a commensurate result lists
<magnetic-fields-translations>`). The dipolar contribution is evaluated using
the ``muesr``/``muLFC`` engine. The stored magnetic model can also be exported as
atom-resolved Fourier coefficients in the format expected by ``muesr``.

Dipolar tensors are evaluated from the selected magnetic-ion positions using a
unit marker moment internally, because the tensor describes the linear coupling
between a magnetic moment and the local field at the muon. The tensor workflow
therefore depends on the chosen magnetic-ion set and lattice summation settings,
not on the detailed Fourier coefficients of a magnetic texture.

Moments follow one convention everywhere in MuFinder. Atom ``j`` in the cell at
lattice translation ``R`` carries

.. math::

   \mathbf{m}_j(\mathbf{R}) =
   \mathrm{Re}\left[\mathbf{F}_j\, e^{-2\pi i\, \mathbf{q} \cdot \mathbf{R}}\right],

where the atom-resolved coefficient :math:`\mathbf{F}_j` already contains the
phase :math:`e^{-2\pi i\, \mathbf{q} \cdot \mathbf{x}_j}` of the atom's
fractional position. ``R`` is measured from the home cell, the cell whose
fractional coordinates lie in ``[0, 1)`` and hold the muon site, so the field
reported for a site at ``r`` is the field at ``r``. Each muon coordinate is
folded into ``[0, 1)``, and one that lands within :math:`10^{-6}` below 1 is
taken as 0, so a site on a cell face (``-1e-7`` or ``0.9999999``) has the home
cell and the reported position of a site at 0. The same rule places the seed of
the equivalent-site orbit and the site that the distortion correction matches
to a relaxed muon. ``muesr`` places each muon
in cell :math:`\lfloor N/2 \rfloor` of its :math:`N_a \times N_b \times N_c`
summation supercell and measures phases from the supercell origin, so MuFinder
multiplies every coefficient by
:math:`e^{2\pi i\, \mathbf{q} \cdot \lfloor \mathbf{N}/2 \rfloor}` before
handing it over. The ``Cells along`` setting therefore changes a result only
through the convergence of the lattice sum, never by moving the muon to a
different magnetic cell.

.. _magnetic-fields-translations:

What a commensurate result lists
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A muon at :math:`\mathbf{r}` and one at :math:`\mathbf{r} + \mathbf{T}`, a lattice
translation away, sit at the same place in the crystal, but in an order with
:math:`\mathbf{q} \neq 0` they see different moments. Each is a real stopping
place, and each is an image of the site. An image is therefore a position in the
site's symmetry orbit combined with a translation.

The period of a wavevector is the smallest :math:`n` for which
:math:`n\mathbf{q}` is a reciprocal lattice vector, so ``q = (1/3, 1/4, 0)`` has
period 12. It is the number of distinct phases :math:`\mathbf{q} \cdot \mathbf{T}`
modulo 1. MuFinder treats a wavevector as commensurate up to period 12 and lists
one row per distinct set of phases, each a separate field, labelled with its
translation (for example ``Custom site + (1, 0, 0)``) and with the position
:math:`\mathbf{r} + \mathbf{T}` in host fractional coordinates. Every field is
linear in the moments, so with
:math:`\mathbf{C} = \mathbf{B}(0) + i\,\mathbf{B}(1/4)`, the field of the order with
its phase advanced by a quarter turn as the imaginary part, the row at
:math:`\mathbf{T}` is

.. math::

   \mathbf{B}(\mathbf{r} + \mathbf{T}) =
   \sum_{\mathbf{q}} \operatorname{Re}\!\left[
   e^{-2\pi i\, \mathbf{q} \cdot \mathbf{T}}\, \mathbf{C}_{\mathbf{q}}(\mathbf{r})\right].

So:

- ``q = 0``, and any reciprocal lattice vector, gives one row per position, labelled
  with the site alone;
- a collinear ``q = (0, 0, 1/2)`` gives two rows, :math:`+\mathbf{B}` and
  :math:`-\mathbf{B}`;
- a helix of period 3 gives three rows, whose :math:`|\mathbf{B}|` can all differ;
- a helix of period 4 gives four rows, in two pairs of opposite vectors;
- with ``Include equivalent sites`` on (the default), images closer than ``0.05 Å``
  are merged without snapping the supplied site coordinates, and images (plus
  commensurate translations) whose ``|B|`` agrees within ``0.25 mT`` are grouped
  into unique ``|B|`` entries carrying their multiplicity ``(×N)`` and every
  member's full field vector.

Each member image stands for the same number of translation-equivalent sites.
Assuming the muon stops equally on each image and is static, quote every distinct
:math:`|\mathbf{B}|` with its multiplicity weight. ``Polarisation`` weights each
unique field group by its multiplicity in zero-field powder simulations and uses
the full member vectors whenever field directions matter (single-crystal
geometries, applied fields, or nuclear dipolar widths). In a single crystal the
vectors matter as well as :math:`|\mathbf{B}|`, and they belong to the one
magnetic domain that was built.

A wavevector of period 13 or more, such as ``q = (0.22, 0, 0)`` of period 50, counts
as incommensurate, whether or not it is a fraction: MuFinder samples its phases as a
distribution, described next, and the structure type reads ``incommensurate``. Quote
the mean, the RMS and the range of such a distribution.

Several wavevectors combine their phases. Two independent wavevectors of period 4
give 16 rows, because every pair of phases occurs in the crystal, and wavevectors that
sum to zero give only the pairs their sum allows. MuFinder lists at most 512 sets of
phases per position. More than that, as from three independent wavevectors of period 9
or more, makes the structure a distribution over every set: three helices of period 9
along ``a``, ``b`` and ``c`` give a distribution of all 729, and the structure type
reads ``incommensurate``.

If any wavevector has a period above 12 the whole structure is a distribution too, and
every component at :math:`\mathbf{q} \neq 0` takes the phases its translations give.
The long-period wavevectors are sampled as continuous phases. A component of period 12
or less that is a whole multiple of one of them, such as a ``1/12`` harmonic of a
``1/24`` helix, keeps that multiple of its phase. Any other component of period 12 or
less, such as a ``q = (1/4, 0, 0)`` wave beside a helix at ``(0.22, 0, 0)``, takes each
of its own phases :math:`\mathbf{q} \cdot \mathbf{T}` exactly and equally often at every
sampled phase of the long-period ones. A component at ``q = 0`` is constant.

For incommensurate structures, a single muon site generally samples a
distribution of local fields rather than one finite set of symmetry-equivalent
values. MuFinder calculates that field distribution, and the
:doc:`polarisation` page takes it as the input for simulating the muon
polarisation and its spectrum.

Each modulated Fourier component is linear in its complex moments
:math:`\mathbf{F}_j`. MuFinder evaluates two static ``muesr`` lattice sums per
modulated component — at phase :math:`0` (giving :math:`\mathbf{C}`) and at a
quarter turn :math:`-\mathrm{i}\mathbf{F}_j` (giving :math:`\mathbf{S}`) — and
evaluates every sampled phase :math:`\theta` (in turns) directly from
:math:`\mathbf{B}(\theta) = \cos(2\pi\theta)\mathbf{C} + \sin(2\pi\theta)\mathbf{S}`.
General elliptical, collinear sinusoidal and circular-helical terms all use the
same exact harmonic representation with no lookup-table rounding or
circular-helix splitting.

.. _magnetic-fields-incommensurate-sampling:

Multi-q Incommensurate Sampling
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

MuFinder samples an incommensurate distribution over the phases of the
propagation-vector basis rows. The important point is that a multi-q texture
has independent phase coordinates, so different propagation-vector basis rows
must not be advanced with one locked phase angle.

Each magnetic component stores a coefficient tuple ``q_coeff = (l, m, n)`` in
the magnetic model's propagation basis:

.. math::

   \mathbf{q}_\alpha =
   l_\alpha\mathbf{k}_1 +
   m_\alpha\mathbf{k}_2 +
   n_\alpha\mathbf{k}_3.

For every component, MuFinder evaluates the exact complex field coefficient
:math:`\mathbf{B}_\alpha = \mathbf{C}_\alpha + i\,\mathbf{S}_\alpha =
\mathbf{B}_\alpha(0) + i\,\mathbf{B}_\alpha(1/4)` from two commensurate lattice
sums inside the fixed 100 Å sphere (one sum when :math:`2\mathbf{q}_\alpha` is a
reciprocal lattice vector, where :math:`\mathbf{S}_\alpha = \mathbf{0}`). The
enclosing supercell repeats along each axis are
:math:`N_i = 2(\lceil R / h_i \rceil + 1) + 1`, where :math:`h_i` is the lattice
plane height normal to axis :math:`i`, placing every face of the summation box at
least one plane spacing beyond :math:`R = 100` Å for every home-cell muon site so
symmetry-equivalent sites see identical spheres.

At any reduced phase :math:`\theta` (in turns), the component field is exact:

.. math::

   \mathbf{B}_\alpha(\theta) =
   \operatorname{Re}\!\left[e^{-2\pi i \theta}\mathbf{B}_\alpha\right] =
   \cos(2\pi\theta)\,\mathbf{C}_\alpha + \sin(2\pi\theta)\,\mathbf{S}_\alpha.

Wavevectors differing by a reciprocal lattice vector have the same translation
phase. A pair such as ``(q, 0, 0)`` and ``(1 − q, 0, 0)`` shares one phase axis
with opposite signs, in either component order, including when both depend on
another component's phase. Each component keeps its own Fourier amplitudes and
phases at the atoms' positions.

MuFinder identifies the active independent phase dimensions from the actual
incommensurate component wavevectors, not merely from populated q-basis rows.
Unused q-basis rows therefore do not add dimensions, and physically dependent
component wavevectors are sampled through one reduced phase axis with the
appropriate integer or fractional phase coefficient. At each sampled point
``Phi_n``, a component's own reduced phase is:

.. math::

   \theta_{\alpha,n} = \Phi_n \cdot \mathbf{c}_\alpha,

where ``c_alpha`` is the component's coefficient in the reduced active phase
basis, and its field is evaluated directly with the cosine/sine formula above
without angular lookup-table rounding. This lets square and hexagonal
skyrmion-style multi-q structures sample the independent phase space cleanly.

A component of period 12 or less that is no whole multiple of the basis (see
:ref:`What a commensurate result lists <magnetic-fields-translations>`) is
evaluated from the same complex coefficient :math:`\mathbf{B}_\alpha` at the
exact translation phases :math:`\mathbf{q}\cdot\mathbf{T}` its lattice
translations visit. For 1D and 2D continuous spaces, a deterministic grid pairs
every continuous grid point with every distinct listed phase set within the
:math:`2^{18}` sample budget; for 3D and higher spaces (or when there are too
many listed sets for a grid), scrambled Sobol sampling draws a uniform lattice
translation per sample from its own stream of the recorded seed. With no
long-period wavevector at all, as for more than 512 listed sets, the grid holds
one sample per set.

Sampling and histogram bins are chosen automatically from the phase-space
dimension :math:`d`:

1D (``grid``)
   A deterministic uniform grid of :math:`2^{15} = 32{,}768` phase points.

2D (``grid``)
   A deterministic :math:`512 \times 512 = 262{,}144` uniform grid.

3D and higher (``sobol``)
   A scrambled Sobol low-discrepancy sequence (``scipy.stats.qmc.Sobol``) of
   :math:`2^{18} = 262{,}144` points, driven by a recorded seed so the exact
   samples reproduce bit for bit.

Histogram bins
   Set automatically to :math:`\operatorname{clip}(\lfloor N / 50 \rfloor, 64, 1024)`
   (655 bins for :math:`2^{15}` samples and 1,024 bins for :math:`2^{18}` samples).

Every distribution entry stores its compact harmonic coefficients
(``fields_T_harmonics`` holding ``offset_T``, ``continuous_cos_T``,
``continuous_sin_T``, ``listed_cos_T`` and ``listed_sin_T``) alongside its
recorded ``calculation_parameters`` (``radius_ang``, ``cells``,
``phase_sampling``, ``phase_sample_count``, ``histogram_bins``,
``independent_q_indices``, ``phase_basis_rlu``, ``listed_phase_q_rlu``,
``phase_sampling_seed`` and ``component_phase_coefficients``). On load,
:func:`~mufinder.science.magnetic_fields.distribution_fields_from_json` and
:func:`~mufinder.science.magnetic_fields.regenerate_phase_samples` rebuild every
sampled field vector bit for bit from those compact parameters without storing
multi-megabyte sample arrays.

.. _magnetic-fields-convergence-checks:

Convergence Checks
~~~~~~~~~~~~~~~~~~

Every incommensurate distribution carries two convergence checks, computed
directly from the exact sampled fields without further lattice sums:

``Distribution samples``
   The distribution is compared against half the phase samples: every other grid
   point along each continuous phase axis (each still paired with every listed
   phase set), or the first half (:math:`2^{m-1}` digital net) of a scrambled
   Sobol sequence. A grid of exact phase sets alone holds every set already and
   has no such check. The check reports the Kolmogorov-Smirnov distance between
   the two cumulative distributions of ``|B|`` and passes when it is at most 1%.

``Histogram bins``
   The mean number of samples per occupied histogram bin, which must be at
   least 20. A single-valued distribution passes. A grid that takes each set of
   exact phases once, with no continuous phase, is exact: more samples would
   only repeat them, so the check passes and says, for example,
   ``Exact: every one of the 729 sets of phases is a sample.``

A structure whose sampled phase space collapses to a single phase reports only
the histogram check. After a calculation, the status line counts any checks
that need attention; selecting a distribution row lists each check with its
verdict under the results table, for new and restored results. The checks are
saved with the result as ``convergence`` entries holding ``setting``, ``label``,
``converged``, ``metric`` and ``message``.

.. _magnetic-fields-rational-snapping:

Rational Wavevector Snapping
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

When a model is accepted in the Magnetic Structure Builder, any used
propagation-vector basis component within :math:`10^{-4}` r.l.u. of a low-order
fraction :math:`p/n` (:math:`1 \le n \le 12`) snaps automatically to the exact
fraction (lowest denominator first), and the page status notes the change. For
example, ``0.3333`` snaps to ``1/3`` so the structure is classified as
commensurate and its translations are listed via the exact single-sum phase
relation :math:`\operatorname{Re}[e^{-2\pi i \mathbf{q}\cdot\mathbf{T}}\mathbf{C}]`,
whereas genuinely incommensurate vectors such as ``0.0147`` remain unchanged and
are evaluated as exact field distributions.

Beyond the dipolar sum, the field calculation includes:

- the Lorentz field. It is part of the Lorentz-sphere evaluation of the
  dipolar sum, not an optional extra, so it is always included and reported as
  its own term (see `Field Terms`_). For order modulated at ``q != 0`` it
  includes the continuum term along ``q`` (see `The Continuum Outside the
  Sphere`_);
- the contact hyperfine term, when a ``Hyperfine coupling`` is entered, from
  the moments of the contact shell set in ``Contact shell…`` (see
  `The Contact Term`_ and :ref:`Choose the contact shell
  <magnetic-fields-contact-shell>`);
- the demagnetizing field for commensurate finite-field calculations and
  incommensurate sampled distributions, exposed as none, sphere, infinite plate,
  advanced ellipsoid, or advanced rectangular prism;
- the muon-induced distortion correction of the dipolar and contact terms, when
  the selected site requests it (see :ref:`Apply muon-induced distortion corrections <magnetic-fields-distortion-corrections>`).

Dipolar tensors from selected magnetic-ion positions and the nuclear-relaxation
distortion correction are available through their own dialogs.

.. _magnetic-fields-continuum:

The Continuum Outside the Sphere
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The lattice sum covers the ions inside a sphere of radius :math:`R` around the
muon; the ions outside it are treated as a magnetised continuum. For one Fourier
mode :math:`\mathbf{M}\, e^{i\mathbf{q}\cdot\mathbf{r}}` of the magnetisation, the
continuum outside the sphere gives at its centre

.. math::

   \mathbf{B}_\mathrm{out} =
   -\mu_0 \left(3\hat{\mathbf{q}}\hat{\mathbf{q}} - 1\right)\cdot\mathbf{M}\,
   \frac{j_1(qR)}{qR},

where :math:`j_1` is the spherical Bessel function of order one. It follows from
integrating the dipolar kernel :math:`(3\hat{\mathbf{r}}\hat{\mathbf{r}} - 1)/r^3`
over :math:`r > R` against the plane-wave expansion of
:math:`e^{i\mathbf{q}\cdot\mathbf{r}}`: only its :math:`l = 2` term survives the
angular integral, and :math:`\int_{qR}^\infty j_2(t)\,dt/t = j_1(qR)/(qR)`
(M. Abramowitz and I. A. Stegun, *Handbook of Mathematical Functions*, §10.1).

``muesr`` reports the ``+1`` part alone: its Lorentz field is :math:`\mu_0/3`
times the mean moment density inside the sphere, which for the same mode is
:math:`\mathbf{B}_\mathrm{Lor} = \mu_0 \mathbf{M}\, j_1(qR)/(qR)`. MuFinder adds
the rest, :math:`-3\hat{\mathbf{q}}(\hat{\mathbf{q}}\cdot\mathbf{B}_\mathrm{Lor})`,
for every Fourier component on both the commensurate and distribution
paths, so the reported ``Lorentz`` term is
:math:`(1 - 3\hat{\mathbf{q}}\hat{\mathbf{q}})\cdot\mathbf{B}_\mathrm{Lor}`. Here
:math:`\mathbf{q}` is the shortest wavevector equivalent to the component's,
since on the lattice a mode at :math:`\mathbf{q}` is the same as one at
:math:`\mathbf{q} + \mathbf{G}` for any reciprocal lattice vector
:math:`\mathbf{G}`. At a zone-boundary point, where several shortest
wavevectors tie, their :math:`\hat{\mathbf{q}}\hat{\mathbf{q}}` are averaged; the
Lorentz field of such a short-period mode is close to zero in any case. A
component at :math:`\mathbf{q} = \mathbf{G}` is uniform:
its field from outside the sphere is the demagnetizing field of the sample
shape (see :doc:`magnetic_fields`).

The added term vanishes for moments perpendicular to :math:`\mathbf{q}`, so
helices and transverse spin-density waves are unchanged. It matters for a moment
component along :math:`\mathbf{q}`, as in a longitudinal spin-density wave or a
cycloid, when the period is not small next to :math:`R`. In the long-wavelength
limit a longitudinal mode in a cubic environment gives
:math:`-2\mu_0 \mathbf{M}/3` and a transverse one :math:`\mu_0 \mathbf{M}/3`.
With the term, the field no longer depends on the sphere radius. The test suite
checks this for a 292 Å spin-density wave, cycloid and helix on a simple cubic
lattice against a sum over whole lattice planes, which needs no sphere: the
fields agree within 1 % for radii of 40 Å to 200 Å.

How the field divides between the lattice sum and the continuum still depends on
:math:`R` for such a mode, even though their sum does not. For that reason a
result whose model has any enabled component at ``q != 0`` shows the two as one
``Dipolar (incl. Lorentz)`` term (see `Field Terms`_).

.. _magnetic-fields-contact-term:

The Contact Term
~~~~~~~~~~~~~~~~

The muon also sees the spin density that the magnetic ions polarise at its own
site, the Fermi contact field (Schenck, 1985). MuFinder follows ``muesr``'s
model of it, in which the contact field is set by the moments of the muon's
nearest magnetic ions:

.. math::

   \mathbf{B}_c = \frac{2\mu_0}{3}\,\mu_B\,A\,\bar{\mathbf{m}},
   \qquad
   \bar{\mathbf{m}} = \frac{\sum_i \mathbf{m}_i / r_i^3}{\sum_i 1/r_i^3}.

The sum runs over the contact shell: the ``Contact neighbours (nnn)`` nearest
magnetic ions closer than the ``Contact radius``. :math:`A`, the ``Hyperfine
coupling`` in Å\ :sup:`-3` per μB, is an input, fitted to a measured field
(as Amato *et al.*, 2014, do for MnSi) or computed by
:doc:`/user_guide/hyperfine_coupling`. An ion counts as magnetic when it carries
a moment in any component of the model.

**Ties across the edge of the shell.** The lattice sum keeps the ``nnn`` ions
with the smallest :math:`r^3` in the order it meets them, and a later ion at the
same distance never replaces an earlier one. Ions that are equidistant in exact
arithmetic differ in the last bits of their computed distances, and those bits
change with ``Cells along``. So when the shell's last places split a set of
tied ions, which of them the sum keeps changes with the size of the sum, and if
their moments differ, so does the contact field. In B2 FeMn (``a = 2.868 Å``,
Fe 2 μB up at the corner, Mn 2 μB down at the body centre) the tetrahedral site
``(1/2, 1/4, 0)`` has two Fe and two Mn at 1.603 Å. With a coupling of
-0.5 T/μB its contact field along ``c`` is, in mT:

.. list-table::
   :header-rows: 1

   * - ``nnn``
     - 20 cells
     - 21 cells
     - 50 cells
     - 100 cells
   * - 1
     - -1000
     - +1000
     - +1000
     - -1000
   * - 2
     - -1000
     - 0
     - 0
     - -1000
   * - 3
     - -333
     - -333
     - +333
     - -333
   * - 4
     - 0
     - 0
     - 0
     - 0

MuFinder keeps the backend's rule, so its fields agree with ``muesr``, and
warns instead. Ions within :data:`~mufinder.science.magnetic_fields.CONTACT_SHELL_TIE_TOLERANCE_ANG`
(10\ :sup:`-3` Å) of the shell's last place count as tied. When the shell keeps
only some of them and their moments differ at some phase of the order, ``Calculation
settings`` and the result name the tied ions and the ``nnn`` that includes them
all. Tied ions with equal moments need no warning: any choice among them gives
the same field, as in a ferromagnet, or at MnSi's site I, whose three nearest
Mn share one phase of the helix.

**One shell for every component.** The backend averages over the ions of one
lattice sum. An order summed in several (components at different wavevectors,
the separately sampled components of a distribution, or a component split into
circular helices) would get one full average per sum, added together. Whenever
more than one sum contributes, MuFinder therefore takes the shell once, over
every magnetic ion, and averages each component's moments over it with one
normalisation; for a single sum it uses the backend's own contact field. At the
B2 octahedral site ``(1/2, 0, 0)``, whose shell is the two Fe at 1.434 Å, the
Fe and Mn components summed separately would give -1000 mT from the Fe plus
+1000 mT from the four Mn at 2.028 Å; the shared shell gives -1000 mT on every
path, as the commensurate sum of the merged components does. The test suite
checks that the shared shell reproduces the backend's contact field, phase by
phase, whenever every sum sees the same shell.

.. _magnetic-fields-field-terms:

Field Terms
~~~~~~~~~~~

Selecting a commensurate result row lists, under the results table, the terms
that sum to its field: ``Dipolar``, ``Lorentz``, ``Contact``,
``Demagnetizing``, ``Distortion correction`` (only for corrected rows) and
``Applied``, each as ``Bx (T)``, ``By (T)``, ``Bz (T)`` and ``|B| (T)``, followed
by their ``Total``. A newly calculated or restored commensurate result selects
its first row. With several rows selected, the first selected row is shown. A
saved result that stores only its total asks for a recalculation instead.

When any enabled component of the model has ``q != 0`` (not a reciprocal
lattice vector), the ``Dipolar`` and ``Lorentz`` rows are replaced by one
``Dipolar (incl. Lorentz)`` row, their sum, because only the sum is independent
of the sphere radius (see `The Continuum Outside the Sphere`_). This applies to
commensurate and distribution rows. A model whose components are
all uniform keeps the two rows, and so does a saved result that does not record
whether its model is modulated.

Selecting a distribution row lists the same terms without a separate distortion
correction, which a corrected distribution includes in its dipolar and contact
terms, under the headings ``Mean Bx (T)``, ``Mean By (T)``, ``Mean Bz (T)``
and ``RMS |B| (T)``: the mean vector of each term over the phase samples and
its root-mean-square magnitude :math:`\sqrt{\langle |\mathbf{B}_\text{term}|^2
\rangle}`. The means sum to the ``Total`` mean, and the ``Total`` RMS is that
of ``|B|``. Both columns are needed: over the phases of a helix the dipolar,
Lorentz and contact terms each average to nearly zero while every sample
carries a large field, and only the RMS shows its size. The demagnetizing and
applied terms are the same at every phase, so their mean is the vector and
their RMS its length. The selected row's convergence checks (see `Convergence
Checks`_) follow the table. A distribution saved without its terms shows its
checks and asks for a recalculation instead.

The results table and the term breakdown show fields to six significant
figures. A component no larger than 10\ :sup:`-12` T, or than 10\ :sup:`-9` of
its row's magnitude, is rounding noise from the lattice sum and shows as ``0``,
and no cell shows ``-0``. For a distribution row the magnitude is the mean
``|B|``. The saved result keeps the calculated values unrounded.


.. _magnetic-fields-worked-examples:

Worked Examples
---------------

The ferromagnet is bcc iron and the helix is MnSi. The antiferromagnet uses one
magnetic ion of 1 μB in a simple cubic cell with ``a = 3 Å``. All use the fixed
100 Å summation sphere with plane-height cells (and MnSi uses a contact shell of
its three tied nearest Mn, ``Contact neighbours (nnn)`` = 3). Positions
are fractional. Each number comes from the calculation and is pinned by
``tests/science/test_magnetic_fields.py``.

Ferromagnet
~~~~~~~~~~~

bcc iron has ``a = 2.868 Å`` with Fe at ``(0, 0, 0)`` and ``(1/2, 1/2, 1/2)``
and 2.2 μB per Fe along ``c``. The bulk magnetisation is
:math:`\mu_0 M = 2.174` T, so the continuum Lorentz field :math:`\mu_0 M / 3`
is 0.7246 T along ``c``; MuFinder reports 0.7245 T (0.724549 T) because
``muesr`` counts the ions inside a finite 100 Å Lorentz sphere. With
``Demagnetizing field`` set to ``Sphere`` the demagnetizing term is -0.7246 T
(-0.724555 T), and the Lorentz and demagnetizing terms sum to -0.000006 T
(cancelling to better than 0.01 mT), the finite-sphere difference. With
``Infinite plate`` it is -2.1737 T, and the two sum to -1.4491 T. Because the
100 Å sphere sits strictly inside its odd plane-height cell box
(``73 x 73 x 73`` cells for bcc Fe), symmetry-equivalent sites agree to better
than :math:`10^{-13}` T and vanishing components print as ``0``.

The two interstitial sites of the bcc lattice have a dipolar field that depends
on how the site's symmetry axis lies relative to the moment. Each site's field
along ``c`` is:

.. list-table::
   :header-rows: 1

   * - Site
     - Axis along ``c`` (T)
     - Axis along ``a`` or ``b`` (T)
     - Mean of the equivalent sites (T)
   * - Octahedral ``(1/2, 0, 0)`` (6b)
     - +1.85 (2 of 6 sites)
     - -0.93 (4 of 6)
     - 0
   * - Tetrahedral ``(1/2, 1/4, 0)`` (12d)
     - -0.53 (4 of 12)
     - +0.26 (8 of 12)
     - 0

The dipolar tensor of each site is traceless and uniaxial. At the octahedral
site ``(1/2, 0, 0)`` it is ``diag(0.8419, -0.4210, -0.4210)`` T/μB, with its axis
along ``a``, and at the tetrahedral site ``(1/2, 1/4, 0)`` it is
``diag(0.1194, -0.2387, 0.1194)`` T/μB, with its axis along ``b``. Multiplied by
the 2.2 μB moment and the ``c`` component of the moment direction, the ``zz``
element gives the field in the table. A muon that visits every equivalent site
of a sublattice sees none of it on average: the mean of the dipolar field over
the equivalent sites is zero.

A ``Hyperfine coupling`` of -0.5045455 T/μB gives a contact field of -1.11 T,
the value measured at low temperature, because ``muesr`` takes the contact field
from the moments of the muon's two nearest Fe. It points against the moment. At
the octahedral site with its axis along ``a``, the dipolar (-0.9260 T), Lorentz
(+0.7245 T) and contact (-1.1100 T) terms sum to -1.3115 T with no demagnetizing
field, and to -2.0360 T with ``Sphere``. A ``Measured bulk magnetisation`` of
2.0 μB per Fe changes the demagnetizing term of a sphere to -0.6587 T and that
total to -1.9702 T.

A-type antiferromagnet
~~~~~~~~~~~~~~~~~~~~~~

With ``q = (0, 0, 1/2)`` the ``ab`` layers alternate along ``c`` and the
Lorentz field vanishes. At the body centre the two neighbouring layers cancel,
so the field is zero. The face centre ``(1/2, 1/2, 0)`` sees -0.5493 T and the
edge centre ``(1/2, 0, 0)`` -0.8003 T along ``c``.

Incommensurate helix
~~~~~~~~~~~~~~~~~~~~

B20 MnSi (space group P2\ :sub:`1`\ 3, ``a = 4.558 Å``) has Mn and Si at the 4a
positions with ``x = 0.138`` and ``x = 0.845``. Below about 29 K the Mn moments
of 0.385 μB turn in the plane perpendicular to ``q = (0.0147, 0.0147, 0.0147)``
r.l.u., a left-handed helix of period about 18 nm that is incommensurate with the
lattice. The muon site is 4a with ``x = 0.532``, whose four positions in one
magnetic domain are site I on the propagation axis and sites II to IV, which are
equivalent to one another (Amato *et al.*, 2014). The worked example
:doc:`/user_guide/examples/mnsi` builds the model step by step.

For one wavevector the sampled field traces an ellipse,
:math:`\mathbf{B}(\theta) = \cos\theta\,\mathbf{B}_0 + \sin\theta\,\mathbf{B}_{90}`,
so :math:`p(|B|)` runs between the two semi-axes and peaks at both ends. On the
axis the ellipse is a circle and the distribution a single line: site I gives
88 mT. Sites II to IV span 90 mT to 207 mT. These include a contact term, the
``Hyperfine coupling`` of -0.505 T/μB times the moments of the muon's nearest
Mn; the sampled distribution applies it at every phase just as a commensurate
field does. The dipolar field alone gives 107 mT at site I and 48 mT to 104 mT
at sites II to IV. The helix's sense matters at sites II to IV, which are not
on the axis: the right-handed helix of the same moment spans 86 mT to 209 mT,
while site I is unchanged.

.. figure:: ../_generated/screenshots/mnsi_field_distribution.webp
   :alt: The field-distribution density plot of the four MnSi muon sites: a
         marked vertical line at 0.088 T (weight 1/4), one merged curve for the
         three equivalent continua from 0.090 T to 0.207 T, and the site-average
         density in inverse tesla.

   ``Open distribution plot`` for the four 4a sites of the MnSi helix. The
   marked vertical line is site I; the other three curves coincide and are
   merged in the legend alongside the site-average probability density.

References
----------

- A. Amato, P. Dalmas de Réotier, D. Andreica, A. Yaouanc, A. Suter, G.
  Lapertot, I. M. Pop, E. Morenzoni, P. Bonfà, F. Bernardini and R. De Renzi,
  Understanding the μSR spectra of MnSi without magnetic polarons, Phys. Rev.
  B **89**, 184425 (2014),
  https://doi.org/10.1103/PhysRevB.89.184425.
- A. Schenck, *Muon Spin Rotation Spectroscopy: Principles and Applications in
  Solid State Physics* (Adam Hilger, Bristol, 1985).
