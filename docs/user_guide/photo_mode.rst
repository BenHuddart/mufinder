Photo Mode
==========

Photo mode lays a structure out as a figure for a paper. The camera button in the
right-hand corner of every :doc:`/user_guide/structure_viewer` opens it, in a window
of its own, on the structure that viewer shows.

The figure starts with the viewer's atoms, point markers (such as muon sites), spins,
isosurfaces, colours, and its ``Cell``, ``Bonds`` and ``Spins`` settings, seen from the same side and fitted
to the page. It is a copy: nothing done in Photo mode changes the structure or the
viewer. A marker drawn faintly in the viewer is translucent in the figure, and one the viewer draws over the
atoms, such as a hop's end point, is drawn over them here too.

Slice planes and the lines and arrows a page draws, such as a phonon mode's, are not
carried over. A viewer that shows only the atoms along a path still hands over all of them.

The page
--------

The page is white paper of the size the figure has in print. ``Page`` sets its width
and height in mm, from 20 to 400; it starts at 86 × 70 mm, a journal column wide. The
structure keeps filling the same share of the page when the page changes size. The list
beside them gives it the width of ``One column`` (86 mm) or ``Two columns`` (178 mm).

``Fit page to figure`` trims the page to what is drawn, with a margin of 2 mm, and moves
nothing on it. ``Undo`` does not change the page's size.

The white is there to show how the figure will look on paper, in the light and dark
appearance alike. It is not part of the figure, whose background is transparent.

The structure
-------------

- Right-drag to rotate the structure, middle-drag to move it on the page, and scroll
  to zoom it about the pointer.
- ``a``, ``b`` and ``c`` look along that lattice vector with the whole structure
  fitted to the page. ``Reset view`` looks from the structure viewer's
  default side, also fitted, whichever side Photo mode opened on.
- ``Rotation`` shows the angles the structure is turned by, in degrees, and takes new ones
  (`Exact angles`_). ``Turn by`` sets a step, from 0.1° to 90°, and the arrows beside
  ``x``, ``y`` and ``z`` turn the structure by that much about its own Cartesian axis of that
  name, anticlockwise or clockwise as seen when the axis points at you. Hold an arrow to keep turning.
- ``Cell`` shows the unit-cell outline.
- ``Bonds`` shows bonds between neighbouring atoms, found as in the structure viewer.
  Markers have none, and a bond is as translucent as the fainter of its atoms.

Exact angles
------------

The ``x``, ``y`` and ``z`` angles of ``Rotation`` describe the whole orientation, so the same three
give the same view of another figure whose cell is set the same way. At 0, 0, 0 the Cartesian
x axis points right, y up and z at you. The structure then turns about the page's own
horizontal axis by ``x``, its vertical axis by ``y`` and the line of sight by ``z``, in that order,
anticlockwise when the axis points at you. ASE writes the same view as ``10x,20y,30z``.

Typing an angle, from -360° to 360°, keeps the other two and the zoom. More than one set of angles gives
the same view: after the structure is turned in any other way, ``y`` is shown between -90° and 90°. With
``y`` at either of these, as when looking along the x axis, the ``x`` and ``z`` angles both turn the structure
on the page; the ``Turn by`` arrows turn it any way from there.

The ``Turn by`` arrows turn about axes that move with the structure, not the page's, so a step
about ``y`` or ``z`` can change all three angles. While ``y`` is between -90° and 90°, a step about ``x``
changes the ``x`` angle alone.

The boundary
------------

``Boundary`` in the ``Structure`` tab beside the page sets how much of the crystal is shown: the range
along a, b and c, in cells. It starts at 0 to 1, one cell with both of its faces, so an
atom at a corner shows at all eight. Muon sites and other markers repeat in the same way.

An atom within 0.1 Å of the boundary counts as on it, because relaxed atoms are rarely
exactly on a face. For larger displacements, widen the range a little, for example
from -0.05 to 1.05. A range runs from -10 to 10. The boundary can hold 10,000 atoms at most, or one
cell if that has more; atoms that bonds bring in from outside it are not counted.
``Cell`` outlines one cell whatever the range.

``Bonds across the boundary`` says what to do where a bond leaves the range:

- ``Stop at the boundary`` shows only the atoms within it.
- ``Add the bonded atoms`` adds the atom at the other end of each such bond.
- ``Complete the molecules`` adds the rest of every molecule with an atom within it.
  Atoms whose bonds go on through the whole crystal, as in a framework or a metal, have
  no molecule to complete: they stop at the boundary, and a note names them.

The bonds are those of the ``Bonds`` styles, whether or not bonds are shown: hiding all of
them, or those of one pair of species, neither adds nor removes atoms. When the
boundary changes, the structure keeps filling the same share of the page.

Undistorted positions
---------------------

From ``Analyse displacements`` (:doc:`structural_relaxation_analysis`), the figure also
shows where the atoms were before the muon distorted the structure, taken from the
``Comparison host``. ``Undistorted positions`` in the ``Structure`` tab sets how:

- ``Show`` shows or hides them all.
- ``Opacity`` sets how solid they and their bonds are. It starts at 26%, as in the
  displacement view.
- ``Moved at least`` leaves out the positions of atoms that moved less than this, so the
  figure shows only what the muon changed. It starts at 0.05 Å; at 0 every one shows. The
  distance is the atom's whole displacement, not only the radial part in the plot.

Undistorted atoms bond among themselves and never to the relaxed structure, with one
exception: where an atom's position is left out because it hardly moved, bonds to it go
to the relaxed atom instead.

Each undistorted position stays beside its atom, even through a cell face: it shows
wherever that atom does. A comparison atom with no counterpart in the relaxed structure
always shows.

They have the radius and colour of their species. To change them alone, choose the
species' own entry under ``Atoms``, such as ``O, undistorted``; an opacity set there goes
before the slider's.

Polyhedra
---------

The ``Polyhedra`` tab beside the page draws coordination polyhedra. Choose a kind of atom
under ``Centres`` and tick ``Show``; other kinds can have polyhedra of their own at the same time.

- ``Corners`` is the kind of atom the corners are at, and ``Up to`` how far one may be from
  the centre. They start at a kind that the centre bonds to, and the longest such bond by
  covalent radii, rounded up to 0.01 Å.
- ``Colour`` is that of the atom at the centre, or one of their own with ``Same as the
  centre`` off. ``Opacity`` starts at 40%.
- ``Edges`` draws the edges in a darker shade, as wide as the unit cell's outline. Faces less than
  5° from being in one plane have no edge between them.

A polyhedron shows wherever its centre does, and with all its corners, even where the atoms
there are hidden or outside the boundary. ``Add the bonded atoms`` in the ``Structure`` tab
brings in those outside; hiding the centre atom leaves out its polyhedron. Corners within
0.1 Å of the plane that fits them best, by least squares, make a flat shape, such as the square of a CuO₄ unit. Fewer than three
corners make none.

Undistorted positions have no polyhedra.

Spins
-----

The ``Spins`` tab beside the page is there when an atom of the figure has a spin or a
moment. Each has an arrow through its atom, along its moment; a spin given as one number
points along the Cartesian z axis, up or down by its sign.

- ``Show`` shows or hides every arrow, and the list below it says which kinds of atom have
  them. A hidden atom has no arrow.
- ``Length`` is the length of an arrow for each μB, so arrows can be compared. It starts at
  one that takes the longest arrow well out of its atom. A spin given as one number, in ħ/2,
  counts as so many μB.
- ``Shaft radius`` sets how thick the arrows are.
- ``Colour by direction`` gives arrows that point against the others the ``Opposite`` colour.
  The axis they are compared along is the one most of the moment lies along. Off, all have
  the one ``Colour``.

An arrow is as translucent as its atom. ``Default style`` returns the arrows to how they
were first drawn. Undistorted positions have none.

Isosurfaces
-----------

The ``Isosurfaces`` tab is there when Photo mode was opened from the ``Potential`` tab of the
UEP analysis window (:doc:`uep_workflow`) with an isosurface shown. Choose one by its name and
its level above the minimum of the potential, and set whether to ``Show`` it, its ``Colour``
and its ``Opacity``. It starts as it is in that window. For another level, change it there and
open Photo mode again.

Isosurfaces repeat over the boundary, and are cut off at it. A range that would repeat them to
more than two million triangles is refused.

Selecting
---------

Click an atom or a bond to select it, and ``Shift``-click to add to the selection or
take away from it. Click empty paper to select nothing. The selection is ringed on the
screen and never exported.

Click a label or the legend to select it instead, and ``Shift``-click to add another.

Styles
------

The ``Structure`` tab beside the page sets how the figure is drawn:

- ``Atoms`` sets the radius, colour and opacity of a species, of the muons or markers
  that look alike, or of the selected atoms. An atom's own style goes before its
  species'. ``Select all`` selects every atom of the kind chosen that is shown.
- ``Bonds`` lists each pair of species. Untick a pair to leave its bonds out of the figure,
  and choose one to set its radius, colour and longest bond. Selecting a bond in the figure
  chooses its pair. The ``Bonds`` button above the page shows or hides the bonds of every ticked
  pair. A bond is coloured half by each atom, or in one colour with ``Split between the
  atoms`` off. With ``Automatic`` on, atoms bond by their covalent radii.
- ``Cell`` sets the width and colour of the unit-cell outline, 0.5 pt wide at first.

``Default style`` returns the atoms or bonds chosen to how they were first drawn. For a
species, that includes atoms with a style of their own.

Lighting
--------

``Lighting`` in the ``Structure`` tab lights the whole figure. ``Style`` sets every control
below it, and ``Default style`` returns them to that style:

- ``Soft``, which a new figure starts in, shows the shape of the atoms without highlights.
- ``Studio`` adds highlights and a light from behind, for the most depth.
- ``Dramatic`` has one strong light from the side. The dark sides hide some of the colour.
- ``Matt`` is nearly even in colour.
- ``Glossy`` is a little deeper, with a small highlight on every atom and bond.

To adjust a style:

- ``Light from`` is where the light comes from. Drag the dot over the ball, or move it with
  the arrow keys: at the ball's middle the light is in front of the page, and at its edge
  beside it. The light keeps its side of the page as the structure turns.
- ``Shadows`` is how dark the side away from the light gets.
- ``Highlights`` is how bright the shine is, with none at 0%.
- ``Contact shading`` darkens atoms and bonds where they are close to other atoms, wherever
  the light is. It tells large atoms that overlap apart. Atoms do not cast shadows on each
  other. With thousands of atoms, changing it, or the place, size, opacity or number of
  the atoms or bonds, takes longer unless it is 0%.

Polyhedra, spin arrows and isosurfaces are lit in the same way, but have no contact shading.
The legend's spheres are shaded in the same style, more simply, and the axes always look the
same.

Legend and labels
-----------------

The ``Text`` tab beside the page holds the figure's text. ``Font`` and ``Size`` set it for
the legend, the labels and the letters of the axes: any font installed, 8 pt at first.

``Legend`` shows a sphere and a name for each kind of atom the figure draws, one below
another or side by side. Untick a kind to leave it out, and use ``Move up`` and ``Move
down`` to put them in another order. The field below the list names the kind chosen;
clear it for the default name. Muons are named ``μ``, or ``μ(1)``, ``μ(2)`` where they
differ in colour: add the charge state yourself, as in ``μ^+(1)``.

There are two kinds of label:

- ``Label selected atoms`` names each selected atom beside it. The label follows its atom
  as the structure turns, moves and grows, and shows only while the atom does. It has the
  legend's name, and changes with it, until ``Same as in the legend`` is off.
  ``Arrow to the atom`` draws an arrow from the text to the atom's edge, if there is room between them, and
  ``Same as the atom`` gives it the atom's colour.
- ``Add text`` puts a line of text on the page, such as ``(a)``. It keeps its place
  between the page's edges when the page changes size.

A label is black at first and has the figure's text size until it gets its own. Labels lie
over the structure, even when their atom is behind others.

These marks work in every name and label, and the buttons below each field add them for
the characters selected:

.. list-table::
   :header-rows: 1

   * - Typed
     - Drawn
   * - ``Ru_2``, ``CO_{12}``
     - the next character, or all in the braces, lowered
   * - ``μ^+``, ``Fe^{3+}``
     - the same, raised
   * - ``*T*_N``
     - what is between the stars in italics
   * - ``\_``, ``\^``, ``\*``
     - the character itself

Drag a label or the legend to move it. Arrow keys move what is selected by 0.5 mm, or 0.1 mm
with ``Shift``. ``Align`` lines the selected text up with each other, or one by itself with
the page. Double-click a label to change its text. ``Remove label``, ``Delete`` or
``Backspace`` removes the selected labels, once confirmed.

Hiding atoms and bonds
----------------------

``Hide selected``, ``Delete`` or ``Backspace`` leaves the selected atoms and bonds out
of the figure; a hidden atom takes its bonds with it. The structure in the project is
not changed. Each image of an atom in another cell is hidden or styled by itself, and
listed with that cell, as in ``#2 Co (1, 0, 0)``. ``Hidden`` lists what is left out: ``Show`` brings back the entries
chosen, and ``Show all`` every one. To hide every bond between two species, untick their
pair under ``Bonds`` instead (`Styles`_).

``Undo`` and ``Redo`` step through every change to how the figure is drawn and to its text,
the ``Cell``, ``Bonds`` and ``Legend`` buttons included.
A slider dragged, or moved with an arrow key held down, is one step.
The view, the page and the axes are not part of these steps.

The axes
--------

The axes point along the lattice vectors and turn with the structure. Drag them to
move them, or drag their lower right corner to resize them; ``Axes size`` sets their
size in mm. They stay on the page, and shrink if it
becomes too small for them. ``Axes`` shows or hides them. Their letters
have the size and font of the figure's text.

Looking closer
--------------

Zooming the page changes only how close you look at it, never the figure:

- pinch, or hold ``Ctrl`` (``Cmd`` on macOS) and scroll, to zoom about the pointer;
- ``Zoom in`` and ``Zoom out`` zoom about the middle of the window;
- ``Fit page`` (``Ctrl+0``) shows the whole page, and keeps it whole as the window is
  resized;
- ``Actual size`` (``Ctrl+1``) shows the page at its size on paper, going by the size
  the screen reports.

Middle-drag or scroll outside the page to move a page larger than the window.

Exporting
---------

``Export…`` asks for a format, a resolution and a background, and then where to save the
page:

.. list-table::
   :header-rows: 1

   * - Format
     - What it holds
   * - ``PDF``
     - The structure and the axes' arrows as images, the rest as vectors: text, legend
       and labels stay sharp at any size. The fonts are included.
   * - ``SVG``
     - The same, with text that can be edited in a drawing program. The fonts are not
       included, so another computer needs them to show the text alike.
   * - ``PNG``, ``TIFF``
     - The whole page as one image. The file records its resolution, so it is placed at the
       page's size in a document.

The resolution is 300, 600 or 1200 dpi. A large page at a high resolution is drawn in
pieces, which takes a few seconds and can be cancelled. A page of more than 200 million
pixels, such as 400 × 400 mm at 1200 dpi, is refused.

The background is transparent. ``White background`` fills the page with white, for a journal
that takes no transparency. The page of a PDF is rounded to a whole point, 0.35 mm.

Photo album
-----------

``Save to album`` keeps the figure in the project. It asks for a name the first time, and
after that saves the photo again under the same name. Closing Photo mode with changes not
saved asks whether to ``Save``, ``Discard`` or ``Keep editing``. Without an open project
there is no album, and the figure is lost when the window closes.

``Photo album``, below ``Journal`` in the navigator, lists the project's photos with their
name, the page each was made from and the date it was last saved:

- ``Open``, a double-click or Enter opens a photo in Photo mode as it was saved. ``Undo``
  starts afresh.
- ``Rename…``, ``Duplicate`` and ``Export…`` work without opening it.
- ``Open source page`` shows the page the photo was made from.
- ``Delete``, or the Delete key, deletes the photos selected, after asking.

A photo has its own copy of the structure, so it stays as it is when the project's structure
changes or is removed.

Out-of-date photos
~~~~~~~~~~~~~~~~~~

A photo remembers the structure and the muon sites it was made from. The album and Photo
mode compare them with the project each time they open, and say ``Out of date`` if the
structure's atoms have moved, or been added or removed, or if one of the photo's muon sites
has moved. New spins count only where the figure's arrows are the structure's own spins, and
not moments that a page worked out. A new name or a muon site found since then does not make
a photo out of date. ``Source deleted`` means that a structure or a site is no longer in the
project; the photo can still be edited and exported.

``Update figure``, in Photo mode, moves the atoms and sites to where the project has them
now. The view, the page, the text and every style stay. Atoms are recognised by element and
by the nearest position, up to 1.5 Å away, so styles follow them if their order has changed.
If changes were made to atoms that are gone, Photo mode names them and asks first. ``Undo``
takes an update back, and the photo in the album changes only when it is saved.

Photo mode says when a figure is not linked to the project, or some of its atoms or markers
are not. This is so where the project has nothing saved with the same elements at the same
places: a supercell being previewed, a frame of a vibration, the ends of a hop, a minimum in
the UEP pages, or a site shown at a symmetry copy of its position. Those are never reported
as out of date, and an update leaves them where they are in the cell. The atoms of the host in the UEP analysis
window are linked to the structure its job was set up on, unless the job ran on a
supercell of it. The same goes for isosurfaces: an update
keeps them as they were calculated, stretched with the cell if that has changed.
