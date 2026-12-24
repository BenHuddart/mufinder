Photo Mode
==========

Photo mode lays a structure out as a figure for a paper. The camera button in the
right-hand corner of every :doc:`/user_guide/structure_viewer` opens it, in a window
of its own, on the structure that viewer shows.

The figure starts with the viewer's atoms, point markers (such as muon sites),
colours, and its ``Cell`` and ``Bonds`` settings, seen from the same side and fitted
to the page. It is a copy: nothing done in Photo mode changes the structure or the
viewer. A marker drawn faintly in the viewer, such as an undistorted position in the
displacement view, is translucent in the figure, and one the viewer draws over the
atoms, such as a hop's end point, is drawn over them here too.

Spin arrows, isosurfaces, slice planes and the lines and arrows a page draws are not
carried over. Every atom is drawn once in the cell, including in a viewer that shows
only the atoms along a path.

The page
--------

The page is white paper of the size the figure has in print. ``Page`` sets its width
and height in mm, from 20 to 400; it starts at 86 × 70 mm, a journal column wide. The
structure keeps filling the same share of the page when the page changes size.

The white is there to show how the figure will look on paper, in the light and dark
appearance alike. It is not part of the figure, whose background is transparent.

The structure
-------------

- Right-drag to rotate the structure, middle-drag to move it on the page, and scroll
  to zoom it about the pointer.
- ``a``, ``b`` and ``c`` look along that lattice vector with the whole structure
  fitted to the page. ``Reset view`` returns to the side Photo mode opened on.
- ``Cell`` shows the unit-cell outline.
- ``Bonds`` shows bonds between neighbouring atoms, found as in the structure viewer.
  Markers have none, and a bond is as translucent as the fainter of its atoms.

Selecting
---------

Click an atom or a bond to select it, and ``Shift``-click to add to the selection or
take away from it. Click empty paper to select nothing. The selection is ringed on the
screen and never exported.

Styles
------

The panel beside the page sets how the figure is drawn:

- ``Atoms`` sets the radius, colour and opacity of a species, of the muons or markers
  that look alike, or of the selected atoms. An atom's own style goes before its
  species'. ``Select all`` selects every atom of the kind chosen.
- ``Bonds`` sets, for each pair of species, the radius, the colour and the longest
  bond. A bond is coloured half by each atom, or in one colour with ``Split between the
  atoms`` off. With ``Automatic`` on, atoms bond by their covalent radii.
- ``Cell`` sets the width and colour of the unit-cell outline, 0.5 pt wide at first.
- ``Finish`` is matt, or glossy with a highlight on every atom and bond.

``Default style`` returns the atoms or bonds chosen to how they were first drawn. For a
species, that includes atoms with a style of their own.

Hiding atoms and bonds
----------------------

``Hide selected``, ``Delete`` or ``Backspace`` leaves the selected atoms and bonds out
of the figure; a hidden atom takes its bonds with it. The structure in the project is
not changed. ``Hidden`` lists what is left out: ``Show`` brings back the entries
chosen, and ``Show all`` every one.

``Undo`` and ``Redo`` step through changes of style, hiding, and the ``Cell`` and
``Bonds`` buttons. The view, the page and the axes are not part of these steps.

The axes
--------

The axes point along the lattice vectors and turn with the structure. Drag them to
move them, or drag their lower right corner to resize them; ``Axes size`` sets their
size in mm. They stay on the page, and shrink if it
becomes too small for them. ``Axes`` shows or hides them. Their letters are
8 pt at any size.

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

``Export PNG…`` saves the page at 600 dpi with a transparent background. The file
records its resolution, so it is placed at the page's size in a document.

The figure is not kept when the window closes: export it first.
