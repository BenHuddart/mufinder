Branding
========

MuFinder presents muon-site discovery as an expedition. The compass logo is the
core metaphor: the muon symbol sits at the centre and its spin is the compass
needle. The interface should read as a field notebook for computational
science: confident about direction, clear about progress, and never a
decorative period piece.

Principles
----------

1. The journey is the interface: the project is a route through workflow
   stages.
2. Completion is earned and marked, never implied.
3. Compass and map motifs guide navigation; they frame the data, not obscure
   it.
4. Styling is tactile but practical. No novelty textures or ornamental clutter
   that harms readability.
5. The light theme is a field notebook; the dark theme is a night expedition.

Logo
----

The red muon sits on the compass dial. Its spin forms the single black
needle pointing northeast. The lettering is outlined in the SVGs, so
viewing the logo requires no installed fonts.

Choose the drawing for the output size in pixels.

* **64 px and up** — ``branding/mufinder_logo.svg`` is the master for the
  welcome page, splash screen, documentation and large desktop icons.
* **32–63 px** — ``branding/mufinder_logo_small.svg`` keeps the letters,
  arcs and diamonds with heavier strokes.
* **Below 32 px** — ``branding/mufinder_logo_tiny.svg`` uses four short
  marks in place of the letters and omits the arcs and shadow.

Windows and Linux use the transparent circular mark. On macOS the compass
sits on a rounded parchment square (``branding/macos_tile.svg``). Only the
desktop icon uses this tile.

After editing the SVGs, run ``make logos`` and commit the generated PNG,
ICO and ICNS in ``src/mufinder/assets/`` with the drawings.
The documentation uses the master SVG and the ICO favicon. The Windows
installer uses the same ICO, and the macOS bundle uses the ICNS
with standard and Retina representations.

Widgets use ``mufinder.branding.logo_path()`` for the 1024 px PNG and
``mufinder.branding.app_icon()`` for the multi-size desktop icon.

Colour
------

``mufinder.app.theme`` is the single home for colour. ``light_palette()`` and
``dark_palette()`` define the tokens below, and widgets read them from
``current_palette()`` rather than hard-coding colours or carrying one-off
stylesheets.

.. list-table::
   :header-rows: 1
   :widths: 22 39 39

   * - Token
     - Light: field notebook
     - Dark: night expedition
   * - ``bg_primary``
     - Parchment main background
     - Deep navy main background
   * - ``bg_surface``, ``bg_surface_alt``
     - Lighter card and control surfaces; alternating rows
     - Raised navy surfaces; alternating rows
   * - ``border``
     - Warm notebook-rule brown
     - Slate divider
   * - ``text_primary``, ``text_muted``
     - Dark ink; muted brown secondary text
     - Warm cream; muted secondary text
   * - ``text_disabled``
     - Faded brown text of a disabled control
     - Dimmed text of a disabled control
   * - ``accent``, ``accent_hover``, ``accent_pressed``
     - Compass red
     - Lantern amber
   * - ``seal_gold``
     - Completion seals and milestone marks
     - Completion seals and milestone marks

Semantic colours (``success``, ``warning``, ``danger``) and the job-state
colours (``status_*``) live in the same palettes. Text labels sit on
transparent backgrounds unless a component needs its own surface.

Both themes hold these contrast ratios against ``bg_primary``, ``bg_surface``
and ``bg_surface_alt``, and ``tests/app/test_theme.py`` checks each token:

- Text, the semantic and job-state colours, and ``accent`` and
  ``accent_hover`` (drawn as text on hover) reach 4.5:1.
- ``border``, ``seal_gold`` and ``accent_pressed`` reach 3:1, the floor for a
  control's edge and other graphics. A table's grid lines are decoration and
  are drawn at half the border's strength; its frame keeps the full border.
- ``text_disabled`` is exempt from 4.5:1 and keeps 3:1. It is fainter than
  ``text_muted``, so a disabled control reads apart from a hint or caption.
- A highlighted menu item and a ticked box draw their text and check in
  ``text_on_accent()``, whichever of the two surfaces reads better on the accent.
- A selected row of a table, tree or list is tinted with ``selected_row_fill()``
  and marked by an accent bar at its left edge. Each cell keeps its own text
  colour, and the tint is weaker in the dark theme so that text and job-state
  colours reach 4.5:1 on it in both. A striped table also underlines the row, a
  cell that is selected on its own carries its own bar, and a row number shown
  beside the cells takes the same tint and bar.

Tooltips take ``bg_surface`` and ``text_primary`` in both themes, whatever the
desktop's own tooltip colours.

Typography
----------

MuFinder bundles its fonts in ``src/mufinder/assets/fonts`` and registers them
with Qt before they are first used, so typography is the same on every
platform:

- Headings use Fraunces (``heading_font_family()``), falling back to Playfair
  Display, Libre Baskerville and Georgia.
- Body text and controls use Inter (``body_font_family()``), falling back to
  Helvetica Neue and Arial.
- Plots use Inter too, falling back to DejaVu Sans for a symbol it lacks and for
  italic variables.

Hero and major section headings use the serif; controls and dense scientific
content use the sans-serif. Copy is plain and actionable.

Scales
------

``mufinder.app.theme`` holds the scales. Every font size, padding and corner
radius in its stylesheets comes from them:

.. list-table::
   :header-rows: 1
   :widths: 22 39 39

   * - Scale
     - Steps (px)
     - Used for
   * - ``TYPE_SCALE``
     - ``caption`` 11, ``body`` 13, ``emphasis`` 15, ``section`` 18, ``page`` 28
     - Font sizes. The application font, and so every control and table, is
       ``caption``.
   * - ``SPACING``
     - ``xs`` 4, ``sm`` 8, ``md`` 12, ``lg`` 16, ``xl`` 24
     - Padding, and the margins and gaps of layouts built with the helpers below
   * - ``RADIUS``
     - ``control`` 6, ``card`` 10
     - Corners of controls, tables and tabs; corners of cards and panels

A stylesheet rounds a frame but does not clip what the frame holds, so square
content (a table header, a scroll bar, a page) starts inside the corner's curve:
at least 3 px from the outer edge of a ``control`` corner, and 4 px from that of a
``card`` one. The stylesheet pads tables, trees, lists and tab panes by 2 px inside
their 1 px border for this, which is not a step of ``SPACING``. The
layout of a card gives its content a margin of ``SPACING.xs`` or more. A job table
inside tabs keeps its own frame, and the tab pane draws none. A frame under tabs
has a square top-left corner, where the first tab stands, so that the edge of the
tab runs straight into it; its other corners are round.

A standard push button is 28 px high, so its click target does not depend on a
padding step; larger desktop text grows it. A button in a table row fills its
row, so a table that sizes its rows to their contents does so after adding its
buttons.

A square corner or an absent padding is ``0px``. A round shape takes half its
side (``ROUND_RADIUS``), and a combo box or spin box keeps a gutter for its
arrow buttons, so neither is a step on a scale.

Text follows the desktop: ``type_scale()`` multiplies ``TYPE_SCALE`` by
``text_scale()``, the desktop's general font size over the usual default of
that platform (13 pt on macOS, 9 pt on Windows, 11 pt elsewhere), from 1 up to 2.
A default or smaller desktop font gives the sizes above, so the smallest step is
never under 11 px. The scale is fixed when a theme is applied, so a change of
desktop font takes effect at the next start or change of appearance. Painted
text and a page's own stylesheet keep their pixel sizes until the page is rebuilt.
A width cap on a control that holds text goes through ``scaled_to_text()``.

Layouts take ``page_margins()``, ``card_margins()`` and ``form_spacing()``, or a
``SPACING`` step. A page moves to these when it is next rebuilt; the harness
counts the literal sizes still passed outside ``theme.py``, and that count may
only fall.

Icons
-----

Every icon is from `Lucide <https://lucide.dev>`_ (version 1.8.0, ISC licence,
some icons MIT from Feather): outline glyphs on a 24-unit grid with a 2-unit
stroke and round ends. The files used are bundled in ``mufinder/assets/icons``
with the licence as ``LICENSE.txt``. Each icon is drawn in the text colour of
the current theme, or the disabled text colour on a disabled control; the job
states on the Job Dashboard take their state's colour. The navigator's stage
seals are MuFinder's own marks and are drawn in code.

Pages name an icon by its role (``remove``, ``help``, ``chevron_down``), and
``mufinder.app.icons`` maps the role to a file. To add an icon, copy the Lucide
SVG into ``mufinder/assets/icons`` unchanged and add its role to that map;
removing a row and dismissing a job use the same × (``x``).

Navigation
----------

The workflow reads as an expedition journal:

- The project navigator is the journal index, in three phases. A completed
  stage shows a gold seal with a tick (``workflow_stage_icon``), a stage under
  way a half-filled seal and a stage not started an empty dotted marker; a thin
  rail joins the seals of a phase. The selected row is tinted with the accent
  and marked by an accent bar at its left edge, and the seal keeps its colours.
- The project home is the journal's front page, built from the same cards
  and tables as the workflow pages with no bitmap artwork. The logo and the
  large welcome title appear only on the welcome page, with no project open
  (see :doc:`/user_guide/project_home`).
