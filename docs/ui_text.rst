UI text style
=============

These rules cover every string MuFinder shows: buttons, menu items, tabs,
window and dialog titles, message boxes, labels, tooltips, status messages,
progress text and the journal. A message that a service or science module
builds and the app displays follows them too.

Capitalisation
--------------

- **Sentence case everywhere**: buttons, menu items, tabs, group boxes, table
  headers, plot labels, file-dialog filters, window and dialog titles, message
  boxes and labels. Capitalise the first word, proper nouns and mathematical or
  physical symbols only (``Delete supercell``, ``Start again``, ``Total energy
  (eV)``, ``Mean Bx (T)``, ``All files (*)``).
- Proper nouns keep their capitals: product and program names (MuFinder,
  CASTEP, SLURM), abbreviations (UEP, NEB, DFT, MPI, SSH) and the names of
  workflow pages when the text refers to the page (Magnetic Fields, Quantum
  Corrections, Energy Barriers).
- A dialog title names what the dialog works on, not the page, so its words
  are lower case after the first: ``Configure relaxation parameters``,
  ``Inspect NEB parameters``, ``Configure quantum corrections parameters``.
  ``K-point`` keeps its capital K in a title and in a button that shares a
  dialog title's words (``Configure K-point parameters``, ``Examine K-point
  convergence``); in running text and sentence-form buttons it is ``k-point``
  (``Set as project default k-point grid``).
- **CASTEP parameter names** use sentence case, whether written by hand in
  ``mufinder.castep_io.catalog_overrides`` or generated from the keyword name
  in ``mufinder.castep_io.schema`` (``Cutoff energy``, ``Basis precision``,
  ``SCF energy tolerance``, ``K-point MP grid``, ``Phonon k-point MP grid``).
  Acronyms and scientific symbols listed in
  ``mufinder.castep_io.KEYWORD_LABEL_ACRONYMS`` (such as ``MP``, ``XC``,
  ``SCF``, ``NEB``, ``MD``, ``TS``, ``ABC``, ``COM``, ``U``) stay upper case,
  proper nouns in ``KEYWORD_LABEL_PROPER_NOUNS`` (``Cartesian``, ``Hubbard``)
  keep their capitals, and ``kpoint`` / ``kpoints`` render as ``K-point`` /
  ``K-points`` at the start of a label and ``k-point`` / ``k-points``
  mid-label.

Punctuation
-----------

- **Ellipsis.** A command that opens a dialog needing more input ends in
  ``…``, the one-character ellipsis (``Export CSV…``, ``Configure…``); a
  command that acts at once has none. Progress text
  ends in ``…`` too (``Connecting to SCARF…``), and so does text cut short.
  Never write three dots.
- **Status messages** are in the past tense and have no final period
  (``Submitted 3 jobs``, ``Saved project``). They give counts, not names, so
  they fit the bar (``Removed 10 jobs; deleted 7 folders; kept 3``); a box says
  why and lists the names under ``Details``.
- **Tooltips and message text** are full sentences that end in a period. A
  tooltip that only names a value (a column header, ``Relaxed site: Mu-3``)
  stays a label.
- **Menu paths** are written ``Setup > CASTEP`` and ``Setup > HPC clusters``,
  with ``>`` between the levels. A change from one value to another is written
  with ``→`` (``2 terms → 4 terms``), never ``->``.
- **Names** of projects, structures, workspaces and other things the user
  named, and of buttons or options the text refers to, go in single quotes:
  ``Delete analysis 'Fe sites'?``, ``Use 'Go to Analysis' to cluster…``.
  Write referenced UI control and field names through
  ``mufinder.domain.text.quote_control`` so multi-word names use non-breaking
  spaces (``'Check\u00a0now'``) and never wrap in the middle of the name.

Counts
------

A count agrees with its number: ``1 job``, ``3 jobs``. Write it with
``mufinder.domain.text.plural`` (``plural(n, "job")``; pass the plural when it
is not the singular with an ``s``, ``plural(n, "analysis", "analyses")``, or to
make a verb agree, ``plural(n, "job was", "jobs were")``). Never write ``(s)``.

Actions and confirmations
-------------------------

- Accept and confirmation buttons name the action (``Delete supercell``,
  ``Run 6 jobs``, ``Save``), never ``Yes``, ``No`` or ``OK`` for a choice. The
  safe answer is ``Cancel`` and is the default button. Ask through
  ``confirm_destructive`` or ``confirm_choice`` in
  ``mufinder.app.workflow_table_utils``.
- **Dialogs that act name their accept button.** Every dialog that carries out
  an action labels its accept button with that action (``Generate 6 cutoffs``,
  ``Generate 4 grids``, ``Add grid``, ``Add 2 parameters``, ``Generate table``,
  ``Add structure``, ``Add component`` / ``Save component``, ``Add texture`` /
  ``Save texture``, ``Rename``, ``Create workspace``, ``Connect``) and keeps it
  as the default button. Dynamic count labels fall back to the uncounted form
  (``Generate cutoffs``, ``Generate grids``, ``Add parameters``) when nothing
  can be counted and reserve width for the widest count so ``Cancel`` never
  shifts. Single-line text prompts go through ``prompt_text`` in
  ``mufinder.app.workflow_table_utils`` rather than ``QInputDialog.getText``.
  Only pure value-entry editors (``BlockParameterDialog``, ``Hubbard U``,
  ``Edit propagation-vector basis``, ``Per-atom phases``, ``Contact shell``)
  and settings dialogs (``Remote cluster connections``, ``Job script
  template``, ``Project defaults``, ``Configure … parameters``, ``Configure
  Magnetic Fields``) keep ``OK``.
- **Confirming a cancel.** When the action being confirmed is itself a
  cancellation, the safe button is not ``Cancel``, which would share the
  action's word: it says what it does and stays the default and the Escape
  choice. A prompt that only cancels jobs uses ``Don't cancel``
  (``DONT_CANCEL_TEXT`` in ``mufinder.app.workflow_table_utils``), which holds
  whatever an active job is doing; pass it to ``confirm_destructive`` and, for
  a row control's three-way prompt, as ``cancel_label`` to
  ``resolve_target_keys``. A prompt that cancels something
  else, or cancels and dismisses together, names what its safe button keeps
  (``Keep generating``, ``Keep them``). A prompt whose action is not a
  cancellation keeps ``Cancel``.
- **Remove** takes something out of a list or out of the project and keeps its
  files, or asks what to do with them (``Remove rows``, ``Remove cluster``).
- **Hide** leaves something out of a view or a figure and changes nothing else. What is
  hidden stays listed or can be shown again (``Hide selected``, ``Show all``), so it
  needs no confirmation.
- **Delete** destroys saved data or files (``Delete jobs``, ``Delete
  supercell``, ``Delete workspace``). The button and its confirmation use the
  same word.
- **Parameter-row and quantum analysis help buttons** show an icon and no
  text (the info icon beside a parameter's name, the help icon on the quantum
  analysis dialog) and carry an accessible name of the form ``Info on <thing>``
  (``Info on Cutoff energy``, ``Info on Muon's nearest atoms``) so a screen
  reader says what each button explains.

Menus
-----

- Every menu-bar title and every entry or submenu in its menus has a mnemonic,
  the letter after ``&`` (``&File``, ``Re&move imported relaxations…``). The
  letter is unique among the menu-bar titles and within each menu; take the
  first letter unless another entry has it. ``E&xit`` on Windows keeps that
  platform's usual letter.
- Text the user chose, such as a recent project's path, has no mnemonic: write
  each ``&`` in it as ``&&`` so it shows as typed.
- Buttons that MuFinder labels itself, on pages and in dialogs, have no
  mnemonics. Standard dialog buttons (``OK``, ``Cancel``, ``Close``) keep
  whatever the platform gives them.
- ``tests/app/main_window/test_menu_bar_mnemonics.py`` checks the menu bar.

Units and terms
---------------

- Units and symbols are written in one form: ``Å``, ``Å⁻¹``, ``Å³``, ``eV``,
  ``eV/Å``, ``eV/Å²``, ``meV``, ``GPa``, ``cm⁻¹``, ``Ha``; ``ΔE``, ``ΔF`` and
  ``ΔS`` for differences; ``≤`` and ``≥`` for bounds (``ΔF ≤ 0.05 eV/Å``).
  Never ``Ang``, ``1/Ang``, ``eV/Ang``, ``Angstrom``, ``dE`` or ``<=``. A space
  separates the number and the unit (``0.05 Å⁻¹``, ``500 eV``).
- A table header or axis label puts its unit in parentheses after the name
  (``ZPE (eV)``, ``K-point spacing (Å⁻¹)``); a header on two lines
  breaks before the parenthesis.
- A CASTEP keyword's unit is shown through ``unit_display_text`` in
  ``mufinder.castep_io.gui_metadata``, which turns CASTEP's token into the form
  above (``1/ang`` as ``Å⁻¹``, ``eV/ang`` as ``eV/Å``, ``cm-1`` as ``cm⁻¹``) and
  shows a token it does not list as written. ``.cell`` and ``.param`` files, parsed
  output, saved calculation parameters and exported files keep the token, and a
  field where a unit is typed takes CASTEP's token. Text the app builds for
  display and saves as it reads, such as a comparison table's parameter
  differences, is saved in the display form.
- CASTEP's own names keep their form where the app shows CASTEP's output, such
  as ``dE/ion`` in the geometry table; their units follow the rule above.
- Terms are spelled one way: ``k-point``, ``cutoff``, ``supercell`` and
  ``cluster`` (the menu is ``Setup > HPC clusters``).
- **British spelling.** User-facing text uses British spelling with ``-ise``
  endings (``optimisation``, ``optimised``, ``optimiser``, ``demagnetising``,
  ``magnetisation``, ``polarised``, ``normalised``, ``minimisation``,
  ``visualisation``, ``colour``, ``centre``, ``neighbour``, ``behaviour``,
  ``cancelled``, ``grey``) and ``keyword catalogue`` (matching ``Site
  catalogue``). CASTEP keywords and values shown verbatim
  (``GEOMETRYOPTIMIZATION``, ``SPIN_POLARIZED``), file names
  (``castep_keywords.json``, ``keyword_catalog.yaml``), settings keys,
  environment variables, code identifiers, CSS/HTML attributes, Matplotlib
  keyword arguments and CASTEP output strings matched when parsing keep their
  existing spellings. The parameter row label ``Spin polarised`` comes from
  ``mufinder.castep_io.catalog_overrides`` while the CASTEP keyword remains
  ``SPIN_POLARIZED``.
- **Grids and supercells** are written in one form: ``4×4×6`` (the
  multiplication sign ``×``, with no spaces) for k-point grids, supercell
  scalings, repeat counts and box dimensions, and ``Unit cell`` for an
  identity (1×1×1) supercell. Build display strings through ``grid_text``,
  ``dimensions_text`` and ``supercell_text`` in ``mufinder.domain.text``.
  Fields where a grid is typed still accept ``4 4 6``, ``4x4x6`` and ``4×4×6``.
  Persisted identifiers and names — k-point sweep mapping keys (``4x4x6``),
  convergence job names (``kgrid_4x4x6``), default supercell asset labels
  (``2x2x2 supercell``), saved journal provenance descriptions and CASTEP
  input files — keep their existing ASCII form.

Messages about jobs and clusters
--------------------------------

A message that says why a job or a cluster operation went wrong takes this
shape, in this order, and leaves out any part it has nothing for:

1. **Headline**: one short line, the most specific cause known, with no final
   period (``Ran out of memory``). Never raw log text over several lines.
2. **Facts**: short label and value rows (``Run``, ``4 k-points on 32 MPI
   processes``).
3. **What to do**: at most two short bullets, each naming a button or field
   that exists and applies to this job (``more 'Memory per CPU (GB)'``). A cause
   with no useful advice has none.
4. **Details**, collapsed at first: the recorded message in full, the log
   lines that show the cause, and longer explanation. Text moved out of the
   message goes here or into the user guide, never away.

The failed-job dialog is the model: its report is built in
``mufinder.services.failure_diagnosis`` (``FailedJobReport``), and the widget
only lays it out. The Job Dashboard's ``Status`` tooltip is its short form,
from the same module (``failure_tooltip``): the headline, then at most one
next step on one line, naming only an action the row offers.

What not to show
----------------

- Never show internal identifiers: enum values, calculation types, field
  names, UUIDs or ``ui_state`` keys. Show the name the user knows.
- Show CASTEP keywords only where the user needs them, such as the parameter
  Info panel and keyword search.

How it is checked
-----------------

``tests/test_agent_harness.py`` reads every string literal under
``src/mufinder`` (docstrings and ``numpy.einsum`` subscripts excepted) and fails
on ``(s)`` after a word, on three dots, on ``->``, on ``Ang`` and ``Angstrom``,
on ``dE``, ``dF`` and ``dS``, and on `` <= `` and `` >= ``;
``PINNED_UI_TEXT_EXCEPTIONS`` holds the literals that are file text or CASTEP's
own names (``dE/ion``, a CIF's ``Angstrom``). It also checks every multi-word
non-docstring string literal under ``src/mufinder`` for American spellings
(``optimiz*``, ``analyz*``, ``demagnetiz*``, ``magnetiz*``, ``polariz*``,
``normaliz*``, ``minimiz*``, ``visualiz*``, ``color``, ``center``,
``neighbor*``, ``behavior*``, ``canceled``, ``gray`` and ``catalog``), skipping
CSS style declarations, HTML tag attributes, ``re.compile`` patterns and
Matplotlib ``loc=`` / ``color=`` keyword arguments;
``PINNED_BRITISH_SPELLING_EXCEPTIONS`` holds the CASTEP-output and internal
type-name literals that must keep their spelling. It fails, too, when a widget
under ``src/mufinder/app`` shows a keyword spec's ``unit`` without
``unit_display_text``. It fails when any module outside
``mufinder.domain.text`` formats a three-axis grid with an f-string
(``{a}x{b}x{c}``, ``{a} x {b} x {c}``, ``{a} × {b} × {c}``, ``{a}×{b}×{c}``)
or an ``x`` / ``×`` ``.join(...)`` call; ``PINNED_GRID_FORMAT_EXCEPTIONS``
pins the persisted names that must keep their ASCII form, each citing
``docs/compatibility_policy.rst``. It also reads every
literal dialog title under ``src/mufinder/app`` (window titles, message boxes,
Qt's file, input and colour dialogs, and the app's helpers that pass a
``title`` on to them) and every literal menu entry, button, tab, group-box
title, table header, non-mathtext plot label and file-dialog / export filter
(including module-level and class-body constants passed to them; CSV export
headers are file text and stay outside this check) and fails on a
word after the first that starts with a capital and a small letter, apart from
proper nouns (and their plurals), mathematical/physical symbols
(``TITLE_SYMBOLS``), single-quoted option or control names, page and panel
names and menu paths. ``PINNED_TITLE_CASE_DIALOG_TITLES``
is empty.
``tests/app/test_parameter_dialog_baseline.py`` checks the parameter dialogs'
titles, which are put together from parts, with no page-name exception, and
``tests/app/test_job_table_baseline.py`` checks every visible header of every
registered job table at runtime. ``tests/test_agent_harness.py`` also checks
that every dialog class under ``src/mufinder/app`` building a
``QDialogButtonBox`` with ``StandardButton.Ok`` either renames that button (or
inherits a parent's rename or allow-listing) or is listed in
``VALUE_DIALOGS_KEEP_OK`` (the value-entry and settings dialogs above), and
forbids static ``QInputDialog.getText`` and ``QInputDialog.getItem`` calls
outside ``workflow_table_utils.py``. The other rules are kept in review;
:doc:`/quality_and_automation` lists the harness checks.
