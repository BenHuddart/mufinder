# Reviewing a MuFinder change

This page is for whoever reviews a pull request, person or agent, and for the author who
answers the review. `AGENTS.md` holds the rules a change follows; this page says what a
review reports, what the author does with each finding, and when the review stops.

## Why there is a bar

An open-ended review of a large diff always finds something, and every fix adds code and
text for the next review to find more in. A review that reports everything and an author
who fixes everything never converge, and the change grows past what was asked for. So a
review here has a bar for what it reports and a fixed number of rounds.

## What the review is for

The harness, the linter and CI own every rule that can be stated as a pattern: layering,
shared homes, styling, UI text case, confirmations, constants. Do not report those. If you
see such a rule broken and the gates passed, report it once as a gap in the harness.

The review covers what no test can decide: whether the change is correct, and whether it
is in proportion to what was asked. It may also suggest a better way to do the same thing,
under *Suggestions* below.

## Before you start

- Read the pull request body: what the change is for, what it leaves out, the limits it
  accepts, and the decisions already taken. These are settled; do not reopen them.
- The baseline is `main`. Behaviour that is the same on `main` is not a finding against
  this change.
- If the body does not say what the change is for or what it leaves out, make that your
  first finding and do not guess.

## What to report

Read anything you need to. Report a problem only when it is one of these:

1. **Regression.** Something that works on `main` and the diff breaks.
2. **Wrong result.** A number, a verdict or a rendered CASTEP input that the change
   produces and that is incorrect on a realistic input.
3. **Lost work.** Data loss, a saved project that no longer loads or loads differently, a
   crash or a hang.
4. **False statement.** Text on screen or in the docs that says something the code does
   not do.
5. **Not what it says.** The change does not do what its description claims.
6. **More than was asked.** Code, options, guards or text that the stated change does not
   need; a new widget or `MainWindow` test for behaviour a lower-layer or standalone-harness
   test already decides; per-widget or per-window tests duplicating a shared baseline or
   harness rule; or superseded point-fix tests left behind when a rule is promoted into a
   baseline or harness.
7. **Poor scaling.** See *Performance* below (including oversized test fixtures or
   `time.sleep` waits in tests).

Do not report:

- an edge case the pull request lists as an accepted limit;
- a wish for more guards, more options or more caveats in app text;
- style, naming or layout that the tools already decide;
- a missing test, unless it is for behaviour you are reporting under the list above.

## How to report

- At most five findings, most serious first. "Nothing clears the bar" is a normal result;
  say so plainly.
- For each: the file and line, the input or steps that trigger it, what happens, what
  should happen, and which of the seven kinds it is.
- Problems that are the same on `main` go in a separate list headed "Also on main", one
  line each. They become issues, not fixes in this change.

## Suggestions

A finding says the change is wrong. A suggestion says it works, but there is a better way
to do what it does: a better algorithm, less work, or a simpler design. List suggestions
under their own heading, after the findings, in the first round only. Give at most two;
"None" is a normal result.

Each suggestion gives:

- the code it replaces, by file and line, and the specific alternative;
- the gain: a measured time or an operation count at a realistic input size, or the code,
  state or concept it removes;
- what it costs or risks, and how to check that the results stay the same.

Leave out a suggestion without a concrete gain, and one that reopens a decision recorded in
the pull request. A cost that the diff makes worse in a way *Performance* lists is a
finding, not a suggestion.

The author gives each suggestion one outcome:

| Outcome | When |
|---|---|
| Adopt | The author has confirmed the gain, behaviour stays the same, and the rewrite stays within the code this change already touches. A speed gain must substantially shorten a wait of more than about 200 ms; a simplification must leave less to maintain. |
| File an issue | It is worth doing, but is larger than this change. |
| Decline | Anything else. Give the reason or the measurement in one line. |

A suggestion never blocks a merge, and its outcome is not argued again in a later round.
The author is judging criticism of their own approach, so whoever merges the change reads
the reasons for the declined ones first.

## What the author does with a finding

| Finding | Action |
|---|---|
| Clears the bar and comes from the diff | Fix it, with a test that fails without the fix, at the lowest layer that shows the problem. |
| Same on `main` | Open an issue. Leave this change alone. |
| Real, but reached only by an unusual route | Document the limit in the user guide or the pull request. Do not add a guard. |
| Asks for more caveats in app text | Decline. The app states a concise verdict; the user guide carries the caveats. |
| Does not clear the bar | Decline in one line. |

Choose the plainest fix. Record the outcome of every finding and every suggestion in the
pull request body under a "Reviews" heading.

Ask the maintainer before fixing when the fix needs a new behaviour rule, reverses a
decision recorded in the pull request, or is larger than the problem it answers.

## Rounds

1. One full review of the change.
2. If the author made fixes or adopted a suggestion, one more review of those commits only
   (`git diff <reviewed commit>..HEAD`). It asks two things: is each one correct, and did
   it break anything. It makes no new suggestions.
3. No further rounds unless the maintainer asks. What remains is listed as follow-ups in
   the pull request.

A change small enough to review in one pass converges; split a large one, and keep moving
code apart from changing its behaviour.

## Performance

Report a performance problem only when the diff does one of these, and name the input
size at which it matters (number of sites, atoms in the supercell, hops, jobs):

- makes the cost grow faster than the input on a project of realistic size;
- repeats on every refresh, repaint or keystroke work that could be done once;
- runs work that grows with the project on the GUI thread;
- slows the test suite with oversized structures, grids or fixtures (such as building a full
  `MainWindow` where a lower-layer or standalone harness suffices), or introduces wall-clock
  `time.sleep` waits instead of deterministic synchronisation (`Event`, `pump_until`).

Measure before fixing. An interaction that stays under about 200 ms on a realistic project
needs no change. When a fix is needed, do less work first; add a cache or a thread only if
that is not enough, since each brings its own bugs. Pin the fix with a test that counts
calls, not one that times them.
