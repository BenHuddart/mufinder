<!--
Title: use a Conventional Commits prefix (feat:, fix:, docs:, refactor:,
chore:). python-semantic-release derives version bumps and the CHANGELOG from
merged commit messages, and the squash-merge title becomes that message.

Agents: `gh pr create --body` does NOT apply this template automatically —
GitHub only injects it into the web form. Read this file and follow it when
writing the body.

For small fixes, Why / What changed / Gates is enough — delete empty sections
rather than padding them.
-->

## Why

<!-- The problem or motivation, with evidence (an observed failure, measured
     numbers, behaviour verified against a real CASTEP run). Link related
     PRs. -->

## What changed

<!-- Group by area with bold lead-ins (**Dialog** — …, **Dispatcher** — …),
     not a file list. Say what each piece does, not which lines moved. -->

## Reviewer notes

<!-- Things a reviewer should weigh, not just read:
     - deliberate design decisions and the alternatives rejected
     - deviations from the original brief, and why
     - known limitations (documented, not fixed)
     - adjacent problems noticed but deliberately NOT touched -->

## Reviews

<!-- Each review finding and what was done with it, as REVIEW.md sets out:
     fixed (with the commit), documented as a limit, filed as an issue, or
     declined in one line. List each suggestion too: adopted, filed as an
     issue, or declined with the reason. Say which reviewer ran and how many
     rounds.
     Delete this section if no review ran. -->

## Verification

<!-- What the new tests pin, not just that tests exist. Call out:
     - the lowest owning layer chosen (science, services, workflow, controller, or standalone widget before MainWindow)
     - which existing parametrised or subtest case was extended (or why a new test was needed)
     - any superseded point-fix or retired-shim tests deleted
     - end-to-end checks, invariants under test, and anything verified against real CASTEP output rather than fixtures -->

## Gates

- Focused tests — <files and outcome>
- `make test-unit` — <outcome> (required local test tier for pure non-`app` changes; fast feedback for all changes)
- Local `make test` — <outcome for `src/mufinder/app/`, `tests/conftest.py`, or `tests/support/` changes; N/A for pure non-`app` changes; or omitted for approved autonomous batch>
- CI on current head — <pending or outcome>
- Coverage — <local or CI result, or pending on CI> (≥ 85%)
- `make harness` — clean (layer boundaries, `MainWindow` size/submit handlers, test-pyramid / `MainWindow` / mirroring / factory / slow / `time.sleep` ratchets)
- `make docs` — clean
- `make lint` — clean (ruff check and ruff format --check)
- Docs updated alongside behaviour (the change is incomplete otherwise)
- `docs/compatibility_policy.rst` and `docs/persisted_data.rst` checked for any renamed/removed persisted name
