"""Shared wording for the state of the CASTEP keyword catalog.

Several places tell the user which keyword metadata the session is running on:
the status bar, the CASTEP setup dialog, the parameter dialog, and the warnings
shown at startup and at submission. They all take their text from here so the
short account of what the limited built-in set means stays consistent. The longer
explanation, with an example, is in ``docs/getting_started/castep_setup.rst``.
"""

from __future__ import annotations

from mufinder.castep_io.schema import (
    OVERRIDE_CATALOG_ORIGIN,
    OVERRIDE_KEYWORDS_JSON_ENV_VAR,
    KeywordCatalogStatus,
)


NO_CATALOG_HEADLINE = "No CASTEP keyword catalogue"
LIMITED_CATALOG_EFFECT = "Some parameters are hidden, and some results may not load."
STARTUP_PROMPT_SUMMARY = f"{LIMITED_CATALOG_EFFECT} Setting it up takes a minute or two."
SUBMISSION_PROMPT_TEXT = "These jobs will be submitted without a CASTEP keyword catalogue."
SUBMISSION_PROMPT_SUMMARY = (
    "Some of their results may not load. Setting the catalogue up first takes a minute or two."
)
CATALOG_SETUP_HINT = (
    "Open Setup > CASTEP to generate the catalogue from your cluster or a local CASTEP, "
    "or to import an existing castep_keywords.json."
)


def catalog_short_label(status: KeywordCatalogStatus) -> str:
    """Return a status-bar sized label for the active catalog."""

    if status.is_starter:
        return "CASTEP keywords: limited built-in set"
    if status.castep_version:
        return f"CASTEP keywords: {status.castep_version}"
    return "CASTEP keywords: loaded"


def _version_text(status: KeywordCatalogStatus, *, unrecorded: str) -> str:
    """Return ``CASTEP <version>``, or ``unrecorded`` when the catalog has none."""

    return f"CASTEP {status.castep_version}" if status.castep_version else unrecorded


def catalog_source_description(status: KeywordCatalogStatus) -> str:
    """Return a sentence saying where the active catalog came from."""

    if status.is_starter:
        return "No keyword catalogue is loaded; MuFinder is using its limited built-in keyword set."

    version = _version_text(status, unrecorded="an unrecorded CASTEP version")
    counts = f"{status.cell_count} cell and {status.param_count} param keywords"
    if status.origin == "setup":
        source = "installed through CASTEP setup"
    else:
        source = (
            f"set by the {OVERRIDE_KEYWORDS_JSON_ENV_VAR} environment variable, "
            "which overrides CASTEP setup"
        )
    return f"Keyword catalogue for {version} ({counts}), {source}:\n{status.path}"


def catalog_status_line(status: KeywordCatalogStatus) -> str:
    """Return the one-line catalog summary shown in ``Setup > CASTEP``.

    An installed catalog reads ``CASTEP 26.11 · 118 cell, 449 param keywords``;
    when the developer override is in force the line says so. Without a catalog
    it is the starter-set sentence.
    """

    if status.is_starter:
        return catalog_source_description(status)
    version = _version_text(status, unrecorded="Unrecorded CASTEP version")
    line = f"{version} · {status.cell_count} cell, {status.param_count} param keywords"
    if status.origin == OVERRIDE_CATALOG_ORIGIN:
        line += f" · Overridden by {OVERRIDE_KEYWORDS_JSON_ENV_VAR}"
    return line


def catalog_detail_text(status: KeywordCatalogStatus) -> str:
    """Return the status-bar tooltip text, including why a configured catalog was skipped."""

    parts = [catalog_source_description(status)]
    if status.issue:
        parts.append(status.issue)
    if status.is_starter:
        parts.append(LIMITED_CATALOG_EFFECT)
    return "\n\n".join(parts)


def catalog_prompt_text(status: KeywordCatalogStatus, summary: str) -> str:
    """Return a prompt's explanation: why a configured catalog was skipped, then ``summary``."""

    return f"{status.issue}\n\n{summary}" if status.issue else summary
