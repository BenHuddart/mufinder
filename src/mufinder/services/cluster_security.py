"""Security helpers for remote cluster execution."""

from __future__ import annotations

import re
from typing import Iterable

from mufinder.domain.cluster import ClusterConfig


_REMOTE_SAFE_JOB_LABEL_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def same_credential_target(previous: ClusterConfig, current: ClusterConfig) -> bool:
    """Can a session or its credentials still serve the selected sign-in?"""

    def host(value: str) -> str:
        # Never fold a Unicode lookalike into an eligible ASCII hostname.
        value = value.strip()
        return value.lower() if value.isascii() else value

    return (
        previous.name.strip().casefold() == current.name.strip().casefold()
        and host(previous.hostname) == host(current.hostname)
        and previous.port == current.port
        and previous.username.strip() == current.username.strip()
        and previous.auth_method.strip().lower() == current.auth_method.strip().lower()
        and previous.jump_host_enabled == current.jump_host_enabled
        and host(previous.jump_hostname) == host(current.jump_hostname)
        and previous.jump_port == current.jump_port
        and previous.jump_username.strip() == current.jump_username.strip()
        and previous.jump_auth_method.strip().lower() == current.jump_auth_method.strip().lower()
        and previous.use_macos_keychain_passwords == current.use_macos_keychain_passwords
    )


def is_remote_safe_job_label(label: str) -> bool:
    """Return whether a job label is safe to use in remote paths and commands."""

    return bool(_REMOTE_SAFE_JOB_LABEL_RE.fullmatch(label.strip()))


def invalid_remote_job_labels(labels: Iterable[str]) -> list[str]:
    """Return unique labels that are unsafe for remote execution."""

    invalid: list[str] = []
    seen: set[str] = set()
    for raw_label in labels:
        label = str(raw_label).strip()
        if not label or is_remote_safe_job_label(label) or label in seen:
            continue
        seen.add(label)
        invalid.append(label)
    return invalid
