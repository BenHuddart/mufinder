"""Shared cluster UI helpers for warnings and SSH trust prompts."""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLineEdit, QMessageBox

from mufinder.app import workflow_table_utils
from mufinder.app.workflow_table_utils import make_message_box_resizable, set_message_box_details
from mufinder.app.blocking_call import BlockingCallCancelled, run_blocking_call
from mufinder.app.cluster_controller import (
    CANCEL_CONNECTION_LOST,
    CANCEL_NOT_CONNECTED,
    CANCEL_REFUSED,
)
from mufinder.domain.cluster import ClusterConfig
from mufinder.domain.text import listed, plural, quote_control
from mufinder.services.keychain import (
    KeychainCredentialError,
    credential_store_for_display,
    is_glamdring_keychain_supported,
    keychain_setup_help,
    load_keychain_credentials,
)
from mufinder.services.ssh_client import (
    SSHCredentials,
    SSHAuthenticationError,
    SSHHostKeyMismatchError,
    SSHProtocolBannerError,
    SSHTransportError,
    SSHUnknownHostKeyError,
    SignInFailure,
)


class WarningText(NamedTuple):
    """A warning in the shape :func:`show_detailed_warning` lays out.

    ``summary`` says what happened, in MuFinder's words; ``checks`` are what to
    try, as short bullets; ``details`` is the raw error or a long list.
    """

    summary: str
    checks: tuple[str, ...] = ()
    details: str = ""


def show_detailed_warning(
    parent,
    title: str,
    summary: str,
    checks: Sequence[str] = (),
    details: str | None = None,
) -> None:
    """Show ``summary``, then ``checks`` as bullets, with ``details`` collapsed under Details.

    The summary and checks are always on screen, so they are MuFinder's own
    short text; raw exception text and long lists go in ``details``, kept
    whole. The arguments after ``title`` are a :class:`WarningText`'s fields,
    so a built warning is shown with ``show_detailed_warning(parent, title, *warning)``.
    """

    box = make_message_box_resizable(QMessageBox(parent))
    box.setIcon(QMessageBox.Icon.Warning)
    box.setWindowTitle(title)
    # Job labels and scheduler errors are shown literally, never read as rich text.
    box.setTextFormat(Qt.TextFormat.PlainText)
    box.setText(summary.strip())
    if checks:
        box.setInformativeText("\n".join(f"• {check}" for check in checks))
    ok_button = box.addButton(QMessageBox.StandardButton.Ok)
    box.setDefaultButton(ok_button)
    if details and details.strip():
        set_message_box_details(box, details.strip())
    box.exec()


def endpoint_label(config: ClusterConfig, endpoint: str) -> str:
    """Return a compact user-facing label for a cluster SSH endpoint."""

    if endpoint == "jump":
        return f"jump host {config.jump_hostname}:{config.jump_port}"
    return f"{config.hostname}:{config.port}"


def prompt_for_cluster_credentials(
    parent,
    config: ClusterConfig,
    *,
    target_secret: str | None = None,
    prompt_optional_key: bool = True,
) -> SSHCredentials | None:
    """Resolve cluster credentials, prompting only when keyring mode is disabled."""

    return resolve_cluster_credentials(
        parent,
        config,
        target_secret=target_secret,
        prompt_optional_key=prompt_optional_key,
    )


def resolve_cluster_credentials(
    parent,
    config: ClusterConfig,
    *,
    target_secret: str | None = None,
    prompt_optional_key: bool = True,
    manual_credentials: SSHCredentials | None = None,
) -> SSHCredentials | None:
    """Resolve credentials from the system keyring or manual prompts/fields."""

    if config.use_macos_keychain_passwords and is_glamdring_keychain_supported(config):
        store = credential_store_for_display()
        try:
            # A lookup can wait on a keyring unlock prompt, so it runs off the GUI thread.
            return run_blocking_call(
                parent,
                lambda: load_keychain_credentials(config),
                title=f"{store.sentence_name} passwords",
                description=f"Reading the Physics and Glamdring passwords from the {store.name}…",
                cancellable=True,
            )
        except BlockingCallCancelled:
            return None
        except KeychainCredentialError as exc:
            show_keychain_credentials_missing(parent, config, exc)
            return None

    if manual_credentials is not None:
        return manual_credentials

    return _prompt_for_manual_cluster_credentials(
        parent,
        config,
        target_secret=target_secret,
        prompt_optional_key=prompt_optional_key,
    )


def show_keychain_credentials_missing(
    parent, config: ClusterConfig, exc: KeychainCredentialError
) -> None:
    """Show setup guidance for missing system keyring credentials."""

    store = credential_store_for_display()
    lines: list[str] = []
    for issue in exc.issues:
        label = "Physics/bastion" if issue.endpoint == "jump" else "Glamdring"
        lines.append(f"- {label}: {issue.command}")
    lines.append("")
    lines.append(keychain_setup_help(config))
    show_detailed_warning(
        parent,
        f"Missing {store.short_name} passwords",
        f"MuFinder could not read the required {store.name} password entries.",
        (
            f"Store them with the setup commands under {quote_control('Details')}, "
            "then connect again.",
        ),
        "\n".join(lines),
    )


def _prompt_for_manual_cluster_credentials(
    parent,
    config: ClusterConfig,
    *,
    target_secret: str | None = None,
    prompt_optional_key: bool = True,
) -> SSHCredentials | None:
    """Prompt for target and jump-host secrets, returning None when required input is cancelled."""

    jump_secret: str | None = None
    if config.jump_host_enabled:
        jump_ok, jump_secret = _prompt_for_endpoint_secret(
            parent,
            config,
            endpoint="jump",
            prompt_optional_key=prompt_optional_key,
        )
        if not jump_ok:
            return None

    resolved_target = target_secret.strip() if target_secret is not None else None
    if resolved_target == "":
        resolved_target = None
    if resolved_target is None:
        target_ok, resolved_target = _prompt_for_endpoint_secret(
            parent,
            config,
            endpoint="target",
            prompt_optional_key=prompt_optional_key,
        )
        if not target_ok:
            return None

    return SSHCredentials(target_secret=resolved_target, jump_secret=jump_secret)


def _prompt_for_endpoint_secret(
    parent,
    config: ClusterConfig,
    *,
    endpoint: str,
    prompt_optional_key: bool,
) -> tuple[bool, str | None]:
    if endpoint == "jump":
        auth_method = config.jump_auth_method.strip().lower()
        username = config.jump_username.strip()
        hostname = config.jump_hostname.strip()
        title_prefix = "Jump host"
        system_name = "Physics/bastion"
    else:
        auth_method = config.auth_method.strip().lower()
        username = config.username.strip()
        hostname = config.hostname.strip()
        title_prefix = config.name
        system_name = config.name

    if auth_method == "password":
        raw_secret, accepted = workflow_table_utils.prompt_text(
            parent,
            f"{title_prefix} password",
            f"Enter {system_name} password for {username}@{hostname}:",
            accept_label="Connect",
            echo_mode=QLineEdit.EchoMode.Password,
        )
        secret = raw_secret.strip()
        return (bool(accepted and secret), secret or None)

    if not prompt_optional_key:
        return True, None

    raw_passphrase, accepted = workflow_table_utils.prompt_text(
        parent,
        f"{title_prefix} key passphrase",
        f"Enter key passphrase for {username}@{hostname} if needed:",
        accept_label="Connect",
        echo_mode=QLineEdit.EchoMode.Password,
    )
    # Cancel stops the connection; an empty answer connects without a passphrase.
    if not accepted:
        return False, None
    return True, raw_passphrase.strip() or None


def format_cluster_connection_error(config: ClusterConfig, exc: Exception) -> WarningText:
    """Return why connecting to ``config`` failed, what to check, and the raw error.

    A host key warning keeps its fingerprints and security advice in the
    summary and checks, which are always on screen.
    """

    raw = str(exc).strip()
    key = exc if isinstance(exc, SSHUnknownHostKeyError) else exc.__cause__
    if isinstance(key, SSHUnknownHostKeyError):
        endpoint = endpoint_label(config, key.endpoint)
        # A key the user declined to trust arrives as the cause of a cancellation.
        what = (
            f"The SSH host key for {endpoint} is not trusted yet."
            if key is exc
            else f"The connection was cancelled because the SSH host key for {endpoint} "
            "was not trusted."
        )
        return WarningText(
            f"{what}\n\nFingerprint: {key.fingerprint_sha256}\nAlgorithm: {key.algorithm}",
            (
                "Trust it only if it matches the cluster documentation or a fingerprint "
                "from your system administrator.",
            ),
            raw,
        )

    if isinstance(exc, SSHHostKeyMismatchError):
        endpoint = endpoint_label(config, exc.endpoint)
        return WarningText(
            f"The SSH host key for {endpoint} does not match the key previously trusted. "
            "This can indicate a real server change or a security problem.\n\n"
            f"Stored: {exc.expected_fingerprint_sha256} ({exc.expected_algorithm})\n"
            f"Presented: {exc.presented_fingerprint_sha256} ({exc.presented_algorithm})",
            ("Verify the new fingerprint with the cluster administrators before trusting it.",),
            raw,
        )

    if isinstance(exc, SSHAuthenticationError):
        return _sign_in_warning(config, exc, raw)

    if isinstance(exc, SSHProtocolBannerError):
        host = "jump host name" if exc.endpoint == "jump" else "cluster hostname"
        return WarningText(
            f"{exc.hostname}:{exc.port} accepted the connection but is not answering as an "
            "SSH server.",
            (
                f"Check the {host} and SSH port in Setup > HPC clusters.",
                "Check VPN or network access.",
                "Try again: the login node may have closed the connection under load.",
            ),
            raw,
        )

    if isinstance(exc, SSHTransportError):
        if exc.endpoint == "jump":
            checks: tuple[str, ...] = (
                "Check VPN or network access.",
                "Check the jump host name and port in Setup > HPC clusters.",
                "Check that the jump host's SSH service is available.",
            )
        elif config.jump_host_enabled:
            # The jump host was reached, so the network to it is not in question.
            checks = (
                "Check the hostname and port in Setup > HPC clusters.",
                "Check that the cluster's SSH service is available.",
            )
        else:
            checks = (
                "Check VPN or network access.",
                "Check the hostname, port and proxy settings in Setup > HPC clusters.",
                "Check that the cluster's SSH service is available.",
            )
        return WarningText(
            f"Could not establish an SSH session to {endpoint_label(config, exc.endpoint)}.",
            checks,
            raw,
        )

    return WarningText(f"Could not connect to {config.name}.", (), raw)


def _sign_in_warning(config: ClusterConfig, exc: SSHAuthenticationError, raw: str) -> WarningText:
    """Return the warning for a sign-in to the endpoint ``exc`` names that failed."""

    if exc.endpoint == "jump":
        username, hostname = config.jump_username, config.jump_hostname
        method, key_path = config.jump_auth_method, config.jump_key_path
        who = f"the jump host {username}@{hostname}"
        where = "under Jump host in Setup > HPC clusters"
    else:
        username, hostname = config.username, config.hostname
        method, key_path = config.auth_method, config.key_path
        who = f"{username}@{hostname}"
        where = "in Setup > HPC clusters"
    failed = f"Authentication failed for {who}"
    if method.strip().lower() == "password":
        return WarningText(f"{failed}.", (f"Check the username and password {where}.",), raw)
    key_file = f"the SSH key file {key_path.strip()}"
    path_check = f"Check the SSH key path {where}."
    if exc.reason is SignInFailure.KEY_UNREADABLE:
        return WarningText(f"{failed}: {key_file} could not be read.", (path_check,), raw)
    if exc.reason is SignInFailure.PASSPHRASE_NEEDED:
        return WarningText(
            f"{failed}: {key_file} needs a passphrase.",
            ("Enter the key passphrase when MuFinder asks for a password or passphrase.",),
            raw,
        )
    if exc.reason is SignInFailure.PASSPHRASE_NOT_ACCEPTED:
        return WarningText(
            f"{failed}: {key_file} could not be opened with the passphrase entered.",
            ("Check the key passphrase.", path_check),
            raw,
        )
    return WarningText(
        f"{failed}: the server did not accept the sign-in.",
        (f"Check the username, SSH key path and key passphrase {where}.",),
        raw,
    )


def cluster_not_set_up_warning(name: str) -> WarningText:
    """Return the warning for a cluster a job names that has no profile in Setup > HPC clusters."""

    return WarningText(f"{name} is not set up.", ("Add it in Setup > HPC clusters.",))


def connection_failures_warning(failures: Sequence[tuple[str, WarningText]]) -> WarningText:
    """Combine the connection failures of several clusters into one warning.

    One failure is shown as it is. With several, the summary says how many
    and gives each cluster one line, the first paragraph of its own summary
    (so a changed host key keeps its security sentence on screen), named
    unless the line starts with the name. One check points to Test
    connection, which shows the same checks, naming the clusters it helps
    with unless that is all of them; it is left out when none has checks or
    a profile (:func:`cluster_not_set_up_warning`).
    Details holds, per cluster, its name, its whole summary with any
    fingerprints, its checks and its raw error.
    """

    if len(failures) == 1:
        return failures[0][1]
    lines = [f"Could not connect to {len(failures)} clusters."]
    sections: list[str] = []
    for name, warning in failures:
        first = warning.summary.split("\n\n", 1)[0].strip()
        lines.append(first if first.startswith(f"{name} ") else f"{name}: {first}")
        sections.append(
            "\n".join(
                [name, warning.summary.strip()]
                + [f"• {check}" for check in warning.checks]
                + ([warning.details.strip()] if warning.details.strip() else [])
            )
        )
    # Test connection shows the same checks, so it is named only for failures that have some.
    testable = [
        name
        for name, warning in failures
        if warning.checks and warning != cluster_not_set_up_warning(name)
    ]
    where = "Use Test connection in Setup > HPC clusters to see what to check for"
    if not testable:
        checks: tuple[str, ...] = ()
    elif len(testable) == len(failures):
        checks = (f"{where} each one.",)
    else:
        checks = (f"{where} {listed(testable)}.",)
    return WarningText("\n".join(lines), checks, "\n\n".join(sections))


#: How many jobs :func:`cancel_failures_warning` names on screen; Details names them all.
CANCEL_FAILURES_SHOWN = 5


def cancel_failures_warning(
    cluster: str, failures: Sequence[tuple[str, str, str]], *, why: str = CANCEL_REFUSED
) -> WarningText:
    """Return the warning for the cancels ``cluster`` did not make.

    Each failure is ``(job, scheduler job ID, error)``, where ``job`` is how
    the text names the job (its quoted label). A job may have ended before its
    cancel reached the scheduler, so the warning says only that a job still
    queued or running carries on. Details gives each job's raw error. ``why``
    is the reason ``ClusterController.cancels_failed`` gives: for
    ``CANCEL_CONNECTION_LOST`` the warning says the connection to ``cluster``
    was lost, for ``CANCEL_NOT_CONNECTED`` that MuFinder is not connected to
    it; both say that ``Cancel`` offers to reconnect.
    """

    named = [f"{job} (scheduler job {remote})" if remote else job for job, remote, _ in failures]
    errors = [error.strip() for _, _, error in failures]
    one = len(failures) == 1
    if why in (CANCEL_CONNECTION_LOST, CANCEL_NOT_CONNECTED):
        because = (
            f"The connection to {cluster} was lost"
            if why == CANCEL_CONNECTION_LOST
            else f"MuFinder is not connected to {cluster}"
        )
        what = (
            f"{because}, so {named[0]} was not cancelled."
            if one
            else f"{because}, so {len(failures)} jobs were not cancelled."
        )
        again = (
            f"Use {quote_control('Cancel')} in the Job Dashboard again: "
            f"it offers to reconnect to {cluster} first."
        )
    else:
        what = (
            f"Could not cancel {named[0]} on {cluster}."
            if one
            else f"Could not cancel {len(failures)} jobs on {cluster}."
        )
        again = f"Use {quote_control('Cancel')} in the Job Dashboard to try again."
    refresh_queue = quote_control("Refresh queue")
    if one:
        return WarningText(
            f"{what} If it is still queued or running, it carries on.",
            (
                again,
                f"Use {refresh_queue} in the status bar to see whether it is still queued or running.",
            ),
            errors[0],
        )
    shown = named[:CANCEL_FAILURES_SHOWN]
    if len(named) > len(shown):
        shown.append(f"and {len(named) - len(shown)} more")
    return WarningText(
        "\n".join([f"{what} Any of them still queued or running carries on.", *shown]),
        (
            again,
            f"Use {refresh_queue} in the status bar to see which are still queued or running.",
        ),
        "\n\n".join(f"{name}\n{error}" for name, error in zip(named, errors, strict=True)),
    )


def reconnect_to_cancel_question(
    groups: Sequence[tuple[str, Sequence[str]]], failure: WarningText | None = None
) -> WarningText:
    """Return the question offering to reconnect so the jobs' schedulers can cancel them.

    ``groups`` gives each cluster that is not connected, in the order it is
    connected to, with how the text names each of its jobs (the quoted
    label). ``failure`` is why connecting failed last time; the question then
    starts with it, keeps its checks and its raw error under Details, and says
    the jobs were not cancelled. The last line says what cancelling in the
    project only leaves behind.
    """

    names = [name for name, _jobs in groups]
    jobs = [job for _name, group in groups for job in group]
    where = listed(names)
    them = jobs[0] if len(jobs) == 1 else plural(len(jobs), "job")
    pronoun = ("it", "it") if len(jobs) == 1 else ("they", "them")
    if len(groups) > 1:
        on = f" ({listed([f'{len(group)} on {name}' for name, group in groups])})"
    else:
        on = f" on {where}"
    project_only = (
        f"{quote_control('Cancel in project only')} ends {pronoun[1]} in MuFinder alone: "
        f"{pronoun[0]} may keep running on {where}. {quote_control('Check now')} can ask "
        f"about {pronoun[1]} later."
    )
    if failure is None:
        verb = "is" if len(names) == 1 else "are"
        return WarningText(
            f"{where} {verb} not connected. Reconnect to cancel {them} there"
            f"{on if len(groups) > 1 else ''}?",
            (project_only,),
        )
    was = "was" if len(jobs) == 1 else "were"
    return WarningText(
        f"{failure.summary.strip()}\n\n{them[0].upper()}{them[1:]}{on} {was} not cancelled.",
        (*failure.checks, project_only),
        failure.details,
    )


def removal_goes_ahead_note(rows: int, jobs: int) -> str:
    """Return the line ``Cancel``'s reconnect question ends with when rows are being removed.

    The removal was confirmed before the question, so ``rows`` go whatever the
    answer; ``jobs`` are those the question asks about.
    """

    removed = "The row is removed" if rows == 1 else "The rows are removed"
    stays = "the job stays" if jobs == 1 else "the jobs stay"
    return (
        f"{removed} whichever you choose. If you don't cancel, {stays} active in the Job Dashboard."
    )


def prompt_to_trust_host_key(parent, config: ClusterConfig, exc: SSHUnknownHostKeyError) -> bool:
    """Prompt the user to trust an unknown SSH host key."""

    endpoint = endpoint_label(config, exc.endpoint)
    answer = workflow_table_utils.confirm_choice(
        parent,
        "Trust SSH host key?",
        f"Trust the SSH host key for {config.name} ({endpoint})?",
        [("trust", "Trust host key"), ("cancel", "Cancel")],
        default="cancel",
        escape="cancel",
        detail=(
            "Only continue if this fingerprint matches the cluster documentation or a "
            "trusted source."
        ),
        detailed_text="\n".join(
            [
                f"Cluster: {config.name}",
                f"Endpoint: {exc.endpoint}",
                f"Host: {exc.hostname}",
                f"Port: {exc.port}",
                f"Algorithm: {exc.algorithm}",
                f"Fingerprint: {exc.fingerprint_sha256}",
            ]
        ),
        icon=QMessageBox.Icon.Warning,
    )
    return answer == "trust"
