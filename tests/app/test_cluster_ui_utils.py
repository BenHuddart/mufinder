"""Tests for shared cluster UI helper functions."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from PySide6.QtCore import Qt

import mufinder.app.cluster_ui_utils as ui_module
from mufinder.app import workflow_table_utils
from mufinder.app.cluster_controller import (
    CANCEL_CONNECTION_LOST,
    CANCEL_NOT_CONNECTED,
    CANCEL_REFUSED,
)
from mufinder.domain.cluster import ClusterConfig
from mufinder.domain.text import quote_control
import mufinder.services.keychain as keychain_module
from mufinder.services.keychain import KeychainCredentialError, KeychainCredentialIssue
from mufinder.services.ssh_client import (
    SSHCredentials,
    SSHAuthenticationError,
    SSHHostKeyMismatchError,
    SSHProtocolBannerError,
    SSHTransportError,
    SSHUnknownHostKeyError,
    SignInFailure,
)
from tests.support.qt import message_box_title


def _config(*, auth_method: str = "key") -> ClusterConfig:
    return ClusterConfig(
        name="Redwood",
        hostname="glamdring.physics.ox.ac.uk",
        port=22,
        username="alice",
        auth_method=auth_method,
        key_path="~/.ssh/id_rsa",
    )


def _jump_config() -> ClusterConfig:
    return ClusterConfig(
        name="Redwood",
        hostname="glamdring.physics.ox.ac.uk",
        username="glam-user",
        auth_method="password",
        jump_host_enabled=True,
        jump_hostname="bastion.physics.ox.ac.uk",
        jump_username="phys-user",
        jump_auth_method="password",
    )


def _jump_key_config() -> ClusterConfig:
    """A jump host that signs in with a key in front of a cluster that takes a password."""

    return replace(_jump_config(), jump_auth_method="key", jump_key_path="~/.ssh/bastion_ed25519")


def _keychain_config() -> ClusterConfig:
    return ClusterConfig(
        name="Redwood",
        hostname="glamdring.physics.ox.ac.uk",
        username="glam-user",
        auth_method="password",
        jump_host_enabled=True,
        jump_hostname="bastion.physics.ox.ac.uk",
        jump_username="phys-user",
        jump_auth_method="password",
        use_macos_keychain_passwords=True,
    )


@pytest.mark.parametrize(
    ("checks", "details", "expected_checks", "expected_details"),
    [
        ((), None, "", ""),
        (("Check VPN.", "Try again."), "raw\nerror", "• Check VPN.\n• Try again.", "raw\nerror"),
        ((), "  \n", "", ""),
    ],
)
def test_show_detailed_warning_shows_summary_checks_and_collapsed_details(
    qapp, monkeypatch, checks, details, expected_checks, expected_details
) -> None:
    shown: list[ui_module.QMessageBox] = []
    monkeypatch.setattr(ui_module.QMessageBox, "exec", lambda box: shown.append(box) or 0)

    ui_module.show_detailed_warning(None, "Title", " 'Site <b>'\n\nMore. ", checks, details)

    (box,) = shown
    assert message_box_title(box) == "Title"
    # The summary is shown whole and literally, never cut to its first line or read as HTML.
    assert box.text() == "'Site <b>'\n\nMore."
    assert box.textFormat() == Qt.TextFormat.PlainText
    assert box.informativeText() == expected_checks
    assert box.detailedText() == expected_details
    assert box.isSizeGripEnabled()
    box.deleteLater()


def _unknown_host_key() -> SSHUnknownHostKeyError:
    return SSHUnknownHostKeyError(
        hostname="glamdring.physics.ox.ac.uk",
        port=22,
        algorithm="ssh-ed25519",
        fingerprint_sha256="SHA256:new",
        key_base64="AAA",
    )


def _host_key_mismatch() -> SSHHostKeyMismatchError:
    return SSHHostKeyMismatchError(
        hostname="glamdring.physics.ox.ac.uk",
        port=22,
        expected_algorithm="ssh-ed25519",
        expected_fingerprint_sha256="SHA256:old",
        presented_algorithm="ssh-rsa",
        presented_fingerprint_sha256="SHA256:new",
    )


@pytest.mark.parametrize(
    ("config", "exc", "summary", "checks"),
    [
        (
            _config(),
            _unknown_host_key(),
            "The SSH host key for glamdring.physics.ox.ac.uk:22 is not trusted yet.\n\n"
            "Fingerprint: SHA256:new\nAlgorithm: ssh-ed25519",
            (
                "Trust it only if it matches the cluster documentation or a fingerprint from "
                "your system administrator.",
            ),
        ),
        (
            _config(),
            _host_key_mismatch(),
            "The SSH host key for glamdring.physics.ox.ac.uk:22 does not match the key "
            "previously trusted. This can indicate a real server change or a security "
            "problem.\n\nStored: SHA256:old (ssh-ed25519)\nPresented: SHA256:new (ssh-rsa)",
            ("Verify the new fingerprint with the cluster administrators before trusting it.",),
        ),
        (
            _config(auth_method="password"),
            SSHAuthenticationError("bad password"),
            "Authentication failed for alice@glamdring.physics.ox.ac.uk.",
            ("Check the username and password in Setup > HPC clusters.",),
        ),
        (
            _config(),
            SSHAuthenticationError("bad key"),
            "Authentication failed for alice@glamdring.physics.ox.ac.uk: the server did not accept the sign-in.",
            ("Check the username, SSH key path and key passphrase in Setup > HPC clusters.",),
        ),
        (
            _config(),
            SSHAuthenticationError("No such file", reason=SignInFailure.KEY_UNREADABLE),
            "Authentication failed for alice@glamdring.physics.ox.ac.uk: the SSH key file "
            "~/.ssh/id_rsa could not be read.",
            ("Check the SSH key path in Setup > HPC clusters.",),
        ),
        (
            _config(),
            SSHAuthenticationError("encrypted", reason=SignInFailure.PASSPHRASE_NEEDED),
            "Authentication failed for alice@glamdring.physics.ox.ac.uk: the SSH key file "
            "~/.ssh/id_rsa needs a passphrase.",
            ("Enter the key passphrase when MuFinder asks for a password or passphrase.",),
        ),
        (
            _config(),
            SSHAuthenticationError("Invalid key", reason=SignInFailure.PASSPHRASE_NOT_ACCEPTED),
            "Authentication failed for alice@glamdring.physics.ox.ac.uk: the SSH key file "
            "~/.ssh/id_rsa could not be opened with the passphrase entered.",
            ("Check the key passphrase.", "Check the SSH key path in Setup > HPC clusters."),
        ),
        # The jump host has its own username and sign-in method, which the warning names.
        (
            _jump_config(),
            SSHAuthenticationError("refused", endpoint="jump"),
            "Authentication failed for the jump host phys-user@bastion.physics.ox.ac.uk.",
            ("Check the username and password under Jump host in Setup > HPC clusters.",),
        ),
        (
            _jump_key_config(),
            SSHAuthenticationError("refused", endpoint="jump"),
            "Authentication failed for the jump host phys-user@bastion.physics.ox.ac.uk: "
            "the server did not accept the sign-in.",
            (
                "Check the username, SSH key path and key passphrase under Jump host in "
                "Setup > HPC clusters.",
            ),
        ),
        (
            _jump_key_config(),
            SSHAuthenticationError("refused"),
            "Authentication failed for glam-user@glamdring.physics.ox.ac.uk.",
            ("Check the username and password in Setup > HPC clusters.",),
        ),
        (
            _config(),
            SSHProtocolBannerError(
                hostname="glamdring.physics.ox.ac.uk",
                port=22,
                details="Error reading SSH protocol banner",
            ),
            "glamdring.physics.ox.ac.uk:22 accepted the connection but is not answering as "
            "an SSH server.",
            (
                "Check the cluster hostname and SSH port in Setup > HPC clusters.",
                "Check VPN or network access.",
                "Try again: the login node may have closed the connection under load.",
            ),
        ),
        (
            _config(),
            SSHTransportError("network down"),
            "Could not establish an SSH session to glamdring.physics.ox.ac.uk:22.",
            (
                "Check VPN or network access.",
                "Check the hostname, port and proxy settings in Setup > HPC clusters.",
                "Check that the cluster's SSH service is available.",
            ),
        ),
        (
            _jump_config(),
            SSHTransportError("network down", endpoint="jump"),
            "Could not establish an SSH session to jump host bastion.physics.ox.ac.uk:22.",
            (
                "Check VPN or network access.",
                "Check the jump host name and port in Setup > HPC clusters.",
                "Check that the jump host's SSH service is available.",
            ),
        ),
        (
            _jump_config(),
            SSHTransportError("The jump host could not open a connection"),
            "Could not establish an SSH session to glamdring.physics.ox.ac.uk:22.",
            (
                "Check the hostname and port in Setup > HPC clusters.",
                "Check that the cluster's SSH service is available.",
            ),
        ),
        (
            _jump_config(),
            SSHProtocolBannerError(
                hostname="bastion.physics.ox.ac.uk",
                port=22,
                details="Error reading SSH protocol banner",
                endpoint="jump",
            ),
            "bastion.physics.ox.ac.uk:22 accepted the connection but is not answering as "
            "an SSH server.",
            (
                "Check the jump host name and SSH port in Setup > HPC clusters.",
                "Check VPN or network access.",
                "Try again: the login node may have closed the connection under load.",
            ),
        ),
        (_config(), RuntimeError("socket closed"), "Could not connect to Redwood.", ()),
    ],
)
def test_format_cluster_connection_error_by_kind(config, exc, summary, checks) -> None:
    warning = ui_module.format_cluster_connection_error(config, exc)

    assert warning.summary == summary
    assert warning.checks == checks
    assert len(warning.checks) <= 3
    # The raw error never leads the message, and is kept whole under Details.
    assert warning.details == str(exc).strip()
    assert not warning.summary.startswith(str(exc).strip())


def test_no_message_fills_its_second_line_with_open_details() -> None:
    """Qt's Show Details… button says it already; a message says what to do instead."""

    source = Path(ui_module.__file__).resolve().parents[1]
    offenders = [
        str(path.relative_to(source))
        for path in source.rglob("*.py")
        if "Open Details to" in path.read_text(encoding="utf-8")
    ]

    assert offenders == []


def test_a_declined_host_key_still_says_why_the_connection_stopped() -> None:
    declined = ConnectionError("Connection cancelled because the SSH host key was not trusted.")
    declined.__cause__ = _unknown_host_key()

    warning = ui_module.format_cluster_connection_error(_config(), declined)

    assert warning.summary == (
        "The connection was cancelled because the SSH host key for "
        "glamdring.physics.ox.ac.uk:22 was not trusted.\n\n"
        "Fingerprint: SHA256:new\nAlgorithm: ssh-ed25519"
    )
    assert warning.details == str(declined)


def test_connection_failures_warning_gives_each_cluster_one_line_and_keeps_the_rest() -> None:
    mismatch = ui_module.format_cluster_connection_error(_config(), _host_key_mismatch())
    transport = ui_module.format_cluster_connection_error(
        _config(), SSHTransportError("network down")
    )
    missing = ui_module.cluster_not_set_up_warning("Retired")

    assert ui_module.connection_failures_warning([("Redwood", mismatch)]) == mismatch
    combined = ui_module.connection_failures_warning(
        [("Redwood", mismatch), ("Glamdring", transport), ("Retired", missing)]
    )

    # One line each: the security sentence stays on screen, the fingerprints go to Details.
    assert combined.summary == (
        "Could not connect to 3 clusters.\n"
        "Redwood: The SSH host key for glamdring.physics.ox.ac.uk:22 does not match the key "
        "previously trusted. This can indicate a real server change or a security problem.\n"
        "Glamdring: Could not establish an SSH session to glamdring.physics.ox.ac.uk:22.\n"
        "Retired is not set up."
    )
    assert combined.checks == (
        "Use Test connection in Setup > HPC clusters to see what to check for Redwood and "
        "Glamdring.",
    )
    assert combined.details == "\n\n".join(
        [
            f"Redwood\n{mismatch.summary}\n• {mismatch.checks[0]}\n{mismatch.details}",
            "Glamdring\n"
            + "\n".join([transport.summary, *(f"• {check}" for check in transport.checks)])
            + "\nnetwork down",
            "Retired\nRetired is not set up.\n• Add it in Setup > HPC clusters.",
        ]
    )
    assert "Presented: SHA256:new (ssh-rsa)" in combined.details


def _failure(name: str, kind: str) -> tuple[str, ui_module.WarningText]:
    if kind == "missing":
        return name, ui_module.cluster_not_set_up_warning(name)
    exc = SSHTransportError("down") if kind == "transport" else ConnectionError("SFTP failed")
    return name, ui_module.format_cluster_connection_error(_config(), exc)


@pytest.mark.parametrize(
    ("kinds", "checks"),
    [
        (
            ("transport", "transport"),
            ("Use Test connection in Setup > HPC clusters to see what to check for each one.",),
        ),
        # A failure with no checks of its own is not promised any.
        (
            ("transport", "generic"),
            ("Use Test connection in Setup > HPC clusters to see what to check for A.",),
        ),
        (("missing", "missing"), ()),
        (("generic", "missing"), ()),
    ],
)
def test_connection_failures_warning_points_to_test_connection_only_where_it_helps(
    kinds, checks
) -> None:
    failures = [_failure(name, kind) for name, kind in zip(("A", "B"), kinds, strict=True)]

    assert ui_module.connection_failures_warning(failures).checks == checks


def test_connection_failures_warning_names_each_cluster_unless_its_line_starts_with_it() -> None:
    auth = ui_module.format_cluster_connection_error(_config(), SSHAuthenticationError("no"))
    combined = ui_module.connection_failures_warning(
        [("A", auth), ("Retired", ui_module.cluster_not_set_up_warning("Retired"))]
    )

    assert combined.summary.splitlines()[1:] == [
        "A: Authentication failed for alice@glamdring.physics.ox.ac.uk: the server did not accept the sign-in.",
        "Retired is not set up.",
    ]


def test_prompt_for_cluster_credentials_collects_jump_then_target(monkeypatch) -> None:
    prompts: list[tuple[str, str, str, object]] = []
    responses = [("phys-secret", True), ("glam-secret", True)]

    def _fake_prompt_text(_parent, title, prompt, *, accept_label, echo_mode=None, **_kwargs):
        prompts.append((title, prompt, accept_label, echo_mode))
        return responses.pop(0)

    monkeypatch.setattr(ui_module.workflow_table_utils, "prompt_text", _fake_prompt_text)

    credentials = ui_module.prompt_for_cluster_credentials(None, _jump_config())

    assert credentials is not None
    assert credentials.jump_secret == "phys-secret"
    assert credentials.target_secret == "glam-secret"
    assert prompts[0][0] == "Jump host password"
    assert "Physics/bastion password" in prompts[0][1]
    assert prompts[0][2] == "Connect"
    assert prompts[0][3] == ui_module.QLineEdit.EchoMode.Password
    assert prompts[1][0] == "Redwood password"
    assert prompts[1][2] == "Connect"
    assert prompts[1][3] == ui_module.QLineEdit.EchoMode.Password


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        (("secret ", True), SSHCredentials(target_secret="secret")),
        # An empty answer means the key has no passphrase.
        (("", True), SSHCredentials()),
        # Issue 382: Cancel stops the connection instead of trying without a passphrase.
        (("typed", False), None),
    ],
    ids=["passphrase", "empty", "cancel"],
)
def test_the_key_passphrase_prompt_answers(monkeypatch, answer, expected) -> None:
    seen: list[tuple[str, str, object]] = []

    def _fake_prompt_text(_parent, title, _label, *, accept_label, echo_mode=None, **_kwargs):
        seen.append((title, accept_label, echo_mode))
        return answer

    monkeypatch.setattr(ui_module.workflow_table_utils, "prompt_text", _fake_prompt_text)

    assert ui_module.prompt_for_cluster_credentials(None, _config(auth_method="key")) == expected
    assert seen == [("Redwood key passphrase", "Connect", ui_module.QLineEdit.EchoMode.Password)]


def test_prompt_for_cluster_credentials_can_skip_optional_key_prompt(monkeypatch) -> None:
    calls: list[str] = []
    monkeypatch.setattr(
        ui_module.workflow_table_utils,
        "prompt_text",
        lambda *_args, **_kwargs: calls.append("prompt") or ("", False),
    )

    credentials = ui_module.prompt_for_cluster_credentials(
        None,
        _config(auth_method="key"),
        prompt_optional_key=False,
    )

    assert credentials is not None
    assert credentials.target_secret is None
    assert calls == []


def test_prompt_for_cluster_credentials_uses_keychain_without_prompting(monkeypatch) -> None:
    prompts: list[str] = []
    monkeypatch.setattr(
        ui_module.workflow_table_utils,
        "prompt_text",
        lambda *_args, **_kwargs: prompts.append("prompt") or ("", False),
    )
    monkeypatch.setattr(
        ui_module,
        "uses_stored_passwords",
        lambda _config: True,
    )
    monkeypatch.setattr(
        ui_module,
        "load_keychain_credentials",
        lambda _config: SSHCredentials(target_secret="glam-secret", jump_secret="physics-secret"),
    )

    credentials = ui_module.prompt_for_cluster_credentials(None, _keychain_config())

    assert credentials == SSHCredentials(target_secret="glam-secret", jump_secret="physics-secret")
    assert prompts == []


def test_prompt_for_cluster_credentials_reports_missing_keychain_entry(monkeypatch) -> None:
    warnings: list[tuple[str, str]] = []
    monkeypatch.setattr(keychain_module.sys, "platform", "darwin")

    def _raise_missing(_config):
        raise KeychainCredentialError(
            [
                KeychainCredentialIssue(
                    endpoint="jump",
                    service="bastion",
                    account="phys-user",
                    command="security add-generic-password -a phys-user -s bastion -w",
                )
            ]
        )

    monkeypatch.setattr(ui_module, "uses_stored_passwords", lambda _config: True)
    monkeypatch.setattr(ui_module, "load_keychain_credentials", _raise_missing)
    monkeypatch.setattr(
        ui_module,
        "show_detailed_warning",
        lambda _parent, title, _summary, _checks, details: warnings.append((title, details)),
    )

    credentials = ui_module.prompt_for_cluster_credentials(None, _keychain_config())

    assert credentials is None
    assert warnings[0][0] == "Missing Keychain passwords"
    assert "security add-generic-password -a phys-user -s bastion -w" in warnings[0][1]


def test_prompt_for_cluster_credentials_reads_keyring_off_the_gui_thread(monkeypatch) -> None:
    calls: list[dict[str, object]] = []

    def _fake_run_blocking_call(parent, op, **kwargs):
        calls.append({"parent": parent, **kwargs})
        return op()

    monkeypatch.setattr(keychain_module.sys, "platform", "linux")
    monkeypatch.setattr(ui_module, "run_blocking_call", _fake_run_blocking_call)
    monkeypatch.setattr(
        ui_module,
        "load_keychain_credentials",
        lambda _config: SSHCredentials(target_secret="glam-secret", jump_secret="physics-secret"),
    )

    credentials = ui_module.prompt_for_cluster_credentials(None, _keychain_config())

    assert credentials == SSHCredentials(target_secret="glam-secret", jump_secret="physics-secret")
    assert calls[0]["cancellable"] is True
    assert calls[0]["title"] == "System keyring passwords"


def test_prompt_for_cluster_credentials_returns_none_when_keyring_lookup_cancelled(
    monkeypatch,
) -> None:
    prompts: list[str] = []
    warnings: list[str] = []

    def _cancelled(*_args, **_kwargs):
        raise ui_module.BlockingCallCancelled("Reading passwords")

    monkeypatch.setattr(ui_module, "uses_stored_passwords", lambda _config: True)
    monkeypatch.setattr(ui_module, "run_blocking_call", _cancelled)
    monkeypatch.setattr(
        ui_module.workflow_table_utils,
        "prompt_text",
        lambda *_args, **_kwargs: prompts.append("prompt") or ("", False),
    )
    monkeypatch.setattr(
        ui_module, "show_detailed_warning", lambda *_args, **_kwargs: warnings.append("warning")
    )

    assert ui_module.prompt_for_cluster_credentials(None, _keychain_config()) is None
    assert prompts == []
    assert warnings == []


def test_prompt_for_cluster_credentials_reports_missing_linux_keyring_entry(monkeypatch) -> None:
    warnings: list[tuple[str, str, str]] = []
    command = (
        "secret-tool store --label='MuFinder bastion (phys-user)' service bastion account phys-user"
    )
    monkeypatch.setattr(keychain_module.sys, "platform", "linux")

    def _raise_missing(_config):
        raise KeychainCredentialError(
            [
                KeychainCredentialIssue(
                    endpoint="jump", service="bastion", account="phys-user", command=command
                )
            ]
        )

    monkeypatch.setattr(ui_module, "load_keychain_credentials", _raise_missing)
    monkeypatch.setattr(
        ui_module,
        "show_detailed_warning",
        lambda _parent, title, summary, checks, details: warnings.append(
            (title, summary, checks, details)
        ),
    )

    credentials = ui_module.prompt_for_cluster_credentials(None, _keychain_config())

    assert credentials is None
    title, summary, checks, details = warnings[0]
    assert title == "Missing keyring passwords"
    assert summary == "MuFinder could not read the required system keyring password entries."
    assert checks == ("Check the setup instructions under 'Details', then connect again.",)
    assert command in details
    assert "sudo apt install libsecret-tools" in details


def test_windows_lookup_recovery_shows_the_failed_account_and_external_setup(monkeypatch):
    monkeypatch.setattr(keychain_module.sys, "platform", "win32")
    warnings = []
    monkeypatch.setattr(ui_module, "show_detailed_warning", lambda *args: warnings.append(args))
    issue = KeychainCredentialIssue(
        "jump", "bastion", "phys-user", "", "No matching entry was found."
    )
    ui_module.show_keychain_credentials_missing(
        None, _keychain_config(), KeychainCredentialError([issue])
    )
    _, title, summary, checks, details = warnings[0]
    assert "Credential Manager" in title and "Windows Credential Manager" in summary
    assert "commands" not in checks[0]
    assert "Physics/bastion: No matching entry was found." in details
    assert "Add a generic credential" in details
    assert details.count("mufinder/bastion/phys-user") == 1
    assert "mufinder/glamdring/glam-user" in details


def test_prompt_to_trust_host_key_names_its_actions_and_defaults_to_cancel(
    monkeypatch, answered_choices
) -> None:
    exc = SSHUnknownHostKeyError(
        hostname="glamdring.physics.ox.ac.uk",
        port=22,
        algorithm="ssh-ed25519",
        fingerprint_sha256="SHA256:test",
        key_base64="AAA",
    )

    # The stub answers with the default, which must be the safe choice.
    assert ui_module.prompt_to_trust_host_key(None, _config(), exc) is False
    (prompt,) = answered_choices
    assert prompt["choices"] == [("trust", "Trust host key"), ("cancel", "Cancel")]
    assert (prompt["default"], prompt["escape"]) == ("cancel", "cancel")
    assert "Fingerprint: SHA256:test" in prompt["detailed_text"]

    monkeypatch.setattr(workflow_table_utils, "confirm_choice", lambda *_a, **_k: "trust")
    assert ui_module.prompt_to_trust_host_key(None, _config(), exc) is True


@pytest.mark.parametrize(
    ("failures", "summary", "details", "why"),
    [
        pytest.param(
            [("'c0'", "412770", "scancel: error ")],
            "Could not cancel 'c0' (scheduler job 412770) on SCARF. If it is still queued or "
            "running, it carries on.",
            "scancel: error",
            CANCEL_REFUSED,
            id="one",
        ),
        # A job still being submitted has no scheduler job ID to name.
        pytest.param(
            [("'s0'", "", "Cluster connection is not active.")],
            "Could not cancel 's0' on SCARF. If it is still queued or running, it carries on.",
            "Cluster connection is not active.",
            CANCEL_REFUSED,
            id="no-scheduler-job-id",
        ),
        pytest.param(
            [("'c0'", "1", "refused"), ("a job", "2", "lost")],
            "Could not cancel 2 jobs on SCARF. Any of them still queued or running carries on.\n"
            "'c0' (scheduler job 1)\na job (scheduler job 2)",
            "'c0' (scheduler job 1)\nrefused\n\na job (scheduler job 2)\nlost",
            CANCEL_REFUSED,
            id="several",
        ),
        # Issue 382: the warning says the connection was lost and that Cancel reconnects.
        pytest.param(
            [("'c0'", "412770", "EOFError")],
            "The connection to SCARF was lost, so 'c0' (scheduler job 412770) was not "
            "cancelled. If it is still queued or running, it carries on.",
            "EOFError",
            CANCEL_CONNECTION_LOST,
            id="one-connection-lost",
        ),
        pytest.param(
            [("'c0'", "1", "EOFError"), ("'c1'", "2", "Cluster connection is not active.")],
            "The connection to SCARF was lost, so 2 jobs were not cancelled. Any of them still "
            "queued or running carries on.\n'c0' (scheduler job 1)\n'c1' (scheduler job 2)",
            "'c0' (scheduler job 1)\nEOFError\n\n'c1' (scheduler job 2)\n"
            "Cluster connection is not active.",
            CANCEL_CONNECTION_LOST,
            id="several-connection-lost",
        ),
        # Connected to another cluster by the time the cancel ran: nothing was sent.
        pytest.param(
            [("'c0'", "412770", "Not connected to SCARF (connected to Redwood)")],
            "MuFinder is not connected to SCARF, so 'c0' (scheduler job 412770) was not "
            "cancelled. If it is still queued or running, it carries on.",
            "Not connected to SCARF (connected to Redwood)",
            CANCEL_NOT_CONNECTED,
            id="one-not-connected",
        ),
    ],
)
def test_cancel_failures_warning_names_each_job_and_keeps_the_errors_under_details(
    failures, summary, details, why
) -> None:
    warning = ui_module.cancel_failures_warning("SCARF", failures, why=why)

    assert warning.summary == summary
    assert warning.details == details
    assert warning.checks[0] == (
        "Use 'Cancel' in the Job Dashboard again: it offers to reconnect to SCARF first."
        if why != CANCEL_REFUSED
        else "Use 'Cancel' in the Job Dashboard to try again."
    )
    assert warning.checks[1].startswith(
        f"Use {quote_control('Refresh queue')} in the status bar to see"
    )


@pytest.mark.parametrize(
    ("groups", "failure", "summary", "checks", "details"),
    [
        pytest.param(
            [("SCARF", ["'c0'"])],
            None,
            "SCARF is not connected. Reconnect to cancel 'c0' there?",
            (
                f"{quote_control('Cancel in project only')} ends it in MuFinder alone: it may "
                f"keep running on SCARF. {quote_control('Check now')} can ask about it later.",
            ),
            "",
            id="one-job",
        ),
        pytest.param(
            [("SCARF", ["'c0'", "'c1'"])],
            None,
            "SCARF is not connected. Reconnect to cancel 2 jobs there?",
            (
                f"{quote_control('Cancel in project only')} ends them in MuFinder alone: they "
                f"may keep running on SCARF. {quote_control('Check now')} can ask about them later.",
            ),
            "",
            id="several-jobs",
        ),
        pytest.param(
            [("Redwood", ["'r0'", "'r1'", "'r2'"]), ("SCARF", ["'c0'"])],
            None,
            "Redwood and SCARF are not connected. Reconnect to cancel 4 jobs there "
            "(3 on Redwood and 1 on SCARF)?",
            (
                f"{quote_control('Cancel in project only')} ends them in MuFinder alone: they "
                f"may keep running on Redwood and SCARF. {quote_control('Check now')} can ask "
                "about them later.",
            ),
            "",
            id="several-clusters",
        ),
        pytest.param(
            [("SCARF", ["'c0'", "'c1'"])],
            ui_module.WarningText(
                "Could not establish an SSH session to scarf.example:22.",
                ("Check VPN or network access.",),
                "timed out",
            ),
            "Could not establish an SSH session to scarf.example:22.\n\n"
            "2 jobs on SCARF were not cancelled.",
            (
                "Check VPN or network access.",
                f"{quote_control('Cancel in project only')} ends them in MuFinder alone: they "
                f"may keep running on SCARF. {quote_control('Check now')} can ask about them later.",
            ),
            "timed out",
            id="connection-failed",
        ),
    ],
)
def test_reconnect_to_cancel_question_names_the_clusters_and_their_jobs(
    groups, failure, summary, checks, details
) -> None:
    question = ui_module.reconnect_to_cancel_question(groups, failure)

    assert question == ui_module.WarningText(summary, checks, details)


def test_cancel_failures_warning_names_the_first_few_jobs_and_counts_the_rest() -> None:
    failures = [(f"'c{index}'", str(index), "lost") for index in range(8)]

    warning = ui_module.cancel_failures_warning("SCARF", failures)

    lines = warning.summary.splitlines()
    assert lines[0].startswith("Could not cancel 8 jobs on SCARF.")
    assert lines[1:] == [f"'c{index}' (scheduler job {index})" for index in range(5)] + [
        "and 3 more"
    ]
    assert "'c7' (scheduler job 7)\nlost" in warning.details
