"""Read-only system keyring credential lookup for supported cluster profiles.

Windows uses Credential Manager, macOS uses the login Keychain through
``security`` and Linux uses Secret Service through ``secret-tool``.
"""

from __future__ import annotations

from dataclasses import dataclass
import shlex
import subprocess
import sys
from typing import Callable

from mufinder.domain.cluster import ClusterConfig
from mufinder.services.ssh_client import SSHCredentials

_GLAMDRING_HOSTNAME = "glamdring.physics.ox.ac.uk"
_BASTION_HOSTNAME = "bastion.physics.ox.ac.uk"
_BASTION_SERVICE = "bastion"
_GLAMDRING_SERVICE = "glamdring"
_SECURITY_BIN = "/usr/bin/security"
_SECRET_TOOL_BIN = "/usr/bin/secret-tool"
# Long enough for the user to answer a keyring unlock or access prompt.
_LOOKUP_TIMEOUT_SECONDS = 120


@dataclass(frozen=True, slots=True)
class CredentialStore:
    """The platform password store MuFinder reads cluster passwords from."""

    name: str
    sentence_name: str
    short_name: str


_MACOS_KEYCHAIN = CredentialStore(
    name="macOS Keychain", sentence_name="macOS Keychain", short_name="Keychain"
)
_SECRET_SERVICE_KEYRING = CredentialStore(
    name="system keyring", sentence_name="System keyring", short_name="keyring"
)
_WINDOWS_STORE = CredentialStore(
    name="Windows Credential Manager",
    sentence_name="Windows Credential Manager",
    short_name="Credential Manager",
)


@dataclass(frozen=True, slots=True)
class KeychainCredentialIssue:
    """One missing or inaccessible keyring credential."""

    endpoint: str
    service: str
    account: str
    command: str
    detail: str = ""


class KeychainCredentialError(ConnectionError):
    """Raised when configured keyring credentials cannot be resolved."""

    def __init__(
        self, issues: list[KeychainCredentialIssue], *, store_name: str = _MACOS_KEYCHAIN.name
    ) -> None:
        self.issues = list(issues)
        missing = ", ".join(f"{issue.service}/{issue.account}" for issue in self.issues)
        noun = "credential" if len(self.issues) == 1 else "credentials"
        super().__init__(f"Missing {store_name} {noun}: {missing}")


SubprocessRun = Callable[..., subprocess.CompletedProcess[str]]


def credential_store(*, platform: str | None = None) -> CredentialStore | None:
    """Return the password store MuFinder can read on this platform, if any."""

    resolved_platform = sys.platform if platform is None else platform
    if resolved_platform == "win32":
        return _WINDOWS_STORE
    if resolved_platform == "darwin":
        return _MACOS_KEYCHAIN
    if resolved_platform.startswith("linux"):
        return _SECRET_SERVICE_KEYRING
    return None


def credential_store_for_display(*, platform: str | None = None) -> CredentialStore:
    """Return the store to name in user-facing text, with a generic fallback."""

    return credential_store(platform=platform) or _SECRET_SERVICE_KEYRING


def is_glamdring_keychain_supported(config: ClusterConfig, *, platform: str | None = None) -> bool:
    """Return whether MuFinder can read this cluster's passwords from a system keyring."""

    store = credential_store(platform=platform)
    if store is _WINDOWS_STORE and (
        config.port != 22
        or config.jump_port != 22
        or not config.hostname.strip().isascii()
        or not config.jump_hostname.strip().isascii()
    ):
        return False
    return (
        store is not None
        and config.hostname.strip().lower() == _GLAMDRING_HOSTNAME
        and config.jump_host_enabled
        and config.jump_hostname.strip().lower() == _BASTION_HOSTNAME
        and config.auth_method.strip().lower() == "password"
        and config.jump_auth_method.strip().lower() == "password"
    )


def uses_stored_passwords(config: ClusterConfig, *, platform: str | None = None) -> bool:
    """Whether this profile opts in and still qualifies on this platform."""
    return config.use_macos_keychain_passwords and is_glamdring_keychain_supported(
        config, platform=platform
    )


def _windows_target(service: str, account: str) -> str:
    # Windows ignores case in target names, but SSH accounts are case-sensitive.
    encoded = "".join(
        chr(byte) if byte in b"abcdefghijklmnopqrstuvwxyz0123456789._-" else f"%{byte:02x}"
        for byte in account.encode("utf-8")
    )
    return f"mufinder/{service}/{encoded}"


def keychain_setup_command(*, endpoint: str, account: str, platform: str | None = None) -> str:
    """Return the external setup command or Windows fields for one entry."""

    service = _service_for_endpoint(endpoint)
    if credential_store(platform=platform) is _WINDOWS_STORE:
        if not account:
            return "Enter the username in the cluster profile, then reopen this help."
        return f"Internet or network address: {_windows_target(service, account)}\nUser name: {account}"
    # A profile without a username yet still gets a command to copy and complete.
    account_argument = shlex.quote(account) if account else "<username>"
    if credential_store(platform=platform) is _SECRET_SERVICE_KEYRING:
        label = shlex.quote(f"MuFinder {service} ({account or 'username'})")
        return f"secret-tool store --label={label} service {service} account {account_argument}"
    return f"security add-generic-password -a {account_argument} -s {service} -w"


def keychain_setup_help(
    config: ClusterConfig,
    *,
    platform: str | None = None,
    issues: list[KeychainCredentialIssue] | None = None,
) -> str:
    """Return setup guidance for the required Redwood/Glamdring keyring entries."""

    store = credential_store_for_display(platform=platform)
    failures = []
    for issue in issues or ():
        label = "Physics/bastion" if issue.endpoint == "jump" else "Glamdring"
        # Only the Windows adapter produces entirely application-owned diagnostics.
        reason = issue.detail if store is _WINDOWS_STORE else ""
        failures.append(f"- {label}: {reason or 'Could not read the password.'}")
    if store is _WINDOWS_STORE:
        steps = (
            "Open Credential Manager > Windows Credentials > Add a generic credential. "
            "Add one entry for each account below. Copy the address exactly and enter "
            "the matching user name and password in Windows."
        )
    else:
        steps = "Run each command in a terminal and enter the password when prompted."
        if store is _SECRET_SERVICE_KEYRING:
            steps = (
                "Unlock your Secret Service keyring and install secret-tool if needed "
                "(Ubuntu: sudo apt install libsecret-tools). " + steps
            )
        if not config.jump_username.strip() or not config.username.strip():
            steps += " Replace <username> with the corresponding account name."
    jump = keychain_setup_command(
        endpoint="jump", account=config.jump_username.strip(), platform=platform
    )
    target = keychain_setup_command(
        endpoint="target", account=config.username.strip(), platform=platform
    )
    instructions = (
        f"MuFinder reads existing {store.name} entries. It never saves passwords.\n\n"
        f"{steps}\n\nPhysics (bastion)\n{jump}\n\nGlamdring\n{target}"
    )
    return "\n".join(failures) + "\n\n" + instructions if failures else instructions


def load_keychain_credentials(
    config: ClusterConfig,
    *,
    runner: SubprocessRun = subprocess.run,
    platform: str | None = None,
) -> SSHCredentials:
    """Load Physics/bastion and Glamdring passwords from the platform keyring."""

    store_name = credential_store_for_display(platform=platform).name
    issues: list[KeychainCredentialIssue] = []
    if credential_store(platform=platform) is _WINDOWS_STORE:
        if not uses_stored_passwords(config, platform=platform):
            raise ConnectionError("Windows Credential Manager is not enabled for this connection.")
        for endpoint, account in (("jump", config.jump_username), ("target", config.username)):
            if not account.strip():
                issues.append(
                    KeychainCredentialIssue(
                        endpoint, _service_for_endpoint(endpoint), "", "", "Missing username."
                    )
                )
        if issues:
            raise KeychainCredentialError(issues, store_name=store_name)
    jump_secret = _find_password(
        endpoint="jump",
        account=config.jump_username.strip(),
        platform=platform,
        runner=runner,
        issues=issues,
    )
    target_secret = _find_password(
        endpoint="target",
        account=config.username.strip(),
        platform=platform,
        runner=runner,
        issues=issues,
    )
    if issues:
        raise KeychainCredentialError(issues, store_name=store_name)
    return SSHCredentials(target_secret=target_secret, jump_secret=jump_secret)


def _service_for_endpoint(endpoint: str) -> str:
    return _BASTION_SERVICE if endpoint == "jump" else _GLAMDRING_SERVICE


def _windows_password(service: str, account: str) -> tuple[str | None, str]:
    """Read just the named generic entry. Never forward native or decoder errors."""
    try:
        import pywintypes
        import win32cred
    except (ImportError, OSError):
        return None, "Windows Credential Manager support is unavailable."
    try:
        item = win32cred.CredRead(_windows_target(service, account), win32cred.CRED_TYPE_GENERIC, 0)
    except pywintypes.error as exc:
        if exc.winerror == 1168:  # ERROR_NOT_FOUND
            return None, "No matching entry was found."
        return None, "Could not read the entry in this Windows sign-in session."
    if item.get("UserName") != account:
        return None, "The stored user name does not match the profile."
    blob = item.get("CredentialBlob")
    if not blob:
        return None, "The entry exists but its password is empty."
    if isinstance(blob, bytes):
        try:
            password = blob.decode("utf-16-le")
        except UnicodeDecodeError:
            pass
        else:
            if "\x00" not in password:
                return password, ""
    return None, "The entry does not contain a valid password."


def _lookup_command(*, service: str, account: str, platform: str | None) -> list[str] | None:
    store = credential_store(platform=platform)
    if store is _MACOS_KEYCHAIN:
        return [_SECURITY_BIN, "find-generic-password", "-a", account, "-s", service, "-w"]
    if store is _SECRET_SERVICE_KEYRING:
        return [_SECRET_TOOL_BIN, "lookup", "service", service, "account", account]
    return None


def _find_password(
    *,
    endpoint: str,
    account: str,
    platform: str | None,
    runner: SubprocessRun,
    issues: list[KeychainCredentialIssue],
) -> str | None:
    service = _service_for_endpoint(endpoint)
    command = keychain_setup_command(endpoint=endpoint, account=account, platform=platform)

    def _issue(detail: str) -> None:
        issues.append(
            KeychainCredentialIssue(
                endpoint=endpoint,
                service=service,
                account=account,
                command=command,
                detail=detail,
            )
        )

    if not account:
        _issue("Missing username.")
        return None
    if credential_store(platform=platform) is _WINDOWS_STORE:
        password, detail = _windows_password(service, account)
        if detail:
            _issue(detail)
        return password
    lookup = _lookup_command(service=service, account=account, platform=platform)
    if lookup is None:
        _issue("No supported system keyring on this platform.")
        return None

    try:
        result = runner(
            lookup,
            capture_output=True,
            text=True,
            check=False,
            timeout=_LOOKUP_TIMEOUT_SECONDS,
        )
    except OSError as exc:
        _issue(str(exc))
        return None
    except subprocess.TimeoutExpired:
        _issue(f"Keyring lookup timed out after {_LOOKUP_TIMEOUT_SECONDS} seconds.")
        return None
    if result.returncode == 0:
        secret = str(result.stdout).replace("\n", "").strip()
        if secret:
            return secret
        _issue("The entry exists but its password is empty.")
        return None

    # Only stderr is reported: stdout is where a lookup prints the secret.
    _issue(str(result.stderr or "").strip() or f"Lookup exited with status {result.returncode}.")
    return None
