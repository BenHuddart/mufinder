"""Syntax checks for shell templates and rendered cluster commands."""

import shutil
import subprocess

import pytest


def check_bash_syntax(script: str) -> subprocess.CompletedProcess[bytes]:
    """Pass the exact UTF-8 text to Bash without host paths or newline translation."""

    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("bash is not installed")
    assert "\r" not in script
    return subprocess.run([bash, "-n"], input=script.encode("utf-8"), capture_output=True)
