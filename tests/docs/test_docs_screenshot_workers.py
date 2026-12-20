"""How ``docs_screenshots.workers`` runs render workers, reports a failure and re-runs a crash.

The module imports no Qt, so it is imported here directly. The workers are a
stand-in script that takes the renderer's done-file option and scene names:
POSIX workers raise real signals. Windows workers return the status of an
access violation or Ctrl+C without raising a fault or opening a crash dialog.
"""

from __future__ import annotations

from pathlib import Path
import signal
import sys
import textwrap

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from docs_screenshots.workers import DONE_FILE_OPTION, describe_exit, render_shares  # noqa: E402

CRASH = "access violation (0xC0000005)" if sys.platform == "win32" else "signal SIGSEGV (-11)"
STOP = "status 3221225786" if sys.platform == "win32" else "signal SIGTERM (-15)"

FAKE_WORKER = textwrap.dedent(
    """
    import faulthandler, os, pathlib, signal, sys, time
    if sys.platform == "win32":
        import ctypes

    faulthandler.enable(all_threads=True)
    assert sys.argv[1] == {option!r}
    done_file = pathlib.Path(sys.argv[2])
    log = pathlib.Path({log!r})
    started = log / done_file.with_suffix(".started").name

    def crash():
        if sys.platform == "win32":
            ctypes.windll.kernel32.ExitProcess(0xC0000005)
        os.kill(os.getpid(), signal.SIGSEGV)

    def wait_for(marker):
        deadline = time.monotonic() + 3
        while not marker.exists():
            if time.monotonic() > deadline:
                sys.exit("Timed out waiting for " + marker.name)
            time.sleep(0.05)

    for name in sys.argv[3:]:
        with started.open("a") as stream:
            stream.write(name + "\\n")
        crashed_before = log / name
        if name == "crash-once-sync":
            wait_for(log / "waiting")
            if crashed_before.exists():
                (log / "rerun").touch()
        if name.startswith("crash-always-") or (
            name.startswith("crash-once-") and not crashed_before.exists()
        ):
            crashed_before.touch()
            crash()
        if name.startswith("term-"):
            if sys.platform == "win32":
                ctypes.windll.kernel32.ExitProcess(0xC000013A)  # STATUS_CONTROL_C_EXIT
            os.kill(os.getpid(), signal.SIGTERM)
        if name.startswith("raise-"):
            sys.exit(1)
        if name.startswith("wait-for-rerun-"):
            (log / "waiting").touch()
            wait_for(log / "rerun")
        with done_file.open("a") as stream:
            stream.write(name + "\\n")
        if name.startswith("crash-after-"):
            crash()
    """
)


@pytest.fixture
def worker_command(tmp_path: Path) -> tuple[list[str], Path]:
    """The stand-in worker's command and the directory of per-process scene logs."""

    log = tmp_path / "logs"
    log.mkdir()
    script = tmp_path / "fake_worker.py"
    script.write_text(FAKE_WORKER.format(option=DONE_FILE_OPTION, log=str(log)), encoding="utf-8")
    return [sys.executable, str(script)], log


def _started(log: Path) -> list[str]:
    # Separate writers avoid concurrent appends losing entries on Windows.
    logs = sorted(log.glob("*.started"), key=lambda path: int(path.stem))
    return [name for path in logs for name in path.read_text(encoding="utf-8").split()]


def test_workers_that_all_succeed_report_nothing(worker_command, capfd) -> None:
    command, log = worker_command

    assert render_shares([["a", "b"], ["c"], []], command)

    assert sorted(_started(log)) == ["a", "b", "c"]
    assert "exited with" not in capfd.readouterr().err


def test_a_crashed_worker_is_reported_and_its_unwritten_scenes_rerun_once(
    worker_command, capfd
) -> None:
    command, log = worker_command

    assert render_shares([["a", "crash-once-b", "c"], ["d"]], command)

    started = _started(log)
    # "a" was written before the crash, so the re-run renders "crash-once-b" and "c".
    assert sorted(started) == sorted(["a", "crash-once-b", "d", "crash-once-b", "c"])
    err = capfd.readouterr().err
    assert f"Render worker 1 exited with {CRASH}." in err
    assert "Its scenes: a, crash-once-b, c." in err
    assert "It was on: crash-once-b." in err
    assert "Rendered before it ended: a." in err
    assert "Re-running its 2 unrendered scenes in a fresh process." in err
    # The fault handler in the worker printed the Python stack of the crash.
    if sys.platform != "win32":
        assert "Fatal Python error: Segmentation fault" in err
    assert "Render worker 2" not in err


def test_a_crash_after_the_last_scene_does_not_repeat_it(worker_command, capfd) -> None:
    command, log = worker_command

    assert render_shares([["crash-after-a"]], command)

    assert _started(log) == ["crash-after-a"]
    err = capfd.readouterr().err
    assert f"Render worker 1 exited with {CRASH}." in err
    assert "nothing to re-run" in err


def test_a_second_crash_fails_the_render(worker_command, capfd) -> None:
    command, log = worker_command

    assert not render_shares([["a", "crash-always-b", "c"]], command)

    assert _started(log) == ["a", "crash-always-b", "crash-always-b"]
    err = capfd.readouterr().err
    assert f"Render worker 1 exited with {CRASH}." in err
    assert f"Re-run worker 1 exited with {CRASH}." in err
    assert "Its scenes: crash-always-b, c." in err


def test_a_worker_that_exits_with_a_status_fails_at_once(worker_command, capfd) -> None:
    command, log = worker_command

    assert not render_shares([["a", "raise-b", "c"], ["d"]], command)

    assert sorted(_started(log)) == ["a", "d", "raise-b"]
    err = capfd.readouterr().err
    assert "Render worker 1 exited with status 1." in err
    assert "It was on: raise-b." in err
    assert "Re-running" not in err


def test_a_rerun_starts_while_the_other_workers_still_run(worker_command, capfd) -> None:
    command, log = worker_command

    # The second worker finishes only once the first worker's crashed scene has
    # been started again, so the render passes only if the re-run does not wait
    # for it.
    assert render_shares([["crash-once-sync"], ["wait-for-rerun-b"]], command)

    assert sorted(_started(log)) == ["crash-once-sync", "crash-once-sync", "wait-for-rerun-b"]
    err = capfd.readouterr().err
    assert f"Render worker 1 exited with {CRASH}." in err
    assert "Render worker 2" not in err


def test_a_stopped_worker_is_not_rerun(worker_command, capfd) -> None:
    command, log = worker_command

    assert not render_shares([["a", "term-b", "c"]], command)

    assert _started(log) == ["a", "term-b"]
    err = capfd.readouterr().err
    assert f"Render worker 1 exited with {STOP}." in err
    assert "Re-running" not in err


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        (-signal.SIGSEGV, "signal SIGSEGV (-11)"),
        (-signal.SIGABRT, f"signal SIGABRT ({-signal.SIGABRT})"),
        (0xC0000005, "access violation (0xC0000005)"),
        (3, "status 3"),
        (-200, "signal 200 (-200)"),
    ],
)
def test_an_exit_code_is_described_by_its_signal_or_status(code: int, expected: str) -> None:
    assert describe_exit(code) == expected
