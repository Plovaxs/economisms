"""The desktop application refuses to start on Windows, with a message, instead of a traceback.

Measured on a real Windows runner (the `desktop-platforms` workflow): importing the desktop modules
there fails with `ModuleNotFoundError: No module named 'fcntl'` (the one-window lock and the job
artifact store use POSIX advisory locks), so `econosim desktop` used to end in a stack trace. The
project does not claim a Windows port it has not built; what it owes a Windows user is a plain
sentence. This file imports only `prometheus.cli` and `displaycheck`, which import everywhere, so
the Windows leg of that workflow can run it.
"""

from __future__ import annotations

import subprocess
import sys
import time

import pytest

from prometheus import cli
from prometheus.desktop import displaycheck
from tests.unit import desktop_ui_support as support


def test_windows_is_refused_and_the_message_says_what_to_do() -> None:
    problem = displaycheck.platform_problem("win32")
    assert problem is not None
    text = problem.text()
    assert "Windows" in text
    assert "Linux" in text and "browser" in text


@pytest.mark.parametrize("platform", ["linux", "darwin", "freebsd14", "cygwin"])
def test_other_platforms_are_not_refused_by_name(platform: str) -> None:
    assert displaycheck.platform_problem(platform) is None


def test_the_running_platform_is_judged_by_its_real_name() -> None:
    assert (displaycheck.platform_problem() is not None) == (sys.platform == "win32")


def test_econosim_desktop_refuses_before_importing_the_desktop_module(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    # if the guard did not come first, importing this would be attempted (and fail loudly here)
    monkeypatch.setitem(sys.modules, "prometheus.desktop.__main__", None)
    assert cli.main(["desktop", "--check"]) == 2
    err = capsys.readouterr().err
    assert err.startswith("econosim desktop: ")
    assert "does not run on Windows" in err


def test_a_supported_platform_reaches_the_desktop_module(monkeypatch: pytest.MonkeyPatch) -> None:
    """The guard must not be a wall: off Windows, the call is handed to the desktop's own main."""
    called: list[list[str] | None] = []
    fake = type(sys)("fake_desktop_main")
    fake.main = lambda argv: called.append(argv) or 0  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "prometheus.desktop.__main__", fake)
    monkeypatch.setattr(sys, "platform", "linux")
    assert cli.main(["desktop", "--check"]) == 0
    assert called == [["--check"]]


@pytest.mark.skipif(sys.platform == "win32", reason="needs /bin/ps")
def test_children_are_found_through_ps_where_there_is_no_proc(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """macOS has no /proc: the desktop tests count worker children through `ps` there. Exercised on
    every platform that has `ps` by pretending /proc is absent."""
    monkeypatch.setattr(support.Path, "is_dir", lambda self: False)
    child = subprocess.Popen(  # noqa: S603 - fixed argv, this interpreter
        [sys.executable, "-c", "import time; time.sleep(60)  # econosim-marker-7f3a"]
    )
    try:
        deadline = time.monotonic() + 10
        found: list[int] = []
        while time.monotonic() < deadline and child.pid not in found:
            found = support.child_processes(b"econosim-marker-7f3a")
            time.sleep(0.05)
        assert child.pid in found
        assert support.child_processes(b"a-marker-nothing-has-5c1e") == []
    finally:
        child.kill()
        child.wait()
