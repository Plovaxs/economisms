"""Listen to the web app with a real screen reader (Orca) in a real Firefox, and check what it says.

`audit_web_keyboard.py` reads the browser's accessibility tree, which is what a screen reader is
*given*. This tool runs the screen reader itself: Orca, on an X display with no screen attached
(Xvfb), a private D-Bus session and AT-SPI bus, Firefox driven by geckodriver, and keys sent as
real X key events (`xdotool`). Orca's own debug log records every string it sends to speech
(`SPEECH OUTPUT: '...'`); that is what is read here. The text goes through speech-dispatcher to
the eSpeak NG synthesiser, and the audio is thrown away (libao's `null` driver), so no sound is
heard by anyone: what is checked is the words, not the voice.

    dbus-run-session -- python tools/audit_screen_reader.py --dist frontend/dist
    dbus-run-session -- python tools/audit_screen_reader.py --self-test

`tools/run_screen_reader_audit.sh` starts the display and the session bus, then runs this. It is
written for the Linux CI runner (the `screen-reader` workflow); on a desktop that has a real
session, running it will not touch that session (everything it starts has its own HOME, XDG
directories, D-Bus and display), but Firefox must not be the sandboxed snap build.

What it checks, per page: the page is read on load and says its `<h1>` and no decorative symbol
(a "check mark" spoken for an icon is noise); Tab, stop by stop, says the accessible name and the
role of what took focus; a modal dialog announces itself; an arrow key in a radio group says the
newly selected option. `--self-test` first runs the same checks against two small fixture pages,
one clean and one with three planted defects, and fails unless the clean page is clean and every
planted defect is found: a checker that cannot fail proves nothing.

What it is not: not a person using a screen reader, not NVDA, JAWS or VoiceOver (the other
products people actually use, with different speech), not a check that the sound is pleasant, and
not a measure of how long it takes to get anywhere. The English strings are Orca 46's. Standard
library only.
"""

from __future__ import annotations

import argparse
import http.server
import json
import os
import re
import shutil
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
import tty
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from audit_web_keyboard import EMPTY_ROLES, MAX_STOPS, NEEDS_NAME, accessible, ask
from audit_web_pages import DEFAULT_PAGES, HEIGHT, WIDTH
from capture_web_screenshots import STORAGE_KEY, Driver

ROOT = Path(__file__).resolve().parent.parent

# Orca's line for a string it presents: `21:31:26.670278 - SPEECH OUTPUT: 'Skip to content'`, with
# a trailing dict on some (`{'established': False}`, and with a speech server running a nested
# `{'established': False, 'family': {...}}`). A quote inside the string is not escaped, so the
# pattern is anchored at the end of the line.
SPEECH_LINE = re.compile(
    r"^(?P<h>\d{2}):(?P<m>\d{2}):(?P<s>\d{2}\.\d+) - SPEECH OUTPUT: "
    r"'(?P<text>.*?)'(?: \{.*\})?\s*$"
)

# What Orca says for each ARIA/HTML role the browser reports, in the words of Orca 46 in English.
# Any of the phrases in the tuple is enough. A role not listed here is not checked for its word.
ROLE_WORDS: dict[str, tuple[str, ...]] = {
    "link": ("link",),
    "button": ("button",),
    "radio": ("radio button",),
    "checkbox": ("check box", "checkbox"),
    "switch": ("switch", "toggle button"),
    "textbox": ("entry", "edit", "text"),
    "searchbox": ("entry", "search", "text"),
    "spinbutton": ("spin button",),
    "combobox": ("combo box",),
    "slider": ("slider",),
    "tab": ("page tab", "tab"),
    "menuitem": ("menu item",),
}
# Words that describe a role or a state and are not a name. A stop that says only these has said
# nothing a person could use.
VOCABULARY = frozenset(
    (
        "link button push toggle radio check box checkbox switch entry edit text search spin combo "
        "slider tab page menu item selected not checked unchecked pressed expanded collapsed "
        "visited unvisited focus mode browse leaving navigation panel main content landmark "
        "heading level"
    ).split()
)
# Symbols the app draws for the eye only. If Orca speaks them, they were not hidden from it.
DECORATIVE = ("✓", "✕", "✔", "✗", "check mark", "multiplication x", "ballot x")
# What Orca says when a key is pressed (key echo), learned from its log. Not part of the page.
KEY_ECHO = frozenset(
    {"tab", "shift tab", "enter", "escape", "return", "space", "control k"}
    | {"left control", "right control", "left shift", "right shift", "left alt", "right alt"}
)


@dataclass(frozen=True)
class Utterance:
    clock: float
    text: str


def parse_speech(log: str) -> list[Utterance]:
    """Every string Orca presented, in order, from the text of its debug log."""
    found: list[Utterance] = []
    for line in log.splitlines():
        match = SPEECH_LINE.match(line)
        if match:
            clock = int(match["h"]) * 3600 + int(match["m"]) * 60 + float(match["s"])
            found.append(Utterance(clock, match["text"]))
    return found


def words(text: str) -> str:
    """Lower case, letters and digits only, single spaces: for comparing what was said to a name."""
    return " ".join(re.sub(r"[^0-9a-z]+", " ", text.casefold()).split())


def said(phrase: str, speech: str) -> bool:
    """Whether `phrase` appears in `speech` as whole words (both compared in `words` form)."""
    needle = words(phrase)
    return bool(needle) and f" {needle} " in f" {words(speech)} "


def content_words(speech: str) -> list[str]:
    """The words in `speech` that are not the vocabulary of roles and states."""
    return [w for w in words(speech).split() if w not in VOCABULARY]


def drop_key_echo(texts: list[str]) -> list[str]:
    return [t for t in texts if t.strip().casefold() not in KEY_ECHO]


def check_stop(name: str, role: str, label: str, spoken: list[str]) -> list[str]:
    """Is what was spoken for one focused control consistent with the browser's name and role?"""
    if not spoken:
        return [f"{name}: Orca said nothing when it took focus"]
    speech = " ".join(spoken)
    problems: list[str] = []
    if label and role in NEEDS_NAME and not said(label, speech):
        problems.append(f"{name}: its name '{label}' was not spoken (heard: {speech!r})")
    if not label and role in NEEDS_NAME:
        problems.append(f"{name}: role {role} has no accessible name (heard: {speech!r})")
    if not content_words(speech):
        problems.append(f"{name}: only its role or state was spoken, no name (heard: {speech!r})")
    phrases = ROLE_WORDS.get(role)
    if phrases and not any(said(p, speech) for p in phrases):
        problems.append(f"{name}: its role '{role}' was not spoken (heard: {speech!r})")
    return problems


def check_page_speech(
    heading: str, tones: list[str], spoken: list[str], complete: bool = True
) -> list[str]:
    """What Orca said as the page was read top to bottom: the heading, the hidden tone words (only
    when the reading reached the end of the page), and no decoration."""
    speech = " ".join(spoken)
    problems: list[str] = []
    if not spoken:
        return ["the page was loaded and Orca said nothing"]
    if heading and not said(heading, speech):
        problems.append(f"the page heading '{heading}' was not spoken")
    for tone in sorted(set(tones)):
        if complete and not said(tone, speech):
            problems.append(
                f"the hidden word '{tone}' (a status colour must not carry alone) was not spoken"
            )
    for symbol in DECORATIVE:
        if symbol in speech or said(symbol, speech):
            problems.append(f"the decorative symbol {symbol!r} was spoken")
    return problems


def pump(source_fd: int, destination: Path) -> None:
    """Copy everything read from `source_fd` into `destination`, flushing after every read.

    Orca writes its debug log through an ordinary Python file, which is buffered in blocks when it
    is a regular file: lines reach the disk seconds late, in bursts, and a spoken string can sit in
    the buffer until later output pushes it out. That showed as speech that arrived "with the next
    key", and it made "the log is quiet" meaningless. Python buffers by line when the file is a
    terminal, so Orca is given a pseudo-terminal and this copies what it prints."""
    with destination.open("ab") as out:
        while True:
            try:
                data = os.read(source_fd, 65536)
            except OSError:  # the other end was closed: Orca has exited
                return
            if not data:
                return
            out.write(data.replace(b"\r\n", b"\n"))
            out.flush()


class Listener:
    """Reads Orca's debug log as it grows."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.last: list[Utterance] = []  # the utterances of the last settle, with their clocks

    def mark(self) -> int:
        return self.path.stat().st_size if self.path.exists() else 0

    def utterances_since(self, mark: int) -> list[Utterance]:
        with self.path.open("rb") as handle:
            handle.seek(mark)
            chunk = handle.read().decode("utf-8", "replace")
        return parse_speech(chunk)

    def texts_since(self, mark: int) -> list[str]:
        return [u.text for u in self.utterances_since(mark)]

    def settle(
        self, mark: int, *, first: float = 6.0, quiet: float = 1.5, limit: float = 25.0
    ) -> list[str]:
        """Wait until Orca has finished reacting to what was done since `mark`, then return what
        it said (the key echo dropped).

        "Finished" is judged by Orca's whole debug log, not by its speech: wait up to `first` s
        for the log to start growing (Orca has noticed), then until it has not grown for `quiet`
        s (Orca is idle), or `limit` s in all. Waiting for speech alone cannot tell a control
        that is silent from one Orca has not got to yet, and an answer that came late was then
        counted against the next key: the first version did that and every stop was off by one.
        Orca is slower than a person tabbing, because every event is a series of questions to the
        browser."""
        began = time.monotonic()
        size = self.mark()
        last = began if size > mark else None
        while True:
            now = time.monotonic()
            current = self.mark()
            if current != size:
                size, last = current, now
            if last is None:
                if now - began >= first:
                    break
            elif now - last >= quiet or now - began >= limit:
                break
            time.sleep(0.05)
        self.last = [
            u for u in self.utterances_since(mark) if u.text.strip().casefold() not in KEY_ECHO
        ]
        return [u.text for u in self.last]

    def debug_since(self, mark: int, limit: int = 10) -> list[str]:
        """Lines of Orca's log about keys, focus and the caret since `mark`: why it was silent."""
        with self.path.open("rb") as handle:
            handle.seek(mark)
            chunk = handle.read().decode("utf-8", "replace")
        pattern = re.compile(r"KEYBINDINGS|INPUT EVENT HANDLER|CARET|locus of focus|SayAll|SAY ALL")
        hits = [ln[:180] for ln in chunk.splitlines() if pattern.search(ln)]
        return hits[:limit]


class Stack:
    """Everything the audit needs, started in order and stopped by the handles recorded here (never
    by name): the AT-SPI bus, speech-dispatcher, Orca, the gateway, geckodriver and Firefox."""

    def __init__(self, dist: Path | None, base_url: str | None, verbose: bool) -> None:
        self.dist = dist
        self.base_url = base_url
        self.verbose = verbose
        self.nudge = False
        self.work = Path(tempfile.mkdtemp(prefix="screen-reader-audit-"))
        self.procs: list[subprocess.Popen[bytes]] = []
        self.env = dict(os.environ)
        self._driver: Driver | None = None
        self.window = ""
        self.orca_log = self.work / "orca.debug"
        self.listener = Listener(self.orca_log)
        self._pty: tuple[int, int] | None = None

    @property
    def driver(self) -> Driver:
        if self._driver is None:
            raise SystemExit("the browser has not been started")
        return self._driver

    @property
    def url(self) -> str:
        if not self.base_url:
            raise SystemExit("no page address: give --dist, --base-url or --self-test")
        return self.base_url.rstrip("/")

    def run(self, argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        """Run a short command to completion in this stack's environment."""
        return subprocess.run(  # noqa: S603 - argv is built from literals and `tool()` in this file
            argv, env=self.env, text=True, check=False, timeout=30, **kwargs
        )

    def start(
        self, argv: list[str], log: str, env: dict[str, str] | None = None
    ) -> subprocess.Popen[bytes]:
        handle = (self.work / log).open("wb")
        proc = subprocess.Popen(  # noqa: S603 - fixed argv built here, never from input
            argv, stdout=handle, stderr=subprocess.STDOUT, env=env or self.env
        )
        self.procs.append(proc)
        return proc

    def prepare_environment(self) -> None:
        if "DISPLAY" not in os.environ or "DBUS_SESSION_BUS_ADDRESS" not in os.environ:
            raise SystemExit(
                "needs an X display and a D-Bus session: run it through "
                "tools/run_screen_reader_audit.sh (or `dbus-run-session -- python ...` under Xvfb)"
            )
        home = self.work / "home"
        runtime = self.work / "run"
        for directory in (
            home,
            runtime,
            home / ".config" / "speech-dispatcher",
            self.work / "speechd",
        ):
            directory.mkdir(parents=True, exist_ok=True)
        runtime.chmod(0o700)
        (home / ".libao").write_text("default_driver=null\n")
        self.write_orca_settings()
        (home / ".config" / "speech-dispatcher" / "speechd.conf").write_text(
            f'LogLevel 2\nLogDir "{self.work / "speechd"}"\n'
            'AudioOutputMethod "libao"\n'
            'AddModule "espeak-ng" "sd_espeak-ng" "espeak-ng.conf"\nDefaultModule espeak-ng\n'
        )
        self.env.update(
            HOME=str(home),
            XDG_RUNTIME_DIR=str(runtime),
            XDG_CONFIG_HOME=str(home / ".config"),
            XDG_DATA_HOME=str(home / ".local" / "share"),
            GNOME_ACCESSIBILITY="1",
            NO_AT_BRIDGE="0",
            LANG="C.UTF-8",
        )

    def write_orca_settings(self) -> None:
        """Orca's own settings file, with the one setting this audit changes.

        By default Orca reads a web page aloud, by itself, as soon as it has loaded ("Start speaking
        when the page loads", `sayAllOnLoad`). That runs for as long as the page is long, keeps
        Orca's log busy so that nothing can tell when it is idle, and answers keys late. A user can
        turn it off in Orca's preferences and many do; here the audit turns it off in the same
        place. Everything else is Orca's default: a settings file that exists but names only this
        one setting is read over the defaults, and a missing file is what makes Orca treat the
        start as the first and write its own."""
        prefs = self.work / "orca-prefs"
        for directory in (prefs, prefs / "app-settings", prefs / "orca-scripts"):
            directory.mkdir(parents=True, exist_ok=True)
        settings = {
            "general": {"sayAllOnLoad": False},
            "profiles": {
                "default": {
                    "profile": ["Default", "default"],
                    "pronunciations": {},
                    "keybindings": {},
                }
            },
            "pronunciations": {},
            "keybindings": {},
        }
        (prefs / "user-settings.conf").write_text(json.dumps(settings, indent=4))

    def boot(self) -> None:
        self.prepare_environment()
        launcher = next(
            (
                p
                for p in (
                    "/usr/libexec/at-spi-bus-launcher",
                    "/usr/lib/at-spi2-core/at-spi-bus-launcher",
                )
                if Path(p).exists()
            ),
            None,
        )
        if launcher is None:
            raise SystemExit("at-spi-bus-launcher not found (package at-spi2-core)")
        self.start([launcher, "--launch-immediately"], "atspi.log")
        time.sleep(1.5)
        self.run(
            [
                tool("gsettings"),
                "set",
                "org.gnome.desktop.interface",
                "toolkit-accessibility",
                "true",
            ]
        )
        master, slave = os.openpty()
        tty.setraw(slave)  # no newline translation on the way through
        self._pty = (master, slave)
        threading.Thread(target=pump, args=(master, self.orca_log), daemon=True).start()
        self.start(
            [
                tool("orca"),
                f"--debug-file={os.ttyname(slave)}",
                "-u",
                str(self.work / "orca-prefs"),
                "--replace",
            ],
            "orca.out",
        )
        self.wait_for_speech("Screen reader on", 30)
        if self.dist is not None:
            self.base_url = "http://127.0.0.1:18080"
            self.start(
                [
                    sys.executable,
                    "-m",
                    "prometheus.webgateway",
                    "serve",
                    "--dist",
                    str(self.dist),
                    "--port",
                    "18080",
                ],
                "gateway.log",
            )
        gecko = shutil.which("geckodriver") or str(
            Path(os.environ.get("GECKOWEBDRIVER", "")) / "geckodriver"
        )
        self.start([gecko, "--port", "4444"], "geckodriver.log")
        self.wait_http("http://127.0.0.1:4444/status", 30)
        if self.base_url and self.dist is not None:
            self.wait_http(self.base_url + "/health/live", 60, "gateway.log")
        driver = Driver("http://127.0.0.1:4444")
        caps = {
            "alwaysMatch": {"moz:firefoxOptions": {"prefs": {"accessibility.force_disabled": 0}}}
        }
        driver.session = driver.call("POST", "/session", {"capabilities": caps})["sessionId"]
        self._driver = driver
        driver.resize(HEIGHT, WIDTH)
        time.sleep(2)
        self.focus_window()

    def wait_for_speech(self, phrase: str, seconds: float) -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if self.orca_log.exists() and any(phrase in t for t in self.listener.texts_since(0)):
                return
            time.sleep(0.3)
        raise SystemExit(
            f"Orca never said {phrase!r} within {seconds:.0f} s: it did not start (see {self.work})"
        )

    def wait_http(self, url: str, seconds: float, log: str = "") -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            try:
                with urllib.request.urlopen(url, timeout=3):  # noqa: S310 - local, http only
                    return
            except OSError:
                time.sleep(0.5)
        tail = ""
        if log and (self.work / log).exists():
            tail = "\n" + (self.work / log).read_text(errors="replace")[-1500:]
        raise SystemExit(f"{url} did not answer within {seconds:.0f} s{tail}")

    def focus_window(self) -> None:
        found = self.run(
            [tool("xdotool"), "search", "--onlyvisible", "--class", "firefox"],
            capture_output=True,
        ).stdout.split()
        if not found:
            raise SystemExit("no Firefox window found on the display")
        self.window = found[0]
        self.run([tool("xdotool"), "windowfocus", "--sync", self.window])

    def key(self, *names: str) -> float:
        """Press keys; returns when, in seconds since midnight (the clock Orca's log uses)."""
        pressed = time.localtime()
        clock = pressed.tm_hour * 3600 + pressed.tm_min * 60 + pressed.tm_sec + (time.time() % 1)
        result = self.run([tool("xdotool"), "key", "--clearmodifiers", *names])
        if result.returncode != 0:
            raise SystemExit(f"xdotool could not press {names}")
        if self.nudge:
            time.sleep(0.5)
            self.run([tool("xdotool"), "key", "Shift_L"])
        return clock

    def stop(self) -> None:
        if self._driver is not None and self._driver.session:
            try:
                self._driver.stop()
            except OSError:
                pass
        for proc in reversed(self.procs):
            proc.terminate()
        for proc in self.procs:
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
        if self._pty is not None:
            for fd in self._pty:
                try:
                    os.close(fd)
                except OSError:
                    pass
            self._pty = None

    def keep_logs(self, destination: Path) -> None:
        destination.mkdir(parents=True, exist_ok=True)
        for name in ("orca.debug", "orca.out", "atspi.log", "gateway.log", "geckodriver.log"):
            source = self.work / name
            if source.exists():
                shutil.copy(source, destination / name)
        speechd = self.work / "speechd"
        if speechd.exists():
            for source in speechd.glob("*.log"):
                shutil.copy(source, destination / f"speechd-{source.name}")


def tool(name: str) -> str:
    """The absolute path of a program this needs, or a clear stop if it is not installed."""
    found = shutil.which(name)
    if found is None:
        raise SystemExit(f"{name} is not installed (see the screen-reader workflow's apt step)")
    return found


def pages_to_audit(chosen: str) -> list[str]:
    return [p for p in chosen.split(",") if p] or list(DEFAULT_PAGES)


def open_page(stack: Stack, route: str) -> list[str]:
    """Load a route and return what Orca said while the page was read on load."""
    mark = stack.listener.mark()
    stack.driver.call("POST", stack.driver.at("/url"), {"url": stack.url + route})
    spoken = stack.listener.settle(mark, first=8.0, quiet=2.5, limit=40.0)
    focus_content(stack)
    return spoken


def focus_content(stack: Stack) -> None:
    """Put keyboard focus in the page itself.

    After WebDriver loads a page the keyboard focus can still be in Firefox's address bar: Tab then
    walks the toolbar, and Orca is still in focus mode (an editable field), where it switches its
    reading keys off. `document.hasFocus()` says whether the page has the focus; F6 is Firefox's
    own way to move it from the address bar to the page."""
    stack.focus_window()
    for _ in range(3):
        if stack.driver.script("return document.hasFocus()"):
            break
        mark = stack.listener.mark()
        stack.key("F6")
        stack.listener.settle(mark)
    else:
        raise SystemExit("could not put keyboard focus in the page (document.hasFocus() is false)")
    stack.driver.script("if (document.activeElement) document.activeElement.blur();")
    time.sleep(0.5)


def read_by_lines(stack: Stack, limit: int = 150) -> tuple[list[str], bool]:
    """Read the page the way a screen-reader user does: caret to the top, then the Down arrow.

    Each press moves Orca's browse-mode caret one line and speaks it. Returns what was said and
    whether the end of the page was reached (a press that says nothing new, twice) before `limit`.
    Orca's "Say All" (keypad plus) is not bound in this setup (the key is only echoed as '+'), and
    Orca does not read a page when it loads; both were learned from its log, not assumed."""
    mark = stack.listener.mark()
    stack.key("ctrl+Home")
    heard = stack.listener.settle(mark)
    if not heard:
        # Orca can still be in focus mode, where this key is not its own. A control that is not
        # editable takes it back to browse mode (it says so); then try again.
        mark = stack.listener.mark()
        stack.key("Tab")
        stack.listener.settle(mark)
        mark = stack.listener.mark()
        stack.key("ctrl+Home")
        heard = stack.listener.settle(mark)
    if not heard and stack.verbose:
        print(
            "      ctrl+Home said nothing; Orca's log:",
            *stack.listener.debug_since(mark),
            sep="\n        ",
        )
    lines = list(heard)
    previous = heard
    stalled = 0
    silent_shown = 0
    for _ in range(limit):
        mark = stack.listener.mark()
        stack.key("Down")
        heard = stack.listener.settle(mark)
        if not heard and stack.verbose and silent_shown < 3:
            silent_shown += 1
            print(
                "      Down said nothing; Orca's log:",
                *stack.listener.debug_since(mark, 14),
                sep="\n        ",
            )
        if not heard or heard == previous:
            stalled += 1
            if stalled >= 2:
                return lines, True
        else:
            stalled = 0
            lines += heard
        previous = heard
    return lines, False


def read_page(stack: Stack, route: str, spoken: list[str], complete: bool) -> list[str]:
    heading = stack.driver.script(
        "const h=document.querySelector('h1');return h?h.textContent.trim():''"
    )
    tones = stack.driver.script(
        "return [...document.querySelectorAll('.sr-only')].map(e=>e.textContent.trim())"
        ".filter(t=>t==='favourable'||t==='unfavourable')"
    )
    found = check_page_speech(str(heading), list(tones), spoken, complete)
    return [f"{route}: {p}" for p in found]


def tab_walk(stack: Stack, route: str) -> tuple[list[str], int, list[str]]:
    """Tab from the top: every stop must be spoken as the browser says it is named."""
    problems: list[str] = []
    transcript: list[str] = []
    reachable = ask(stack.driver, "collect")
    seen: set[int] = set()
    stops = 0
    for _ in range(MAX_STOPS):
        mark = stack.listener.mark()
        pressed = stack.key("Tab")
        spoken = stack.listener.settle(mark)
        stop = ask(stack.driver, "stop")
        if stop["none"]:
            break
        index = stop["index"]
        if index in seen and index >= 0:
            break
        if index >= 0:
            seen.add(index)
        stops += 1
        role, label = accessible(stack.driver)
        name = f"{route} {stop['tag'].lower()} '{stop['text']}'"
        transcript.append(f"{role:12s} {label[:40]!r:44s} -> {' | '.join(spoken)}")
        if stack.verbose:
            when = [f"+{u.clock - pressed:.1f}s {u.text!r}" for u in stack.listener.last]
            transcript.append(f"        timeline: {'; '.join(when)}")
        if not spoken and stack.verbose:
            transcript += [f"        dbg: {line}" for line in stack.listener.debug_since(mark)]
        if stop["tag"] == "SUMMARY":
            continue  # a native disclosure widget: Gecko gives it no role, Orca's wording varies
        if role in EMPTY_ROLES:
            # the keyboard audit reports a missing role; here, that it is not silent
            if not spoken:
                problems.append(f"{name}: takes focus, has no role, and Orca said nothing")
            continue
        problems += check_stop(name, role, label, spoken)
    else:
        problems.append(f"{route}: focus did not leave or cycle within {MAX_STOPS} Tab presses")
    problems += [
        f"{route}: never reached by Tab: {c['tag'].lower()} '{c['text']}'"
        for i, c in enumerate(reachable)
        if i not in seen
    ]
    return problems, stops, transcript


def dialog_check(stack: Stack, route: str) -> list[str]:
    """Ctrl+K opens the command palette: Orca must announce a dialog, by its name."""
    problems: list[str] = []
    mark = stack.listener.mark()
    stack.key("ctrl+k")
    spoken = stack.listener.settle(mark)
    state = ask(stack.driver, "dialogs")
    label = stack.driver.script(
        "const d=document.querySelector('[role=dialog]');"
        "return d?(d.getAttribute('aria-label')||''):''"
    )
    speech = " ".join(spoken)
    if state["count"] != 1:
        problems.append(f"{route}: Ctrl+K did not open one dialog ({state['count']})")
    elif not said("dialog", speech):
        problems.append(
            f"{route}: the command palette opened and Orca did not say 'dialog' (heard: {speech!r})"
        )
    elif label and not said(str(label), speech):
        problems.append(f"{route}: the dialog's name '{label}' was not spoken (heard: {speech!r})")
    mark = stack.listener.mark()
    stack.key("Escape")
    stack.listener.settle(mark, first=1.5)
    return problems


def radio_check(stack: Stack, route: str) -> list[str]:
    """In a radio group an arrow key selects the next option: Orca must say which and 'selected'."""
    problems: list[str] = []
    for index, group in enumerate(ask(stack.driver, "radios")):
        if group["size"] < 2:
            continue
        label = group["label"].strip()
        if not ask(stack.driver, "focusRadio", index):
            problems.append(f"{route}: radio group '{label}' has no selected radio to focus")
            continue
        mark = stack.listener.mark()
        stack.key("Right")
        spoken = stack.listener.settle(mark)
        now = stack.driver.script(
            "const a=document.activeElement;"
            "return {name:(a.getAttribute('aria-label')||a.textContent||'').trim(),"
            "checked:a.getAttribute('aria-checked')}"
        )
        speech = " ".join(spoken)
        if now["checked"] != "true":
            problems.append(
                f"{route}: radio group '{label}': an arrow key did not select what took focus"
            )
        elif not said(now["name"], speech):
            problems.append(
                f"{route}: radio group '{label}': the newly selected '{now['name']}' "
                f"was not spoken (heard: {speech!r})"
            )
        elif not said("selected", speech) or said("not selected", speech):
            problems.append(
                f"{route}: radio group '{label}': 'selected' was not spoken for "
                f"'{now['name']}' (heard: {speech!r})"
            )
    return problems


def audit(stack: Stack, pages: list[str], theme: str | None, quick: bool) -> tuple[int, list[str]]:
    """Two passes. First every page is read line by line, with no Tab pressed, because Tab into a
    text field puts Orca in focus mode, where its reading keys are switched off, and it stays
    there on the next page. Then every page is walked with Tab."""
    problems: list[str] = []
    total_stops = 0
    if theme:
        stack.driver.call("POST", stack.driver.at("/url"), {"url": stack.url + "/"})
        time.sleep(1.5)
        stored = json.dumps({"theme": theme})
        stack.driver.script(f"localStorage.setItem('{STORAGE_KEY}', {json.dumps(stored)})")
    for route in pages:
        announced = open_page(stack, route)
        focus_content(stack)
        began = time.monotonic()
        spoken, complete = read_by_lines(stack)
        found = read_page(stack, route, spoken, complete)
        took = time.monotonic() - began
        how = "to the end" if complete else "NOT to the end"
        print(
            f"read  {route:20s}{len(announced):3d} on load, {len(spoken):4d} read "
            f"in {took:3.0f} s, "
            f"{how}  {'ok' if not found else f'{len(found)} problem(s)'}",
            flush=True,
        )
        if stack.verbose:
            print(f"      {' | '.join(spoken)[:1500]}")
        for line in found:
            print("    ", line)
        problems += found
    for route in pages:
        open_page(stack, route)
        focus_content(stack)
        found = []
        walked, stops, transcript = tab_walk(stack, route)
        found += walked
        if not quick and route == "/":
            focus_content(stack)
            found += dialog_check(stack, route)
        if route == "/settings":
            focus_content(stack)
            found += radio_check(stack, route)
        total_stops += stops
        print(
            f"walk  {route:20s}{stops:4d} stops  "
            f"{'ok' if not found else f'{len(found)} problem(s)'}",
            flush=True,
        )
        if stack.verbose:
            for line in transcript:
                print("      ", line)
        for line in found:
            print("    ", line)
        problems += found
    return total_stops, problems


# ---------------------------------------------------------------------------------------------
# The self-test: a checker that cannot fail proves nothing, so it is first run on two small pages.
# ---------------------------------------------------------------------------------------------
_HEAD = (
    '<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Fixture</title></head><body>'
)
FIXTURE_CLEAN = (
    _HEAD + '<main id="main"><h1>Fixture page</h1>'
    '<p>Status <span aria-hidden="true">✓</span><span class="sr-only" '
    'style="position:absolute;left:-9999px">favourable</span> value 42</p>'
    '<a href="/other">Other page</a> <button type="button">Run the thing</button>'
    '<label>Amount <input type="number" value="3"></label></main></body></html>'
)
FIXTURE_BROKEN = (
    _HEAD + '<main id="main"><h1>Broken page</h1>'
    "<p>Status ✓ value 42</p>"  # defect 1: a decorative symbol that is not hidden
    '<button type="button"><svg width="10" height="10" aria-hidden="true">'
    '<circle cx="5" cy="5" r="4"/></svg></button>'  # defect 2: a button with no name
    '<div tabindex="0"></div>'  # defect 3: focusable, and nothing to say
    "</main></body></html>"
)


@contextmanager
def fixture_server(pages: dict[str, str]) -> Iterator[str]:
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 - http.server's name
            body = pages.get(self.path)
            self.send_response(200 if body else 404)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write((body or "").encode())

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = socketserver.TCPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


# One expectation per planted defect: a pattern that must appear among the problems found.
PLANTED = (
    r"decorative symbol",
    r"role button has no accessible name|only its role",
    r"said nothing",
)


def self_test(stack: Stack) -> list[str]:
    """Run the audit on the clean and the broken fixture; return what is wrong with the checker."""
    wrong: list[str] = []
    with fixture_server({"/clean": FIXTURE_CLEAN, "/broken": FIXTURE_BROKEN}) as base:
        stack.base_url = base
        _, clean = audit(stack, ["/clean"], None, quick=True)
        _, broken = audit(stack, ["/broken"], None, quick=True)
    if clean:
        wrong.append(f"the clean fixture was reported as having problems: {clean}")
    for pattern in PLANTED:
        if not any(re.search(pattern, p) for p in broken):
            wrong.append(
                f"the planted defect /{pattern}/ was NOT found in the broken fixture: {broken}"
            )
    return wrong


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else None)
    parser.add_argument(
        "--dist",
        type=Path,
        help="a built copy of the web app (the demo edition), served through the gateway",
    )
    parser.add_argument("--base-url", help="an already running copy instead of --dist")
    parser.add_argument(
        "--pages", default="", help="comma-separated routes (default: the main pages)"
    )
    parser.add_argument(
        "--theme", default="", help="one theme id to audit under (default: the app's own)"
    )
    parser.add_argument(
        "--self-test", action="store_true", help="check the checker on two fixture pages first"
    )
    parser.add_argument(
        "--only-self-test", action="store_true", help="the self-test and nothing else"
    )
    parser.add_argument("--quick", action="store_true", help="skip the dialog check")
    parser.add_argument("--nudge", action="store_true", help="press Shift after every key")
    parser.add_argument(
        "--verbose", action="store_true", help="print what was said at every Tab stop"
    )
    parser.add_argument("--keep-logs", type=Path, help="copy Orca's and the servers' logs here")
    args = parser.parse_args()
    if not (args.dist or args.base_url or args.only_self_test):
        parser.error("give --dist, --base-url or --only-self-test")
    stack = Stack(args.dist, args.base_url, args.verbose)
    stack.nudge = args.nudge
    status = 0
    try:
        stack.boot()
        if args.self_test or args.only_self_test:
            wrong = self_test(stack)
            print(
                "self-test:",
                "the checker finds what was planted and passes the clean page"
                if not wrong
                else "FAILED",
            )
            for line in wrong:
                print("    ", line)
            status = 1 if wrong else 0
            stack.base_url = args.base_url or ("http://127.0.0.1:18080" if args.dist else None)
        if status == 0 and not args.only_self_test:
            stops, problems = audit(
                stack, pages_to_audit(args.pages), args.theme or None, args.quick
            )
            print(f"\n{stops} Tab stops heard, {len(problems)} problem(s)")
            status = 1 if problems else 0
    finally:
        if args.keep_logs:
            stack.keep_logs(args.keep_logs)
        stack.stop()
    return status


if __name__ == "__main__":
    sys.exit(main())
