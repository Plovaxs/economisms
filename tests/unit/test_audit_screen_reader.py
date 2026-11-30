"""The parts of tools/audit_screen_reader.py that can be tested without Orca: reading its debug log,
comparing what was said to a name and a role, and the fixtures its self-test plants defects in.

The Orca log excerpt below is real: it is lines from the debug log of Orca 46.1 reading a page in
Firefox 160 on a GitHub Actions runner (Ubuntu 24.04), from the run that first showed this works.
The part that needs Orca itself (a speech server, an X display, key events) is exercised by the
`screen-reader` workflow, not here."""

from __future__ import annotations

import re
import sys
import threading
import time
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[2] / "tools"
sys.path.insert(0, str(TOOLS))

import audit_screen_reader as sr  # noqa: E402 - needs the tools directory on the path first

ORCA_LOG = """\
21:31:12.307320 - SPEECH OUTPUT: 'Screen reader on.' {'established': False}
21:31:24.737276 - SPEECH OUTPUT: 'Mozilla Firefox frame.' {'established': False}
21:31:25.865551 - AXHypertext: Child at offset 0 is [link: 'Skip to content']
21:31:26.670278 - SPEECH OUTPUT: 'Skip to content'
21:31:26.675454 - SPEECH OUTPUT: 'link'
21:31:26.809002 - SPEECH OUTPUT: 'favourable'
21:31:29.978804 - SPEECH OUTPUT: 'tab' {'established': False}
21:31:30.024877 - SPEECH OUTPUT: 'Skip to content link.' {'established': False}
21:31:32.025961 - SPEECH OUTPUT: 'First page link.' {'established': False}
21:31:38.077803 - SPEECH OUTPUT: 'Theme panel.' {'established': False}
21:31:38.077869 - SPEECH OUTPUT: 'Aurora.' {'established': False}
21:31:38.077895 - SPEECH OUTPUT: 'selected radio button' {'established': False}
21:31:40.156009 - SPEECH OUTPUT: 'Amount 3 spin button.' {'established': False}
"""
# Orca's line once a speech server is running: a nested dict follows the text (seen in the same run
# that showed the speech pipeline working end to end).
ORCA_LOG += (
    "21:40:48.362382 - SPEECH OUTPUT: 'Screen reader on.' "
    "{'established': False, 'family': {'name': None, 'gender': None, 'lang': None, "
    "'dialect': None, 'variant': None}}\n"
)


# ---- reading the log -------------------------------------------------------------------------
def test_the_speech_lines_of_a_real_orca_log_are_read_and_the_rest_ignored() -> None:
    heard = sr.parse_speech(ORCA_LOG)
    assert [u.text for u in heard] == [
        "Screen reader on.",
        "Mozilla Firefox frame.",
        "Skip to content",
        "link",
        "favourable",
        "tab",
        "Skip to content link.",
        "First page link.",
        "Theme panel.",
        "Aurora.",
        "selected radio button",
        "Amount 3 spin button.",
        "Screen reader on.",  # the line with the nested dict, appended above
    ]


def test_the_clock_is_seconds_since_midnight() -> None:
    first = sr.parse_speech("01:02:03.500000 - SPEECH OUTPUT: 'x'")[0]
    assert first.clock == pytest.approx(3600 + 120 + 3.5)


def test_a_quote_inside_the_spoken_text_is_kept() -> None:
    line = "09:00:00.100000 - SPEECH OUTPUT: 'Don't panic link.' {'established': False}"
    assert [u.text for u in sr.parse_speech(line)] == ["Don't panic link."]


def test_a_line_that_only_mentions_speech_is_not_an_utterance() -> None:
    assert sr.parse_speech("09:00:00.1 - SPEECH: Initializing") == []
    assert sr.parse_speech("not a log line SPEECH OUTPUT: 'x'") == []


def test_the_key_echo_is_dropped_and_page_text_that_contains_a_key_name_is_kept() -> None:
    texts = ["tab", "Skip to content link.", "Tab", "Tabs link.", "control k", "left control"]
    assert sr.drop_key_echo(texts) == ["Skip to content link.", "Tabs link."]


# ---- comparing what was said ------------------------------------------------------------------
def test_a_name_is_found_as_whole_words_ignoring_case_and_punctuation() -> None:
    speech = "Run the thing, push button."
    assert sr.said("run the THING", speech)
    assert sr.said("Run", speech)
    assert not sr.said("Ru", speech)  # not a whole word
    assert not sr.said("the thin", speech)
    assert not sr.said("", speech)


def test_a_symbol_has_no_words() -> None:
    assert sr.words("✓ Done!") == "done"


def test_role_and_state_words_are_not_a_name() -> None:
    assert sr.content_words("push button") == []
    assert sr.content_words("selected radio button") == []
    assert sr.content_words("Aurora selected radio button") == ["aurora"]


# ---- one focused control ---------------------------------------------------------------------
def test_a_control_spoken_with_its_name_and_role_is_fine() -> None:
    assert sr.check_stop("a", "link", "Skip to content", ["Skip to content link."]) == []
    assert sr.check_stop("a", "radio", "Aurora", ["Aurora.", "selected radio button"]) == []
    assert sr.check_stop("a", "spinbutton", "Amount", ["Amount 3 spin button."]) == []


def test_silence_is_a_problem() -> None:
    assert "said nothing" in sr.check_stop("a", "button", "Go", [])[0]


def test_a_name_that_was_not_spoken_is_a_problem() -> None:
    problems = sr.check_stop("a", "button", "Run the thing", ["Go push button."])
    assert any("'Run the thing' was not spoken" in p for p in problems)


def test_a_button_with_no_name_is_a_problem_twice_over() -> None:
    problems = sr.check_stop("a", "button", "", ["push button"])
    assert any("no accessible name" in p for p in problems)
    assert any("only its role" in p for p in problems)


def test_a_role_that_was_not_spoken_is_a_problem() -> None:
    problems = sr.check_stop("a", "link", "Docs", ["Docs"])
    assert any("role 'link' was not spoken" in p for p in problems)


def test_a_role_with_no_listed_wording_is_not_held_to_one() -> None:
    assert sr.check_stop("a", "banner", "", ["Site header"]) == []


# ---- a whole page read on load ----------------------------------------------------------------
def test_a_page_that_says_its_heading_and_its_hidden_words_is_fine() -> None:
    spoken = ["Economy", "heading level 1", "Inflation", "favourable", "unfavourable"]
    assert sr.check_page_speech("Economy", ["favourable", "unfavourable"], spoken) == []


def test_a_page_read_in_silence_is_a_problem() -> None:
    assert sr.check_page_speech("Economy", [], []) == ["the page was loaded and Orca said nothing"]


def test_a_missing_heading_and_a_missing_hidden_word_are_each_reported() -> None:
    problems = sr.check_page_speech("Economy", ["favourable"], ["Something else"])
    assert any("heading 'Economy'" in p for p in problems)
    assert any("'favourable'" in p for p in problems)


def test_a_hidden_word_is_only_demanded_when_the_whole_page_was_read() -> None:
    spoken = ["Economy", "heading level 1"]
    assert sr.check_page_speech("Economy", ["favourable"], spoken, complete=False) == []
    assert sr.check_page_speech("Economy", ["favourable"], spoken, complete=True) != []


@pytest.mark.parametrize("spoken", [["Status ✓ value"], ["Status check mark value"]])
def test_a_decorative_symbol_that_is_spoken_is_reported(spoken: list[str]) -> None:
    problems = sr.check_page_speech("", [], spoken)
    assert any("decorative symbol" in p for p in problems)


# ---- radio buttons read on a page ---------------------------------------------------------------
RADIOS = ["Aurora.", "selected radio button", "Paper.", "not selected radio button"]


def test_every_radio_announced_with_the_right_state_is_fine() -> None:
    assert sr.check_radio_speech(2, 1, RADIOS, complete=True) == []


def test_a_radio_that_orca_did_not_announce_is_reported() -> None:
    problems = sr.check_radio_speech(3, 1, RADIOS, complete=True)
    assert any("3 radio buttons" in p and "only 2" in p for p in problems)


def test_a_line_read_twice_is_not_a_problem() -> None:
    twice = [*RADIOS, "Paper.", "not selected radio button"]
    assert sr.check_radio_speech(2, 1, twice, complete=True) == []


def test_a_state_that_orca_did_not_say_is_reported() -> None:
    silent = ["Aurora.", "selected radio button", "Paper.", "radio button"]
    problems = sr.check_radio_speech(2, 1, silent, complete=True)
    assert any("'not selected'" in p for p in problems)


def test_radios_are_only_counted_when_the_page_was_read_to_the_end() -> None:
    assert sr.check_radio_speech(9, 1, RADIOS, complete=False) == []
    assert sr.check_radio_speech(0, 0, [], complete=True) == []


# ---- reading the log as it grows --------------------------------------------------------------
def _speech(text: str) -> str:
    return f"10:00:00.000000 - SPEECH OUTPUT: '{text}'\n"


def test_settle_waits_for_the_quiet_after_the_last_utterance_and_ignores_earlier_lines(
    tmp_path: Path,
) -> None:
    log = tmp_path / "orca.debug"
    log.write_text(_speech("before the mark"))
    listener = sr.Listener(log)
    mark = listener.mark()

    def speak() -> None:
        for text in ("tab", "Docs", "link."):
            time.sleep(0.15)
            with log.open("a") as handle:
                handle.write("10:00:00.0 - some other debug line\n" + _speech(text))

    thread = threading.Thread(target=speak)
    thread.start()
    heard = listener.settle(mark, first=3.0, quiet=0.4, limit=10.0)
    thread.join()
    assert heard == ["Docs", "link."]  # the key echo and the earlier line are not part of it


def test_settle_waits_out_a_silent_reaction_before_a_late_answer(tmp_path: Path) -> None:
    """Orca logs for a while (busy asking the browser questions) before it says anything: that
    answer belongs to the key, and the wait must not end during the silent part."""
    log = tmp_path / "orca.debug"
    log.write_text("")
    mark = sr.Listener(log).mark()

    def react() -> None:
        for _ in range(8):  # 0.8 s of log lines and no speech
            time.sleep(0.1)
            with log.open("a") as handle:
                handle.write("10:00:00.0 - AXObject: asking the browser\n")
        with log.open("a") as handle:
            handle.write(_speech("Late answer link."))

    thread = threading.Thread(target=react)
    thread.start()
    heard = sr.Listener(log).settle(mark, first=3.0, quiet=0.5, limit=10.0)
    thread.join()
    assert heard == ["Late answer link."]


def test_a_reaction_with_no_speech_is_waited_out_and_reported_as_nothing_heard(
    tmp_path: Path,
) -> None:
    log = tmp_path / "orca.debug"
    log.write_text("")
    mark = sr.Listener(log).mark()

    def react() -> None:
        for _ in range(3):
            time.sleep(0.1)
            with log.open("a") as handle:
                handle.write("10:00:00.0 - KEYBINDINGS: handled, nothing to say\n")

    thread = threading.Thread(target=react)
    thread.start()
    started = time.monotonic()
    heard = sr.Listener(log).settle(mark, first=20.0, quiet=0.4, limit=30.0)
    thread.join()
    assert heard == []
    # it noticed the reaction and went on at once, instead of waiting out `first` (20 s)
    assert time.monotonic() - started < 10.0


def test_debug_lines_about_keys_and_focus_are_picked_out_for_a_silent_stop(tmp_path: Path) -> None:
    log = tmp_path / "orca.debug"
    log.write_text("10:00:00.0 - KEYBINDINGS: 'Down' matches []\n10:00:00.1 - AXObject: noise\n")
    lines = sr.Listener(log).debug_since(0)
    assert len(lines) == 1 and "KEYBINDINGS" in lines[0]


def test_settle_gives_up_when_nothing_is_ever_said(tmp_path: Path) -> None:
    log = tmp_path / "orca.debug"
    log.write_text("")
    started = time.monotonic()
    assert sr.Listener(log).settle(0, first=0.3, quiet=0.1, limit=5.0) == []
    assert time.monotonic() - started < 4.0  # it stopped at `first`, not at `limit`


def test_settle_stops_at_the_limit_for_a_speaker_that_never_stops(tmp_path: Path) -> None:
    log = tmp_path / "orca.debug"
    log.write_text("")
    stop = threading.Event()

    def chatter() -> None:
        while not stop.is_set():
            with log.open("a") as handle:
                handle.write(_speech("again"))
            time.sleep(0.05)

    thread = threading.Thread(target=chatter)
    thread.start()
    try:
        started = time.monotonic()
        heard = sr.Listener(log).settle(0, first=1.0, quiet=0.5, limit=0.8)
        assert 0.7 < time.monotonic() - started < 8.0
        assert heard
    finally:
        stop.set()
        thread.join()


# ---- the self-test's fixtures ----------------------------------------------------------------
def test_the_clean_fixture_has_none_of_the_planted_defects() -> None:
    clean = sr.FIXTURE_CLEAN
    assert 'tabindex="0"></div>' not in clean
    assert '<span aria-hidden="true">✓</span>' in clean  # the symbol is there, and hidden
    assert not re.search(r"<button[^>]*>\s*<svg", clean)  # every button has text


def test_the_broken_fixture_has_each_planted_defect() -> None:
    broken = sr.FIXTURE_BROKEN
    assert "Status ✓ value" in broken  # an unhidden symbol
    assert re.search(r'<button type="button"><svg', broken)  # a button with no name
    assert '<div tabindex="0"></div>' in broken  # focusable and empty


def test_each_planted_defect_is_matched_by_a_message_the_checkers_really_produce() -> None:
    produced = (
        sr.check_page_speech("Broken page", [], ["Broken page", "Status check mark value 42"])
        + sr.check_stop("/broken button ''", "button", "", ["push button"])
        + sr.check_stop("/broken div ''", "generic", "", [])
    )
    for pattern in sr.PLANTED:
        assert any(re.search(pattern, p) for p in produced), pattern


def test_the_clean_fixture_speech_produces_no_problem() -> None:
    assert (
        sr.check_page_speech("Fixture page", ["favourable"], ["Fixture page", "favourable"]) == []
    )


def test_a_missing_program_is_a_clear_stop_not_a_traceback() -> None:
    with pytest.raises(SystemExit, match="no-such-screen-reader"):
        sr.tool("no-such-screen-reader")


def test_the_orca_settings_file_turns_off_reading_on_load_and_names_every_section(
    tmp_path: Path,
) -> None:
    import json

    stack = sr.Stack(None, None, False)
    stack.work = tmp_path
    stack.write_orca_settings()
    saved = json.loads((tmp_path / "orca-prefs" / "user-settings.conf").read_text())
    assert saved["general"]["sayAllOnLoad"] is False
    # Orca's JSON backend reads all four sections and a profile named "default" with a "profile"
    assert set(saved) == {"general", "profiles", "pronunciations", "keybindings"}
    assert saved["profiles"]["default"]["profile"] == ["Default", "default"]
    assert (tmp_path / "orca-prefs" / "app-settings").is_dir()


def test_a_terminal_delivers_every_line_at_once_where_a_plain_file_holds_it_back(
    tmp_path: Path,
) -> None:
    """Why Orca is given a pseudo-terminal: its debug log, a regular file, is written in blocks, so
    a spoken string reached the disk late and was counted against the next key. A terminal makes
    Python write line by line, and `pump` copies the lines on as they come."""
    import os
    import subprocess
    import tty

    writer = (
        "import sys, time\n"
        "f = open(sys.argv[1], 'w')\n"  # the same call Orca makes for its debug file
        "f.write('first line\\n')\n"  # and no flush
        "time.sleep(2)\n"
    )
    plain = tmp_path / "plain.log"
    child = subprocess.Popen([sys.executable, "-c", writer, str(plain)])  # noqa: S603
    time.sleep(1.0)
    held_back = plain.read_text()
    child.wait()

    master, slave = os.openpty()
    tty.setraw(slave)
    copied = tmp_path / "copied.log"
    thread = threading.Thread(target=sr.pump, args=(master, copied), daemon=True)
    thread.start()
    child = subprocess.Popen([sys.executable, "-c", writer, os.ttyname(slave)])  # noqa: S603
    try:
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and not (copied.exists() and copied.read_text()):
            time.sleep(0.05)
        delivered = copied.read_text() if copied.exists() else ""
    finally:
        child.wait()
        os.close(slave)
        os.close(master)
    assert held_back == ""  # a regular file: nothing yet, one second after the write
    assert delivered == "first line\n"  # a terminal: there, with the child still running
