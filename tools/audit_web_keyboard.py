"""Audit how the web app behaves for a keyboard and for assistive technology, in a real Firefox.

Like `audit_web_pages.py` this only *drives* two things you start yourself: a built copy of the web
app being served through the gateway (so the real Content-Security-Policy is in force) and a
WebDriver server (`geckodriver --port 4444`).

    python tools/audit_web_keyboard.py                          # aurora, every main page
    python tools/audit_web_keyboard.py --themes aurora,paper --pages /,/settings
    python tools/audit_web_keyboard.py --pages /atlas --settings '{"depth": "off"}'   # the 2D web

What it does, per page: press Tab from the top of the page until focus leaves or cycles, and for
every stop ask the browser's own accessibility engine (the W3C WebDriver `computedrole` and
`computedlabel` commands) what a screen reader would be told: a role and a name. It checks that
every stop has both, that the focused element is on screen, that a focus indicator is drawn and has
3:1 contrast against the surface behind it, that the first stop is the skip link and that it moves
focus into the content, and that nothing that should be reachable by Tab is not. Once per theme it
opens the command palette and the shortcuts dialog and checks the dialog role, its name, that focus
moves in and stays in, and that closing returns focus; and on the settings page it checks the
radio groups (one selected, one tab stop, arrows move both).

What it is not: not a screen reader. It reads the same tree a screen reader reads (the browser's
accessibility tree) but never hears a word of speech. That needs a person, or NVDA, VoiceOver or
Orca on a real display, and is listed as not done in docs/INTERFACE_AND_ACCESSIBILITY.md.
Standard library only.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

from audit_web_pages import DEFAULT_PAGES, HEIGHT, WIDTH, theme_ids
from capture_web_screenshots import STORAGE_KEY, Driver

SCRIPT = Path(__file__).with_name("audit_web_keyboard.js").read_text()
ELEMENT_KEY = "element-6066-11e4-a52e-4f735466cecf"
TAB, SHIFT, ENTER, ESCAPE, ARROW_RIGHT = "", "", "", "", ""
MAX_STOPS = 200
RING_CONTRAST = 3.0
# roles that must come with a name for a screen reader to say anything useful
NEEDS_NAME = {
    "button", "link", "radio", "switch", "checkbox", "textbox", "combobox", "slider",
    "spinbutton", "tab", "menuitem", "option", "searchbox", "listbox",
}  # fmt: skip
EMPTY_ROLES = {"", "generic", "none", "presentation", "text leaf"}


def ask(driver: Driver, what: str, *extra: Any) -> Any:
    return driver.call(
        "POST", driver.at("/execute/sync"), {"script": SCRIPT, "args": [what, *extra]}
    )


def press(driver: Driver, *keys: str, hold: str = "") -> None:
    """Press keys with no pause (the slow `Driver.keys` waits half a second every time)."""
    actions: list[dict[str, str]] = []
    if hold:
        actions.append({"type": "keyDown", "value": hold})
    for key in keys:
        actions += [{"type": "keyDown", "value": key}, {"type": "keyUp", "value": key}]
    if hold:
        actions.append({"type": "keyUp", "value": hold})
    driver.call(
        "POST",
        driver.at("/actions"),
        {"actions": [{"type": "key", "id": "kb", "actions": actions}]},
    )
    driver.call("DELETE", driver.at("/actions"))
    time.sleep(0.04)


def accessible(driver: Driver) -> tuple[str, str]:
    """The role and name the browser's accessibility engine computes for the focused element."""
    active = driver.call("GET", driver.at("/element/active"))
    ref = active[ELEMENT_KEY]
    role = driver.call("GET", driver.at(f"/element/{ref}/computedrole"))
    label = driver.call("GET", driver.at(f"/element/{ref}/computedlabel"))
    return str(role), str(label).strip()


def luminance(c: dict[str, float]) -> float:
    def lin(v: float) -> float:
        v /= 255
        return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4

    return 0.2126 * lin(c["r"]) + 0.7152 * lin(c["g"]) + 0.0722 * lin(c["b"])


def ratio(a: dict[str, float], b: dict[str, float]) -> float:
    x, y = luminance(a), luminance(b)
    return (max(x, y) + 0.05) / (min(x, y) + 0.05)


def rgb(css: str) -> dict[str, float] | None:
    """The colour of a CSS `rgb()`/`rgba()` string, or None when it is fully transparent."""
    m = re.search(r"rgba?\(([^)]+)\)", css)
    if not m:
        return None
    p = [float(x) for x in m.group(1).split(",")]
    if len(p) > 3 and p[3] == 0:
        return None
    return {"r": p[0], "g": p[1], "b": p[2]}


def focus_indicator(driver: Driver, name: str, stop: dict[str, Any]) -> list[str]:
    """Is there a visible focus indicator, and is it 3:1 against the surface behind it?

    An outline is the normal one (but not on the inside of an SVG, where Firefox does not paint it).
    Where there is none (an element that draws its own cue), the
    element is blurred, painted again after the transitions, and compared with the focused state:
    whatever changed is the cue, and a changed border or stroke colour must itself be 3:1."""
    ring = (
        rgb(stop["outlineColor"])
        if stop["outlineStyle"] != "none" and stop["outlineWidth"] > 0 and not stop["svg"]
        else None
    )
    if ring:
        if not stop["gradient"] and ratio(ring, stop["behind"]) < RING_CONTRAST:
            return [
                f"{name}: focus ring {ratio(ring, stop['behind']):.2f}:1 on its surface (needs 3:1)"
            ]
        return []
    if stop["boxShadow"] != "none":
        return []
    time.sleep(0.3)  # let colour transitions finish, still focused by the keyboard
    focused = ask(driver, "stop")["snap"]
    ask(driver, "blurActive")
    time.sleep(0.3)
    unfocused = ask(driver, "snapPrev")
    ask(driver, "refocusPrev")  # so that the next Tab continues from here
    before, after = unfocused, focused
    changed = [
        key for key in ("border", "background", "shadow", "stroke") if before[key] != after[key]
    ]
    if not changed:
        return [
            f"{name}: no visible focus indicator (no outline, and nothing else changes on focus)"
        ]
    new = rgb(after["stroke"] if "stroke" in changed else after["border"])
    if ("stroke" in changed or "border" in changed) and new and not stop["gradient"]:
        if ratio(new, stop["behind"]) < RING_CONTRAST:
            return [
                f"{name}: the only focus cue is a colour change, "
                f"{ratio(new, stop['behind']):.2f}:1 (needs 3:1)"
            ]
    return []


def traverse(driver: Driver) -> tuple[list[str], int]:
    """Tab through the page. Returns (problems, number of stops)."""
    problems: list[str] = []
    reachable = ask(driver, "collect")
    seen: set[int] = set()
    stops = 0
    for step in range(MAX_STOPS):
        press(driver, TAB)
        stop = ask(driver, "stop")
        if stop["none"]:
            break  # focus left the page's content (to the browser itself), or wrapped
        stops += 1
        name = f"{stop['tag'].lower()} '{stop['text']}'"
        index = stop["index"]
        if index in seen and index >= 0:
            break  # went round
        if index >= 0:
            seen.add(index)
        if step == 0 and "skip" not in stop["text"].lower():
            problems.append(f"the first Tab stop is {name}, not the skip link")
        role, label = accessible(driver)
        if stop["tag"] == "SUMMARY":
            pass  # a native <summary> is a disclosure widget; Gecko's computedrole is empty for it
        elif role in EMPTY_ROLES:
            problems.append(
                f"{name}: focusable but the accessibility engine gives it no role ('{role}')"
            )
        elif role in NEEDS_NAME and not label:
            problems.append(f"{name}: role {role} has no accessible name")
        if not stop["onScreen"]:
            time.sleep(
                0.3
            )  # the skip link slides in (a 150 ms transition); measure again when it has
            stop = ask(driver, "stop")
        if not stop["onScreen"]:
            problems.append(f"{name}: focused but not on screen")
        problems += focus_indicator(driver, name, stop)
    else:
        problems.append(
            f"focus did not leave or cycle within {MAX_STOPS} Tab presses (a keyboard trap?)"
        )
    for index, control in enumerate(reachable):
        if index not in seen:
            problems.append(f"never reached by Tab: {control['tag'].lower()} '{control['text']}'")
    return problems, stops


def skip_link(driver: Driver) -> list[str]:
    """First Tab lands on the skip link; Enter on it puts focus in the main content."""
    problems: list[str] = []
    ask(driver, "collect")
    press(driver, TAB)
    first = ask(driver, "stop")
    if first["none"] or "skip" not in first["text"].lower():
        return ["the first Tab stop is not the skip link"]
    press(driver, ENTER)
    time.sleep(0.2)
    landed = driver.script(
        "const a=document.activeElement;return {id:a.id,inMain:!!a.closest('main'),tag:a.tagName}"
    )
    if landed["id"] != "main" and not landed["inMain"]:
        problems.append(
            f"the skip link did not move focus into the content (focus is on {landed['tag']})"
        )
    return problems


def dialogs(driver: Driver) -> list[str]:
    """The command palette and the shortcuts dialog: role, name, focus in, kept, and back."""
    problems: list[str] = []
    for label, text, control in (("command palette", "", "k"), ("shortcuts dialog", "?", "")):
        # focus a real control first, so that "focus goes back where it was" can be checked
        if not driver.script(
            "window.__restore=document.querySelector('nav a[href], aside a[href]');"
            "if(window.__restore) window.__restore.focus();"
            "return document.activeElement === window.__restore"
        ):
            raise SystemExit("the audit could not focus a control to restore focus to")
        driver.keys(text, control=control)
        state = ask(driver, "dialogs")
        if state["count"] != 1:
            problems.append(f"{label}: expected one open dialog, found {state['count']}")
            continue
        if state["modal"] != ["true"]:
            problems.append(f"{label}: not marked aria-modal")
        if not state["named"][0]:
            problems.append(f"{label}: the dialog has no accessible name")
        if not state["focusInside"]:
            problems.append(f"{label}: focus did not move into the dialog")
        escaped = 0
        for _ in range(12):
            press(driver, TAB)
            if not ask(driver, "stop").get("insideDialog", False):
                escaped += 1
        if escaped:
            problems.append(
                f"{label}: Tab moved focus out of the open modal dialog {escaped} time(s) in 12"
            )
        press(driver, ESCAPE)
        time.sleep(0.2)
        after = ask(driver, "dialogs")
        if after["count"] != 0:
            problems.append(f"{label}: Escape did not close it")
        elif not driver.script("return document.activeElement === window.__restore"):
            problems.append(f"{label}: closing it did not return focus to the control that had it")
    return problems


def radios(driver: Driver) -> list[str]:
    """Each radio group on the settings page: one selected, one tab stop, an arrow moves both."""
    problems: list[str] = []
    for index, group in enumerate(ask(driver, "radios")):
        name = f"radio group '{group['label'].strip()}'"
        if group["checked"] != 1:
            problems.append(f"{name}: {group['checked']} selected (expected 1)")
        if group["tabbable"] != 1:
            problems.append(f"{name}: {group['tabbable']} tab stops (expected 1: the selected one)")
        if group["size"] < 2:
            continue
        ask(driver, "focusRadio", index)
        before = ask(driver, "radioState", index)
        press(driver, ARROW_RIGHT)
        time.sleep(0.15)
        after = ask(driver, "radioState", index)
        if after["checkedIndex"] == before["checkedIndex"] and group["size"] > 1:
            problems.append(f"{name}: the arrow key did not change the selection")
        elif after["activeIndex"] != after["checkedIndex"]:
            problems.append(f"{name}: after an arrow key, focus is not on the newly selected radio")
    return problems


def audit(
    driver: Driver, base: str, themes: list[str], pages: list[str], extra: dict[str, Any]
) -> int:
    driver.resize(HEIGHT, WIDTH)
    total = stops_total = 0
    for theme in themes:
        driver.open(base, "/", wait=0.6)
        stored = json.dumps({**extra, "theme": theme})
        driver.script(f"localStorage.setItem('{STORAGE_KEY}', {json.dumps(stored)})")
        for page in pages:
            driver.open(base, page, wait=1.4)
            found, stops = traverse(driver)
            driver.open(base, page, wait=0.8)
            found += skip_link(driver)
            if page == "/":
                found += dialogs(driver)
            if page == "/settings":
                found += radios(driver)
            total += len(found)
            stops_total += stops
            print(
                f"{theme:18s}{page:22s}{stops:4d} stops  "
                f"{'ok' if not found else f'{len(found)} problem(s)'}"
            )
            for line in found:
                print("    ", line)
    driver.script(f"localStorage.removeItem('{STORAGE_KEY}')")
    print(
        f"\n{len(themes)} theme(s) x {len(pages)} pages: {stops_total} Tab stops checked, "
        f"{total} problem(s)"
    )
    return 1 if total else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else None)
    parser.add_argument("--base-url", default="http://127.0.0.1:18080")
    parser.add_argument("--driver-url", default="http://127.0.0.1:4444")
    parser.add_argument("--themes", default="aurora", help="comma-separated theme ids, or 'all'")
    parser.add_argument(
        "--pages", default="", help="comma-separated routes (default: the main pages)"
    )
    parser.add_argument(
        "--settings",
        default="{}",
        help='other settings to audit under, as JSON, e.g. \'{"depth": "off"}\' for the 2D Atlas',
    )
    args = parser.parse_args()
    themes = theme_ids() if args.themes == "all" else [t for t in args.themes.split(",") if t]
    pages = [p for p in args.pages.split(",") if p] or list(DEFAULT_PAGES)
    driver = Driver(args.driver_url)
    driver.start()
    try:
        return audit(driver, args.base_url, themes, pages, json.loads(args.settings))
    finally:
        driver.stop()


if __name__ == "__main__":
    sys.exit(main())
