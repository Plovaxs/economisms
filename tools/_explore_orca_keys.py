"""THROWAWAY exploration (never merged): which keys make Orca read a page, and what does it say."""
from __future__ import annotations

import re
import sys

import audit_screen_reader as sr

PAGE = (
    '<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Explore</title></head><body>'
    '<main><h1>Explore page</h1><p>First paragraph of text.</p><h2>Second heading</h2>'
    '<p>Status <span aria-hidden="true">✓</span><span style="position:absolute;left:-9999px">'
    "favourable</span> value 42</p><ul><li>item one</li><li>item two</li></ul>"
    "<p>Last line here.</p></main></body></html>"
)
KEYWORDS = re.compile(r"INPUT EVENT|KEYBINDING|keybinding|sayAll|SAY ALL|say all|consumed|Consumed|KP_|HANDLED|handler", re.I)


def attempt(stack: sr.Stack, label: str, *keys: str) -> None:
    mark = stack.listener.mark()
    stack.key(*keys)
    heard = stack.listener.settle(mark, first=2.5, quiet=1.0, limit=15.0)
    print(f"[{label}] -> {heard}", flush=True)
    with stack.orca_log.open("rb") as handle:
        handle.seek(mark)
        chunk = handle.read().decode("utf-8", "replace")
    hits = [line[:200] for line in chunk.splitlines() if KEYWORDS.search(line) and "SPEECH OUTPUT" not in line]
    for line in hits[:8]:
        print("      dbg:", line, flush=True)


def main() -> int:
    stack = sr.Stack(None, None, True)
    try:
        stack.boot()
        with sr.fixture_server({"/p": PAGE}) as base:
            stack.base_url = base
            sr.open_page(stack, "/p")
            sr.focus_content(stack)
            for i in range(7):
                attempt(stack, f"Down #{i + 1}", "Down")
            attempt(stack, "ctrl+Home", "ctrl+Home")
            attempt(stack, "Down after ctrl+Home", "Down")
            attempt(stack, "KP_Add", "KP_Add")
            attempt(stack, "Up", "Up")
            attempt(stack, "KP_Insert+semicolon", "KP_Insert+semicolon")
            attempt(stack, "Insert+semicolon", "Insert+semicolon")
            attempt(stack, "h (next heading)", "h")
            attempt(stack, "h again", "h")
            attempt(stack, "ctrl+Home again", "ctrl+Home")
            attempt(stack, "Home", "Home")
            attempt(stack, "KP_Add after Home", "KP_Add")
    finally:
        stack.keep_logs(sr.Path("/tmp/sr-explore"))
        stack.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
