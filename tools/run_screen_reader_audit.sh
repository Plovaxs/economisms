#!/usr/bin/env bash
# Run a command inside a virtual X display and a private D-Bus session, which is what
# tools/audit_screen_reader.py needs and the only thing it expects of its caller.
#
#   bash tools/run_screen_reader_audit.sh python tools/audit_screen_reader.py --dist frontend/dist
#
# The display is Xvfb (no screen is attached, nothing appears anywhere) on :99 unless SR_DISPLAY is
# set. It never touches a display or session bus that already exists; it stops only the Xvfb it
# started, by the process id it recorded.
set -eu
number="${SR_DISPLAY:-99}"
Xvfb ":${number}" -screen 0 1280x900x24 -nolisten tcp > /dev/null 2>&1 &
xvfb=$!
trap 'kill "$xvfb" 2>/dev/null || true' EXIT
export DISPLAY=":${number}"
sleep 2
dbus-run-session -- "$@"
