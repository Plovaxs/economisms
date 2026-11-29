#!/usr/bin/env bash
# THROWAWAY probe (never merged): does Orca produce speech for Firefox on a CI runner, and in what format?
set -u
L=/tmp/probe; mkdir -p "$L/www" "$L/ffprofile"
cat > "$L/www/index.html" <<'HTML'
<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Probe page</title></head><body>
<a href="#main" class="skip">Skip to content</a>
<nav aria-label="Primary"><a href="/one">First page</a> <a href="/two">Second page</a></nav>
<main id="main"><h1>Probe heading</h1>
<p>Metric <span aria-hidden="true">&#10003;</span><span style="position:absolute;left:-9999px">favourable</span> value 42</p>
<button type="button">Run the thing</button>
<div role="radiogroup" aria-label="Theme"><button role="radio" aria-checked="true" tabindex="0">Aurora</button><button role="radio" aria-checked="false" tabindex="-1">Paper</button></div>
<label>Amount <input type="number" value="3"></label>
</main></body></html>
HTML
export DISPLAY=:99
Xvfb :99 -screen 0 1280x900x24 -nolisten tcp > "$L/xvfb.log" 2>&1 &
XVFB=$!
sleep 2
cat > "$L/inner.sh" <<'INNER'
set -u
L=/tmp/probe
export GNOME_ACCESSIBILITY=1 NO_AT_BRIDGE=0
export XDG_RUNTIME_DIR=/tmp/probe/xdg; mkdir -p -m 700 "$XDG_RUNTIME_DIR"
echo "== session bus: $DBUS_SESSION_BUS_ADDRESS"
/usr/libexec/at-spi-bus-launcher --launch-immediately > "$L/atspi-bus.log" 2>&1 &
sleep 1.5
gsettings set org.gnome.desktop.interface toolkit-accessibility true 2>&1 | head -3
gsettings get org.gnome.desktop.interface toolkit-accessibility 2>&1
# speech-dispatcher: a module that needs no audio device
mkdir -p "$HOME/.config/speech-dispatcher"
cp /etc/speech-dispatcher/speechd.conf "$HOME/.config/speech-dispatcher/speechd.conf"
cat >> "$HOME/.config/speech-dispatcher/speechd.conf" <<'CONF'
LogLevel 4
LogDir "/tmp/probe/speechd"
AddModule "dummy" "sd_dummy" "dummy.conf"
DefaultModule dummy
CONF
mkdir -p /tmp/probe/speechd
echo "== spd-say test"; timeout 10 spd-say -w -o dummy "hello probe" 2>&1 | head -5; echo "spd-say exit $?"
orca --debug-file="$L/orca.debug" -u "$L/orca-prefs" --replace > "$L/orca.out" 2>&1 &
ORCA=$!
sleep 6
echo "== orca alive? $(kill -0 $ORCA 2>&1 && echo yes || echo no)"
(cd "$L/www" && python3 -m http.server 18099 --bind 127.0.0.1 > "$L/http.log" 2>&1 &) 
sleep 1
cat > "$L/ffprofile/user.js" <<'JS'
user_pref("accessibility.force_disabled", 0);
user_pref("browser.shell.checkDefaultBrowser", false);
user_pref("browser.aboutwelcome.enabled", false);
user_pref("datareporting.policy.dataSubmissionEnabled", false);
user_pref("browser.startup.homepage_override.mstone", "ignore");
user_pref("browser.tabs.warnOnClose", false);
JS
firefox --no-remote --profile "$L/ffprofile" http://127.0.0.1:18099/index.html > "$L/firefox.out" 2>&1 &
FF=$!
sleep 12
echo "== windows"; xdotool search --onlyvisible --class firefox 2>&1 | head
WID=$(xdotool search --onlyvisible --class firefox 2>/dev/null | head -1)
echo "WID=$WID"
xdotool windowfocus "$WID" 2>&1 | head -2
sleep 1
for k in Tab Tab Tab Tab Tab Tab Tab; do
  before=$(wc -l < "$L/orca.debug" 2>/dev/null || echo 0)
  xdotool key "$k"; sleep 2
  after=$(wc -l < "$L/orca.debug" 2>/dev/null || echo 0)
  echo "-- pressed $k: orca debug lines $before -> $after"
done
echo "== SPEECH OUTPUT lines"; grep -n "SPEECH OUTPUT" "$L/orca.debug" | head -80 | cut -c1-300
echo "== other speech lines"; grep -n -i "speech" "$L/orca.debug" | grep -v "SPEECH AND VERBOSITY" | head -30 | cut -c1-220
echo "== events mentioning the page"; grep -n -i "Skip to content\|First page\|Run the thing\|Probe heading\|Aurora" "$L/orca.debug" | head -30 | cut -c1-260
echo "== orca.debug size: $(wc -c < "$L/orca.debug")"
echo "== orca.out"; head -40 "$L/orca.out"
echo "== speechd logs"; ls -la "$L/speechd"; tail -30 "$L/speechd"/speech-dispatcher.log; cat "$L/speechd"/dummy.log
echo "== firefox.out"; head -20 "$L/firefox.out"
kill $FF $ORCA 2>/dev/null
INNER
dbus-run-session -- bash "$L/inner.sh"
kill $XVFB 2>/dev/null
pkill -f "http.server 18099" 2>/dev/null
exit 0
