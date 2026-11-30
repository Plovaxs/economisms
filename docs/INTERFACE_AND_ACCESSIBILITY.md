# Interface, themes and accessibility

What the two front doors let you change, how it is held to account, and, as importantly, what has **not**
been checked. "Accessible" is a claim about people; this page only claims what a test or a real-browser run
here can back.

## Web app

**Open the command palette with `Ctrl K` (or `Cmd K`, or `/`).** It searches every page, every theme, every
accessibility switch and every model of the Atlas. `?` lists all shortcuts. `Alt 1` to `Alt 5` switch
workspace (Overview, Dashboard, Labs, Model zoo, Settings), `Alt T` cycles the theme, `Alt M` reduces or allows
motion, `Alt B` hides the sidebar.

**Settings** (`/settings`, or the palette) apply at once and are kept in this browser (one JSON object under
the key `econosim.settings.v1`, read and written inside `try/catch`, so blocked storage costs only persistence).
They can be exported, imported and reset on the page. A value that is not one of the listed choices is never
accepted, whatever a stored or imported object says.

| Group | What can be set |
|---|---|
| Theme | twelve palettes (Aurora, Tokyo Night, Catppuccin Mocha and Latte, Gruvbox, Rosé Pine, Nord, Kanagawa, Everforest, Matte Black, and two high-contrast sets, dark and light), or follow the operating system |
| Text | size 85% to 150%, typeface (Inter, JetBrains Mono, the system's), line spacing |
| Motion and effects | motion (follow the system, full, reduced), panels (glass, less blur, solid), the ambient glow, cards that lean toward the pointer |
| Accessibility | contrast (standard or high, or follow the system), colour-blind-safe chart colours, underline every link, a strong focus ring, 44 px click targets |
| Layout | corner radius, gaps between panels, density, sidebar left, right or hidden, the status bar and its clock |
| 3D model web | quality (automatic, low, off), labels, auto-rotation |

"Follow the system" means the operating system's own preference (`prefers-color-scheme`,
`prefers-reduced-motion`, `prefers-contrast`, `prefers-reduced-transparency`), re-read live when it changes.

**The 3D model web** (Atlas page) draws the model zoo's graph on spheres: families are clusters on the outer
shell, the baselines each model was judged against sit on an inner shell near them, pipelines at the core.
Drag to orbit (it coasts when you let go), wheel or pinch to zoom, click to select. Keyboard: arrows rotate, `+`
and `-` zoom, `0` resets, `[` and `]` choose the previous or next model. Lines for judged-against, model
relations and pipeline flows can be switched off, families hidden, labels set to selected, all or none. It is
a hand-written canvas engine with no dependency (`frontend/src/three/engine.ts`), so it adds no third-party
origin to the Content-Security-Policy. With motion reduced it never moves by itself and the flowing dots along
pipelines are not drawn; with 3D set to off, or in a browser without canvas, the 2D web shows the same graph.

## Desktop application

A **Settings** page (the eighth, `Ctrl 8`) with the colour theme (follow the system, dark, light), a
high-contrast variant of either, text size 85% to 150% (the whole application, charts included), reduced
motion, and how the Atlas opens (3D or 2D, turning or still, which labels). Settings are saved to
`settings.json` in the state directory (mode `0600`, in a `0700` directory, written atomically). A
`--theme dark` or `--theme light` given on the command line wins for that run: it is not written to the
file, not even when you change some other setting meanwhile, and it is saved only if you pick a theme on the
Settings page yourself (`--theme system`, the default, means "use the saved one"). The Atlas has the same 3D
web as the browser, in the same engine ported to Python (`desktop/orbit3d.py`).

## What is held to account

* **Contrast is computed, not eyeballed, on the surfaces the components really paint.** For each of the
  twelve web themes the tests check WCAG 2.x contrast: the text scale (`slate-50` to `slate-500`) at 4.5:1
  on seven surfaces (the page, the main panel, the opaque panel, the raised surface, a glass card, a field
  inside a card, and a card in the "solid panels" setting, each built the way the browser stacks the
  translucent layers); the brighter stops on a hovered row and on a neutral chip, and on a selected option
  (the accent at 10% over a card, for each of the three accents); the status colours as text on all of
  those and on their own 10% tinted chips; the text on the accent gradient at 4.5:1 on *all three*
  gradient stops; the accent stops 3:1 against the page as non-text marks; that the colour-vision-safe
  chart series are 3:1 visible, and that the focus ring colour (accent-c) is 3:1 on every one of those surfaces. The stylesheet's first-paint defaults are compared with the engine's
  Aurora theme so there is no flash. The desktop's two high-contrast palettes are held to 7:1 for text,
  7:1 for text on the accent, 4.5:1 for the accent and the status text, and strong hairlines.
* **The markup cannot quietly undo that arithmetic.** Six source guards fail the Vitest run if a
  component dims text with an opacity utility, tints a selected or active surface with the accent at more
  than 10%, sets words in an accent colour (accents are only measured as 3:1 marks), draws a chart with several
  series and no cue other than colour, removes the focus outline without drawing another indicator, or puts a
  state variant in front of an arbitrary selector variant (which never matches). Where a hover
  changes the surface, the dimmer text brightens on hover instead.
* **A real-browser audit of the pages, in every theme.** `tools/audit_web_pages.py` drives headless
  Firefox through this project's own gateway (real Content-Security-Policy) and, for each page in each
  theme, measures the contrast of every text element from the browser's computed colours, and checks
  accessible names, duplicate ids, heading levels, a single `<h1>` and the landmark regions. The last run
  covered 15 pages in all 12 themes (13,788 text elements measured, none under 4.5:1, or 3:1 for large
  text, no unnamed control, no duplicate id, no skipped heading level). It is a reproducible check of
  those pages as rendered with default settings, not a conformance claim: it skips text over gradients, 756
  elements in that run (the gradient pill is held by the unit test above instead), and does not see hover
  and focus states, closed dialogs, error and loading states, or large text and the other settings.
  Its first run found real problems that the unit tests had missed (dim digits on inactive workspace
  pills, tinted chips and nested cards that were lighter than the surfaces the tests modelled); they are
  fixed, and the unit tests now model those surfaces.
* **Keyboard and structure.** Tests drive the settings controls (radio groups with one tab stop and arrow keys,
  switches), the palette (a modal combobox with `aria-activedescendant`, Escape, focus returned, Tab kept inside)
  and the shell (skip link, landmarks, a named main region, the page announced after navigation) through
  Testing Library by role and name.
* **Colour vision, simulated and measured.** `frontend/src/settings/vision.ts` simulates protanopia,
  deuteranopia and tritanopia (Machado, Oliveira and Fernandes 2009, severity 1.0, on linear sRGB) and measures how
  far apart two colours look (distance in OKLab, times 100). The floors were written down before anything was
  measured: 8 under each deficiency, 15 for normal vision, 3:1 for a mark on its surface. They are chart-design
  guidance, not a standard (WCAG has no number for "two series can be told apart"). The model is held to its own
  invariants (greys stay grey, the published OKLab values of white and red, red becomes `[109, 95, 0]` for
  protanopia and `[163, 144, 0]` for deuteranopia), and it reproduces to the digit what the desktop palette's
  validator had published for that palette (worst adjacent separation 9.1 light and 8.4 dark, 19.6 and 19.3 for
  normal vision), so two independent implementations agree. Measuring found the "colour-vision-safe" series set
  was not safe: the dark set was 4.8 apart under deuteranopia and 3.3 under tritanopia (and 2.9:1 on one
  surface), the light set 5.2 apart under protanopia. It was replaced by the smallest change from the Okabe-Ito
  picks that meets the floors: every pair is at least 10 apart under all three deficiencies, at least 15 for
  normal vision, and 3:1 on every surface a chart is drawn on in every theme of the scheme (`vision.test.ts`; the
  old values fail 6 of those tests).
  Colour is not the only cue either. The one chart that draws two series (the MARL lab's bars) stripes the second,
  and a source guard fails the build for any chart that draws several series without a stripe or a dash; a
  metric whose tone is good or bad now carries a check mark or a cross and the word (`favourable`,
  `unfavourable`) for a screen reader, instead of green or red alone.
* **A real-browser keyboard and accessibility-tree audit.** `tools/audit_web_keyboard.py` (with
  `audit_web_keyboard.js`) drives headless Firefox through the gateway. On each page it presses Tab from the top
  until focus leaves or cycles, and for every stop asks the browser's own accessibility engine, through the W3C
  WebDriver `computedrole` and `computedlabel` commands, what a screen reader would be told. It checks that every
  stop has a role and, where one is needed, a name; is on screen; draws a focus indicator that is 3:1 against the
  surface behind it (for an element that has no outline, such as a node of the 2D web, it compares the
  keyboard-focused and the blurred state and requires a change that is itself 3:1); that the first stop is the
  skip link and that it moves focus into the content; and that every control that should be reachable is. It also
  opens the command palette and the shortcuts dialog (role, name, `aria-modal`, focus moves in, Tab cannot leave,
  Escape closes, focus returns to the control that had it) and drives each radio group on the settings page (one
  selected, one tab stop, an arrow key moves both). The last run: every one of the 15 main pages in the default theme (487 Tab stops), the home, settings and Atlas pages in all 12 themes (1,620), and the 2D Atlas web in all 12 themes (1,284, with the setting that switches the 3D view off), with no problem found in any of them. Its first runs found real defects, now
  fixed and guarded: the theme choice was 13 radio buttons with 13 tab stops and no arrow keys (it now shares
  one `useRadioGroup` with every other radio group); text fields suppressed the focus ring and kept only a
  one-pixel border colour, and the command palette's search field had no focus indicator at all; the nodes of the
  2D Atlas web never showed the focus stroke they were written to show (Tailwind generated
  `.cls > :focus-visible` for `focus-visible:[&>*]:...`, putting the state on the child, so the rule never
  matched). The tool itself was wrong several times on the way (it took the transparent outline of a text
  field for a ring, trusted a computed outline that Firefox does not paint on an SVG element, and measured a
  sliding skip link mid-transition) and each of those was found by checking it against a build known to be
  right or wrong before believing a clean result.
* **A screen reader was run: Orca, in CI.** `tools/audit_screen_reader.py`, run by the `screen-reader` workflow, starts
  Orca 46 on a virtual X display (Xvfb) with a private D-Bus and AT-SPI bus, Firefox 160 driven through geckodriver,
  and sends real X key events (`xdotool`). What Orca sends to speech is read from its own debug log
  (`SPEECH OUTPUT`); the text goes through speech-dispatcher to the eSpeak NG synthesiser and the audio is thrown away
  (libao's `null` driver), so nobody hears anything: the words are what is checked, not the voice. On six pages of the
  demo edition (home, economy explorer, balance sheets, portfolio risk, settings, the MARL lab) it reads each page from
  top to bottom with the arrow keys, as a browse-mode user does (between about 65 and 260 strings a page, every page
  to its end), and checks that the page heading is spoken, that no decorative symbol is (the check mark and the cross
  are hidden from it; the word `favourable` or `unfavourable` is what it reads), and that every radio button is
  announced with its state (on the settings page 55 announced for 55 radio buttons, 15 "selected" and 40 "not
  selected", as in the page). It presses Tab through every stop (200 of them) and checks that what Orca said contains
  the accessible name and the role the browser computes (links, push buttons, spin buttons, radio buttons). It opens
  the command palette with Ctrl+K and checks that Orca says "dialog" and its name. **It found no defect in the app.**
  Every failure on the way was the checker's own: a debug log that is written in blocks, so speech reached it seconds
  late and was counted against the next key (Orca is now given a pseudo-terminal, which Python writes line by line);
  Orca reading the page aloud by itself as it loads (its own preference, now off, as a user can set it); its reading
  keys being off in focus mode, which it is still in from the address bar unless focus really leaves the page and
  comes back (F6 twice); a keypad-plus "say all" that did nothing in this setup (it was only echoed), so pages are read
  with the arrow keys; and a radio-group check by arrow key, which Orca does not pass in browse mode (see below). The
  checker is shown to be able to fail: it first runs on two small pages, one clean and one with three planted defects
  (a decorative symbol that is not hidden, a button with no name, a focusable element that says nothing), and fails
  unless the clean page passes and all three are found. It passed that self-test in all four runs of its final
  version. One run takes about half an hour (27 minutes on `main`), because every key waits for Orca to finish, so it runs when the frontend
  changes and once a week. The counts vary by a few strings between runs (a wrapped line can be read twice).
* **A real browser, with the real Content-Security-Policy.** The demo edition was served by this project's own
  gateway (`style-src 'self'`, `script-src 'self'`) and driven in headless Firefox: the palette changed the
  theme, the choice survived a reload, the 3D canvas was painted, a drag rotated it, large text and the
  high-contrast palette applied. Themes are applied through the CSS object model, which that policy allows;
  nothing is inline style or inline script.
* **The 3D maths** (vectors, rotation, projection, depth order, picking, inertia, the layout) is pure code with
  its own tests, in TypeScript and again in Python. The two implementations are held to one recorded file
  (`frontend/src/atlas/layout.parity.json`: the layout of all 59 drawn nodes and 24 projections, written by the
  TypeScript engine and checked by both test suites to 1e-6), so neither can drift unnoticed. A click on a
  model in the 3D view is tested end to end (the pointer position over a model's projected disc selects it;
  a drag that ends on a model, or a click on a hidden family, does not).

## What has not been checked

* **One screen reader, and no person.** Orca 46 was run (see above), on Linux, in English, in Firefox, on six of the
  fifteen pages. NVDA, JAWS and VoiceOver, which most blind and low-vision people use, on Windows and macOS, in other
  browsers and with other wording, were not run, and no switch device was tried. The audit measures what Orca says,
  not whether the pages are *good* to listen to: how long it takes to reach a number, whether the order makes sense
  to a person, whether the descriptions are enough. Nobody who relies on a screen reader has used this. Orca's "read
  the page when it loads" preference was off for the audit (a user can turn it off; one who leaves it on hears the
  page read aloud as it loads, which was not measured). In browse mode Orca keeps the arrow keys for its own cursor,
  so a radio group is operated in focus mode there; the arrow keys of the radio groups are checked by the keyboard
  audit with direct key events, not through Orca. The 3D canvas is not read by any of this, and the apt packages
  that provide Orca are not hash-locked like the Python and npm dependencies (they only run this check).
* **No formal audit.** This is not a WCAG conformance claim and no one independent has reviewed it.
* **The 3D canvas is not itself readable by assistive technology.** What it offers instead is a live
  announcement of the selected model, keyboard stepping through models, the model card beside it, and the 2D
  web and the Settings switch that replaces it.
* **What the colour-vision model is not.** It is the model of the average person with complete red-, green- or
  blue-blindness, not of the milder, far commoner anomalous trichromacy, and not a diagnosis. Only the chart
  colours are measured; the whole page was not run through a simulator, and no person with a colour-vision
  deficiency used it. The default chart series (the theme's own accents) are not held to the floors, because they
  exist to look good; the colour-vision-safe setting is where they are, and a second series is told apart by
  texture. The desktop's palette was validated for adjacent pairs under protanopia and deuteranopia; under
  tritanopia the light set's worst adjacent pair is 5.8 apart, below the floor of 8 (every desktop chart also has a
  legend, direct labels and a table view).
* **Every page at 150% text, on touch devices, on small screens.** The layout is responsive in the usual way
  and checked at a few sizes in a screenshot, not exhaustively.
* **The desktop on Windows and macOS** is now measured, not assumed, by the `desktop-platforms` workflow on real
  GitHub runners (Qt's headless `offscreen` platform, so no real display and no installer). **Windows:** the desktop
  cannot be imported (`No module named 'fcntl'`, 9 collection errors on the first valid run), so `econosim desktop`
  refuses with a message and exit 2 (`test_desktop_platform.py`, run on the Windows leg together with the real
  command). **macOS** (Apple silicon, Python 3.12): 697 of the 724 desktop tests pass, 27 are skipped with a reason and
  none fail. It is a required check of that workflow since seven runs in a row were green (two from pushes, then five
  dispatched one at a time on the same desktop code; the rule was written down before they were counted), and it also
  runs once a week because `macos-latest` moves. It is not a required status check of the branch protection: a
  workflow that runs only when desktop files change would leave every other pull request waiting for a check that
  never reports. 22 of the skips need the isolated job worker, which needs Linux (parent-death signalling, resource
  limits): on macOS the window opens and the explorers work, but running a job is reported unavailable, by design, and
  that is shown in the status bar and the storage card. One more skip is the explorer child's CPU limit, which is applied
  only on Linux: on macOS a calculation has the wall-clock limit and no CPU backstop. The first runs found tests that
  assumed Linux (`/proc`, a worker, an rlimit, a fixture that really started Qt and hung for 30 minutes, a message-box
  title that macOS ignores); they are fixed. Still not done: a window on a real macOS or Windows display, Intel Macs,
  other Python versions, a Windows port, and the desktop's high-contrast palettes there (they are checked by contrast ratios
  and by rendering on Linux).

To regenerate every picture in the README from a running build: `tools/capture_web_screenshots.py --extras`
for the web app and `econosim desktop --screenshots DIR` for the desktop application.
