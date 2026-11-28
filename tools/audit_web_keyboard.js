// The in-page half of tools/audit_web_keyboard.py: runs inside the page (WebDriver "execute script")
// with one argument, the name of the question to answer, and returns plain data.
//
//   "collect"  every control a keyboard user should be able to reach (visible, enabled, not
//              tabindex=-1, not hidden from assistive technology), remembered on `window` so that the
//              later calls can number the focused element against it
//   "stop"     what the focused element is: where it is, how its focus ring is drawn, and the
//              composited colour of the surface behind that ring
//   "dialogs"  the open dialogs, and whether the focused element is inside one
//
// Plain JavaScript, no dependency. It reads the page; it changes nothing but the focus the caller
// asks for and the `window.__auditFocusables` list.
const what = arguments[0];

const FOCUSABLE =
  "a[href],button,input,select,textarea,summary,[tabindex],[contenteditable=true],[role=button],[role=link],[role=radio],[role=switch],[role=tab],[role=menuitem],[role=option]";

function isReachable(el) {
  if (el.matches(":disabled") || el.getAttribute("tabindex") === "-1") return false;
  if (el.tagName === "INPUT" && el.type === "hidden") return false;
  if (el.closest("[inert],[aria-hidden=true]")) return false;
  const style = getComputedStyle(el);
  if (style.visibility === "hidden" || style.display === "none") return false;
  const box = el.getBoundingClientRect();
  return box.width > 0 && box.height > 0;
}

const parse = (css) => {
  const m = css && css.match(/rgba?\(([^)]+)\)/);
  if (!m) return null;
  const p = m[1].split(",").map(parseFloat);
  return { r: p[0], g: p[1], b: p[2], a: p.length > 3 ? p[3] : 1 };
};
const over = (top, bottom) => {
  const a = top.a + bottom.a * (1 - top.a);
  if (a === 0) return { r: 0, g: 0, b: 0, a: 0 };
  const mixc = (t, b) => (t * top.a + b * bottom.a * (1 - top.a)) / a;
  return { r: mixc(top.r, bottom.r), g: mixc(top.g, bottom.g), b: mixc(top.b, bottom.b), a };
};
const baseTriplet = getComputedStyle(document.documentElement).getPropertyValue("--c-base").trim().split(/\s+/).join(",");
const pageBackground = parse(baseTriplet ? `rgb(${baseTriplet})` : "rgb(0,0,0)") || { r: 0, g: 0, b: 0, a: 1 };

// The surface a focus ring is drawn on: the ancestors' backgrounds composited, NOT the element's
// own (the ring sits outside it, in the offset). `gradient` is set when one of them is an image.
function surfaceBehind(el) {
  const chain = [];
  for (let e = el.parentElement; e; e = e.parentElement) chain.push(e);
  let base = pageBackground;
  let gradient = false;
  for (let i = chain.length - 1; i >= 0; i--) {
    const style = getComputedStyle(chain[i]);
    const bg = parse(style.backgroundColor);
    const isRoot = chain[i].tagName === "BODY" || chain[i].tagName === "HTML";
    if (style.backgroundImage && style.backgroundImage !== "none" && !isRoot) gradient = true;
    if (bg && bg.a > 0) base = over(bg, base);
  }
  return { color: base, gradient };
}

// How the element is painted, as strings: compared between focused and unfocused to see what a
// focus indicator that is not an outline actually changes.
function snap(el) {
  const style = getComputedStyle(el);
  const child = el.firstElementChild && String(el.firstElementChild.namespaceURI).includes("svg") ? getComputedStyle(el.firstElementChild) : null;
  return {
    border: style.borderTopColor,
    background: style.backgroundColor,
    shadow: style.boxShadow,
    stroke: child ? child.stroke : "",
  };
}

if (what === "collect") {
  const list = [...document.querySelectorAll(FOCUSABLE)].filter(isReachable);
  window.__auditFocusables = list;
  return list.map((el) => ({
    tag: el.tagName,
    text: (el.getAttribute("aria-label") || el.textContent || "").trim().replace(/\s+/g, " ").slice(0, 40),
    role: el.getAttribute("role") || "",
  }));
}

if (what === "stop") {
  const el = document.activeElement;
  if (!el || el === document.body || el === document.documentElement) return { none: true };
  const style = getComputedStyle(el);
  const box = el.getBoundingClientRect();
  const behind = surfaceBehind(el);
  const list = window.__auditFocusables || [];
  return {
    none: false,
    index: list.indexOf(el),
    tag: el.tagName,
    id: el.id,
    role: el.getAttribute("role") || "",
    text: (el.getAttribute("aria-label") || el.textContent || "").trim().replace(/\s+/g, " ").slice(0, 40),
    outlineStyle: style.outlineStyle,
    outlineWidth: parseFloat(style.outlineWidth) || 0,
    outlineColor: style.outlineColor,
    boxShadow: style.boxShadow,
    onScreen: box.bottom > 0 && box.top < innerHeight && box.right > 0 && box.left < innerWidth,
    behind: { r: behind.color.r, g: behind.color.g, b: behind.color.b },
    gradient: behind.gradient,
    // Firefox does not paint `outline` on the inner elements of an SVG, whatever the computed style says
    svg: el instanceof SVGElement && el.localName !== "svg",
    insideDialog: !!el.closest("[role=dialog]"),
    snap: snap(el),
  };
}

if (what === "blurActive") {
  window.__auditPrev = document.activeElement;
  window.__auditPrev.blur();
  return true;
}
if (what === "snapPrev") return snap(window.__auditPrev);
if (what === "refocusPrev") {
  window.__auditPrev.focus();
  return document.activeElement === window.__auditPrev;
}

if (what === "dialogs") {
  const dialogs = [...document.querySelectorAll("[role=dialog]")].filter((d) => d.getBoundingClientRect().width > 0);
  const el = document.activeElement;
  return {
    count: dialogs.length,
    modal: dialogs.map((d) => d.getAttribute("aria-modal")),
    named: dialogs.map((d) => !!(d.getAttribute("aria-label") || d.getAttribute("aria-labelledby"))),
    focusInside: dialogs.some((d) => d.contains(el)),
    activeTag: el ? el.tagName : "",
    activeText: el ? (el.getAttribute("aria-label") || el.textContent || "").trim().slice(0, 30) : "",
    activeIsBody: !el || el === document.body,
  };
}

if (what === "live") {
  return [...document.querySelectorAll("[role=status],[role=alert],[aria-live]")].map((el) => ({
    role: el.getAttribute("role") || "",
    live: el.getAttribute("aria-live") || "",
    text: el.textContent.trim().slice(0, 40),
  }));
}

if (what === "radios") {
  return [...document.querySelectorAll("[role=radiogroup]")].map((group) => {
    const radios = [...group.querySelectorAll("[role=radio]")];
    return {
      label: group.getAttribute("aria-label") || (document.getElementById(group.getAttribute("aria-labelledby") || "") || {}).textContent || "",
      size: radios.length,
      checked: radios.filter((r) => r.getAttribute("aria-checked") === "true").length,
      tabbable: radios.filter((r) => r.tabIndex >= 0).length,
    };
  });
}

if (what === "focusRadio") {
  const group = document.querySelectorAll("[role=radiogroup]")[arguments[1]];
  const radio = group && group.querySelector("[role=radio][aria-checked=true]");
  if (radio) radio.focus();
  return !!radio;
}

if (what === "radioState") {
  const group = document.querySelectorAll("[role=radiogroup]")[arguments[1]];
  const radios = [...group.querySelectorAll("[role=radio]")];
  return {
    checkedIndex: radios.findIndex((r) => r.getAttribute("aria-checked") === "true"),
    activeIndex: radios.indexOf(document.activeElement),
    tabbableIndex: radios.findIndex((r) => r.tabIndex >= 0),
  };
}

return null;
