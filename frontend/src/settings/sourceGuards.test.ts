import { describe, expect, it } from "vitest";

// The theme tests compute contrast for the colours a theme defines. These guards keep the markup from
// quietly undoing that arithmetic: a translucent text element is a different, unchecked colour.
const sources = import.meta.glob("../**/*.tsx", { query: "?raw", import: "default", eager: true }) as Record<
  string,
  string
>;

describe("component markup", () => {
  it("finds the components it is meant to guard", () => {
    expect(Object.keys(sources).length).toBeGreaterThan(20);
  });

  it("never dims text with an opacity utility (it would defeat the computed contrast)", () => {
    const offenders: string[] = [];
    for (const [file, text] of Object.entries(sources)) {
      if (/\.test\.tsx$/.test(file)) continue;
      text.split("\n").forEach((line, index) => {
        // `disabled:opacity-40` and `hover:opacity-90` are states, `before:`/`after:` are decoration
        const plain = line.match(/(?<![:\w-])opacity-\d+/);
        if (plain) offenders.push(`${file}:${index + 1}  ${line.trim().slice(0, 90)}`);
      });
    }
    expect(offenders).toEqual([]);
  });

  it("tints a selected or active surface with the accent at 10% at most", () => {
    // The theme tests compute text contrast on the accent at 10% over a card. A stronger tint under
    // text would be a surface nobody measured. (The switch track at 60% carries no text.)
    const offenders: string[] = [];
    for (const [file, text] of Object.entries(sources)) {
      if (/\.test\.tsx$/.test(file)) continue;
      text.split("\n").forEach((line, index) => {
        for (const m of line.matchAll(/(?<![\w:-])bg-accent-[abc]\/(\d+)/g)) {
          if (Number(m[1]) > 10 && m[1] !== "60") offenders.push(`${file}:${index + 1}  ${m[0]}`);
        }
      });
    }
    expect(offenders).toEqual([]);
  });

  it("never sets text in an accent colour (accents are tested as 3:1 marks, not as 4.5:1 text)", () => {
    const offenders: string[] = [];
    for (const [file, text] of Object.entries(sources)) {
      if (/\.test\.tsx$/.test(file)) continue;
      text.split("\n").forEach((line, index) => {
        // on an icon (sized with h-N w-N) the colour is a mark, which only needs 3:1; on words 4.5:1
        if (/(?<![\w:-])text-accent-[abc]/.test(line) && !/\bh-\d+ w-\d+/.test(line)) offenders.push(`${file}:${index + 1}`);
      });
    }
    expect(offenders).toEqual([]);
  });

  it("gives a chart with two or more series a cue other than colour (WCAG 1.4.1)", () => {
    // `vision.test.ts` shows the default series colours can look alike to a colour-blind reader. A
    // chart that draws more than one series must therefore stripe one of them (HatchPattern) or dash
    // a line; it cannot rely on the legend's colours alone.
    const offenders: string[] = [];
    for (const [file, text] of Object.entries(sources)) {
      if (/\.test\.tsx$/.test(file)) continue;
      const series = (text.match(/<(Bar|Line|Area)\s/g) ?? []).length;
      const charts = (text.match(/<(BarChart|LineChart|AreaChart|ComposedChart)[\s>]/g) ?? []).length;
      if (series > charts && !/HatchPattern|strokeDasharray=\{?"\d+ \d+"[^/]*dataKey|dataKey[^/]*strokeDasharray=\{?"\d+ \d+"/.test(text)) {
        offenders.push(`${file}: ${series} series in ${charts} chart(s)`);
      }
    }
    expect(offenders).toEqual([]);
  });

  it("never removes the focus outline without drawing another focus indicator", () => {
    // tokens.css draws a 2px ring on every :focus-visible, and the theme tests hold its colour to 3:1
    // on every surface. `outline-none` throws that away, so it is allowed only where focus is moved
    // by the program (the main region, not a tab stop) or where the element strokes its own cue
    // (a node of the 2D web turns its outline accent-c).
    const allowed = [/shell-panel/, /\[&:focus-visible>\*:not\(text\)\]:stroke-accent-c/];
    const offenders: string[] = [];
    for (const [file, text] of Object.entries(sources)) {
      if (/\.test\.tsx$/.test(file)) continue;
      text.split("\n").forEach((line, index) => {
        if (/(?<![\w-])(?:focus(?:-visible)?:)?outline-none/.test(line) && !allowed.some((a) => a.test(line))) {
          offenders.push(`${file}:${index + 1}  ${line.trim().slice(0, 100)}`);
        }
      });
    }
    expect(offenders).toEqual([]);
  });

  it("never puts a state variant in front of an arbitrary selector variant", () => {
    // `focus-visible:[&>*]:stroke-x` is generated as `.cls > *:focus-visible`: the state lands on the
    // CHILD, so the rule never matches. That is how the Atlas nodes lost their focus cue without a
    // test noticing. Write the whole selector in one variant: `[&:focus-visible>*]:stroke-x`.
    const offenders: string[] = [];
    for (const [file, text] of Object.entries(sources)) {
      if (/\.test\.tsx$/.test(file)) continue;
      text.split("\n").forEach((line, index) => {
        if (/(?<![\w[-])(?:focus|focus-visible|hover|active|disabled|focus-within):\[&/.test(line)) {
          offenders.push(`${file}:${index + 1}  ${line.trim().slice(0, 100)}`);
        }
      });
    }
    expect(offenders).toEqual([]);
  });
});
