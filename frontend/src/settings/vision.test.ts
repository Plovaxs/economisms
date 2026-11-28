import { describe, expect, it } from "vitest";
import { contrastRatio, mix, type Rgb } from "./contrast";
import { CVD_SAFE, THEMES } from "./themes";
import { MACHADO, VISIONS, closestPair, distance, oklabFromLinear, simulateLinear, type Vision } from "./vision";

// The floors, written down before the measurement and not tuned to it. They are chart-design
// guidance (a distance between colours in OKLab, times 100), not a standard: WCAG has no number for
// "two series can be told apart", only 1.4.1 (colour is not the only cue) and 1.4.11 (3:1 for marks).
const CVD_FLOOR = 8;
const NORMAL_FLOOR = 15;
const MARK_CONTRAST = 3;

const CVD: readonly Exclude<Vision, "normal">[] = ["protanopia", "deuteranopia", "tritanopia"];

describe("the colour-vision model", () => {
  it("keeps every grey grey: each row of each matrix sums to 1", () => {
    for (const vision of CVD) {
      for (const row of MACHADO[vision]) {
        expect(row[0] + row[1] + row[2], vision).toBeCloseTo(1, 5);
      }
    }
  });

  it("leaves white, black and mid grey unchanged for every vision", () => {
    for (const vision of VISIONS) {
      for (const grey of [0, 128, 255]) {
        const out = simulateLinear([grey, grey, grey], vision);
        const same = simulateLinear([grey, grey, grey], "normal");
        for (let i = 0; i < 3; i++) expect(out[i], `${vision} ${grey}`).toBeCloseTo(same[i], 5);
      }
    }
  });

  it("agrees with the published OKLab values for white and red", () => {
    const white = oklabFromLinear(simulateLinear([255, 255, 255], "normal"));
    expect(white[0]).toBeCloseTo(1, 4);
    expect(white[1]).toBeCloseTo(0, 4);
    expect(white[2]).toBeCloseTo(0, 4);
    const red = oklabFromLinear(simulateLinear([255, 0, 0], "normal"));
    expect(red[0]).toBeCloseTo(0.627955, 4);
    expect(red[1]).toBeCloseTo(0.224863, 4);
    expect(red[2]).toBeCloseTo(0.125846, 4);
  });

  it("turns pure red into a dark olive for red-blind and red-weak vision, as it is reported to look", () => {
    // sRGB-encode the simulated linear colour; the numbers were computed a second, independent way
    const encode = (x: number) => Math.round(255 * (x <= 0.0031308 ? 12.92 * x : 1.055 * x ** (1 / 2.4) - 0.055));
    const protan = simulateLinear([255, 0, 0], "protanopia").map(encode);
    const deutan = simulateLinear([255, 0, 0], "deuteranopia").map(encode);
    expect(protan).toEqual([109, 95, 0]);
    expect(deutan).toEqual([163, 144, 0]);
  });

  it("tells the two apart: red and green are far apart normally and nearly one colour to deuteranopes", () => {
    const red: Rgb = [200, 60, 50];
    const green: Rgb = [60, 160, 50];
    expect(distance(red, green, "normal")).toBeGreaterThan(20);
    expect(distance(red, green, "deuteranopia")).toBeLessThan(12);
    expect(distance(red, red, "deuteranopia")).toBe(0);
  });
});

/** Every surface a chart can sit on in one theme: the page, the raised surface (tooltips), the glass
 * card the chart is drawn in, and a card inside a card. Same stacking as `themes.test.ts`. */
function chartSurfaces(theme: (typeof THEMES)[number]): Rgb[] {
  const main = mix(theme.bg, theme.overlay, 0.02);
  const card = mix(main, theme.overlay, 0.05);
  const nested = mix(card, theme.overlay, 0.05);
  return [theme.bg, theme.surface, card, nested];
}

describe.each(["dark", "light"] as const)("the colour-vision-safe palette, %s scheme", (scheme) => {
  const palette = CVD_SAFE[scheme];

  it("has four colours that stay apart for normal vision", () => {
    expect(palette).toHaveLength(4);
    expect(closestPair(palette, "normal").distance).toBeGreaterThanOrEqual(NORMAL_FLOOR);
  });

  it.each(CVD)("keeps all four apart under simulated %s", (vision) => {
    const { distance: d, pair } = closestPair(palette, vision);
    expect(d, `closest pair ${pair} looks only ${d.toFixed(1)} apart`).toBeGreaterThanOrEqual(CVD_FLOOR);
  });

  it("is visible (3:1) on every surface a chart is drawn on, in every theme of the scheme", () => {
    for (const theme of THEMES.filter((t) => t.scheme === scheme)) {
      for (const [i, colour] of palette.entries()) {
        for (const surface of chartSurfaces(theme)) {
          expect(contrastRatio(colour, surface), `${theme.id} series ${i} on ${surface}`).toBeGreaterThanOrEqual(MARK_CONTRAST);
        }
      }
    }
  });
});
