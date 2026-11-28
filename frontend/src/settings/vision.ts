// How a colour looks to a person with a colour-vision deficiency, and how far apart two colours
// look to them. Used by the tests that hold every theme's chart colours to a stated distance; not
// shipped to users as a feature.
//
// The simulation is Machado, Oliveira and Fernandes (2009, "A Physiologically-based Model for
// Simulation of Color Vision Deficiency", IEEE TVCG 15(6)), severity 1.0 (the complete form of each
// deficiency), applied to LINEAR sRGB and clamped to the gamut. The distance is Euclidean in OKLab
// (Ottosson, 2020), times 100, so 1 is roughly one just-noticeable difference.
//
// What this is and is not: a model of the average person with that deficiency, used to ask "can two
// chart colours still be told apart". It is not a diagnosis, not a simulation of anomalous
// (partial) trichromacy, and not a WCAG criterion (WCAG 1.4.1 asks that colour is never the ONLY
// cue, which is a different, structural question the tests answer separately).

import { toLinear, type Rgb } from "./contrast";

export type Vision = "normal" | "protanopia" | "deuteranopia" | "tritanopia";
export const VISIONS: readonly Vision[] = ["normal", "protanopia", "deuteranopia", "tritanopia"];

type Matrix = readonly [readonly [number, number, number], readonly [number, number, number], readonly [number, number, number]];

/** Machado et al. (2009), severity 1.0, rows of the 3x3 matrix applied to linear [r, g, b]. */
export const MACHADO: Record<Exclude<Vision, "normal">, Matrix> = {
  protanopia: [
    [0.152286, 1.052583, -0.204868],
    [0.114503, 0.786281, 0.099216],
    [-0.003882, -0.048116, 1.051998],
  ],
  deuteranopia: [
    [0.367322, 0.860646, -0.227968],
    [0.280085, 0.672501, 0.047413],
    [-0.01182, 0.04294, 0.968881],
  ],
  tritanopia: [
    [1.255528, -0.076749, -0.178779],
    [-0.078411, 0.930809, 0.147602],
    [0.004733, 0.691367, 0.3039],
  ],
};

export type Lab = readonly [number, number, number];

const clamp01 = (x: number) => Math.min(1, Math.max(0, x));

/** The colour as the given vision sees it, as LINEAR sRGB in 0..1 (never rounded to 8 bits). */
export function simulateLinear(colour: Rgb, vision: Vision): readonly [number, number, number] {
  const lin: [number, number, number] = [toLinear(colour[0]), toLinear(colour[1]), toLinear(colour[2])];
  if (vision === "normal") return lin;
  const m = MACHADO[vision];
  return [
    clamp01(m[0][0] * lin[0] + m[0][1] * lin[1] + m[0][2] * lin[2]),
    clamp01(m[1][0] * lin[0] + m[1][1] * lin[1] + m[1][2] * lin[2]),
    clamp01(m[2][0] * lin[0] + m[2][1] * lin[1] + m[2][2] * lin[2]),
  ];
}

/** OKLab of a LINEAR sRGB colour (Ottosson). */
export function oklabFromLinear([r, g, b]: readonly [number, number, number]): Lab {
  const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b);
  const m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b);
  const s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
  return [
    0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s,
    1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s,
    0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s,
  ];
}

/** How far apart two colours look to `vision`: OKLab distance times 100. */
export function distance(a: Rgb, b: Rgb, vision: Vision): number {
  const x = oklabFromLinear(simulateLinear(a, vision));
  const y = oklabFromLinear(simulateLinear(b, vision));
  return 100 * Math.hypot(x[0] - y[0], x[1] - y[1], x[2] - y[2]);
}

export interface Closest {
  distance: number;
  /** indices into the colour list */
  pair: readonly [number, number];
}

/** The two colours of the list that look most alike to `vision`, and how alike. */
export function closestPair(colours: readonly Rgb[], vision: Vision): Closest {
  let best: Closest = { distance: Infinity, pair: [0, 0] };
  for (let i = 0; i < colours.length; i++) {
    for (let j = i + 1; j < colours.length; j++) {
      const d = distance(colours[i], colours[j], vision);
      if (d < best.distance) best = { distance: d, pair: [i, j] };
    }
  }
  return best;
}
