// A diagonal-stripe fill for a chart series, so that a second series differs from the first by
// texture and not only by colour (WCAG 1.4.1, "use of colour"): two series whose colours a person
// with a colour-vision deficiency cannot tell apart still read as "solid" and "striped".
//
// Put it in the chart's `<defs>` and fill the series with `hatchUrl(id)` (from ./hatch):
//
//   <BarChart ...>
//     <defs><HatchPattern id="my-hatch" colour={chart.series[0]} /></defs>
//     <Bar dataKey="b" fill={hatchUrl("my-hatch")} stroke={chart.series[0]} />
//
// The id must be unique in the page. Only SVG attributes are used (no inline style), so the page's
// Content-Security-Policy (`style-src 'self'`) is unaffected.

interface HatchPatternProps {
  id: string;
  colour: string;
}

export function HatchPattern({ id, colour }: HatchPatternProps) {
  return (
    <pattern id={id} width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
      <rect width="7" height="7" fill={colour} fillOpacity={0.16} />
      <rect width="3" height="7" fill={colour} />
    </pattern>
  );
}
