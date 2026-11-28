interface MetricStatProps {
  label: string;
  value: string;
  tone?: "default" | "good" | "bad";
}

const TONE_CLASSES: Record<NonNullable<MetricStatProps["tone"]>, string> = {
  default: "text-slate-100",
  good: "text-good",
  bad: "text-bad",
};

// The tone is also said without colour: a mark that differs in SHAPE for people who cannot tell
// the green from the red, and the same thing in words for a screen reader (WCAG 1.4.1).
const TONE_MARK = {
  good: { glyph: "\u2713", word: "favourable" },
  bad: { glyph: "\u2715", word: "unfavourable" },
} as const;

export function MetricStat({ label, value, tone = "default" }: MetricStatProps) {
  return (
    <div className="rounded-xl border border-white/10 bg-white/5 px-4 py-3 transition-colors duration-200 hover:border-white/25">
      <p className="text-xs uppercase tracking-wider text-slate-500">{label}</p>
      <p className={`mt-1 font-mono text-xl font-semibold ${TONE_CLASSES[tone]}`}>
        {value}
        {tone !== "default" && (
          <>
            <span aria-hidden="true" className="ml-2">
              {TONE_MARK[tone].glyph}
            </span>
            <span className="sr-only"> ({TONE_MARK[tone].word})</span>
          </>
        )}
      </p>
    </div>
  );
}
