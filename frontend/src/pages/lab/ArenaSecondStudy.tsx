import { useState } from "react";

import { GlassCard } from "../../components/GlassCard";
import { Segmented, Switch } from "../../components/controls";

// Mirrors src/prometheus/arena/v2/summary.py, which writes src/data/arena-v2.json from the result files.
export interface StudySummary {
  problems: {
    name: string;
    title: string;
    evidence: string;
    basicRule: string;
    models: { model: string; role: string; validationLoss: number; testLoss: number; skill: number }[];
  }[];
  hypotheses: {
    id: string;
    problem: string;
    model: string;
    against: string;
    expected: string;
    difference: number;
    pHolm: number;
    decision: string;
  }[];
}

const CELL = "px-3 py-2 text-left";
const SHOWN = 10;

const ROLES: Record<string, string> = { C: "best classical", D: "best deep", H: "best hybrid" };

// A verdict is a word first; the mark differs in shape and the colour comes last (WCAG 1.4.1).
const DECISIONS: Record<string, [string, string]> = {
  better: ["▲", "text-good"],
  worse: ["▼", "text-bad"],
  equivalent: ["=", "text-slate-300"],
  inconclusive: ["●", "text-slate-300"],
};

const signed = (value: number) => `${value >= 0 ? "+" : ""}${(value * 100).toFixed(1)}%`;
const pValue = (value: number) => (value < 0.001 ? "<0.001" : value.toFixed(3));
const against = (name: string) => name.replace(":classical", " with a classical layer for the circuit");

function Headings({ names }: { names: string[] }) {
  return (
    <thead>
      <tr className="border-b border-white/10 text-slate-400">
        {names.map((name) => (
          <th key={name} scope="col" className={CELL}>
            {name}
          </th>
        ))}
      </tr>
    </thead>
  );
}

export function SecondStudy({ summary }: { summary: StudySummary }) {
  const [chosen, setChosen] = useState(summary.problems[0].name);
  const [all, setAll] = useState(false);
  const problem = summary.problems.find((p) => p.name === chosen) ?? summary.problems[0];
  const title = (name: string) => summary.problems.find((p) => p.name === name)?.title ?? name;
  const ranked = problem.models.map((row, index) => ({ ...row, rank: index + 1 }));
  const shown = all ? ranked : ranked.filter((row) => row.rank <= SHOWN || row.role);

  return (
    <section aria-labelledby="second-study" className="flex flex-col gap-6">
      <div>
        <h2 id="second-study" className="text-xl font-semibold text-slate-100">
          Second study: stronger baselines, more networks, more data
        </h2>
        <p className="mt-1 text-sm text-slate-400">
          Recorded results, not a run of this page. Settings and the compared models were chosen on validation
          data and written down before any test prediction. The run above keeps the first study&apos;s method.
        </p>
      </div>

      <GlassCard className="overflow-x-auto p-6">
        <table className="w-full text-sm">
          <caption className="mb-3 text-left text-sm font-medium text-slate-300">
            The six comparisons fixed in advance. Below zero: the first model is more accurate. Verdicts use
            p-values corrected for the six (Holm).
          </caption>
          <Headings names={["", "Data", "Comparison", "Difference in error", "Corrected p", "Verdict"]} />
          <tbody>
            {summary.hypotheses.map((h) => {
              const [mark, colour] = DECISIONS[h.decision] ?? DECISIONS.inconclusive;
              return (
                <tr key={h.id} className="border-b border-white/5 text-slate-300">
                  <th scope="row" className={`${CELL} font-medium text-slate-200`}>
                    {h.id}
                  </th>
                  <td className={CELL}>{title(h.problem)}</td>
                  <td className={CELL}>
                    <span className="font-mono">{h.model}</span> vs{" "}
                    <span className="font-mono">{against(h.against)}</span>
                  </td>
                  <td className={`${CELL} font-mono`}>{signed(h.difference)}</td>
                  <td className={`${CELL} font-mono`}>{pValue(h.pHolm)}</td>
                  <td className={`${CELL} ${colour}`}>
                    <span aria-hidden="true" className="mr-1">
                      {mark}
                    </span>
                    {h.decision}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </GlassCard>

      <Segmented
        label="Data of the second study"
        value={chosen}
        options={summary.problems.map((p) => ({ value: p.name, label: p.title }))}
        onChange={setChosen}
      />

      <GlassCard className="overflow-x-auto p-6">
        <Switch label={`Show all ${ranked.length} models`} checked={all} onChange={setAll} />
        <table className="mt-4 w-full text-sm">
          <caption className="mb-3 text-left text-sm font-medium text-slate-300">
            {problem.title} ({problem.evidence}). Ranked by test error; the last column names the models chosen
            on validation data, which is not always the best on the test. Skill is against the basic rule{" "}
            <span className="font-mono">{problem.basicRule}</span>.
          </caption>
          <Headings names={["Rank", "Model", "Test error", "Skill", "Chosen on validation as"]} />
          <tbody>
            {shown.map((row) => (
              <tr key={row.model} className="border-b border-white/5 text-slate-300">
                <td className={`${CELL} font-mono`}>{row.rank}</td>
                <th scope="row" className={`${CELL} font-mono font-medium text-slate-200`}>
                  {row.model}
                </th>
                <td className={`${CELL} font-mono`}>{row.testLoss.toFixed(4)}</td>
                <td className={`${CELL} font-mono`}>{signed(row.skill)}</td>
                <td className={CELL}>{ROLES[row.role] ?? ""}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </GlassCard>
    </section>
  );
}
