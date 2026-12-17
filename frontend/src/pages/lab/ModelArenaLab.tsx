import { useState } from "react";
import { Bar, BarChart, CartesianGrid, Cell, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";

import { GlassCard } from "../../components/GlassCard";
import { NumberField } from "../../components/NumberField";
import { PageHeader } from "../../components/PageHeader";
import { RunJobPanel } from "../../components/RunJobPanel";
import { Segmented } from "../../components/controls";
import { useJobPolling } from "../../hooks/useJobPolling";
import summary from "../../data/arena-v2.json";
import { useChartTheme } from "../../settings/useSettings";
import { SecondStudy } from "./ArenaSecondStudy";

// Mirrors orchestration/model_arena_run.py and arena/compare.py::evaluate_task.
interface ModelRow {
  label: string;
  family: "classical" | "deep" | "quantum" | "hybrid";
  role: "competitor" | "control";
  test_loss: number;
  skill_vs_naive: number;
  n_parameters: number;
  fit_seconds: number;
  verdict: string;
  difference?: number;
  ci_low?: number;
  ci_high?: number;
}

interface QuantumPart {
  model: string;
  control: string;
  difference: number;
  ci_low: number;
  ci_high: number;
  verdict: string;
}

interface TaskReport {
  title: string;
  question: string;
  loss_name: string;
  naive_name: string;
  n_train: number;
  n_validation: number;
  n_test: number;
  test_from: string;
  test_to: string;
  reference_model: string;
  family_best: Record<string, string>;
  models: Record<string, ModelRow>;
  quantum_part: QuantumPart[];
}

export interface ArenaPayload {
  answer: string;
  config: { tasks: string[] };
  tasks: Record<string, TaskReport>;
  limitations: string[];
}

// The families in a fixed order: the order gives each its chart colour.
const FAMILIES = [
  ["classical", "Classical"],
  ["deep", "Deep learning"],
  ["quantum", "Quantum"],
  ["hybrid", "Hybrid"],
] as const;

const familyName = (key: string) => FAMILIES.find(([id]) => id === key)?.[1] ?? key;

// The job store sorts JSON keys, so the reading order is stated here: family by family, simplest first.
const MODEL_ORDER = [
  "naive",
  "linear",
  "rbf_kernel",
  "mlp",
  "gru",
  "cnn",
  "vqc",
  "quantum_kernel",
  "hybrid_mlp",
  "hybrid_gru",
];
const byReadingOrder = (a: string, b: string) => MODEL_ORDER.indexOf(a) - MODEL_ORDER.indexOf(b);

// A verdict is a word first; the mark differs in shape and the colour comes last (WCAG 1.4.1).
function Verdict({ verdict }: { verdict: string }) {
  const good = verdict === "better" || verdict === "the quantum part helps";
  const bad = verdict === "worse" || verdict === "the quantum part hurts";
  return (
    <span className={good ? "text-good" : bad ? "text-bad" : "text-slate-300"}>
      <span aria-hidden="true" className="mr-1">
        {good ? "▲" : bad ? "▼" : "●"}
      </span>
      {verdict === "reference" ? "the reference" : verdict}
    </span>
  );
}

const percent = (skill: number) => `${skill >= 0 ? "+" : ""}${(skill * 100).toFixed(1)}%`;
const number = (value: number) => (Math.abs(value) >= 1 ? value.toFixed(2) : value.toFixed(4));
const interval = (row: { ci_low?: number; ci_high?: number }) =>
  row.ci_low === undefined || row.ci_high === undefined
    ? "–"
    : `[${number(row.ci_low)}, ${number(row.ci_high)}]`;

const CELL = "px-3 py-2 text-left";

function Scoreboard({ tasks, names }: { tasks: Record<string, TaskReport>; names: string[] }) {
  return (
    <GlassCard className="overflow-x-auto p-6">
      <table className="w-full text-sm">
        <caption className="mb-3 text-left text-sm font-medium text-slate-300">
          Scoreboard: each family&apos;s best model (chosen on validation data). The percentage is how much
          smaller its test error is than the naive rule&apos;s; the words compare it with the best classical
          model.
        </caption>
        <thead>
          <tr className="border-b border-white/10 text-slate-400">
            <th scope="col" className={CELL}>
              Family
            </th>
            {names.map((name) => (
              <th key={name} scope="col" className={CELL}>
                {tasks[name].title}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {FAMILIES.map(([family, label]) => (
            <tr key={family} className="border-b border-white/5">
              <th scope="row" className={`${CELL} font-medium text-slate-200`}>
                {label}
              </th>
              {names.map((key) => {
                const task = tasks[key];
                const row = task.models[task.family_best[family]];
                return (
                  <td key={key} className={CELL}>
                    <span className="block font-mono text-slate-100">{percent(row.skill_vs_naive)}</span>
                    <span className="block text-xs">
                      <Verdict verdict={row.verdict} />
                    </span>
                    <span className="block text-xs text-slate-500">{row.label}</span>
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </GlassCard>
  );
}

function TaskDetail({ task }: { task: TaskReport }) {
  const chart = useChartTheme();
  const colour = (family: string) => chart.series[FAMILIES.findIndex(([id]) => id === family)];
  const competing = Object.entries(task.models)
    .filter(([, row]) => row.role === "competitor")
    .sort(([a], [b]) => byReadingOrder(a, b));
  // The family is part of each bar's name, so nothing rests on the bar colours alone.
  const bars = competing.map(([key, row]) => ({
    key,
    family: row.family,
    name: `${familyName(row.family)}: ${row.label}`,
    skill: Number((row.skill_vs_naive * 100).toFixed(2)),
  }));
  return (
    <>
      <GlassCard className="p-6">
        <p className="text-sm font-medium text-slate-200">{task.question}</p>
        <p className="mb-4 mt-1 text-xs text-slate-400">
          Tested on {task.n_test} months, {task.test_from.slice(0, 7)} to {task.test_to.slice(0, 7)}, after
          training on {task.n_train}. Bars: error saved against the naive rule ({task.naive_name}), measured by{" "}
          {task.loss_name}; left of zero is worse than it.
        </p>
        <ResponsiveContainer width="100%" height={34 * bars.length + 40}>
          <BarChart data={bars} layout="vertical" margin={{ left: 8, right: 16 }}>
            <CartesianGrid strokeDasharray="3 3" stroke={chart.grid} />
            <XAxis type="number" stroke={chart.axis} fontSize={12} unit="%" />
            <YAxis dataKey="name" type="category" stroke={chart.axis} fontSize={11} width={250} interval={0} />
            <ReferenceLine x={0} stroke={chart.axis} />
            <Tooltip contentStyle={{ background: chart.tooltipBackground, border: `1px solid ${chart.tooltipBorder}`, color: chart.ink }} />
            <Bar dataKey="skill" name="Error saved (%)" radius={[0, 4, 4, 0]}>
              {bars.map((bar) => (
                <Cell key={bar.key} fill={colour(bar.family)} />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </GlassCard>

      <GlassCard className="overflow-x-auto p-6">
        <table className="w-full text-sm">
          <caption className="mb-3 text-left text-sm font-medium text-slate-300">
            Every model against the best classical one. The interval is for the difference in error; below zero
            means more accurate.
          </caption>
          <thead>
            <tr className="border-b border-white/10 text-slate-400">
              {["Model", "Family", "Test error", "Against naive", "Verdict", "Interval", "Fitted values", "Seconds"].map(
                (heading) => (
                  <th key={heading} scope="col" className={CELL}>
                    {heading}
                  </th>
                ),
              )}
            </tr>
          </thead>
          <tbody>
            {competing.map(([key, row]) => (
              <tr key={key} className="border-b border-white/5 text-slate-300">
                <th scope="row" className={`${CELL} font-medium text-slate-200`}>
                  {row.label}
                </th>
                <td className={CELL}>{familyName(row.family)}</td>
                <td className={`${CELL} font-mono`}>{number(row.test_loss)}</td>
                <td className={`${CELL} font-mono`}>{percent(row.skill_vs_naive)}</td>
                <td className={CELL}>
                  <Verdict verdict={row.verdict} />
                </td>
                <td className={`${CELL} font-mono text-xs`}>{interval(row)}</td>
                <td className={`${CELL} font-mono`}>{row.n_parameters.toLocaleString("en-US")}</td>
                <td className={`${CELL} font-mono`}>{row.fit_seconds.toFixed(2)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </GlassCard>

      <GlassCard className="overflow-x-auto p-6">
        <table className="w-full text-sm">
          <caption className="mb-3 text-left text-sm font-medium text-slate-300">
            Does the quantum part help? Each quantum model minus its classical twin: same inputs, same
            surroundings, the circuit replaced.
          </caption>
          <thead>
            <tr className="border-b border-white/10 text-slate-400">
              {["Quantum model", "Classical twin", "Answer", "Interval"].map((heading) => (
                <th key={heading} scope="col" className={CELL}>
                  {heading}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {[...task.quantum_part]
              .sort((a, b) => byReadingOrder(a.model, b.model))
              .map((pair) => (
                <tr key={pair.model} className="border-b border-white/5 text-slate-300">
                  <th scope="row" className={`${CELL} font-medium text-slate-200`}>
                    {task.models[pair.model].label}
                  </th>
                  <td className={CELL}>{task.models[pair.control].label}</td>
                  <td className={CELL}>
                    <Verdict verdict={pair.verdict} />
                  </td>
                  <td className={`${CELL} font-mono text-xs`}>{interval(pair)}</td>
                </tr>
              ))}
          </tbody>
        </table>
      </GlassCard>
    </>
  );
}

export function ArenaResults({ payload }: { payload: ArenaPayload }) {
  const names = payload.config.tasks.filter((name) => name in payload.tasks);
  const [chosen, setChosen] = useState(names[0]);
  const task = payload.tasks[chosen] ?? payload.tasks[names[0]];
  return (
    <>
      <GlassCard className="p-6">
        <p className="text-xs uppercase tracking-wider text-slate-500">Answer from this run</p>
        <p className="mt-1 text-lg font-medium text-slate-100">{payload.answer}</p>
      </GlassCard>
      <Scoreboard tasks={payload.tasks} names={names} />
      <Segmented
        label="Problem"
        value={chosen}
        options={names.map((name) => ({ value: name, label: payload.tasks[name].title }))}
        onChange={setChosen}
      />
      <TaskDetail task={task} />
      <GlassCard className="p-6">
        <p className="text-sm font-medium text-slate-300">What this does not show</p>
        <ul className="mt-2 list-disc pl-5 text-sm text-slate-400">
          {payload.limitations.map((line) => (
            <li key={line}>{line}</li>
          ))}
        </ul>
      </GlassCard>
    </>
  );
}

export function ModelArenaLab() {
  const { state, submit } = useJobPolling("model_arena");
  const [seed, setSeed] = useState(0);
  const [seeds, setSeeds] = useState(3);
  const payload = state.phase === "done" ? (state.artifact.model_arena as ArenaPayload | undefined) : undefined;

  return (
    <div className="flex flex-col gap-6">
      <PageHeader
        title="Model Arena"
        description="Do more advanced models make better economic predictions? Classical, deep-learning, quantum and hybrid models on recession, inflation, volatility and market-return data: one split, one tuning budget, one decision rule. A run takes a few minutes."
      />
      <RunJobPanel
        state={state}
        onRun={() =>
          submit({
            seed,
            tasks: ["recession", "inflation", "volatility", "market_return"],
            n_seeds: seeds,
            max_epochs: 300,
            patience: 30,
            bootstrap_resamples: 5000,
          })
        }
        configFields={
          <>
            <NumberField label="Seed" value={seed} onChange={setSeed} min={0} />
            <NumberField label="Training seeds" value={seeds} onChange={setSeeds} min={1} />
          </>
        }
      />
      {payload && <ArenaResults payload={payload} />}
      <SecondStudy summary={summary} />
    </div>
  );
}
