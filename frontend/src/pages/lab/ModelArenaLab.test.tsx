import { fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

// The demo's recording of the real backend: the page is tested against what it will really get, keys
// sorted by the job store. It stays inside frontend/, which is all the Docker build stage copies.
import recording from "../../../demo-data/recording.json";
import { SettingsProvider } from "../../settings/SettingsProvider";
import { ArenaResults, type ArenaPayload } from "./ModelArenaLab";

const payload = recording.jobs.model_arena.artifact.model_arena as unknown as ArenaPayload;
const asked = payload.config.tasks.map((name) => payload.tasks[name]);

function show() {
  return render(
    <SettingsProvider>
      <ArenaResults payload={payload} />
    </SettingsProvider>,
  );
}

const table = (name: RegExp) => screen.getByRole("table", { name });

// jsdom has no layout, so the chart's size observer needs a stand-in; the tables carry the numbers.
class NoResize {
  observe() {}
  unobserve() {}
  disconnect() {}
}

describe("model arena results", () => {
  beforeEach(() => vi.stubGlobal("ResizeObserver", NoResize));
  afterEach(() => vi.unstubAllGlobals());

  it("states the run's answer and scores all four families on all four problems", () => {
    show();
    expect(screen.getByText(payload.answer)).toBeInTheDocument();
    const rows = within(table(/scoreboard/i)).getAllByRole("row");
    expect(rows).toHaveLength(5);
    expect(rows.slice(1).map((row) => within(row).getByRole("rowheader").textContent)).toEqual([
      "Classical",
      "Deep learning",
      "Quantum",
      "Hybrid",
    ]);
    expect(within(rows[1]).getAllByRole("cell")).toHaveLength(4);
  });

  it("lists only competing models, and pairs every quantum model with its classical twin", () => {
    show();
    expect(within(table(/against the best classical one/i)).getAllByRole("row")).toHaveLength(11);
    const pairs = within(table(/does the quantum part help/i)).getAllByRole("row");
    expect(pairs).toHaveLength(5);
  });

  it("switches the problem shown with a radio group", () => {
    show();
    expect(screen.getByText(asked[0].question)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("radio", { name: asked[2].title }));
    expect(screen.getByText(asked[2].question)).toBeInTheDocument();
    expect(screen.queryByText(asked[0].question)).not.toBeInTheDocument();
  });

  it("keeps its own reading order when the job store has sorted the keys", () => {
    // Without this the test would prove nothing: the keys really are not in the order asked for.
    expect(Object.keys(payload.tasks)).not.toEqual(payload.config.tasks);
    show();
    const headings = within(table(/scoreboard/i)).getAllByRole("columnheader");
    expect(headings.slice(1).map((cell) => cell.textContent)).toEqual(asked.map((task) => task.title));
    const families = within(table(/against the best classical one/i))
      .getAllByRole("row")
      .slice(1)
      .map((row) => within(row).getAllByRole("cell")[0].textContent);
    expect(families).toEqual([
      ...Array(3).fill("Classical"),
      ...Array(3).fill("Deep learning"),
      ...Array(2).fill("Quantum"),
      ...Array(2).fill("Hybrid"),
    ]);
  });

  it("says every verdict in words, not by colour alone", () => {
    show();
    const text = table(/scoreboard/i).textContent ?? "";
    expect(text).toContain("the reference");
    expect(text).toContain("no detectable difference");
    expect(text).toContain("worse");
  });
});
