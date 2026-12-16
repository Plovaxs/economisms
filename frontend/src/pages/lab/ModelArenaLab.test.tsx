import { fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

// The recorded run of the real backend: the page is tested against the shape it will really get.
import recorded from "../../../../docs/arena/results.json";
import { SettingsProvider } from "../../settings/SettingsProvider";
import { ArenaResults, type ArenaPayload } from "./ModelArenaLab";

const payload = recorded as unknown as ArenaPayload;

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
    const tasks = Object.values(payload.tasks);
    expect(screen.getByText(tasks[0].question)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("radio", { name: tasks[2].title }));
    expect(screen.getByText(tasks[2].question)).toBeInTheDocument();
    expect(screen.queryByText(tasks[0].question)).not.toBeInTheDocument();
  });

  it("says every verdict in words, not by colour alone", () => {
    show();
    const text = table(/scoreboard/i).textContent ?? "";
    expect(text).toContain("the reference");
    expect(text).toContain("no detectable difference");
    expect(text).toContain("worse");
  });
});
