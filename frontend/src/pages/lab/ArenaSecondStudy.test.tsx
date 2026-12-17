import { fireEvent, render, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import summary from "../../data/arena-v2.json";
import { SettingsProvider } from "../../settings/SettingsProvider";
import { SecondStudy } from "./ArenaSecondStudy";

function show() {
  return render(
    <SettingsProvider>
      <SecondStudy summary={summary} />
    </SettingsProvider>,
  );
}

const rows = (name: RegExp) => within(screen.getByRole("table", { name })).getAllByRole("row").slice(1);

describe("the second arena's recorded result", () => {
  it("states all six comparisons with a verdict in words", () => {
    show();
    const stated = rows(/fixed in advance/i);
    expect(stated).toHaveLength(6);
    stated.forEach((row, index) => {
      expect(row).toHaveTextContent(summary.hypotheses[index].decision);
    });
  });

  it("shows the leading models and every named one, then all of them on request", () => {
    show();
    const first = summary.problems[0];
    const leading = first.models.filter((model, index) => index < 10 || model.role);
    expect(rows(/ranked by test error/i)).toHaveLength(leading.length);
    fireEvent.click(screen.getByRole("switch", { name: /show all/i }));
    expect(rows(/ranked by test error/i)).toHaveLength(first.models.length);
  });

  it("switches the data with a radio group", () => {
    show();
    const last = summary.problems[summary.problems.length - 1];
    fireEvent.click(screen.getByRole("radio", { name: last.title }));
    expect(screen.getByRole("table", { name: /ranked by test error/i })).toHaveTextContent(last.title);
  });
});
