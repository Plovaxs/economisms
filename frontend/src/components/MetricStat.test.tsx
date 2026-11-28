import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { MetricStat } from "./MetricStat";
import { StatusBadge } from "./StatusBadge";

describe("MetricStat", () => {
  it("renders the real label and value passed in, not a placeholder", () => {
    render(<MetricStat label="GRU observed coverage" value="10.7%" />);
    expect(screen.getByText("GRU observed coverage")).toBeInTheDocument();
    expect(screen.getByText("10.7%")).toBeInTheDocument();
  });
});

describe("MetricStat tone without colour", () => {
  it("says nothing extra when there is no tone", () => {
    render(<MetricStat label="Runs" value="12" />);
    expect(screen.queryByText("\u2713")).toBeNull();
    expect(screen.queryByText(/favourable/)).toBeNull();
  });

  it("marks a good value with a check mark and the word, not only a green colour", () => {
    render(<MetricStat label="CVaR" value="0.12" tone="good" />);
    expect(screen.getByText("\u2713")).toHaveAttribute("aria-hidden", "true");
    expect(screen.getByText("(favourable)")).toHaveClass("sr-only");
  });

  it("marks a bad value with a cross and the word, a different shape from the good one", () => {
    render(<MetricStat label="Coverage" value="10.7%" tone="bad" />);
    expect(screen.getByText("\u2715")).toBeInTheDocument();
    expect(screen.getByText("(unfavourable)")).toBeInTheDocument();
    expect(screen.queryByText("\u2713")).toBeNull();
  });

  it("still finds the value by its own text", () => {
    render(<MetricStat label="Coverage" value="10.7%" tone="bad" />);
    expect(screen.getByText("10.7%")).toBeInTheDocument();
  });
});

describe("StatusBadge", () => {
  it("renders the exact status label passed in", () => {
    render(<StatusBadge label="classical better" tone="bad" />);
    expect(screen.getByText("classical better")).toBeInTheDocument();
  });
});
