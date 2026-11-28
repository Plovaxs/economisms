import { render } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { HatchPattern } from "./HatchPattern";
import { hatchUrl } from "./hatch";

describe("HatchPattern", () => {
  it("defines a pattern with the given id and colour, drawn only with SVG attributes", () => {
    const { container } = render(
      <svg>
        <defs>
          <HatchPattern id="t-hatch" colour="#41d0fe" />
        </defs>
      </svg>,
    );
    const pattern = container.querySelector("pattern#t-hatch");
    expect(pattern).not.toBeNull();
    expect(pattern?.querySelectorAll("rect")).toHaveLength(2);
    expect([...container.querySelectorAll("rect")].some((r) => r.getAttribute("fill") === "#41d0fe")).toBe(true);
    // nothing for the Content-Security-Policy to refuse
    expect(container.querySelector("[style]")).toBeNull();
  });

  it("is referenced by a url() paint", () => {
    expect(hatchUrl("t-hatch")).toBe("url(#t-hatch)");
  });
});
