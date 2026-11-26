import { fmtBytes, fmtNumber, fmtPct, humanize, parseNumberList } from "../../src/utils/format";
import { lossColor } from "../../src/components/charts";

describe("format helpers", () => {
  it("formats numbers without inventing values", () => {
    expect(fmtNumber(null)).toBe("—");
    expect(fmtNumber(0.123456)).toBe("0.123");
    expect(fmtNumber(0.00001)).toBe("1.00e-5");
    expect(fmtNumber(Number.NaN)).toBe("NaN");
  });
  it("formats percentages and bytes", () => {
    expect(fmtPct(0.256)).toBe("25.6%");
    expect(fmtPct(undefined)).toBe("—");
    expect(fmtBytes(2048)).toBe("2.0 KB");
  });
  it("humanizes snake case", () => {
    expect(humanize("data_quality_failure")).toBe("Data quality failure");
  });
  it("parses severity lists and rejects junk", () => {
    expect(parseNumberList("0, 0.5 1")).toEqual([0, 0.5, 1]);
    expect(() => parseNumberList("0, abc")).toThrow();
  });
  it("colours heatmap cells by loss and leaves missing cells transparent", () => {
    expect(lossColor(null, 1)).toBe("transparent");
    expect(lossColor(0, 1)).toContain("hsl(140");
    expect(lossColor(1, 1)).toContain("hsl(0");
  });
});
