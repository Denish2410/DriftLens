import { render, screen } from "@testing-library/react";
import { EstimateCard, trendPoints } from "../../src/components/estimation";
import type { PerformanceEstimate } from "../../src/types/api";

function estimate(over: Partial<PerformanceEstimate> = {}): PerformanceEstimate {
  return {
    id: 1, model_version_id: 1, calibration_profile_id: 3, source: "dataset_version", dataset_version_id: 4,
    window_start: null, window_end: null, metric: "accuracy", kind: "estimated", value: 0.81,
    interval_low: 0.77, interval_high: 0.85, threshold: 0.5, sample_size: 3000, measured_value: null,
    measured_rows: 0, reportable: true, non_reportable_reason: null, created_at: "2026-11-28T00:00:00Z",
    result: {
      kind: "estimated", metric: "accuracy", value: 0.81, n: 3000, sampling_interval: [0.8, 0.82],
      calibration_allowance: 0.03, interval: [0.77, 0.85], confidence_level: 0.95,
      warnings: ["Score distribution shifted from reference (PSI 0.300)"], assumptions: ["Calibrated on held-out data."],
      calibration: { method: "isotonic", quality: "good", validation_ece: 0.01 },
    },
    ...over,
  };
}

describe("EstimateCard", () => {
  it("labels the number as ESTIMATED with its interval, components and warnings", () => {
    render(<EstimateCard estimate={estimate()} />);
    expect(screen.getAllByText("ESTIMATED").length).toBeGreaterThan(0);
    expect(screen.getByLabelText("Estimated accuracy 81.0%")).toBeInTheDocument();
    expect(screen.getByText(/interval 77.0% – 85.0%/)).toBeInTheDocument();
    expect(screen.getByText(/Calibration allowance: ±3.0%/)).toBeInTheDocument();
    expect(screen.getByText(/Score distribution shifted/)).toBeInTheDocument();
    expect(screen.queryByText("MEASURED")).toBeNull();
  });

  it("shows measured accuracy separately when labels exist", () => {
    render(<EstimateCard estimate={estimate({ measured_value: 0.79, measured_rows: 250 })} />);
    expect(screen.getByText("MEASURED")).toBeInTheDocument();
    expect(screen.getByText(/on 250 labelled rows/)).toBeInTheDocument();
  });

  it("never shows a number for unavailable results", () => {
    render(<EstimateCard estimate={estimate({
      kind: "unavailable", value: null, interval_low: null, interval_high: null,
      result: { kind: "unavailable", metric: "accuracy", value: null, reason: "no calibration evidence" },
    })} />);
    expect(screen.getByText("UNAVAILABLE")).toBeInTheDocument();
    expect(screen.getByText("no calibration evidence")).toBeInTheDocument();
    expect(screen.queryByText(/%/)).toBeNull();
  });

  it("flags non-reportable estimates", () => {
    render(<EstimateCard estimate={estimate({ reportable: false, non_reportable_reason: "computed from demo (synthetic) data" })} />);
    expect(screen.getByRole("note")).toHaveTextContent("Not reportable");
  });
});

describe("trendPoints", () => {
  it("orders chronologically and leaves gaps for unavailable estimates", () => {
    const pts = trendPoints([
      estimate({ id: 3, kind: "unavailable", value: null }),
      estimate({ id: 2, measured_value: 0.8 }),
    ]);
    expect(pts.map((p) => p.label)).toEqual(["#2", "#3"]);
    expect(pts[1].estimated).toBeNull();
    expect(pts[1].band).toBeNull();
    expect(pts[0].measured).toBe(0.8);
  });
});
