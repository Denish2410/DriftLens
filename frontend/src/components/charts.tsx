// Chart wrappers. Every chart has an accessible text label and renders only
// the numbers passed to it - no synthetic fallback data.

import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceArea,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

const PALETTE = ["#4f46e5", "#0891b2", "#d97706", "#db2777", "#059669", "#7c3aed", "#dc2626"];

export interface Series {
  key: string;
  label: string;
}

export function LineSeriesChart({ data, x, series, height = 280, threshold, band, label, yDomain }: {
  data: Record<string, unknown>[];
  x: string;
  series: Series[];
  height?: number;
  threshold?: { value: number; label: string };
  band?: [number, number] | null;
  label: string;
  yDomain?: [number | "auto", number | "auto"];
}) {
  return (
    <figure aria-label={label} className="w-full">
      <ResponsiveContainer width="100%" height={height}>
        <LineChart data={data} margin={{ top: 10, right: 20, bottom: 5, left: 0 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#94a3b833" />
          <XAxis dataKey={x} tick={{ fontSize: 12 }} />
          <YAxis tick={{ fontSize: 12 }} domain={yDomain ?? ["auto", "auto"]} />
          <Tooltip />
          <Legend />
          {band && <ReferenceArea x1={band[0]} x2={band[1]} fill="#ef4444" fillOpacity={0.12} label="failure boundary" />}
          {threshold && <ReferenceLine y={threshold.value} stroke="#ef4444" strokeDasharray="4 4" label={threshold.label} />}
          {series.map((s, i) => (
            <Line key={s.key} type="monotone" dataKey={s.key} name={s.label} stroke={PALETTE[i % PALETTE.length]} strokeWidth={2} dot={{ r: 3 }} connectNulls={false} />
          ))}
        </LineChart>
      </ResponsiveContainer>
      <figcaption className="sr-only">{label}</figcaption>
    </figure>
  );
}

export function GroupedBarChart({ data, x, series, height = 260, label, horizontal = false }: {
  data: Record<string, unknown>[];
  x: string;
  series: Series[];
  height?: number;
  label: string;
  horizontal?: boolean;
}) {
  return (
    <figure aria-label={label} className="w-full">
      <ResponsiveContainer width="100%" height={height}>
        <BarChart data={data} layout={horizontal ? "vertical" : "horizontal"} margin={{ top: 10, right: 20, bottom: 5, left: horizontal ? 80 : 0 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#94a3b833" />
          {horizontal ? (
            <>
              <XAxis type="number" tick={{ fontSize: 12 }} />
              <YAxis type="category" dataKey={x} tick={{ fontSize: 12 }} width={120} />
            </>
          ) : (
            <>
              <XAxis dataKey={x} tick={{ fontSize: 11 }} />
              <YAxis tick={{ fontSize: 12 }} />
            </>
          )}
          <Tooltip />
          {series.length > 1 && <Legend />}
          {series.map((s, i) => (
            <Bar key={s.key} dataKey={s.key} name={s.label} fill={PALETTE[i % PALETTE.length]} radius={[3, 3, 0, 0]} />
          ))}
        </BarChart>
      </ResponsiveContainer>
      <figcaption className="sr-only">{label}</figcaption>
    </figure>
  );
}

/** Colour scale for vulnerability heatmap cells: 0 loss -> green, high loss -> red. */
export function lossColor(loss: number | null | undefined, maxLoss: number): string {
  if (loss === null || loss === undefined) return "transparent";
  const t = maxLoss > 0 ? Math.min(Math.max(loss / maxLoss, 0), 1) : 0;
  const hue = 140 - 140 * t;
  return `hsl(${hue} 70% 45% / ${0.25 + 0.6 * t})`;
}
