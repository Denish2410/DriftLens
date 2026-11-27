// Presentation of label-free estimates. Estimated numbers always carry an
// ESTIMATED label and their interval; unavailable results never show a number.

import { AlertTriangle, FlaskConical } from "lucide-react";
import {
  CartesianGrid,
  ComposedChart,
  Area,
  Legend,
  Line,
  ResponsiveContainer,
  Scatter,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { CalibrationProfile, PerformanceEstimate, ReliabilityBin } from "../types/api";
import { fmtDate, fmtNumber, fmtPct, humanize } from "../utils/format";
import { Badge, Card } from "./ui";

export function KindBadge({ kind }: { kind: "estimated" | "measured" | "unavailable" }) {
  const tone = kind === "estimated" ? "violet" : kind === "measured" ? "green" : "slate";
  return <Badge tone={tone}>{kind.toUpperCase()}</Badge>;
}

export function QualityBadge({ quality }: { quality: string | null | undefined }) {
  if (!quality) return <Badge>unavailable</Badge>;
  return <Badge tone={quality === "good" ? "green" : quality === "acceptable" ? "amber" : "red"}>calibration {quality}</Badge>;
}

function sentence(text: string): string {
  const t = text.trim();
  return /[.!?]$/.test(t) ? t : `${t}.`;
}

export function NonReportableBanner({ reason }: { reason: string | null }) {
  return (
    <div role="note" className="flex items-start gap-2 rounded-lg border border-amber-300 bg-amber-50 p-3 text-xs text-amber-900 dark:border-amber-800 dark:bg-amber-950/40 dark:text-amber-200">
      <FlaskConical className="mt-0.5 h-4 w-4 shrink-0" aria-hidden />
      <span><b>Not reportable.</b> {sentence(reason ?? "Marked as test output")} Do not present this as production performance.</span>
    </div>
  );
}

export function EstimateCard({ estimate }: { estimate: PerformanceEstimate }) {
  const r = estimate.result;
  return (
    <Card title={<span className="flex flex-wrap items-center gap-2">Accuracy <KindBadge kind={estimate.kind} /></span>}
      actions={<span className="text-xs text-slate-500">#{estimate.id} · {fmtDate(estimate.created_at)}</span>}>
      {!estimate.reportable && <div className="mb-4"><NonReportableBanner reason={estimate.non_reportable_reason} /></div>}
      {estimate.kind === "unavailable" ? (
        <div role="status" className="rounded-lg bg-slate-100 p-4 text-sm dark:bg-slate-800">
          <p className="font-medium">No estimate available</p>
          <p className="mt-1 text-slate-600 dark:text-slate-300">{r.reason}</p>
        </div>
      ) : (
        <>
          <div className="grid gap-4 sm:grid-cols-3">
            <div>
              <p className="text-xs uppercase tracking-wide text-slate-500">Estimated accuracy</p>
              <p className="text-3xl font-semibold" aria-label={`Estimated accuracy ${fmtPct(estimate.value)}`}>{fmtPct(estimate.value)}</p>
              <p className="text-xs text-slate-500">{Math.round((r.confidence_level ?? 0.95) * 100)}% interval {fmtPct(estimate.interval_low)} – {fmtPct(estimate.interval_high)}</p>
            </div>
            <div className="text-sm">
              <p className="text-xs uppercase tracking-wide text-slate-500">Uncertainty components</p>
              <p>Sampling: {fmtPct(r.sampling_interval?.[0])} – {fmtPct(r.sampling_interval?.[1])}</p>
              <p>Calibration allowance: ±{fmtPct(r.calibration_allowance)}</p>
              <p className="text-xs text-slate-500">Neither covers calibration changing in production.</p>
            </div>
            <div className="text-sm">
              <p className="text-xs uppercase tracking-wide text-slate-500">Measured (for comparison)</p>
              {estimate.measured_value === null ? <p className="text-slate-500">No labels in this batch yet</p> : (
                <p><KindBadge kind="measured" /> {fmtPct(estimate.measured_value)} <span className="text-xs text-slate-500">on {estimate.measured_rows} labelled rows</span></p>
              )}
            </div>
          </div>
          {(r.warnings?.length ?? 0) > 0 && (
            <ul className="mt-4 space-y-1 rounded-lg border border-amber-200 bg-amber-50 p-3 text-xs text-amber-900 dark:border-amber-900 dark:bg-amber-950/30 dark:text-amber-200">
              {r.warnings!.map((w) => <li key={w} className="flex gap-2"><AlertTriangle className="h-3.5 w-3.5 shrink-0" aria-hidden />{w}</li>)}
            </ul>
          )}
        </>
      )}
      <details className="mt-4 text-sm">
        <summary className="cursor-pointer text-slate-600 dark:text-slate-300">Evidence and provenance</summary>
        <dl className="mt-2 grid grid-cols-1 gap-x-6 gap-y-1 text-xs sm:grid-cols-2">
          <dt className="text-slate-500">Source</dt><dd>{humanize(estimate.source)}{estimate.dataset_version_id ? ` · dataset version #${estimate.dataset_version_id}` : ""}</dd>
          {estimate.window_start && <><dt className="text-slate-500">Window</dt><dd>{fmtDate(estimate.window_start)} → {fmtDate(estimate.window_end)}</dd></>}
          <dt className="text-slate-500">Calibration profile</dt><dd>{estimate.calibration_profile_id ? `#${estimate.calibration_profile_id}` : "none"}{r.calibration ? ` · ${r.calibration.method}, ${r.calibration.quality}, validation ECE ${fmtNumber(Number(r.calibration.validation_ece))}` : ""}</dd>
          <dt className="text-slate-500">Rows / threshold</dt><dd>{estimate.sample_size} · {estimate.threshold}</dd>
          {r.predicted_positive_rate !== undefined && <><dt className="text-slate-500">Predicted / expected positive rate</dt><dd>{fmtPct(r.predicted_positive_rate)} / {fmtPct(r.expected_positive_rate)}</dd></>}
          {r.shift_checks && <><dt className="text-slate-500">Shift checks</dt><dd>prevalence shift {fmtNumber(r.shift_checks.prevalence_shift)}, score PSI {fmtNumber(r.shift_checks.score_psi)}</dd></>}
        </dl>
        {r.assumptions && (
          <ul className="mt-2 list-disc pl-5 text-xs text-slate-600 dark:text-slate-400">{r.assumptions.map((a) => <li key={a}>{a}</li>)}</ul>
        )}
      </details>
    </Card>
  );
}

export interface TrendPoint {
  label: string;
  estimated: number | null;
  band: [number, number] | null;
  measured: number | null;
}

/** Chronological trend points; unavailable estimates become gaps, never zeros. */
export function trendPoints(estimates: PerformanceEstimate[]): TrendPoint[] {
  return [...estimates]
    .sort((a, b) => a.id - b.id)
    .map((e) => ({
      label: `#${e.id}`,
      estimated: e.kind === "estimated" ? e.value : null,
      band: e.kind === "estimated" && e.interval_low !== null && e.interval_high !== null ? [e.interval_low, e.interval_high] : null,
      measured: e.measured_value,
    }));
}

export function EstimateTrend({ estimates }: { estimates: PerformanceEstimate[] }) {
  const data = trendPoints(estimates);
  if (data.length < 2) return <p className="text-sm text-slate-500">At least two estimates are needed for a trend.</p>;
  return (
    <figure aria-label="Estimated accuracy with interval and measured accuracy over successive estimates" className="w-full">
      <ResponsiveContainer width="100%" height={280}>
        <ComposedChart data={data} margin={{ top: 10, right: 16, bottom: 5, left: 0 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#94a3b833" />
          <XAxis dataKey="label" tick={{ fontSize: 12 }} />
          <YAxis domain={[0, 1]} tickFormatter={(v: number) => `${Math.round(v * 100)}%`} tick={{ fontSize: 12 }} />
          <Tooltip formatter={(v) => (Array.isArray(v) ? v.map((x) => fmtPct(x as number)).join(" – ") : fmtPct(v as number))} />
          <Legend />
          <Area dataKey="band" name="Estimate interval" stroke="none" fill="#7c3aed" fillOpacity={0.15} connectNulls={false} />
          <Line dataKey="estimated" name="Estimated (ESTIMATED)" stroke="#7c3aed" strokeWidth={2} dot={{ r: 3 }} connectNulls={false} />
          <Scatter dataKey="measured" name="Measured (labels)" fill="#059669" />
        </ComposedChart>
      </ResponsiveContainer>
    </figure>
  );
}

export function ReliabilityChart({ raw, calibrated }: { raw: ReliabilityBin[]; calibrated: ReliabilityBin[] }) {
  const data = calibrated.map((b, i) => ({
    bin: `${b.lower.toFixed(1)}–${b.upper.toFixed(1)}`,
    ideal: (b.lower + b.upper) / 2,
    calibrated: b.count ? b.observed_rate : null,
    raw: raw[i]?.count ? raw[i].observed_rate : null,
  }));
  return (
    <figure aria-label="Reliability diagram on validation data: observed positive rate per probability bin" className="w-full">
      <ResponsiveContainer width="100%" height={240}>
        <ComposedChart data={data} margin={{ top: 10, right: 16, bottom: 5, left: 0 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#94a3b833" />
          <XAxis dataKey="bin" tick={{ fontSize: 10 }} />
          <YAxis domain={[0, 1]} tick={{ fontSize: 12 }} />
          <Tooltip />
          <Legend />
          <Line dataKey="ideal" name="Perfect calibration" stroke="#94a3b8" strokeDasharray="4 4" dot={false} />
          <Line dataKey="raw" name="Raw" stroke="#d97706" connectNulls={false} />
          <Line dataKey="calibrated" name="Calibrated" stroke="#4f46e5" strokeWidth={2} connectNulls={false} />
        </ComposedChart>
      </ResponsiveContainer>
    </figure>
  );
}

export function CalibrationSummary({ profile }: { profile: CalibrationProfile }) {
  const p = profile.profile;
  if (profile.status !== "ok") {
    return <div role="status" className="rounded-lg bg-slate-100 p-3 text-sm dark:bg-slate-800"><b>Calibration unavailable.</b> {p.reason}</div>;
  }
  const v = p.validation;
  return (
    <div className="space-y-3 text-sm">
      <div className="flex flex-wrap items-center gap-2"><QualityBadge quality={profile.quality} /><Badge>{profile.method}</Badge><span className="text-xs text-slate-500">fit {p.split.fit_rows} / validate {p.split.validation_rows} rows · seed {profile.seed}</span></div>
      {profile.quality === "poor" && <p className="rounded-lg bg-red-50 p-2 text-xs text-red-800 dark:bg-red-950/40 dark:text-red-300">Calibration quality is poor: estimates from this profile are unreliable.</p>}
      <dl className="grid grid-cols-2 gap-x-4 gap-y-1 text-xs">
        <dt className="text-slate-500">Validation ECE raw → calibrated</dt><dd>{fmtNumber(v.raw.ece)} → {fmtNumber(v.calibrated.ece)}</dd>
        <dt className="text-slate-500">Brier raw → calibrated</dt><dd>{fmtNumber(v.raw.brier)} → {fmtNumber(v.calibrated.brier)}</dd>
        <dt className="text-slate-500">Accuracy estimate error (validation)</dt><dd>{fmtNumber(v.accuracy_estimation_error)}</dd>
        <dt className="text-slate-500">Leakage guard</dt><dd>{profile.leakage_guard.strategy ? humanize(profile.leakage_guard.strategy) : "—"}</dd>
      </dl>
      <ReliabilityChart raw={v.reliability_raw} calibrated={v.reliability_calibrated} />
      {(p.warnings as string[]).length > 0 && <ul className="list-disc pl-5 text-xs text-amber-700 dark:text-amber-300">{(p.warnings as string[]).map((w) => <li key={w}>{w}</li>)}</ul>}
      {!profile.reportable && <NonReportableBanner reason={profile.non_reportable_reason} />}
    </div>
  );
}
