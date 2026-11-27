import { useMutation, useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { api, errorMessage } from "../api/client";
import { GroupedBarChart, LineSeriesChart } from "../components/charts";
import { Badge, Button, Card, EmptyState, ErrorState, Field, Input, PageHeader, Select, Spinner, Table, useToast } from "../components/ui";
import { useDatasetVersions, useDetectors, useModelVersions, useProjectId } from "../hooks/useProjectData";
import type { Analysis, DetectorResult, FeatureDrift, Page } from "../types/api";
import { fmtDate, fmtNumber, fmtPct, humanize, SEVERITY_TONE } from "../utils/format";

function useAnalysis(kind: Analysis["kind"]) {
  const pid = useProjectId();
  const [params, setParams] = useSearchParams();
  const selected = params.get("analysis");
  const list = useQuery({
    queryKey: ["analyses", pid, kind],
    queryFn: () => api.get<Page<{ id: number; created_at: string; summary: Record<string, unknown> }>>(`/projects/${pid}/analyses?kind=${kind}&size=20`),
  });
  const id = selected ?? list.data?.items[0]?.id?.toString() ?? null;
  const analysis = useQuery({
    queryKey: ["analysis", pid, id], enabled: id !== null,
    queryFn: () => api.get<Analysis>(`/projects/${pid}/analyses/${id}`),
  });
  return { pid, list, analysis, select: (aid: number) => setParams({ analysis: String(aid) }) };
}

function DatasetPair({ value, onChange }: { value: { ref: string; cur: string }; onChange: (v: { ref: string; cur: string }) => void }) {
  const versions = useDatasetVersions();
  const opts = (versions.data ?? []).map((v) => ({ value: v.id, label: v.label }));
  return (
    <>
      <Field label="Reference dataset"><Select required value={value.ref} onChange={(e) => onChange({ ...value, ref: e.target.value })} placeholder="Select…" options={opts} /></Field>
      <Field label="Current dataset"><Select required value={value.cur} onChange={(e) => onChange({ ...value, cur: e.target.value })} placeholder="Select…" options={opts} /></Field>
    </>
  );
}

function HistoryList({ items, onSelect, current }: { items: { id: number; created_at: string }[]; onSelect: (id: number) => void; current?: number }) {
  if (!items.length) return null;
  return (
    <Card title="Previous analyses">
      <ul className="space-y-1 text-sm">
        {items.map((a) => (
          <li key={a.id}><button onClick={() => onSelect(a.id)} className={a.id === current ? "font-semibold text-indigo-600" : "text-indigo-600 hover:underline"}>#{a.id} · {fmtDate(a.created_at)}</button></li>
        ))}
      </ul>
    </Card>
  );
}

export function DriftExplorer() {
  const toast = useToast();
  const { pid, list, analysis, select } = useAnalysis("drift");
  const detectors = useDetectors();
  const [pair, setPair] = useState({ ref: "", cur: "" });
  const [correction, setCorrection] = useState("benjamini_hochberg");
  const [numDet, setNumDet] = useState<string[]>(["ks_test", "psi", "wasserstein"]);
  const [catDet, setCatDet] = useState<string[]>(["chi_square", "total_variation", "unseen_categories"]);
  const [focus, setFocus] = useState<string | null>(null);
  const run = useMutation({
    mutationFn: () => api.post<Analysis>(`/projects/${pid}/drift`, {
      reference_dataset_version_id: Number(pair.ref), current_dataset_version_id: Number(pair.cur),
      numerical_detectors: numDet, categorical_detectors: catDet, correction,
    }),
    onSuccess: (a) => { toast("Drift analysis complete"); list.refetch(); select(a.id); },
    onError: (e) => toast(errorMessage(e), "error"),
  });
  const a = analysis.data;
  const features: FeatureDrift[] = a?.result.features ?? [];
  const focusFeature = features.find((f) => f.feature === focus) ?? features.find((f) => f.drift_detected) ?? features[0];
  const history = useQuery({
    queryKey: ["drift-history", pid, focusFeature?.feature], enabled: !!focusFeature,
    queryFn: () => api.get<{ analysis_id: number; statistic: number | null }[]>(`/projects/${pid}/drift/history?feature=${encodeURIComponent(focusFeature!.feature)}&detector=${focusFeature!.kind === "numerical" ? "psi" : "total_variation"}`),
  });
  const toggle = (arr: string[], set: (v: string[]) => void, name: string) => set(arr.includes(name) ? arr.filter((x) => x !== name) : [...arr, name]);
  const psiDetails = focusFeature?.results.find((r) => r.detector === "psi")?.details as { reference_proportions?: number[]; current_proportions?: number[] } | undefined;
  const tvdDetails = focusFeature?.results.find((r) => r.detector === "total_variation")?.details as { largest_changes?: { category: string; reference: number; current: number }[] } | undefined;

  return (
    <>
      <PageHeader title="Drift explorer" description="Per-feature statistical tests and distances with multiple-testing correction. Significance is reported separately from effect size." />
      <div className="grid gap-6 lg:grid-cols-4">
        <div className="space-y-6">
          <Card title="Run analysis">
            <form className="space-y-3" onSubmit={(e) => { e.preventDefault(); run.mutate(); }}>
              <DatasetPair value={pair} onChange={setPair} />
              <Field label="Correction"><Select value={correction} onChange={(e) => setCorrection(e.target.value)} options={[
                { value: "benjamini_hochberg", label: "Benjamini-Hochberg (FDR)" }, { value: "bonferroni", label: "Bonferroni (FWER)" }, { value: "none", label: "None" }]} /></Field>
              <fieldset className="text-sm"><legend className="mb-1 font-medium">Numerical detectors</legend>
                {(detectors.data ?? []).filter((d) => d.data_kind === "numerical").map((d) => (
                  <label key={d.name} className="flex items-center gap-2"><input type="checkbox" checked={numDet.includes(d.name)} onChange={() => toggle(numDet, setNumDet, d.name)} /> {d.name}</label>
                ))}
              </fieldset>
              <fieldset className="text-sm"><legend className="mb-1 font-medium">Categorical detectors</legend>
                {(detectors.data ?? []).filter((d) => d.data_kind === "categorical").map((d) => (
                  <label key={d.name} className="flex items-center gap-2"><input type="checkbox" checked={catDet.includes(d.name)} onChange={() => toggle(catDet, setCatDet, d.name)} /> {d.name}</label>
                ))}
              </fieldset>
              <Button type="submit" loading={run.isPending} disabled={!pair.ref || !pair.cur}>Run drift analysis</Button>
            </form>
          </Card>
          <HistoryList items={list.data?.items ?? []} onSelect={select} current={a?.id} />
        </div>
        <div className="space-y-6 lg:col-span-3">
          {analysis.isLoading && <Spinner />}
          {!a && !analysis.isLoading && <EmptyState title="No drift analyses yet" hint="Choose a reference and current dataset version and run an analysis." />}
          {a && (
            <>
              <Card title={`Analysis #${a.id} · ${String(a.summary.features_drifted)}/${String(a.summary.features_evaluated)} features drifted`}>
                <p className="mb-3 text-xs text-slate-500">Correction: {String(a.summary.correction)} · reference rows {String(a.summary.reference_rows)} · current rows {String(a.summary.current_rows)} · {fmtNumber(a.duration_ms, 0)} ms</p>
                <Table rows={features} columns={[
                  { key: "feature", label: "Feature", render: (f: FeatureDrift) => <button className="font-medium text-indigo-600" onClick={() => setFocus(f.feature)}>{f.feature}</button> },
                  { key: "kind", label: "Kind" },
                  { key: "drift", label: "Decision", render: (f: FeatureDrift) => f.drift_detected ? <Badge tone="red">drift ({f.drift_votes}/{f.evaluated})</Badge> : <Badge tone="green">stable ({f.drift_votes}/{f.evaluated})</Badge> },
                  ...["ks_test", "psi", "wasserstein", "chi_square", "total_variation"].map((d) => ({
                    key: d, label: d,
                    render: (f: FeatureDrift) => {
                      const r = f.results.find((x) => x.detector === d);
                      if (!r) return "—";
                      if (r.status !== "ok") return <span title={r.interpretation} className="text-xs text-slate-500">{humanize(r.status)}</span>;
                      return <span className={r.drift_detected ? "font-semibold text-red-600" : ""} title={r.interpretation}>{fmtNumber(r.statistic)}{r.p_value !== null && <span className="text-xs text-slate-500"> (p={fmtNumber(r.p_value)})</span>}</span>;
                    },
                  })),
                ]} />
              </Card>
              {focusFeature && (
                <div className="grid gap-6 xl:grid-cols-2">
                  <Card title={`Distribution · ${focusFeature.feature}`}>
                    {psiDetails?.reference_proportions ? (
                      <GroupedBarChart label="Reference vs current share per PSI bin" x="bin"
                        data={psiDetails.reference_proportions.map((p, i) => ({ bin: `bin ${i + 1}`, reference: p, current: psiDetails.current_proportions?.[i] }))}
                        series={[{ key: "reference", label: "Reference" }, { key: "current", label: "Current" }]} />
                    ) : tvdDetails?.largest_changes ? (
                      <GroupedBarChart label="Reference vs current category share" x="category"
                        data={tvdDetails.largest_changes} series={[{ key: "reference", label: "Reference" }, { key: "current", label: "Current" }]} />
                    ) : <p className="text-sm text-slate-500">Run PSI (numerical) or total variation (categorical) to see distributions.</p>}
                    <p className="mt-2 text-xs text-slate-500">Numerical bins are reference quantiles, so a stable feature shows equal reference bars.</p>
                  </Card>
                  <Card title="Detector details">
                    <ul className="space-y-2 text-sm">
                      {focusFeature.results.map((r: DetectorResult) => (
                        <li key={r.detector} className="rounded-lg border border-slate-200 p-2 dark:border-slate-800">
                          <div className="flex items-center justify-between"><span className="font-medium">{r.detector}</span>{r.drift_detected ? <Badge tone="red">drift</Badge> : <Badge tone="green">no drift</Badge>}</div>
                          <p className="text-xs text-slate-500">threshold {fmtNumber(r.threshold)} ({r.decision_basis === "p_value" ? "alpha on corrected p" : "score"}) · effect size {fmtNumber(r.effect_size)} · n={r.reference_size}/{r.current_size}</p>
                          <p className="mt-1 text-xs">{r.interpretation}</p>
                        </li>
                      ))}
                    </ul>
                  </Card>
                  <Card title="Historical trend" className="xl:col-span-2">
                    {(history.data?.length ?? 0) < 2 ? <p className="text-sm text-slate-500">At least two stored analyses are needed for a trend.</p> : (
                      <LineSeriesChart label="Drift statistic over stored analyses" x="analysis_id" data={history.data!} series={[{ key: "statistic", label: focusFeature.kind === "numerical" ? "PSI" : "TVD" }]} />
                    )}
                  </Card>
                </div>
              )}
              {a.result.multivariate?.length > 0 && (
                <Card title="Multivariate checks">
                  <Table rows={a.result.multivariate} columns={[
                    { key: "detector", label: "Detector" },
                    { key: "statistic", label: "Statistic", render: (r: DetectorResult) => fmtNumber(r.statistic) },
                    { key: "p_value", label: "p-value", render: (r: DetectorResult) => fmtNumber(r.p_value) },
                    { key: "drift", label: "Decision", render: (r: DetectorResult) => r.drift_detected ? <Badge tone="red">drift</Badge> : <Badge tone="green">no drift</Badge> },
                    { key: "interpretation", label: "Interpretation", className: "max-w-md whitespace-normal" },
                  ]} />
                </Card>
              )}
            </>
          )}
        </div>
      </div>
    </>
  );
}

export function PerformancePage() {
  const toast = useToast();
  const { pid, list, analysis, select } = useAnalysis("performance");
  const models = useModelVersions();
  const versions = useDatasetVersions();
  const [form, setForm] = useState({ mv: "", cur: "", ref: "", subgroup: "", window: "" });
  const run = useMutation({
    mutationFn: () => api.post<Analysis>(`/projects/${pid}/performance`, {
      model_version_id: Number(form.mv), current_dataset_version_id: Number(form.cur),
      reference_dataset_version_id: form.ref ? Number(form.ref) : null,
      subgroup_column: form.subgroup || null, window: form.window || null,
    }),
    onSuccess: (a) => { toast("Performance evaluated"); list.refetch(); select(a.id); },
    onError: (e) => toast(errorMessage(e), "error"),
  });
  const a = analysis.data;
  const dsOpts = (versions.data ?? []).map((v) => ({ value: v.id, label: v.label }));
  const metricRows = a ? Object.entries((a.result.current?.metrics ?? {}) as Record<string, { value: number | null; reason: string | null }>).map(([k, v]) => ({
    metric: k, current: v.value, reason: v.reason, reference: a.result.reference?.metrics?.[k]?.value ?? null,
  })) : [];

  return (
    <>
      <PageHeader title="Performance monitoring" description="Measured metrics require ground-truth labels. Rows without labels are excluded and counted; prediction drift is shown separately and never treated as degradation." actions={
        <Link to={`/p/${pid}/performance/estimated`} className="text-sm text-indigo-600">Labels not in yet? Estimated performance →</Link>
      } />
      <div className="grid gap-6 lg:grid-cols-4">
        <div className="space-y-6">
          <Card title="Evaluate">
            <form className="space-y-3" onSubmit={(e) => { e.preventDefault(); run.mutate(); }}>
              <Field label="Model version"><Select required value={form.mv} onChange={(e) => setForm({ ...form, mv: e.target.value })} placeholder="Select…" options={(models.data ?? []).map((m) => ({ value: m.id, label: m.label }))} /></Field>
              <Field label="Current dataset" hint="Needs target and prediction columns"><Select required value={form.cur} onChange={(e) => setForm({ ...form, cur: e.target.value })} placeholder="Select…" options={dsOpts} /></Field>
              <Field label="Reference dataset (optional)"><Select value={form.ref} onChange={(e) => setForm({ ...form, ref: e.target.value })} placeholder="None" options={dsOpts} /></Field>
              <Field label="Subgroup column (optional)"><Input value={form.subgroup} onChange={(e) => setForm({ ...form, subgroup: e.target.value })} /></Field>
              <Field label="Time window (optional)" hint="e.g. 1D, 12h, 1W"><Input value={form.window} onChange={(e) => setForm({ ...form, window: e.target.value })} /></Field>
              <Button type="submit" loading={run.isPending} disabled={!form.mv || !form.cur}>Evaluate</Button>
            </form>
          </Card>
          <HistoryList items={list.data?.items ?? []} onSelect={select} current={a?.id} />
        </div>
        <div className="space-y-6 lg:col-span-3">
          {!a && !analysis.isLoading && <EmptyState title="No evaluations yet" hint="Upload a dataset with target and prediction columns, then evaluate a model version." />}
          {a && (
            <>
              <Card title={`Evaluation #${a.id}`}>
                {!a.summary.labels_available ? (
                  <ErrorState message={String(a.result.current?.reason ?? "Measured performance unavailable: no ground-truth labels.")} />
                ) : (
                  <>
                    <p className="mb-3 text-xs text-slate-500">{String(a.result.current.labelled_rows)} labelled rows · {String(a.result.current.unlabelled_rows)} unlabelled rows excluded</p>
                    <Table rows={metricRows} columns={[
                      { key: "metric", label: "Metric" },
                      { key: "reference", label: "Reference", render: (r: { reference: number | null }) => fmtNumber(r.reference) },
                      { key: "current", label: "Current", render: (r: { current: number | null; reason: string | null }) => r.current === null ? <span className="text-xs text-slate-500">undefined: {r.reason}</span> : fmtNumber(r.current) },
                    ]} />
                  </>
                )}
              </Card>
              {a.result.comparison && (
                <Card title="Degradation vs reference">
                  <Table rows={a.result.comparison} columns={[
                    { key: "metric", label: "Metric" },
                    { key: "relative_degradation", label: "Relative degradation", render: (r: { relative_degradation?: number }) => fmtPct(r.relative_degradation) },
                    { key: "tolerance", label: "Tolerance", render: (r: { tolerance?: number }) => fmtPct(r.tolerance) },
                    { key: "degraded", label: "Status", render: (r: { degraded: boolean | null }) => r.degraded === null ? <Badge>unavailable</Badge> : r.degraded ? <Badge tone="red">degraded</Badge> : <Badge tone="green">within tolerance</Badge> },
                  ]} />
                </Card>
              )}
              {a.result.prediction_drift && (
                <Card title="Prediction drift (outputs only)">
                  <p className="mb-2 text-sm">{a.result.prediction_drift.drift_detected ? <Badge tone="amber">output distribution changed</Badge> : <Badge tone="green">no output drift</Badge>}</p>
                  <p className="text-xs text-slate-500">{a.result.prediction_drift.interpretation}</p>
                  {a.result.prediction_drift.class_frequencies && (
                    <GroupedBarChart label="Predicted class share" x="class" data={a.result.prediction_drift.class_frequencies}
                      series={[{ key: "reference_share", label: "Reference" }, { key: "current_share", label: "Current" }]} height={220} />
                  )}
                </Card>
              )}
              {a.result.windows && (
                <Card title="Performance over time">
                  <LineSeriesChart label="Windowed metric trend" x="window_start"
                    data={a.result.windows.map((w: { window_start: string; metrics?: Record<string, { value: number | null }> }) => ({ window_start: w.window_start.slice(0, 16), f1: w.metrics?.f1?.value ?? null, rmse: w.metrics?.rmse?.value ?? null }))}
                    series={[{ key: "f1", label: "F1" }, { key: "rmse", label: "RMSE" }]} />
                </Card>
              )}
              {a.result.subgroups && (
                <Card title="Subgroup performance">
                  <Table rows={a.result.subgroups} columns={[
                    { key: "group", label: "Group" },
                    { key: "labelled_rows", label: "Labelled rows" },
                    { key: "f1", label: "F1 / RMSE", render: (g: { metrics?: Record<string, { value: number | null }> }) => fmtNumber(g.metrics?.f1?.value ?? g.metrics?.rmse?.value) },
                    { key: "sufficient_sample", label: "Sample", render: (g: { sufficient_sample: boolean }) => g.sufficient_sample ? "ok" : <Badge tone="amber">small</Badge> },
                  ]} />
                </Card>
              )}
            </>
          )}
        </div>
      </div>
    </>
  );
}

interface QualityIssue { check: string; category: string; severity: string; message: string; column: string | null }

export function DataQualityPage() {
  const toast = useToast();
  const { pid, list, analysis, select } = useAnalysis("data_quality");
  const [pair, setPair] = useState({ ref: "", cur: "" });
  const run = useMutation({
    mutationFn: () => api.post<Analysis>(`/projects/${pid}/data-quality`, { reference_dataset_version_id: Number(pair.ref), current_dataset_version_id: Number(pair.cur) }),
    onSuccess: (a) => { toast("Quality checks complete"); list.refetch(); select(a.id); },
    onError: (e) => toast(errorMessage(e), "error"),
  });
  const a = analysis.data;
  const issues: QualityIssue[] = a?.result.issues ?? [];
  return (
    <>
      <PageHeader title="Data quality studio" description="Separates pipeline failures (missing columns, type changes) from gradual quality degradation and freshness issues." />
      <div className="grid gap-6 lg:grid-cols-4">
        <div className="space-y-6">
          <Card title="Run checks">
            <form className="space-y-3" onSubmit={(e) => { e.preventDefault(); run.mutate(); }}>
              <DatasetPair value={pair} onChange={setPair} />
              <Button type="submit" loading={run.isPending} disabled={!pair.ref || !pair.cur}>Check quality</Button>
            </form>
          </Card>
          <HistoryList items={list.data?.items ?? []} onSelect={select} current={a?.id} />
        </div>
        <div className="space-y-6 lg:col-span-3">
          {!a && !analysis.isLoading && <EmptyState title="No quality checks yet" />}
          {a && (
            <Card title={`Check #${a.id}`} actions={a.summary.passed ? <Badge tone="green">passed</Badge> : <Badge tone="red">failed</Badge>}>
              <div className="mb-3 flex flex-wrap gap-2">{Object.entries((a.summary.issues_by_category ?? {}) as Record<string, number>).map(([k, v]) => <Badge key={k} tone={k === "pipeline_failure" ? "red" : "amber"}>{humanize(k)}: {v}</Badge>)}</div>
              <Table rows={issues} empty="No issues found" columns={[
                { key: "severity", label: "Severity", render: (i: QualityIssue) => <Badge tone={SEVERITY_TONE[i.severity] ?? "slate"}>{i.severity}</Badge> },
                { key: "category", label: "Category", render: (i: QualityIssue) => humanize(i.category) },
                { key: "column", label: "Column" },
                { key: "message", label: "Finding", className: "max-w-lg whitespace-normal" },
              ]} />
            </Card>
          )}
        </div>
      </div>
    </>
  );
}
