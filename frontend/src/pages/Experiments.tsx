import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useState } from "react";
import { Link, useParams, useSearchParams } from "react-router-dom";
import { api, errorMessage } from "../api/client";
import { GroupedBarChart, LineSeriesChart, lossColor } from "../components/charts";
import { Badge, Button, Card, EmptyState, ErrorState, JsonBlock, PageHeader, Select, Spinner, Table, useToast } from "../components/ui";
import { useExperiment, useProjectId } from "../hooks/useProjectData";
import type { Experiment, ExperimentStatus, Page } from "../types/api";
import { fmtDate, fmtNumber, fmtPct, humanize } from "../utils/format";

const STATUS_TONE: Record<ExperimentStatus, "green" | "red" | "amber" | "blue" | "slate"> = {
  completed: "green", failed: "red", cancelled: "slate", running: "blue", queued: "amber",
};

export function StatusBadge({ status }: { status: ExperimentStatus }) {
  return <Badge tone={STATUS_TONE[status]}>{status}</Badge>;
}

export function ExperimentHistory() {
  const pid = useProjectId();
  const [type, setType] = useState("");
  const q = useQuery({
    queryKey: ["experiments", pid, type],
    queryFn: () => api.get<Page<Experiment>>(`/projects/${pid}/experiments?size=50${type ? `&type=${type}` : ""}`),
    refetchInterval: (query) => (query.state.data?.items.some((e) => ["queued", "running"].includes(e.status)) ? 2000 : false),
  });
  return (
    <>
      <PageHeader title="Experiment history" description="Every lab run is persisted with its configuration, seed, status and results." actions={
        <Select aria-label="Filter by type" value={type} onChange={(e) => setType(e.target.value)} placeholder="All types"
          options={["stress_test", "simulation", "benchmark", "forecast", "explainability", "training"].map((t) => ({ value: t, label: humanize(t) }))} />
      } />
      <Card>
        {q.isLoading && <Spinner />}
        {q.error && <ErrorState message={errorMessage(q.error)} />}
        {q.data && (q.data.items.length ? (
          <Table rows={q.data.items} columns={[
            { key: "id", label: "#", render: (e: Experiment) => <Link className="text-indigo-600" to={`/p/${pid}/experiments/${e.id}`}>#{e.id}</Link> },
            { key: "name", label: "Name" },
            { key: "type", label: "Type", render: (e: Experiment) => humanize(e.type) },
            { key: "status", label: "Status", render: (e: Experiment) => <StatusBadge status={e.status} /> },
            { key: "progress", label: "Progress", render: (e: Experiment) => fmtPct(e.progress, 0) },
            { key: "seed", label: "Seed" },
            { key: "duration_ms", label: "Duration", render: (e: Experiment) => e.duration_ms ? `${(e.duration_ms / 1000).toFixed(1)} s` : "—" },
            { key: "created_at", label: "Created", render: (e: Experiment) => fmtDate(e.created_at) },
          ]} />
        ) : <EmptyState title="No experiments yet" hint="Launch a simulation, stress test, benchmark, forecast, explanation or training run." />)}
      </Card>
    </>
  );
}

// eslint-disable-next-line @typescript-eslint/no-explicit-any
type Artifact = Record<string, any>;

function StressResult({ artifact, exp }: { artifact: Artifact; exp: Experiment }) {
  const result = artifact.result;
  const vmap = artifact.vulnerability_map;
  const scenarios: string[] = [...new Set<string>(result.aggregates.map((a: { scenario: string }) => a.scenario))];
  const sevs: number[] = vmap.severities;
  const data = sevs.map((s) => {
    const row: Record<string, number | null> = { severity: s };
    for (const sc of scenarios) row[sc] = result.aggregates.find((a: { scenario: string; severity: number }) => a.scenario === sc && a.severity === s)?.metric_mean ?? null;
    return row;
  });
  const firstBoundary = Object.values(vmap.boundaries as Record<string, { boundary_interval: [number, number] | null }>).find((b) => b.boundary_interval)?.boundary_interval ?? null;
  return (
    <>
      <Card title={`Robustness curves · ${exp.summary.metric} (baseline ${fmtNumber(result.baseline.value)})`}>
        <LineSeriesChart label="Metric versus perturbation severity per scenario" x="severity" data={data}
          series={scenarios.map((s) => ({ key: s, label: s }))}
          threshold={{ value: Number(exp.config.min_acceptable), label: "minimum acceptable" }} band={firstBoundary} height={340} />
        <p className="mt-2 text-xs text-slate-500">Points are means over {String(exp.config.trials)} trials of real inference. Gaps mean performance could not be validly measured.</p>
      </Card>
      <Card title="Failure boundaries (observed on the tested grid only)">
        <Table rows={Object.entries(vmap.boundaries as Record<string, Artifact>).map(([scenario, b]) => ({ scenario, ...b }))} columns={[
          { key: "scenario", label: "Scenario" },
          { key: "status", label: "Status", render: (b: Artifact) => <Badge tone={b.status === "boundary_found" ? "red" : b.status === "fails_at_baseline" ? "red" : b.status === "unavailable" ? "slate" : "green"}>{humanize(b.status)}</Badge> },
          { key: "boundary_interval", label: "Interval", render: (b: Artifact) => b.boundary_interval ? `${b.boundary_interval[0]} – ${b.boundary_interval[1]}` : "—" },
          { key: "conservative_interval", label: "Conservative (CI)", render: (b: Artifact) => b.conservative_interval ? `${b.conservative_interval[0]} – ${b.conservative_interval[1]}` : "—" },
          { key: "non_monotonic", label: "Non-monotonic", render: (b: Artifact) => b.non_monotonic ? <Badge tone="amber">yes</Badge> : "no" },
          { key: "missing", label: "Missing severities", render: (b: Artifact) => (b.missing_severities ?? []).join(", ") || "—" },
        ]} />
      </Card>
      <Card title="Aggregates">
        <Table rows={result.aggregates} columns={[
          { key: "scenario", label: "Scenario" },
          { key: "severity", label: "Severity" },
          { key: "metric_mean", label: "Mean", render: (a: Artifact) => fmtNumber(a.metric_mean) },
          { key: "ci", label: "95% CI", render: (a: Artifact) => a.ci95_low === null ? "—" : `${fmtNumber(a.ci95_low)} – ${fmtNumber(a.ci95_high)}` },
          { key: "relative_loss", label: "Rel. loss", render: (a: Artifact) => fmtPct(a.relative_loss) },
          { key: "labels_source", label: "Labels", render: (a: Artifact) => a.labels_source.join(", ") },
          { key: "prediction_shift_mean", label: "Prediction shift", render: (a: Artifact) => fmtNumber(a.prediction_shift_mean) },
          { key: "latency_ms_per_row", label: "Latency ms/row", render: (a: Artifact) => fmtNumber(a.latency_ms_per_row, 4) },
        ]} />
      </Card>
    </>
  );
}

function ResultView({ exp, artifact }: { exp: Experiment; artifact: Artifact }) {
  if (exp.type === "stress_test") return <StressResult artifact={artifact} exp={exp} />;
  if (exp.type === "benchmark") {
    return (
      <Card title="Benchmark summary">
        <p className="mb-3 text-xs text-slate-500">{artifact.note}</p>
        <Table rows={artifact.summary} columns={[
          { key: "scenario", label: "Scenario" },
          { key: "detector", label: "Detector" },
          { key: "detection_rate", label: "Detection rate", render: (r: Artifact) => fmtPct(r.detection_rate) },
          { key: "false_alarm_rate", label: "False-alarm rate", render: (r: Artifact) => fmtPct(r.false_alarm_rate) },
          { key: "mean_delay", label: "Mean delay", render: (r: Artifact) => fmtNumber(r.mean_delay, 0) },
          { key: "missed", label: "Missed" },
          { key: "mean_runtime_ms", label: "Runtime ms", render: (r: Artifact) => fmtNumber(r.mean_runtime_ms, 1) },
          { key: "mean_peak_memory_kb", label: "Peak KB", render: (r: Artifact) => fmtNumber(r.mean_peak_memory_kb, 0) },
        ]} />
        <div className="mt-4 grid gap-4 md:grid-cols-2">
          {Object.entries(artifact.rankings_by_scenario as Record<string, string[]>).map(([s, r]) => (
            <div key={s} className="text-sm"><p className="font-medium">{s}</p><ol className="list-decimal pl-5">{r.map((d) => <li key={d}>{d}</li>)}</ol></div>
          ))}
        </div>
      </Card>
    );
  }
  if (exp.type === "forecast") {
    if (!artifact.available) return <ErrorState message={artifact.reason} />;
    const hist = artifact.history as number[];
    const data = [
      ...hist.map((v, i) => ({ step: i - hist.length + 1, history: v })),
      ...artifact.forecast.map((v: number, i: number) => ({ step: i + 1, forecast: v, lower: artifact.lower[i], upper: artifact.upper[i] })),
    ];
    return (
      <Card title={`Forecast · method ${artifact.method} · ${artifact.beats_naive ? "beats" : "does not beat"} naive baseline`}>
        <LineSeriesChart label="Drift metric history and forecast with interval" x="step" data={data}
          series={[{ key: "history", label: "History" }, { key: "forecast", label: "Forecast" }, { key: "lower", label: "Lower" }, { key: "upper", label: "Upper" }]}
          threshold={artifact.threshold_crossing ? { value: artifact.threshold_crossing.threshold, label: "threshold" } : undefined} />
        <Table rows={Object.entries(artifact.backtest as Record<string, Artifact>).map(([m, s]) => ({ method: m, ...s }))} columns={[
          { key: "method", label: "Method" }, { key: "mae", label: "Backtest MAE", render: (r: Artifact) => fmtNumber(r.mae, 5) },
          { key: "rmse", label: "RMSE", render: (r: Artifact) => fmtNumber(r.rmse, 5) }, { key: "origins", label: "Origins" },
        ]} />
        <p className="mt-2 text-xs text-slate-500">{artifact.caveat} History: {artifact.history_source}.</p>
      </Card>
    );
  }
  if (exp.type === "explainability") {
    const imp = artifact.permutation_importance?.features ?? [];
    const shap = artifact.shap_reference?.features ?? [];
    return (
      <div className="grid gap-6 lg:grid-cols-2">
        <Card title={`Permutation importance (n=${artifact.permutation_importance?.sample_size ?? "—"})`}>
          <GroupedBarChart horizontal label="Permutation importance per feature" x="feature" data={imp} series={[{ key: "importance_mean", label: "Mean drop in score" }]} height={300} />
        </Card>
        <Card title={`Mean |SHAP| (n=${artifact.shap_reference?.sample_size ?? "—"}, background ${artifact.shap_reference?.background_size ?? "—"})`}>
          {shap.length ? <GroupedBarChart horizontal label="Mean absolute SHAP per feature" x="feature" data={shap} series={[{ key: "mean_abs_shap", label: "Mean |SHAP|" }]} height={300} /> : <p className="text-sm text-slate-500">{artifact.shap_note}</p>}
        </Card>
        {artifact.attribution_shift && (
          <Card title="Attribution shift (reference → current)" className="lg:col-span-2">
            <Table rows={artifact.attribution_shift} columns={[
              { key: "feature", label: "Feature" },
              { key: "reference_mean_abs_shap", label: "Reference", render: (r: Artifact) => fmtNumber(r.reference_mean_abs_shap) },
              { key: "current_mean_abs_shap", label: "Current", render: (r: Artifact) => fmtNumber(r.current_mean_abs_shap) },
              { key: "relative_change", label: "Change", render: (r: Artifact) => fmtPct(r.relative_change) },
            ]} />
          </Card>
        )}
        {artifact.shap_local_examples?.[0] && (
          <Card title="Local explanation (waterfall data, first explained row)" className="lg:col-span-2">
            <p className="mb-2 text-xs text-slate-500">Base value {fmtNumber(artifact.shap_local_examples[0].base_value)}; contributions add up to the model output.</p>
            <GroupedBarChart horizontal label="SHAP contributions for one row" x="feature" data={artifact.shap_local_examples[0].contributions} series={[{ key: "shap", label: "SHAP" }]} height={260} />
          </Card>
        )}
      </div>
    );
  }
  if (exp.type === "training") {
    const metrics = (artifact.metrics?.metrics ?? {}) as Record<string, { value: number | null; reason: string | null }>;
    return (
      <Card title={`Candidate ${exp.summary.version} · not promoted`}>
        <Table rows={Object.entries(metrics).map(([k, v]) => ({ metric: k, value: v.value, reason: v.reason }))} columns={[
          { key: "metric", label: "Held-out metric" },
          { key: "value", label: "Value", render: (r: Artifact) => r.value === null ? `undefined: ${r.reason}` : fmtNumber(r.value) },
        ]} />
        {artifact.comparison && <div className="mt-4"><p className="mb-2 text-sm font-medium">Comparison on {artifact.comparison.evaluated_on}</p><JsonBlock value={artifact.comparison} /></div>}
        <p className="mt-3 text-sm">Promote explicitly from the <Link className="text-indigo-600" to={`../models`} relative="path">model registry</Link> once you are satisfied.</p>
      </Card>
    );
  }
  if (exp.type === "simulation") {
    return (
      <Card title={`Generated dataset version #${exp.summary.generated_dataset_version_id}`}>
        <p className="mb-2 text-sm">Label policy: <Badge tone={artifact.label_policy === "requires_oracle" ? "amber" : "green"}>{artifact.label_policy}</Badge> — {artifact.label_policy_note}</p>
        <p className="mb-3 text-xs text-slate-500">Ground-truth drift start: {String(artifact.ground_truth.drift_start)} · change points: {artifact.ground_truth.change_points.join(", ")} · source checksum {String(artifact.original_dataset.checksum).slice(0, 12)}…</p>
        <Table rows={artifact.before_after} columns={[
          { key: "feature", label: "Feature" },
          { key: "mean_before", label: "Mean before", render: (r: Artifact) => fmtNumber(r.mean_before) },
          { key: "mean_after", label: "Mean after", render: (r: Artifact) => fmtNumber(r.mean_after) },
          { key: "std_before", label: "Std before", render: (r: Artifact) => fmtNumber(r.std_before) },
          { key: "std_after", label: "Std after", render: (r: Artifact) => fmtNumber(r.std_after) },
          { key: "missing", label: "Missing before → after", render: (r: Artifact) => `${fmtPct(r.missing_rate_before)} → ${fmtPct(r.missing_rate_after)}` },
        ]} />
      </Card>
    );
  }
  return <JsonBlock value={artifact} />;
}

export function ExperimentDetail() {
  const pid = useProjectId();
  const { experimentId } = useParams();
  const qc = useQueryClient();
  const toast = useToast();
  const exp = useExperiment(Number(experimentId));
  const done = exp.data?.status === "completed" || (exp.data?.status === "cancelled" && exp.data.summary && Object.keys(exp.data.summary).length > 0);
  const artifact = useQuery({
    queryKey: ["artifact", pid, experimentId], enabled: !!done,
    queryFn: () => api.get<Artifact>(`/projects/${pid}/experiments/${experimentId}/artifact`),
  });
  const status = exp.data?.status;
  useEffect(() => {
    // Experiments create versions, datasets and incidents: refresh lists that depend on them.
    if (status && !["queued", "running"].includes(status)) {
      for (const key of ["model-versions", "dataset-versions", "incidents", "overview", "experiments"]) {
        qc.invalidateQueries({ queryKey: [key, pid] });
      }
    }
  }, [status, qc, pid]);
  const cancel = useMutation({
    mutationFn: () => api.post(`/projects/${pid}/experiments/${experimentId}/cancel`),
    onSuccess: () => { toast("Cancellation requested"); qc.invalidateQueries({ queryKey: ["experiment", pid, Number(experimentId)] }); },
  });
  if (exp.isLoading) return <Spinner />;
  if (exp.error) return <ErrorState message={errorMessage(exp.error)} />;
  const e = exp.data!;
  return (
    <>
      <PageHeader title={`${e.name} (#${e.id})`} description={`${humanize(e.type)} · seed ${e.seed} · created ${fmtDate(e.created_at)}`} actions={
        ["queued", "running"].includes(e.status) && <Button variant="secondary" onClick={() => cancel.mutate()}>Cancel</Button>
      } />
      <Card className="mb-6">
        <div className="flex flex-wrap items-center gap-4 text-sm">
          <StatusBadge status={e.status} />
          <div className="h-2 w-64 overflow-hidden rounded-full bg-slate-200 dark:bg-slate-800" role="progressbar" aria-valuenow={Math.round(e.progress * 100)} aria-valuemin={0} aria-valuemax={100}>
            <div className="h-full bg-indigo-600 transition-all" style={{ width: `${e.progress * 100}%` }} />
          </div>
          <span>{fmtPct(e.progress, 0)}</span>
          {e.duration_ms && <span className="text-slate-500">{(e.duration_ms / 1000).toFixed(1)} s</span>}
        </div>
        {e.error && <div className="mt-3"><ErrorState message={e.error} /></div>}
      </Card>
      {["queued", "running"].includes(e.status) && <Spinner label="Experiment running — this page updates automatically…" />}
      {artifact.data && <div className="space-y-6"><ResultView exp={e} artifact={artifact.data} /></div>}
      <details className="mt-6"><summary className="cursor-pointer text-sm text-slate-500">Configuration</summary><JsonBlock value={e.config} /></details>
    </>
  );
}

interface Cell { severity: number; status: string; reason?: string; metric_mean?: number; absolute_loss?: number; relative_loss?: number }
interface VRow { scenario: string; features: string[]; cells: Cell[] }

export function VulnerabilityExplorer() {
  const pid = useProjectId();
  const [params, setParams] = useSearchParams();
  const [cell, setCell] = useState<{ scenario: string; severity: number } | null>(null);
  const stress = useQuery({
    queryKey: ["experiments", pid, "stress_test", "completed"],
    queryFn: () => api.get<Page<Experiment>>(`/projects/${pid}/experiments?type=stress_test&status=completed&size=50`),
  });
  const expId = params.get("experiment") ?? stress.data?.items[0]?.id?.toString() ?? null;
  const vmap = useQuery({
    queryKey: ["vmap", pid, expId], enabled: expId !== null,
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    queryFn: () => api.get<any>(`/projects/${pid}/experiments/${expId}/vulnerability-map`),
  });
  const trials = useQuery({
    queryKey: ["cell", pid, expId, cell?.scenario, cell?.severity], enabled: cell !== null,
    queryFn: () => api.get<Artifact[]>(`/projects/${pid}/experiments/${expId}/cells?scenario=${encodeURIComponent(cell!.scenario)}&severity=${cell!.severity}`),
  });
  const v = vmap.data;
  const maxLoss = v ? Math.max(0, ...v.rows.flatMap((r: VRow) => r.cells.map((c) => c.absolute_loss ?? 0))) : 0;

  return (
    <>
      <PageHeader title="Vulnerability explorer" description="Heatmaps built only from measured stress-test trials. Unmeasured cells are marked, never estimated. Click a cell to inspect its trials." actions={
        <Select aria-label="Stress-test experiment" value={expId ?? ""} onChange={(e) => setParams({ experiment: e.target.value })}
          options={(stress.data?.items ?? []).map((e) => ({ value: e.id, label: `#${e.id} ${e.name}` }))} />
      } />
      {stress.data && !stress.data.items.length && <EmptyState title="No completed stress tests" hint="Run a stress test in the Stress testing lab first." />}
      {vmap.isLoading && <Spinner />}
      {v && (
        <div className="space-y-6">
          <Card title={`Absolute ${v.metric} loss vs baseline ${fmtNumber(v.baseline)} (requirement ${v.threshold})`}>
            <div className="overflow-x-auto">
              <table className="text-sm">
                <thead><tr><th className="px-2 py-1 text-left">Scenario</th>{v.severities.map((s: number) => <th key={s} className="px-2 py-1">{s}</th>)}</tr></thead>
                <tbody>
                  {v.rows.map((r: VRow) => (
                    <tr key={r.scenario}>
                      <th scope="row" className="whitespace-nowrap px-2 py-1 text-left font-medium">{r.scenario}</th>
                      {r.cells.map((c) => (
                        <td key={c.severity} className="p-0.5">
                          <button onClick={() => setCell({ scenario: r.scenario, severity: c.severity })}
                            title={c.status === "missing" ? `missing: ${c.reason}` : `mean ${fmtNumber(c.metric_mean)}, loss ${fmtNumber(c.absolute_loss)}`}
                            className="h-12 w-20 rounded text-xs font-medium"
                            style={{ background: c.status === "missing" ? "repeating-linear-gradient(45deg,#94a3b833,#94a3b833 4px,transparent 4px,transparent 8px)" : lossColor(c.absolute_loss, maxLoss) }}>
                            {c.status === "missing" ? "n/a" : fmtNumber(c.metric_mean, 3)}
                          </button>
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="mt-2 text-xs text-slate-500">{v.note}</p>
          </Card>
          <div className="grid gap-6 lg:grid-cols-2">
            <Card title="Scenario ranking (area under loss curve)">
              <Table rows={v.scenario_ranking} columns={[
                { key: "scenario", label: "Scenario" },
                { key: "loss_auc", label: "Loss AUC", render: (r: Artifact) => fmtNumber(r.loss_auc) },
                { key: "worst_severity", label: "Worst severity" },
                { key: "missing_cells", label: "Missing cells" },
              ]} />
            </Card>
            <Card title="Feature sensitivity">
              <Table rows={v.feature_ranking} empty="No measured feature sensitivity" columns={[
                { key: "feature", label: "Feature" },
                { key: "max_loss_auc", label: "Max loss AUC", render: (r: Artifact) => fmtNumber(r.max_loss_auc) },
                { key: "scenarios", label: "Scenarios" },
              ]} />
              {v.worst_case && <p className="mt-3 text-sm">Worst tested case: <b>{v.worst_case.scenario}</b> at severity {v.worst_case.severity} ({v.metric} {fmtNumber(v.worst_case.metric_mean)}).</p>}
            </Card>
          </div>
          {cell && (
            <Card title={`Trials · ${cell.scenario} @ ${cell.severity}`}>
              {trials.isLoading ? <Spinner /> : <Table rows={trials.data ?? []} columns={[
                { key: "trial", label: "Trial" }, { key: "seed", label: "Seed" },
                { key: "value", label: v.metric, render: (t: Artifact) => fmtNumber(t.value) },
                { key: "labels_source", label: "Labels" },
                { key: "prediction_shift", label: "Prediction shift", render: (t: Artifact) => fmtNumber(t.prediction_shift) },
                { key: "error", label: "Error", render: (t: Artifact) => t.error ?? "—" },
              ]} />}
            </Card>
          )}
        </div>
      )}
    </>
  );
}
