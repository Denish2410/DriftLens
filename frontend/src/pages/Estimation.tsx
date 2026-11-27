import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Link } from "react-router-dom";
import { api, errorMessage } from "../api/client";
import { CalibrationSummary, EstimateCard, EstimateTrend, KindBadge } from "../components/estimation";
import { Button, Card, EmptyState, ErrorState, Field, Input, PageHeader, Select, Spinner, Table, useToast } from "../components/ui";
import { useDatasetVersions, useModelVersions, useProjectId } from "../hooks/useProjectData";
import type { CalibrationProfile, Page, PerformanceEstimate } from "../types/api";
import { fmtDate, fmtPct } from "../utils/format";

export function EstimatedPerformancePage() {
  const pid = useProjectId();
  const qc = useQueryClient();
  const toast = useToast();
  const models = useModelVersions();
  const versions = useDatasetVersions();
  const [mv, setMv] = useState("");
  const [selected, setSelected] = useState<number | null>(null);
  const [pf, setPf] = useState({ dv: "", method: "auto", threshold: 0.5, seed: 0 });
  const [ef, setEf] = useState({ source: "dataset_version", dv: "", start: "", end: "", threshold: "", nonReportable: false });
  const binary = (models.data ?? []).filter((m) => m.task === "binary_classification");
  const profiles = useQuery({
    queryKey: ["profiles", pid, mv], enabled: !!mv,
    queryFn: () => api.get<Page<CalibrationProfile>>(`/projects/${pid}/calibration-profiles?model_version_id=${mv}&size=20`),
  });
  const estimates = useQuery({
    queryKey: ["estimates", pid, mv], enabled: !!mv,
    queryFn: () => api.get<Page<PerformanceEstimate>>(`/projects/${pid}/performance-estimates?model_version_id=${mv}&size=100`),
  });
  const latestProfile = profiles.data?.items[0];
  const current = estimates.data?.items.find((e) => e.id === selected) ?? estimates.data?.items[0];
  const dsOpts = (versions.data ?? []).map((v) => ({ value: v.id, label: v.label }));

  const createProfile = useMutation({
    mutationFn: () => api.post<CalibrationProfile>(`/projects/${pid}/calibration-profiles`, {
      model_version_id: Number(mv), dataset_version_id: Number(pf.dv), method: pf.method, threshold: pf.threshold, seed: pf.seed,
    }),
    onSuccess: (p) => { toast(p.status === "ok" ? "Calibration profile fitted" : "Profile stored as unavailable"); qc.invalidateQueries({ queryKey: ["profiles", pid, mv] }); },
    onError: (e) => toast(errorMessage(e), "error"),
  });
  const createEstimate = useMutation({
    mutationFn: () => api.post<PerformanceEstimate>(`/projects/${pid}/performance-estimates`, {
      model_version_id: Number(mv), source: ef.source,
      dataset_version_id: ef.source === "dataset_version" ? Number(ef.dv) : null,
      window_start: ef.source === "ingested" && ef.start ? new Date(ef.start).toISOString() : null,
      window_end: ef.source === "ingested" && ef.end ? new Date(ef.end).toISOString() : null,
      threshold: ef.threshold === "" ? null : Number(ef.threshold), non_reportable: ef.nonReportable,
    }),
    onSuccess: (e) => { setSelected(e.id); qc.invalidateQueries({ queryKey: ["estimates", pid, mv] }); },
    onError: (e) => toast(errorMessage(e), "error"),
  });

  return (
    <>
      <PageHeader title="Estimated performance" description="Label-free accuracy estimates for calibrated binary classifiers. Estimates are always labelled ESTIMATED, carry their uncertainty and assumptions, and never replace measured metrics." actions={
        <Link to={`/p/${pid}/performance`} className="text-sm text-indigo-600">Measured performance →</Link>
      } />
      <Card className="mb-6">
        <div className="flex flex-col gap-3 sm:flex-row sm:items-end">
          <div className="sm:w-96"><Field label="Model version (binary classifiers)"><Select value={mv} onChange={(e) => { setMv(e.target.value); setSelected(null); }} placeholder={binary.length ? "Select…" : "No binary classifier versions"} options={binary.map((m) => ({ value: m.id, label: m.label }))} /></Field></div>
          <p className="text-xs text-slate-500">Confidence equals accuracy only when probabilities are calibrated, and calibration can break under prevalence shift or concept drift. Treat estimates as a monitoring signal until labels arrive.</p>
        </div>
      </Card>
      {!mv ? <EmptyState title="Choose a model version" hint="Regression and multiclass models are not supported by this estimator." /> : (
        <div className="grid gap-6 xl:grid-cols-3">
          <div className="min-w-0 space-y-6">
            <Card title="1 · Calibration evidence">
              {profiles.isLoading ? <Spinner /> : latestProfile ? <CalibrationSummary profile={latestProfile} /> : <p className="mb-3 text-sm text-slate-500">No calibration profile yet: estimates are unavailable until one is fitted.</p>}
              <form className="mt-4 space-y-3 border-t border-slate-200 pt-4 dark:border-slate-800" onSubmit={(e) => { e.preventDefault(); createProfile.mutate(); }}>
                <Field label="Labelled reference dataset" hint="If this is the training dataset, only its held-out split is used."><Select required value={pf.dv} onChange={(e) => setPf({ ...pf, dv: e.target.value })} placeholder="Select…" options={dsOpts} /></Field>
                <div className="grid grid-cols-3 gap-2">
                  <Field label="Method"><Select value={pf.method} onChange={(e) => setPf({ ...pf, method: e.target.value })} options={["auto", "platt", "isotonic", "none"].map((m) => ({ value: m, label: m }))} /></Field>
                  <Field label="Threshold"><Input type="number" step="0.01" min={0.01} max={0.99} value={pf.threshold} onChange={(e) => setPf({ ...pf, threshold: Number(e.target.value) })} /></Field>
                  <Field label="Seed"><Input type="number" min={0} value={pf.seed} onChange={(e) => setPf({ ...pf, seed: Number(e.target.value) })} /></Field>
                </div>
                <Button type="submit" variant="secondary" loading={createProfile.isPending} disabled={!pf.dv}>Fit calibration profile</Button>
              </form>
            </Card>
            <Card title="2 · Estimate">
              <form className="space-y-3" onSubmit={(e) => { e.preventDefault(); createEstimate.mutate(); }}>
                <Field label="Predictions from"><Select value={ef.source} onChange={(e) => setEf({ ...ef, source: e.target.value })} options={[{ value: "dataset_version", label: "A dataset version" }, { value: "ingested", label: "Ingested predictions (SDK)" }]} /></Field>
                {ef.source === "dataset_version" ? (
                  <Field label="Dataset"><Select required value={ef.dv} onChange={(e) => setEf({ ...ef, dv: e.target.value })} placeholder="Select…" options={dsOpts} /></Field>
                ) : (
                  <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                    <Field label="Window start"><Input type="datetime-local" value={ef.start} onChange={(e) => setEf({ ...ef, start: e.target.value })} /></Field>
                    <Field label="Window end"><Input type="datetime-local" value={ef.end} onChange={(e) => setEf({ ...ef, end: e.target.value })} /></Field>
                  </div>
                )}
                <Field label="Threshold (blank = validated threshold)"><Input type="number" step="0.01" min={0.01} max={0.99} value={ef.threshold} onChange={(e) => setEf({ ...ef, threshold: e.target.value })} /></Field>
                <label className="flex items-center gap-2 text-sm"><input type="checkbox" checked={ef.nonReportable} onChange={(e) => setEf({ ...ef, nonReportable: e.target.checked })} /> Mark as test output (not reportable)</label>
                {createEstimate.error && <ErrorState message={errorMessage(createEstimate.error)} />}
                <Button type="submit" loading={createEstimate.isPending} disabled={ef.source === "dataset_version" && !ef.dv}>Estimate accuracy</Button>
              </form>
            </Card>
          </div>
          <div className="min-w-0 space-y-6 xl:col-span-2">
            {estimates.isLoading && <Spinner />}
            {estimates.error && <ErrorState message={errorMessage(estimates.error)} onRetry={() => estimates.refetch()} />}
            {current ? <EstimateCard estimate={current} /> : estimates.data && <EmptyState title="No estimates yet" hint="Fit a calibration profile, then estimate on a dataset or a window of ingested predictions." />}
            {estimates.data && estimates.data.items.length > 0 && (
              <>
                <Card title="Estimated vs measured over time"><EstimateTrend estimates={estimates.data.items} /></Card>
                <Card title="History">
                  <Table rows={estimates.data.items} columns={[
                    { key: "id", label: "#", render: (e: PerformanceEstimate) => <button className="text-indigo-600" onClick={() => setSelected(e.id)}>#{e.id}</button> },
                    { key: "kind", label: "Kind", render: (e: PerformanceEstimate) => <KindBadge kind={e.kind} /> },
                    { key: "value", label: "Estimate", render: (e: PerformanceEstimate) => e.kind === "estimated" ? `${fmtPct(e.value)} (${fmtPct(e.interval_low)}–${fmtPct(e.interval_high)})` : "—" },
                    { key: "measured", label: "Measured", render: (e: PerformanceEstimate) => e.measured_value === null ? "—" : `${fmtPct(e.measured_value)} (n=${e.measured_rows})` },
                    { key: "n", label: "Rows", render: (e: PerformanceEstimate) => e.sample_size },
                    { key: "reportable", label: "Reportable", render: (e: PerformanceEstimate) => e.reportable ? "yes" : "no" },
                    { key: "created_at", label: "When", render: (e: PerformanceEstimate) => fmtDate(e.created_at) },
                  ]} />
                </Card>
              </>
            )}
          </div>
        </div>
      )}
    </>
  );
}
