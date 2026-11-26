// Launch forms for long-running experiments. Each submission creates a
// persistent experiment and opens its live detail page.

import { useMutation, useQuery } from "@tanstack/react-query";
import { useState, type ReactNode } from "react";
import { useNavigate } from "react-router-dom";
import { api, errorMessage } from "../api/client";
import { Badge, Button, Card, ErrorState, Field, FieldGroup, Input, PageHeader, Select } from "../components/ui";
import { useDatasetVersions, useDetectors, useModelVersions, usePerturbations, useProjectId } from "../hooks/useProjectData";
import type { Experiment, Model, Page } from "../types/api";
import { humanize, parseNumberList } from "../utils/format";

function useLaunch(path: string) {
  const pid = useProjectId();
  const navigate = useNavigate();
  return useMutation({
    mutationFn: (body: unknown) => api.post<Experiment>(`/projects/${pid}/${path}`, body),
    onSuccess: (e) => navigate(`/p/${pid}/experiments/${e.id}`),
  });
}

function LaunchCard({ title, error, children, onSubmit, pending, disabled, label }: {
  title: string; error: unknown; children: ReactNode; onSubmit: () => void; pending: boolean; disabled?: boolean; label: string;
}) {
  const [localError, setLocalError] = useState<string | null>(null);
  return (
    <Card title={title}>
      <form className="space-y-4" onSubmit={(e) => {
        e.preventDefault();
        setLocalError(null);
        try { onSubmit(); } catch (err) { setLocalError(errorMessage(err)); }
      }}>
        {(error || localError) ? <ErrorState message={localError ?? errorMessage(error)} /> : null}
        {children}
        <Button type="submit" loading={pending} disabled={disabled}>{label}</Button>
      </form>
    </Card>
  );
}

function FeaturePicker({ columns, value, onChange }: { columns: string[]; value: string[]; onChange: (v: string[]) => void }) {
  if (!columns.length) return <p className="text-xs text-slate-500">Select a dataset/model first.</p>;
  return (
    <div className="flex flex-wrap gap-2">
      {columns.map((c) => (
        <label key={c} className="flex items-center gap-1 rounded-md border border-slate-200 px-2 py-1 text-xs dark:border-slate-700">
          <input type="checkbox" checked={value.includes(c)} onChange={() => onChange(value.includes(c) ? value.filter((x) => x !== c) : [...value, c])} /> {c}
        </label>
      ))}
    </div>
  );
}

export function SimulationLab() {
  const versions = useDatasetVersions();
  const perts = usePerturbations();
  const launch = useLaunch("simulations");
  const [f, setF] = useState({ dv: "", perturbation: "mean_shift", severity: 0.5, seed: 0, pattern: "sudden", start: 0, duration: 0, period: 0, name: "scenario" });
  const [features, setFeatures] = useState<string[]>([]);
  const dv = versions.data?.find((v) => String(v.id) === f.dv);
  const spec = perts.data?.find((p) => p.name === f.perturbation);
  return (
    <>
      <PageHeader title="Drift simulation lab" description="Generate reproducible drifted datasets. The source is never modified; the generated version records seed, ground-truth drift location and label-validity policy." />
      <div className="grid gap-6 lg:grid-cols-2">
        <LaunchCard title="Scenario" label="Generate dataset" error={launch.error} pending={launch.isPending} disabled={!f.dv}
          onSubmit={() => launch.mutate({ dataset_version_id: Number(f.dv), perturbation: f.perturbation, features, severity: f.severity, seed: f.seed, pattern: f.pattern, start: f.start, duration: f.duration, period: f.period, name: f.name })}>
          <Field label="Source dataset"><Select required value={f.dv} onChange={(e) => { setF({ ...f, dv: e.target.value }); setFeatures([]); }} placeholder="Select…" options={(versions.data ?? []).map((v) => ({ value: v.id, label: v.label }))} /></Field>
          <Field label="Perturbation"><Select value={f.perturbation} onChange={(e) => setF({ ...f, perturbation: e.target.value })} options={(perts.data ?? []).map((p) => ({ value: p.name, label: humanize(p.name) }))} /></Field>
          {spec && <p className="text-xs text-slate-500">{spec.description} Label policy: <Badge tone={spec.label_policy === "requires_oracle" ? "amber" : "green"}>{spec.label_policy}</Badge></p>}
          <FieldGroup label="Features"><FeaturePicker columns={dv?.columns ?? []} value={features} onChange={setFeatures} /></FieldGroup>
          <div className="grid grid-cols-2 gap-3">
            <Field label={`Severity: ${f.severity}`}><input type="range" min={0} max={1} step={0.05} value={f.severity} onChange={(e) => setF({ ...f, severity: Number(e.target.value) })} className="w-full" /></Field>
            <Field label="Seed"><Input type="number" min={0} value={f.seed} onChange={(e) => setF({ ...f, seed: Number(e.target.value) })} /></Field>
            <Field label="Pattern"><Select value={f.pattern} onChange={(e) => setF({ ...f, pattern: e.target.value })} options={["sudden", "gradual", "incremental", "recurring"].map((p) => ({ value: p, label: p }))} /></Field>
            <Field label="Start row"><Input type="number" min={0} value={f.start} onChange={(e) => setF({ ...f, start: Number(e.target.value) })} /></Field>
            <Field label="Duration (rows)"><Input type="number" min={0} value={f.duration} onChange={(e) => setF({ ...f, duration: Number(e.target.value) })} /></Field>
            <Field label="Period (recurring)"><Input type="number" min={0} value={f.period} onChange={(e) => setF({ ...f, period: Number(e.target.value) })} /></Field>
          </div>
          <Field label="Name"><Input required value={f.name} onChange={(e) => setF({ ...f, name: e.target.value })} /></Field>
        </LaunchCard>
        <Card title="Label validity">
          <ul className="space-y-2 text-sm">
            <li><Badge tone="green">preserved</Badge> measurement corruption (noise, missing values, unit errors): the entity is unchanged, so labels are kept.</li>
            <li><Badge tone="green">resampled</Badge> rows are re-weighted, never altered: labels stay real.</li>
            <li><Badge tone="amber">requires_oracle</Badge> inputs describe a different population: old labels are invalid. Stress tests relabel with a ground-truth oracle (available for demo datasets) or report performance as unavailable.</li>
          </ul>
          <p className="mt-3 text-xs text-slate-500">Changing inputs is covariate drift. Genuine concept drift (P(y|x) changes) is generated by the concept-drift streams used in the Detector Arena and fraud demo.</p>
        </Card>
      </div>
    </>
  );
}

interface ScenarioRow { perturbation: string; features: string[] }

export function StressLab() {
  const models = useModelVersions();
  const versions = useDatasetVersions();
  const perts = usePerturbations();
  const launch = useLaunch("stress-tests");
  const [f, setF] = useState({ mv: "", dv: "", metric: "roc_auc", min: 0.75, trials: 3, seed: 0, severities: "0, 0.25, 0.5, 0.75, 1", name: "" });
  const [scenarios, setScenarios] = useState<ScenarioRow[]>([{ perturbation: "gaussian_noise", features: [] }]);
  const mv = models.data?.find((m) => String(m.id) === f.mv);
  const internal = (models.data ?? []).filter((m) => m.source === "internal");
  return (
    <>
      <PageHeader title="Stress testing lab" description="Sweep controlled perturbations across severities with repeated trials and real model inference. Results feed robustness curves, failure boundaries and vulnerability maps." />
      <LaunchCard title="Experiment configuration" label="Run stress test" error={launch.error} pending={launch.isPending} disabled={!f.mv || !f.dv}
        onSubmit={() => launch.mutate({
          model_version_id: Number(f.mv), dataset_version_id: Number(f.dv), scenarios,
          severities: parseNumberList(f.severities), metric: f.metric, min_acceptable: f.min, trials: f.trials, seed: f.seed, name: f.name,
        })}>
        <div className="grid gap-4 md:grid-cols-2">
          <Field label="Model version" hint="Only DriftLens-trained (internal) versions can be executed"><Select required value={f.mv} onChange={(e) => setF({ ...f, mv: e.target.value })} placeholder={internal.length ? "Select…" : "Train a model in the Retraining studio first"} options={internal.map((m) => ({ value: m.id, label: m.label }))} /></Field>
          <Field label="Evaluation dataset" hint="Must contain the model's target column"><Select required value={f.dv} onChange={(e) => setF({ ...f, dv: e.target.value })} placeholder="Select…" options={(versions.data ?? []).map((v) => ({ value: v.id, label: v.label }))} /></Field>
          <Field label="Metric"><Select value={f.metric} onChange={(e) => setF({ ...f, metric: e.target.value })} options={["roc_auc", "f1", "accuracy", "pr_auc", "log_loss", "brier", "rmse", "mae", "r2"].map((m) => ({ value: m, label: m }))} /></Field>
          <Field label="Minimum acceptable value" hint="For error metrics (rmse, mae, log_loss) this is the maximum"><Input type="number" step="any" value={f.min} onChange={(e) => setF({ ...f, min: Number(e.target.value) })} /></Field>
          <Field label="Severities" hint="Comma-separated values in [0, 1]"><Input value={f.severities} onChange={(e) => setF({ ...f, severities: e.target.value })} /></Field>
          <div className="grid grid-cols-2 gap-3">
            <Field label="Trials"><Input type="number" min={1} max={20} value={f.trials} onChange={(e) => setF({ ...f, trials: Number(e.target.value) })} /></Field>
            <Field label="Seed"><Input type="number" min={0} value={f.seed} onChange={(e) => setF({ ...f, seed: Number(e.target.value) })} /></Field>
          </div>
        </div>
        <div className="space-y-3">
          <p className="text-sm font-medium">Scenarios</p>
          {scenarios.map((s, i) => (
            <div key={i} className="rounded-lg border border-slate-200 p-3 dark:border-slate-800">
              <div className="mb-2 flex gap-2">
                <Select aria-label="Perturbation" value={s.perturbation} onChange={(e) => setScenarios(scenarios.map((x, j) => j === i ? { ...x, perturbation: e.target.value } : x))}
                  options={(perts.data ?? []).filter((p) => p.applies_to !== "target").map((p) => ({ value: p.name, label: humanize(p.name) }))} />
                <Button type="button" variant="ghost" onClick={() => setScenarios(scenarios.filter((_, j) => j !== i))} disabled={scenarios.length === 1}>Remove</Button>
              </div>
              <FeaturePicker columns={mv?.features ?? []} value={s.features} onChange={(v) => setScenarios(scenarios.map((x, j) => j === i ? { ...x, features: v } : x))} />
            </div>
          ))}
          <Button type="button" variant="secondary" onClick={() => setScenarios([...scenarios, { perturbation: "missing_injection", features: [] }])}>Add scenario</Button>
        </div>
        <Field label="Name"><Input value={f.name} onChange={(e) => setF({ ...f, name: e.target.value })} /></Field>
      </LaunchCard>
    </>
  );
}

export function ExplainabilityLab() {
  const models = useModelVersions();
  const versions = useDatasetVersions();
  const launch = useLaunch("explainability");
  const [f, setF] = useState({ mv: "", dv: "", cur: "", rows: 200, seed: 0 });
  const opts = (versions.data ?? []).map((v) => ({ value: v.id, label: v.label }));
  return (
    <>
      <PageHeader title="Explainability studio" description="Permutation importance and SHAP attributions on deterministic samples (sample sizes are reported). Comparing a current dataset shows how attributions shift." />
      <div className="max-w-2xl">
        <LaunchCard title="Explain a model" label="Compute explanations" error={launch.error} pending={launch.isPending} disabled={!f.mv || !f.dv}
          onSubmit={() => launch.mutate({ model_version_id: Number(f.mv), dataset_version_id: Number(f.dv), current_dataset_version_id: f.cur ? Number(f.cur) : null, max_rows: f.rows, seed: f.seed })}>
          <Field label="Model version (internal)"><Select required value={f.mv} onChange={(e) => setF({ ...f, mv: e.target.value })} placeholder="Select…" options={(models.data ?? []).filter((m) => m.source === "internal").map((m) => ({ value: m.id, label: m.label }))} /></Field>
          <Field label="Reference dataset"><Select required value={f.dv} onChange={(e) => setF({ ...f, dv: e.target.value })} placeholder="Select…" options={opts} /></Field>
          <Field label="Current dataset (optional)"><Select value={f.cur} onChange={(e) => setF({ ...f, cur: e.target.value })} placeholder="None" options={opts} /></Field>
          <div className="grid grid-cols-2 gap-3">
            <Field label="Rows to explain"><Input type="number" min={10} max={1000} value={f.rows} onChange={(e) => setF({ ...f, rows: Number(e.target.value) })} /></Field>
            <Field label="Seed"><Input type="number" min={0} value={f.seed} onChange={(e) => setF({ ...f, seed: Number(e.target.value) })} /></Field>
          </div>
        </LaunchCard>
      </div>
    </>
  );
}

export function ForecastingLab() {
  const launch = useLaunch("forecasts");
  const [mode, setMode] = useState<"history" | "values">("history");
  const [f, setF] = useState({ feature: "", detector: "psi", values: "", horizon: 7, threshold: "0.2" });
  return (
    <>
      <PageHeader title="Drift forecasting" description="Forecasts a historical drift metric with backtested methods compared against a naive baseline. Forecasting a drift metric is not forecasting model failure." />
      <div className="max-w-2xl">
        <LaunchCard title="Forecast" label="Run forecast" error={launch.error} pending={launch.isPending}
          onSubmit={() => launch.mutate({
            feature: mode === "history" ? f.feature : null, detector: f.detector,
            values: mode === "values" ? parseNumberList(f.values) : null,
            horizon: f.horizon, threshold: f.threshold === "" ? null : Number(f.threshold),
          })}>
          <Field label="History source"><Select value={mode} onChange={(e) => setMode(e.target.value as "history" | "values")} options={[{ value: "history", label: "Stored drift analyses for a feature" }, { value: "values", label: "Paste values" }]} /></Field>
          {mode === "history" ? (
            <div className="grid grid-cols-2 gap-3">
              <Field label="Feature"><Input required value={f.feature} onChange={(e) => setF({ ...f, feature: e.target.value })} /></Field>
              <Field label="Detector"><Input value={f.detector} onChange={(e) => setF({ ...f, detector: e.target.value })} /></Field>
            </div>
          ) : (
            <Field label="Values" hint="At least 12 observations, oldest first"><Input required value={f.values} onChange={(e) => setF({ ...f, values: e.target.value })} /></Field>
          )}
          <div className="grid grid-cols-2 gap-3">
            <Field label="Horizon (steps)"><Input type="number" min={1} max={60} value={f.horizon} onChange={(e) => setF({ ...f, horizon: Number(e.target.value) })} /></Field>
            <Field label="Alert threshold"><Input type="number" step="any" value={f.threshold} onChange={(e) => setF({ ...f, threshold: e.target.value })} /></Field>
          </div>
        </LaunchCard>
      </div>
    </>
  );
}

export function DetectorArena() {
  const detectors = useDetectors();
  const launch = useLaunch("benchmarks");
  const [selected, setSelected] = useState<string[]>(["ks_test", "psi", "wasserstein", "jensen_shannon", "adwin", "page_hinkley"]);
  const [f, setF] = useState({ seeds: "1, 2, 3, 4, 5", tuning: "101, 102, 103", window: 200, calibrate: false, severity: 0.5 });
  const all = [...(detectors.data ?? []).filter((d) => d.data_kind === "numerical").map((d) => d.name), "adwin", "page_hinkley", "ddm"];
  return (
    <>
      <PageHeader title="Detector Arena" description="Compare detectors on synthetic streams with known drift locations under identical conditions. Tuning seeds are kept disjoint from evaluation seeds; rankings are per scenario." />
      <div className="max-w-3xl">
        <LaunchCard title="Benchmark" label="Run benchmark" error={launch.error} pending={launch.isPending} disabled={!selected.length}
          onSubmit={() => launch.mutate({
            detectors: selected,
            scenarios: [
              { name: `sudden_${f.severity}sd`, pattern: "sudden", severity: f.severity, length: 3000, drift_start: 1500 },
              { name: `gradual_${f.severity}sd`, pattern: "gradual", severity: f.severity, length: 3000, drift_start: 1500, duration: 600 },
              { name: "no_drift", pattern: "none", length: 3000 },
            ],
            eval_seeds: parseNumberList(f.seeds), tuning_seeds: f.calibrate ? parseNumberList(f.tuning) : [],
            window: f.window, calibrate: f.calibrate,
          })}>
          <FieldGroup label="Detectors"><FeaturePicker columns={all} value={selected} onChange={setSelected} /></FieldGroup>
          <div className="grid grid-cols-2 gap-3">
            <Field label="Mean shift (std units)"><Input type="number" step="0.1" min={0.1} value={f.severity} onChange={(e) => setF({ ...f, severity: Number(e.target.value) })} /></Field>
            <Field label="Window size"><Input type="number" min={20} value={f.window} onChange={(e) => setF({ ...f, window: Number(e.target.value) })} /></Field>
            <Field label="Evaluation seeds"><Input value={f.seeds} onChange={(e) => setF({ ...f, seeds: e.target.value })} /></Field>
            <Field label="Tuning seeds"><Input value={f.tuning} disabled={!f.calibrate} onChange={(e) => setF({ ...f, tuning: e.target.value })} /></Field>
          </div>
          <label className="flex items-center gap-2 text-sm"><input type="checkbox" checked={f.calibrate} onChange={(e) => setF({ ...f, calibrate: e.target.checked })} /> Calibrate score thresholds to a 5% false-alarm rate on tuning seeds</label>
        </LaunchCard>
      </div>
    </>
  );
}

export function RetrainingStudio() {
  const pid = useProjectId();
  const versions = useDatasetVersions();
  const modelVersions = useModelVersions();
  const models = useQuery({ queryKey: ["models", pid, false], queryFn: () => api.get<Page<Model>>(`/projects/${pid}/models?size=100`) });
  const launch = useLaunch("retraining");
  const [f, setF] = useState({ model: "", dv: "", algorithm: "random_forest", target: "", version: "v1", seed: 0, compare: "", timestamp: "" });
  const [features, setFeatures] = useState<string[]>([]);
  const [categorical, setCategorical] = useState<string[]>([]);
  const dv = versions.data?.find((v) => String(v.id) === f.dv);
  const model = models.data?.items.find((m) => String(m.id) === f.model);
  const algos = model?.task === "regression" ? ["ridge", "random_forest", "gradient_boosting", "xgboost"] : ["logistic_regression", "random_forest", "gradient_boosting", "xgboost"];
  return (
    <>
      <PageHeader title="Retraining studio" description="Train candidate versions with leakage-safe preprocessing (fit on the training split only) and tracked seeds. Candidates are never promoted automatically." />
      <LaunchCard title="Train a candidate" label="Train candidate" error={launch.error} pending={launch.isPending} disabled={!f.model || !f.dv || !features.length || !f.target}
        onSubmit={() => launch.mutate({
          model_id: Number(f.model), dataset_version_id: Number(f.dv), algorithm: f.algorithm, features,
          categorical_features: categorical.filter((c) => features.includes(c)), target_column: f.target,
          version: f.version, seed: f.seed, compare_with_version_id: f.compare ? Number(f.compare) : null,
          timestamp_column: f.timestamp || null,
        })}>
        <div className="grid gap-4 md:grid-cols-2">
          <Field label="Model"><Select required value={f.model} onChange={(e) => setF({ ...f, model: e.target.value, compare: "" })} placeholder="Select…" options={(models.data?.items ?? []).map((m) => ({ value: m.id, label: `${m.name} (${humanize(m.task)})` }))} /></Field>
          <Field label="Training dataset"><Select required value={f.dv} onChange={(e) => { const v = versions.data?.find((x) => String(x.id) === e.target.value); setF({ ...f, dv: e.target.value, target: v?.target_column ?? "" }); setFeatures([]); setCategorical([]); }} placeholder="Select…" options={(versions.data ?? []).map((v) => ({ value: v.id, label: v.label }))} /></Field>
          <Field label="Algorithm"><Select value={f.algorithm} onChange={(e) => setF({ ...f, algorithm: e.target.value })} options={algos.map((a) => ({ value: a, label: humanize(a) }))} /></Field>
          <Field label="Target column"><Select required value={f.target} onChange={(e) => setF({ ...f, target: e.target.value })} placeholder="Select…" options={(dv?.columns ?? []).map((c) => ({ value: c, label: c }))} /></Field>
          <Field label="Version label"><Input required value={f.version} onChange={(e) => setF({ ...f, version: e.target.value })} /></Field>
          <Field label="Seed"><Input type="number" min={0} value={f.seed} onChange={(e) => setF({ ...f, seed: Number(e.target.value) })} /></Field>
          <Field label="Timestamp column (time-aware split)"><Select value={f.timestamp} onChange={(e) => setF({ ...f, timestamp: e.target.value })} placeholder="None (stratified split)" options={(dv?.columns ?? []).map((c) => ({ value: c, label: c }))} /></Field>
          <Field label="Compare with version"><Select value={f.compare} onChange={(e) => setF({ ...f, compare: e.target.value })} placeholder="None" options={(modelVersions.data ?? []).filter((m) => String(m.model_id) === f.model).map((m) => ({ value: m.id, label: m.label }))} /></Field>
        </div>
        <FieldGroup label="Features"><FeaturePicker columns={(dv?.columns ?? []).filter((c) => c !== f.target)} value={features} onChange={setFeatures} /></FieldGroup>
        <FieldGroup label="Categorical features"><FeaturePicker columns={features} value={categorical} onChange={setCategorical} /></FieldGroup>
      </LaunchCard>
    </>
  );
}
