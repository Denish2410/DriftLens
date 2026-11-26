import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState, type FormEvent } from "react";
import { Link, useParams } from "react-router-dom";
import { api, errorMessage } from "../api/client";
import { Badge, Button, Card, EmptyState, ErrorState, Field, Input, PageHeader, Select, Spinner, Table, useToast } from "../components/ui";
import { useProjectId } from "../hooks/useProjectData";
import type { Model, ModelVersion, Page, Task } from "../types/api";
import { fmtDate, fmtNumber, humanize } from "../utils/format";

const TASKS: Task[] = ["binary_classification", "multiclass_classification", "regression"];

export function ModelRegistry() {
  const pid = useProjectId();
  const qc = useQueryClient();
  const toast = useToast();
  const [showArchived, setShowArchived] = useState(false);
  const [form, setForm] = useState({ name: "", task: "binary_classification" as Task, description: "" });
  const models = useQuery({
    queryKey: ["models", pid, showArchived],
    queryFn: () => api.get<Page<Model>>(`/projects/${pid}/models?size=100&include_archived=${showArchived}`),
  });
  const create = useMutation({
    mutationFn: () => api.post<Model>(`/projects/${pid}/models`, form),
    onSuccess: () => {
      toast("Model registered");
      setForm({ ...form, name: "", description: "" });
      qc.invalidateQueries({ queryKey: ["models", pid] });
    },
    onError: (e) => toast(errorMessage(e), "error"),
  });
  const submit = (e: FormEvent) => {
    e.preventDefault();
    create.mutate();
  };

  return (
    <>
      <PageHeader title="Model registry" description="Register models, track versions and lineage. Executable versions are trained inside DriftLens; external models are monitored metadata-only." />
      <div className="grid gap-6 lg:grid-cols-3">
        <Card title="Register a model">
          <form className="space-y-3" onSubmit={submit}>
            <Field label="Name"><Input required value={form.name} onChange={(e) => setForm({ ...form, name: e.target.value })} /></Field>
            <Field label="Task"><Select value={form.task} onChange={(e) => setForm({ ...form, task: e.target.value as Task })} options={TASKS.map((t) => ({ value: t, label: humanize(t) }))} /></Field>
            <Field label="Description"><Input value={form.description} onChange={(e) => setForm({ ...form, description: e.target.value })} /></Field>
            <Button type="submit" loading={create.isPending}>Register</Button>
          </form>
        </Card>
        <Card title="Models" className="lg:col-span-2" actions={
          <label className="flex items-center gap-2 text-sm"><input type="checkbox" checked={showArchived} onChange={(e) => setShowArchived(e.target.checked)} /> Show archived</label>
        }>
          {models.isLoading && <Spinner />}
          {models.error && <ErrorState message={errorMessage(models.error)} />}
          {models.data && (models.data.items.length ? (
            <Table rows={models.data.items} columns={[
              { key: "name", label: "Name", render: (m: Model) => <Link className="font-medium text-indigo-600" to={`/p/${pid}/models/${m.id}`}>{m.name}</Link> },
              { key: "task", label: "Task", render: (m: Model) => humanize(m.task) },
              { key: "status", label: "Status", render: (m: Model) => <Badge tone={m.status === "active" ? "green" : "slate"}>{m.status}</Badge> },
              { key: "active_version_id", label: "Active version", render: (m: Model) => m.active_version_id ? `#${m.active_version_id}` : "—" },
              { key: "created_at", label: "Created", render: (m: Model) => fmtDate(m.created_at) },
            ]} />
          ) : <EmptyState title="No models registered" hint="Register a model, then train a version in the Retraining studio or register an external version." />)}
        </Card>
      </div>
    </>
  );
}

export function ModelDetail() {
  const pid = useProjectId();
  const { modelId } = useParams();
  const qc = useQueryClient();
  const toast = useToast();
  const [v, setV] = useState({ version: "", features: "", target: "" });
  const model = useQuery({ queryKey: ["model", pid, modelId], queryFn: () => api.get<Model>(`/projects/${pid}/models/${modelId}`) });
  const versions = useQuery({ queryKey: ["versions", pid, modelId], queryFn: () => api.get<ModelVersion[]>(`/projects/${pid}/models/${modelId}/versions`) });
  const comparison = useQuery({
    queryKey: ["comparison", pid, modelId],
    queryFn: () => api.get<{ version: string; source: string; active: boolean; algorithm: string | null; train_rows: number | null; test_metrics: Record<string, number | null> }[]>(`/projects/${pid}/models/${modelId}/comparison`),
  });
  const refresh = () => {
    qc.invalidateQueries({ queryKey: ["model", pid, modelId] });
    qc.invalidateQueries({ queryKey: ["versions", pid, modelId] });
    qc.invalidateQueries({ queryKey: ["comparison", pid, modelId] });
    qc.invalidateQueries({ queryKey: ["model-versions", pid] });
  };
  const promote = useMutation({
    mutationFn: (id: number) => api.post(`/projects/${pid}/models/${modelId}/versions/${id}/promote`),
    onSuccess: () => { toast("Version promoted"); refresh(); },
    onError: (e) => toast(errorMessage(e), "error"),
  });
  const archive = useMutation({
    mutationFn: (status: string) => api.patch(`/projects/${pid}/models/${modelId}`, { status }),
    onSuccess: () => { toast("Model updated"); refresh(); },
  });
  const addVersion = useMutation({
    mutationFn: () => api.post(`/projects/${pid}/models/${modelId}/versions`, {
      version: v.version, features: v.features.split(",").map((s) => s.trim()).filter(Boolean), target_column: v.target || null,
    }),
    onSuccess: () => { toast("Metadata-only version registered"); setV({ version: "", features: "", target: "" }); refresh(); },
    onError: (e) => toast(errorMessage(e), "error"),
  });

  if (model.isLoading) return <Spinner />;
  if (model.error) return <ErrorState message={errorMessage(model.error)} />;
  const m = model.data!;
  const metricNames = [...new Set((comparison.data ?? []).flatMap((c) => Object.keys(c.test_metrics)))].slice(0, 6);

  return (
    <>
      <PageHeader title={m.name} description={`${humanize(m.task)} · ${m.description || "no description"}`} actions={
        <Button variant="secondary" onClick={() => archive.mutate(m.status === "active" ? "archived" : "active")}>{m.status === "active" ? "Archive" : "Restore"}</Button>
      } />
      <Card title="Versions">
        {versions.isLoading ? <Spinner /> : (
          <Table rows={versions.data ?? []} empty="No versions yet" columns={[
            { key: "version", label: "Version", render: (x: ModelVersion) => <span className="font-medium">{x.version}{x.id === m.active_version_id && <> <Badge tone="green">active</Badge></>}</span> },
            { key: "source", label: "Source", render: (x: ModelVersion) => <Badge tone={x.source === "internal" ? "violet" : "slate"}>{x.source === "internal" ? "trained in DriftLens" : "metadata only"}</Badge> },
            { key: "features", label: "Features", render: (x: ModelVersion) => `${x.features.length}` },
            { key: "sha", label: "Artifact SHA-256", render: (x: ModelVersion) => x.artifact_sha256 ? <code className="text-xs">{x.artifact_sha256.slice(0, 12)}…</code> : "—" },
            { key: "parent", label: "Parent", render: (x: ModelVersion) => x.parent_version_id ? `#${x.parent_version_id}` : "—" },
            { key: "created_at", label: "Created", render: (x: ModelVersion) => fmtDate(x.created_at) },
            { key: "promote", label: "", render: (x: ModelVersion) => x.id !== m.active_version_id && <Button variant="secondary" onClick={() => promote.mutate(x.id)}>Promote</Button> },
          ]} />
        )}
      </Card>
      <div className="mt-6 grid gap-6 lg:grid-cols-2">
        <Card title="Version comparison (held-out test metrics recorded at training)">
          <Table rows={comparison.data ?? []} empty="No versions to compare" columns={[
            { key: "version", label: "Version" },
            { key: "algorithm", label: "Algorithm", render: (c: { algorithm: string | null }) => c.algorithm ?? "external" },
            ...metricNames.map((name) => ({ key: name, label: name, render: (c: { test_metrics: Record<string, number | null> }) => fmtNumber(c.test_metrics[name]) })),
          ]} />
        </Card>
        <Card title="Register an external (metadata-only) version">
          <p className="mb-3 text-xs text-slate-500">DriftLens never executes uploaded model files. External models are monitored through ingested predictions.</p>
          <form className="space-y-3" onSubmit={(e) => { e.preventDefault(); addVersion.mutate(); }}>
            <Field label="Version"><Input required value={v.version} onChange={(e) => setV({ ...v, version: e.target.value })} placeholder="1.0.0" /></Field>
            <Field label="Features" hint="Comma-separated feature names"><Input required value={v.features} onChange={(e) => setV({ ...v, features: e.target.value })} /></Field>
            <Field label="Target column"><Input value={v.target} onChange={(e) => setV({ ...v, target: e.target.value })} /></Field>
            <Button type="submit" loading={addVersion.isPending}>Register version</Button>
          </form>
        </Card>
      </div>
    </>
  );
}
