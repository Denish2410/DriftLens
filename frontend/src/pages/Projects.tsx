import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { FolderPlus, Trash2 } from "lucide-react";
import { useState, type FormEvent } from "react";
import { Link } from "react-router-dom";
import { api, errorMessage } from "../api/client";
import { Badge, Button, Card, ConfirmDialog, EmptyState, ErrorState, Field, Input, PageHeader, Spinner, Stat, Table, useToast } from "../components/ui";
import { useProjectId } from "../hooks/useProjectData";
import type { Page, Project } from "../types/api";
import { fmtDate } from "../utils/format";

export function Projects() {
  const qc = useQueryClient();
  const toast = useToast();
  const [name, setName] = useState("");
  const [description, setDescription] = useState("");
  const [toDelete, setToDelete] = useState<Project | null>(null);
  const [confirmText, setConfirmText] = useState("");
  const projects = useQuery({ queryKey: ["projects"], queryFn: () => api.get<Page<Project>>("/projects?size=100") });

  const create = useMutation({
    mutationFn: () => api.post<Project>("/projects", { name, description }),
    onSuccess: (p) => {
      toast(`Project ${p.name} created`);
      setName("");
      setDescription("");
      qc.invalidateQueries({ queryKey: ["projects"] });
    },
    onError: (e) => toast(errorMessage(e), "error"),
  });
  const remove = useMutation({
    mutationFn: (p: Project) => api.del(`/projects/${p.id}?confirm=${encodeURIComponent(confirmText)}`),
    onSuccess: () => {
      toast("Project deleted");
      setToDelete(null);
      setConfirmText("");
      qc.invalidateQueries({ queryKey: ["projects"] });
    },
    onError: (e) => toast(errorMessage(e), "error"),
  });

  const submit = (e: FormEvent) => {
    e.preventDefault();
    create.mutate();
  };

  return (
    <>
      <PageHeader title="Projects" description="Each project isolates its models, datasets, experiments and reports." />
      <div className="grid gap-6 lg:grid-cols-3">
        <Card title="New project" className="lg:col-span-1">
          <form onSubmit={submit} className="space-y-3">
            <Field label="Name"><Input required maxLength={120} value={name} onChange={(e) => setName(e.target.value)} placeholder="churn-monitoring" /></Field>
            <Field label="Description"><Input value={description} onChange={(e) => setDescription(e.target.value)} /></Field>
            <Button type="submit" loading={create.isPending}><FolderPlus className="h-4 w-4" aria-hidden /> Create</Button>
          </form>
        </Card>
        <Card title="Your projects" className="lg:col-span-2">
          {projects.isLoading && <Spinner />}
          {projects.error && <ErrorState message={errorMessage(projects.error)} onRetry={() => projects.refetch()} />}
          {projects.data && (projects.data.items.length === 0 ? (
            <EmptyState title="No projects yet" hint="Create a project, then add a demo dataset to explore DriftLens." />
          ) : (
            <Table
              rows={projects.data.items}
              columns={[
                { key: "name", label: "Name", render: (p: Project) => <Link className="font-medium text-indigo-600" to={`/p/${p.id}/overview`}>{p.name}</Link> },
                { key: "description", label: "Description" },
                { key: "created_at", label: "Created", render: (p: Project) => fmtDate(p.created_at) },
                { key: "actions", label: "", render: (p: Project) => <Button variant="ghost" aria-label={`Delete ${p.name}`} onClick={() => setToDelete(p)}><Trash2 className="h-4 w-4" /></Button> },
              ]}
            />
          ))}
        </Card>
      </div>
      <ConfirmDialog
        open={toDelete !== null}
        danger
        title="Delete project?"
        confirmLabel="Delete permanently"
        body={<>This removes every model, dataset, experiment and report in <b>{toDelete?.name}</b>. Type the project name to confirm.</>}
        onCancel={() => { setToDelete(null); setConfirmText(""); }}
        onConfirm={() => toDelete && remove.mutate(toDelete)}
      >
        <Input className="mt-3" aria-label="Project name confirmation" value={confirmText} onChange={(e) => setConfirmText(e.target.value)} />
      </ConfirmDialog>
    </>
  );
}

interface Overview {
  registered_models: number;
  healthy_models: number;
  models_requiring_investigation: number;
  active_incidents: number;
  recent_drift_events: { analysis_id: number; created_at: string; drifted_features: string[] }[];
  recent_performance: { analysis_id: number; created_at: string; metrics: Record<string, number | null>; degraded: string[] }[];
  experiment_activity: Record<string, number>;
  recent_stress_failures: { incident_id: number; title: string; created_at: string }[];
  note: string;
}

export function OverviewPage() {
  const pid = useProjectId();
  const q = useQuery({ queryKey: ["overview", pid], queryFn: () => api.get<Overview>(`/projects/${pid}/overview`) });
  if (q.isLoading) return <Spinner />;
  if (q.error) return <ErrorState message={errorMessage(q.error)} onRetry={() => q.refetch()} />;
  const o = q.data!;
  return (
    <>
      <PageHeader title="Overview" description="Live health summary derived from stored analyses, experiments and unresolved incidents." />
      <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
        <Stat label="Registered models" value={o.registered_models} />
        <Stat label="Healthy models" value={o.healthy_models} hint="No unresolved incidents" />
        <Stat label="Needs investigation" value={o.models_requiring_investigation} />
        <Stat label="Active incidents" value={o.active_incidents} />
      </div>
      <div className="mt-6 grid gap-6 lg:grid-cols-2">
        <Card title="Recent drift events">
          <Table rows={o.recent_drift_events} empty="No drift detected in recent analyses" columns={[
            { key: "analysis_id", label: "Analysis", render: (r: Overview["recent_drift_events"][0]) => <Link className="text-indigo-600" to={`/p/${pid}/drift?analysis=${r.analysis_id}`}>#{r.analysis_id}</Link> },
            { key: "drifted_features", label: "Drifted features", render: (r: Overview["recent_drift_events"][0]) => r.drifted_features.join(", ") },
            { key: "created_at", label: "When", render: (r: Overview["recent_drift_events"][0]) => fmtDate(r.created_at) },
          ]} />
        </Card>
        <Card title="Recent performance evaluations">
          <Table rows={o.recent_performance} empty="No performance evaluations yet" columns={[
            { key: "analysis_id", label: "Analysis", render: (r: Overview["recent_performance"][0]) => `#${r.analysis_id}` },
            { key: "degraded", label: "Degraded metrics", render: (r: Overview["recent_performance"][0]) => r.degraded?.length ? <Badge tone="red">{r.degraded.join(", ")}</Badge> : <Badge tone="green">none</Badge> },
            { key: "created_at", label: "When", render: (r: Overview["recent_performance"][0]) => fmtDate(r.created_at) },
          ]} />
        </Card>
        <Card title="Experiment activity">
          {Object.keys(o.experiment_activity).length === 0 ? <p className="text-sm text-slate-500">No experiments yet.</p> : (
            <div className="flex flex-wrap gap-2">{Object.entries(o.experiment_activity).map(([k, v]) => <Badge key={k} tone={k === "failed" ? "red" : k === "completed" ? "green" : "blue"}>{k}: {v}</Badge>)}</div>
          )}
        </Card>
        <Card title="Recent stress-test failures">
          <Table rows={o.recent_stress_failures} empty="No stress-test failures recorded" columns={[
            { key: "title", label: "Incident", render: (r: Overview["recent_stress_failures"][0]) => <Link className="text-indigo-600" to={`/p/${pid}/incidents?id=${r.incident_id}`}>{r.title}</Link> },
            { key: "created_at", label: "When", render: (r: Overview["recent_stress_failures"][0]) => fmtDate(r.created_at) },
          ]} />
        </Card>
      </div>
      <p className="mt-4 text-xs text-slate-500">{o.note}</p>
    </>
  );
}
