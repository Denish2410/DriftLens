import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Link } from "react-router-dom";
import { API_URL, api, errorMessage } from "../api/client";
import { Badge, Button, Card, Field, Input, PageHeader, Select, Table, useToast } from "../components/ui";
import { useAuth } from "../hooks/useAuth";
import type { Page, Project } from "../types/api";
import { fmtDate } from "../utils/format";

interface ApiKey { id: number; name: string; prefix: string; created_at: string; revoked_at: string | null; last_used_at: string | null; key?: string }

export function SettingsPage() {
  const { user, refreshUser } = useAuth();
  const toast = useToast();
  const qc = useQueryClient();
  const [name, setName] = useState(user?.full_name ?? "");
  const [pw, setPw] = useState({ current: "", next: "" });
  const [projectId, setProjectId] = useState("");
  const [newKey, setNewKey] = useState<string | null>(null);
  const projects = useQuery({ queryKey: ["projects"], queryFn: () => api.get<Page<Project>>("/projects?size=100") });
  const keys = useQuery({ queryKey: ["keys", projectId], enabled: !!projectId, queryFn: () => api.get<ApiKey[]>(`/projects/${projectId}/api-keys`) });
  const save = useMutation({
    mutationFn: () => api.patch("/auth/me/settings", { full_name: name }),
    onSuccess: () => { toast("Profile saved"); refreshUser(); },
  });
  const change = useMutation({
    mutationFn: () => api.post("/auth/me/password", { current_password: pw.current, new_password: pw.next }),
    onSuccess: () => { toast("Password changed - please sign in again"); setPw({ current: "", next: "" }); },
    onError: (e) => toast(errorMessage(e), "error"),
  });
  const createKey = useMutation({
    mutationFn: () => api.post<ApiKey>(`/projects/${projectId}/api-keys?name=sdk`),
    onSuccess: (k) => { setNewKey(k.key ?? null); qc.invalidateQueries({ queryKey: ["keys", projectId] }); },
  });
  const revoke = useMutation({
    mutationFn: (id: number) => api.del(`/projects/${projectId}/api-keys/${id}`),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["keys", projectId] }),
  });
  return (
    <>
      <PageHeader title="Settings" />
      <div className="grid gap-6 lg:grid-cols-2">
        <Card title="Profile">
          <form className="space-y-3" onSubmit={(e) => { e.preventDefault(); save.mutate(); }}>
            <Field label="Email"><Input value={user?.email ?? ""} disabled /></Field>
            <Field label="Name"><Input value={name} onChange={(e) => setName(e.target.value)} /></Field>
            <Button type="submit" loading={save.isPending}>Save</Button>
          </form>
        </Card>
        <Card title="Change password">
          <form className="space-y-3" onSubmit={(e) => { e.preventDefault(); change.mutate(); }}>
            <Field label="Current password"><Input type="password" required value={pw.current} onChange={(e) => setPw({ ...pw, current: e.target.value })} /></Field>
            <Field label="New password"><Input type="password" required minLength={10} value={pw.next} onChange={(e) => setPw({ ...pw, next: e.target.value })} /></Field>
            <Button type="submit" loading={change.isPending}>Change password</Button>
          </form>
        </Card>
        <Card title="Ingestion API keys" className="lg:col-span-2">
          <div className="mb-4 flex gap-2">
            <Select aria-label="Project" value={projectId} onChange={(e) => { setProjectId(e.target.value); setNewKey(null); }} placeholder="Choose a project…" options={(projects.data?.items ?? []).map((p) => ({ value: p.id, label: p.name }))} />
            <Button disabled={!projectId} onClick={() => createKey.mutate()}>Create key</Button>
          </div>
          {newKey && <p className="mb-3 rounded-lg bg-amber-50 p-3 text-sm dark:bg-amber-950/40">Copy this key now - it is shown only once: <code className="break-all">{newKey}</code></p>}
          <Table rows={keys.data ?? []} empty={projectId ? "No keys" : "Choose a project"} columns={[
            { key: "prefix", label: "Key", render: (k: ApiKey) => <code>{k.prefix}…</code> },
            { key: "created_at", label: "Created", render: (k: ApiKey) => fmtDate(k.created_at) },
            { key: "last_used_at", label: "Last used", render: (k: ApiKey) => fmtDate(k.last_used_at) },
            { key: "status", label: "Status", render: (k: ApiKey) => k.revoked_at ? <Badge>revoked</Badge> : <Badge tone="green">active</Badge> },
            { key: "revoke", label: "", render: (k: ApiKey) => !k.revoked_at && <Button variant="ghost" onClick={() => revoke.mutate(k.id)}>Revoke</Button> },
          ]} />
        </Card>
      </div>
    </>
  );
}

const SNIPPET = `from driftlens_sdk import DriftLensClient

client = DriftLensClient(
    base_url="${API_URL}",
    api_key="dlk_...",           # project API key (Settings)
    model_version_id=1,          # registered model version
    exclude_features=["email"],  # never leaves your process
)

pid = client.log_prediction({"amount": 42.0, "channel": "online"},
                            prediction=1, probabilities=0.87, latency_ms=3.2)
client.flush()

# later, when ground truth arrives
client.log_label(pid, 0)`;

export function DocsPage() {
  return (
    <>
      <PageHeader title="Documentation & SDK" description="How DriftLens works and how to send predictions from your own services." />
      <div className="grid gap-6 lg:grid-cols-2">
        <Card title="Python SDK">
          <p className="mb-3 text-sm">The SDK (in <code>sdk/</code>) is standard-library only, batches events, drops excluded features locally, and never raises into your inference path by default.</p>
          <pre className="overflow-auto rounded-lg bg-slate-950 p-3 text-xs text-slate-100">{SNIPPET}</pre>
        </Card>
        <Card title="Workflow">
          <ol className="list-decimal space-y-2 pl-5 text-sm">
            <li>Create a project and upload (or generate) reference and current datasets.</li>
            <li>Register a model; train an executable version in the Retraining studio or register an external version.</li>
            <li>Run drift, data-quality and performance analyses; incidents and recommendations are raised from the results.</li>
            <li>Stress-test internal versions and inspect failure boundaries and vulnerability maps.</li>
            <li>Benchmark detectors, forecast drift metrics, and export reports.</li>
          </ol>
          <p className="mt-4 text-sm">Interactive API reference: <a className="text-indigo-600" href={`${API_URL}/docs`} target="_blank" rel="noreferrer">OpenAPI docs</a>. Methodology lives in the repository <code>docs/</code> folder.</p>
          <p className="mt-2 text-sm"><Link to="/projects" className="text-indigo-600">Go to projects →</Link></p>
        </Card>
        <Card title="Principles" className="lg:col-span-2">
          <ul className="list-disc space-y-1 pl-5 text-sm">
            <li>No fabricated metrics: unlabelled data yields "unavailable", undefined metrics show their reason.</li>
            <li>Distance-based detectors never report p-values; statistical significance is shown separately from effect size.</li>
            <li>Prediction drift alone never triggers a retraining recommendation; candidates are never promoted automatically.</li>
            <li>Uploaded model files are never deserialised; only checksum-verified, DriftLens-trained artifacts are executed.</li>
          </ul>
        </Card>
      </div>
    </>
  );
}
