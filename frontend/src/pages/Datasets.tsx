import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Sparkles, Upload } from "lucide-react";
import { useState, type FormEvent } from "react";
import { Link, useParams } from "react-router-dom";
import { api, errorMessage } from "../api/client";
import { Badge, Button, Card, EmptyState, ErrorState, Field, Input, PageHeader, Select, Spinner, Table, useToast } from "../components/ui";
import { useDatasetVersions, useProjectId } from "../hooks/useProjectData";
import type { Dataset, DatasetVersion, Page } from "../types/api";
import { fmtBytes, fmtDate, fmtNumber, fmtPct } from "../utils/format";

export function DatasetStudio() {
  const pid = useProjectId();
  const qc = useQueryClient();
  const toast = useToast();
  const [form, setForm] = useState({ name: "", role: "reference" });
  const [demo, setDemo] = useState({ demo: "customer_churn", rows: 5000, seed: 0 });
  const datasets = useQuery({ queryKey: ["datasets", pid], queryFn: () => api.get<Page<Dataset>>(`/projects/${pid}/datasets?size=100`) });
  const versions = useDatasetVersions();
  const refresh = () => {
    qc.invalidateQueries({ queryKey: ["datasets", pid] });
    qc.invalidateQueries({ queryKey: ["dataset-versions", pid] });
  };
  const create = useMutation({
    mutationFn: () => api.post(`/projects/${pid}/datasets`, form),
    onSuccess: () => { toast("Dataset created"); setForm({ ...form, name: "" }); refresh(); },
    onError: (e) => toast(errorMessage(e), "error"),
  });
  const makeDemo = useMutation({
    mutationFn: () => api.post(`/projects/${pid}/datasets/demo?demo=${demo.demo}&rows=${demo.rows}&seed=${demo.seed}`),
    onSuccess: () => { toast("Synthetic demo dataset generated"); refresh(); },
    onError: (e) => toast(errorMessage(e), "error"),
  });

  return (
    <>
      <PageHeader title="Dataset studio" description="Upload CSV or JSON, assign column roles, and inspect schemas, profiles and versions. Source files are stored unchanged and checksummed." />
      <div className="grid gap-6 lg:grid-cols-3">
        <div className="space-y-6">
          <Card title="New dataset">
            <form className="space-y-3" onSubmit={(e: FormEvent) => { e.preventDefault(); create.mutate(); }}>
              <Field label="Name"><Input required value={form.name} onChange={(e) => setForm({ ...form, name: e.target.value })} /></Field>
              <Field label="Role"><Select value={form.role} onChange={(e) => setForm({ ...form, role: e.target.value })} options={["reference", "current", "training"].map((r) => ({ value: r, label: r }))} /></Field>
              <Button type="submit" loading={create.isPending}>Create</Button>
            </form>
          </Card>
          <Card title="Generate demo data">
            <p className="mb-3 text-xs text-slate-500">Synthetic, clearly labelled demo data with a known ground-truth generator. No personal data.</p>
            <div className="space-y-3">
              <Field label="Scenario"><Select value={demo.demo} onChange={(e) => setDemo({ ...demo, demo: e.target.value })} options={[
                { value: "customer_churn", label: "Customer churn (classification)" },
                { value: "house_prices", label: "House prices (regression)" },
                { value: "fraud_detection", label: "Fraud detection (imbalanced)" },
              ]} /></Field>
              <div className="grid grid-cols-2 gap-2">
                <Field label="Rows"><Input type="number" min={500} max={50000} value={demo.rows} onChange={(e) => setDemo({ ...demo, rows: Number(e.target.value) })} /></Field>
                <Field label="Seed"><Input type="number" min={0} value={demo.seed} onChange={(e) => setDemo({ ...demo, seed: Number(e.target.value) })} /></Field>
              </div>
              <Button onClick={() => makeDemo.mutate()} loading={makeDemo.isPending}><Sparkles className="h-4 w-4" aria-hidden /> Generate</Button>
            </div>
          </Card>
        </div>
        <div className="space-y-6 lg:col-span-2">
          <Card title="Datasets">
            {datasets.isLoading && <Spinner />}
            {datasets.error && <ErrorState message={errorMessage(datasets.error)} />}
            {datasets.data && (datasets.data.items.length ? (
              <Table rows={datasets.data.items} columns={[
                { key: "name", label: "Name", render: (d: Dataset) => <Link className="font-medium text-indigo-600" to={`/p/${pid}/datasets/${d.id}`}>{d.name}</Link> },
                { key: "role", label: "Role", render: (d: Dataset) => <Badge>{d.role}</Badge> },
                { key: "description", label: "Description", className: "max-w-xs truncate" },
                { key: "created_at", label: "Created", render: (d: Dataset) => fmtDate(d.created_at) },
              ]} />
            ) : <EmptyState title="No datasets yet" hint="Create a dataset and upload a file, or generate a demo dataset." />)}
          </Card>
          <Card title="All versions">
            <Table rows={versions.data ?? []} empty="No versions yet" columns={[
              { key: "label", label: "Version" },
              { key: "source", label: "Source", render: (v: { source: string }) => <Badge tone={v.source === "demo" ? "violet" : v.source === "simulation" ? "amber" : "slate"}>{v.source}</Badge> },
              { key: "target_column", label: "Target" },
            ]} />
          </Card>
        </div>
      </div>
    </>
  );
}

export function DatasetDetail() {
  const pid = useProjectId();
  const { datasetId } = useParams();
  const qc = useQueryClient();
  const toast = useToast();
  const [file, setFile] = useState<File | null>(null);
  const [roles, setRoles] = useState({ target_column: "", prediction_column: "", probability_column: "", timestamp_column: "", excluded_columns: "" });
  const [selected, setSelected] = useState<number | null>(null);
  const [against, setAgainst] = useState("");
  const dataset = useQuery({ queryKey: ["dataset", pid, datasetId], queryFn: () => api.get<Dataset>(`/projects/${pid}/datasets/${datasetId}`) });
  const versions = useQuery({ queryKey: ["dsversions", pid, datasetId], queryFn: () => api.get<DatasetVersion[]>(`/projects/${pid}/datasets/${datasetId}/versions`) });
  const all = useDatasetVersions();
  const current = selected ?? versions.data?.[0]?.id ?? null;
  const profile = useQuery({
    queryKey: ["profile", pid, current], enabled: current !== null,
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    queryFn: () => api.get<{ profile: any; features: string[] }>(`/projects/${pid}/datasets/versions/${current}/profile`),
  });
  const preview = useQuery({
    queryKey: ["preview", pid, current], enabled: current !== null,
    queryFn: () => api.get<{ columns: string[]; rows: Record<string, unknown>[] }>(`/projects/${pid}/datasets/versions/${current}/preview?rows=20`),
  });
  const diff = useQuery({
    queryKey: ["diff", pid, current, against], enabled: current !== null && against !== "" && Number(against) !== current,
    queryFn: () => api.get<{ compatible: boolean; missing_columns: string[]; unexpected_columns: string[]; changed_types: { column: string; reference_type: string; current_type: string }[] }>(`/projects/${pid}/datasets/versions/${current}/schema-diff?against=${against}`),
  });
  const upload = useMutation({
    mutationFn: () => {
      const fd = new FormData();
      fd.append("file", file!);
      Object.entries(roles).forEach(([k, v]) => v && fd.append(k, v));
      return api.upload<DatasetVersion>(`/projects/${pid}/datasets/${datasetId}/versions`, fd);
    },
    onSuccess: (dv) => {
      toast(`Version ${dv.version} uploaded (${dv.row_count} rows)`);
      setSelected(dv.id);
      qc.invalidateQueries({ queryKey: ["dsversions", pid, datasetId] });
      qc.invalidateQueries({ queryKey: ["dataset-versions", pid] });
    },
    onError: (e) => toast(errorMessage(e), "error"),
  });

  if (dataset.isLoading) return <Spinner />;
  if (dataset.error) return <ErrorState message={errorMessage(dataset.error)} />;
  const prof = profile.data?.profile;

  return (
    <>
      <PageHeader title={dataset.data!.name} description={dataset.data!.description || `Role: ${dataset.data!.role}`} />
      <div className="grid gap-6 lg:grid-cols-3">
        <Card title="Upload a new version">
          <form className="space-y-3" onSubmit={(e) => { e.preventDefault(); if (file) upload.mutate(); }}>
            <Field label="File (.csv or .json)"><input type="file" accept=".csv,.json" required onChange={(e) => setFile(e.target.files?.[0] ?? null)} className="text-sm" /></Field>
            {(["target_column", "prediction_column", "probability_column", "timestamp_column"] as const).map((k) => (
              <Field key={k} label={k.replace(/_/g, " ")}><Input value={roles[k]} onChange={(e) => setRoles({ ...roles, [k]: e.target.value })} /></Field>
            ))}
            <Field label="Excluded columns" hint="Comma-separated; e.g. identifiers or sensitive fields"><Input value={roles.excluded_columns} onChange={(e) => setRoles({ ...roles, excluded_columns: e.target.value })} /></Field>
            <Button type="submit" loading={upload.isPending} disabled={!file}><Upload className="h-4 w-4" aria-hidden /> Upload</Button>
          </form>
        </Card>
        <Card title="Versions" className="lg:col-span-2">
          <Table rows={versions.data ?? []} empty="No versions uploaded yet" columns={[
            { key: "version", label: "Version", render: (v: DatasetVersion) => <button className={v.id === current ? "font-semibold text-indigo-600" : "text-indigo-600"} onClick={() => setSelected(v.id)}>v{v.version}</button> },
            { key: "row_count", label: "Rows" },
            { key: "column_count", label: "Columns" },
            { key: "size_bytes", label: "Size", render: (v: DatasetVersion) => fmtBytes(v.size_bytes) },
            { key: "sha256", label: "SHA-256", render: (v: DatasetVersion) => <code className="text-xs">{v.sha256.slice(0, 12)}…</code> },
            { key: "source", label: "Source", render: (v: DatasetVersion) => <Badge>{v.source}</Badge> },
            { key: "created_at", label: "Uploaded", render: (v: DatasetVersion) => fmtDate(v.created_at) },
          ]} />
        </Card>
      </div>
      {current !== null && prof && (
        <div className="mt-6 space-y-6">
          <Card title={`Profile · ${prof.rows} rows · ${prof.duplicate_rows} duplicate rows`}>
            <Table
              rows={Object.entries(prof.column_profiles as Record<string, Record<string, unknown>>).map(([name, p]) => ({ name, ...p }))}
              columns={[
                { key: "name", label: "Column", render: (r: Record<string, unknown>) => <span className="font-medium">{String(r.name)}</span> },
                { key: "type", label: "Type", render: (r: Record<string, unknown>) => <Badge>{String(r.type)}</Badge> },
                { key: "missing_rate", label: "Missing", render: (r: Record<string, unknown>) => fmtPct(r.missing_rate) },
                { key: "unique", label: "Unique" },
                { key: "mean", label: "Mean", render: (r: Record<string, unknown>) => fmtNumber(r.mean) },
                { key: "std", label: "Std", render: (r: Record<string, unknown>) => fmtNumber(r.std) },
                { key: "min", label: "Min", render: (r: Record<string, unknown>) => fmtNumber(r.min) },
                { key: "max", label: "Max", render: (r: Record<string, unknown>) => fmtNumber(r.max) },
                { key: "top", label: "Top values", render: (r: Record<string, unknown>) => ((r.top_values as { value: string; count: number }[] | undefined) ?? []).slice(0, 3).map((t) => `${t.value} (${t.count})`).join(", ") || "—" },
              ]}
            />
          </Card>
          <Card title="Schema comparison" actions={
            <Select aria-label="Compare against version" value={against} onChange={(e) => setAgainst(e.target.value)} placeholder="Compare against…" options={(all.data ?? []).filter((v) => v.id !== current).map((v) => ({ value: v.id, label: v.label }))} />
          }>
            {!diff.data ? <p className="text-sm text-slate-500">Pick a reference version to compare schemas.</p> : (
              <div className="space-y-2 text-sm">
                <p>{diff.data.compatible ? <Badge tone="green">compatible</Badge> : <Badge tone="red">incompatible</Badge>}</p>
                <p>Missing columns: {diff.data.missing_columns.join(", ") || "none"}</p>
                <p>Unexpected columns: {diff.data.unexpected_columns.join(", ") || "none"}</p>
                <p>Changed types: {diff.data.changed_types.map((c) => `${c.column} (${c.reference_type} → ${c.current_type})`).join(", ") || "none"}</p>
              </div>
            )}
          </Card>
          <Card title="Preview (first 20 rows)">
            {preview.data && <Table rows={preview.data.rows} columns={preview.data.columns.map((c) => ({ key: c, label: c }))} />}
          </Card>
        </div>
      )}
    </>
  );
}
