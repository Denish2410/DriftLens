import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { useSearchParams } from "react-router-dom";
import { API_URL, api, errorMessage } from "../api/client";
import { Badge, Button, Card, EmptyState, ErrorState, Field, Input, JsonBlock, PageHeader, Select, Spinner, Table, useToast } from "../components/ui";
import { useProjectId } from "../hooks/useProjectData";
import type { Incident, IncidentEvent, Page, Recommendation, Report } from "../types/api";
import { fmtDate, humanize, SEVERITY_TONE } from "../utils/format";

const NEXT: Record<string, string[]> = {
  detected: ["open", "acknowledged", "resolved"],
  open: ["acknowledged", "investigating", "resolved"],
  acknowledged: ["investigating", "resolved", "open"],
  investigating: ["resolved", "acknowledged"],
  resolved: ["open"],
};

export function IncidentsPage() {
  const pid = useProjectId();
  const qc = useQueryClient();
  const toast = useToast();
  const [params, setParams] = useSearchParams();
  const [status, setStatus] = useState("");
  const [note, setNote] = useState("");
  const selected = params.get("id");
  const incidents = useQuery({
    queryKey: ["incidents", pid, status],
    queryFn: () => api.get<Page<Incident>>(`/projects/${pid}/incidents?size=100${status ? `&status=${status}` : ""}`),
  });
  const recs = useQuery({ queryKey: ["recs", pid], queryFn: () => api.get<Page<Recommendation>>(`/projects/${pid}/recommendations?size=20`) });
  const incident = incidents.data?.items.find((i) => String(i.id) === selected);
  const events = useQuery({
    queryKey: ["events", pid, selected], enabled: !!selected,
    queryFn: () => api.get<IncidentEvent[]>(`/projects/${pid}/incidents/${selected}/events`),
  });
  const refresh = () => {
    qc.invalidateQueries({ queryKey: ["incidents", pid] });
    qc.invalidateQueries({ queryKey: ["events", pid, selected] });
  };
  const transition = useMutation({
    mutationFn: (to: string) => api.post(`/projects/${pid}/incidents/${selected}/transition`, { status: to, note }),
    onSuccess: () => { toast("Incident updated"); setNote(""); refresh(); },
    onError: (e) => toast(errorMessage(e), "error"),
  });
  const addNote = useMutation({
    mutationFn: () => api.post(`/projects/${pid}/incidents/${selected}/notes`, { note }),
    onSuccess: () => { setNote(""); refresh(); },
  });
  const recAction = useMutation({
    mutationFn: ({ id, action }: { id: number; action: string }) => api.post(`/projects/${pid}/recommendations/${id}/${action}`),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["recs", pid] }),
  });

  return (
    <>
      <PageHeader title="Incidents & recommendations" description="Incidents are raised from real findings, deduplicated while unresolved and respect a cooldown after resolution." actions={
        <Select aria-label="Filter status" value={status} onChange={(e) => setStatus(e.target.value)} placeholder="All statuses" options={Object.keys(NEXT).map((s) => ({ value: s, label: s }))} />
      } />
      <div className="grid gap-6 lg:grid-cols-5">
        <Card title="Incidents" className="lg:col-span-3">
          {incidents.isLoading && <Spinner />}
          {incidents.error && <ErrorState message={errorMessage(incidents.error)} />}
          {incidents.data && (incidents.data.items.length ? (
            <Table rows={incidents.data.items} columns={[
              { key: "severity", label: "Severity", render: (i: Incident) => <Badge tone={SEVERITY_TONE[i.severity] ?? "slate"}>{i.severity}</Badge> },
              { key: "title", label: "Title", className: "max-w-xs truncate", render: (i: Incident) => <button className="text-left text-indigo-600" onClick={() => setParams({ id: String(i.id) })}>{i.title}</button> },
              { key: "type", label: "Type", render: (i: Incident) => humanize(i.type) },
              { key: "status", label: "Status", render: (i: Incident) => <Badge tone={i.status === "resolved" ? "green" : "amber"}>{i.status}</Badge> },
              { key: "occurrences", label: "Seen" },
              { key: "last_seen_at", label: "Last seen", render: (i: Incident) => fmtDate(i.last_seen_at) },
            ]} />
          ) : <EmptyState title="No incidents" hint="Incidents appear when analyses or experiments find drift, degradation, quality failures or stress-test violations." />)}
        </Card>
        <Card title={incident ? `#${incident.id} ${incident.title}` : "Incident details"} className="lg:col-span-2">
          {!incident ? <p className="text-sm text-slate-500">Select an incident.</p> : (
            <div className="space-y-4">
              <div className="flex flex-wrap gap-2">
                {NEXT[incident.status].map((s) => <Button key={s} variant="secondary" onClick={() => transition.mutate(s)}>{s === "open" && incident.status === "resolved" ? "Reopen" : humanize(s)}</Button>)}
              </div>
              <Field label="Note"><Input value={note} onChange={(e) => setNote(e.target.value)} placeholder="Investigation or resolution note" /></Field>
              <Button variant="secondary" disabled={!note} onClick={() => addNote.mutate()}>Add note</Button>
              <div>
                <p className="mb-1 text-sm font-medium">Evidence snapshot</p>
                <JsonBlock value={incident.evidence} />
              </div>
              <ol className="space-y-1 border-l border-slate-200 pl-3 text-xs dark:border-slate-700">
                {(events.data ?? []).map((ev) => (
                  <li key={ev.id}><b>{ev.event_type}</b>{ev.to_status && ` → ${ev.to_status}`} · {fmtDate(ev.created_at)}{ev.note && ` · ${ev.note}`}</li>
                ))}
              </ol>
            </div>
          )}
        </Card>
      </div>
      <Card title="Open recommendations" className="mt-6">
        {(recs.data?.items ?? []).length === 0 ? <p className="text-sm text-slate-500">No open recommendations.</p> : (
          <div className="grid gap-4 md:grid-cols-2">
            {recs.data!.items.map((r) => (
              <div key={r.id} className="rounded-lg border border-slate-200 p-4 dark:border-slate-800">
                <div className="mb-1 flex items-center justify-between"><p className="font-medium">{r.title}</p><Badge tone={SEVERITY_TONE[r.severity] ?? "slate"}>{r.severity}</Badge></div>
                <p className="text-sm">{r.payload.suggested_action}</p>
                <ul className="mt-2 list-disc pl-5 text-xs text-slate-600 dark:text-slate-400">{r.payload.evidence.map((e) => <li key={e}>{e}</li>)}</ul>
                {r.payload.limitations.length > 0 && <p className="mt-2 text-xs text-slate-500">Limitations: {r.payload.limitations.join(" ")}</p>}
                <div className="mt-3 flex gap-2">
                  <Button variant="secondary" onClick={() => recAction.mutate({ id: r.id, action: "accept" })}>Accept</Button>
                  <Button variant="ghost" onClick={() => recAction.mutate({ id: r.id, action: "dismiss" })}>Dismiss</Button>
                </div>
              </div>
            ))}
          </div>
        )}
      </Card>
    </>
  );
}

const REPORT_TYPES = ["model_health", "drift", "performance", "data_quality", "stress_test", "vulnerability", "benchmark", "retraining", "incident_history"];

export function ReportsPage() {
  const pid = useProjectId();
  const qc = useQueryClient();
  const toast = useToast();
  const [f, setF] = useState({ report_type: "drift", source: "" });
  const reports = useQuery({ queryKey: ["reports", pid], queryFn: () => api.get<Page<Report>>(`/projects/${pid}/reports?size=50`) });
  const create = useMutation({
    mutationFn: () => {
      const t = f.report_type;
      const body: Record<string, unknown> = { report_type: t };
      if (["drift", "performance", "data_quality"].includes(t)) body.analysis_id = Number(f.source);
      else if (["stress_test", "vulnerability", "benchmark", "retraining"].includes(t)) body.experiment_id = Number(f.source);
      else if (t === "model_health") body.model_id = Number(f.source);
      return api.post<Report>(`/projects/${pid}/reports`, body);
    },
    onSuccess: () => { toast("Report generated"); qc.invalidateQueries({ queryKey: ["reports", pid] }); },
    onError: (e) => toast(errorMessage(e), "error"),
  });
  const download = async (r: Report, format: "csv" | "html" | "json") => {
    try {
      const text = format === "json" ? JSON.stringify(await api.get(`/projects/${pid}/reports/${r.id}/export?format=json`), null, 2)
        : await api.text(`/projects/${pid}/reports/${r.id}/export?format=${format}`);
      const blob = new Blob([text], { type: format === "html" ? "text/html" : format === "csv" ? "text/csv" : "application/json" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = `driftlens-report-${r.id}.${format}`;
      a.click();
      URL.revokeObjectURL(a.href);
    } catch (e) {
      toast(errorMessage(e), "error");
    }
  };
  const sourceLabel = ["drift", "performance", "data_quality"].includes(f.report_type) ? "Analysis id" : f.report_type === "model_health" ? "Model id" : f.report_type === "incident_history" ? "" : "Experiment id";
  return (
    <>
      <PageHeader title="Reports" description="Reports copy stored results with versions, methods, thresholds, sample sizes, recommendations and limitations. CSV exports are protected against formula injection." />
      <div className="grid gap-6 lg:grid-cols-3">
        <Card title="Generate">
          <form className="space-y-3" onSubmit={(e) => { e.preventDefault(); create.mutate(); }}>
            <Field label="Type"><Select value={f.report_type} onChange={(e) => setF({ ...f, report_type: e.target.value })} options={REPORT_TYPES.map((t) => ({ value: t, label: humanize(t) }))} /></Field>
            {sourceLabel && <Field label={sourceLabel}><Input required type="number" min={1} value={f.source} onChange={(e) => setF({ ...f, source: e.target.value })} /></Field>}
            <Button type="submit" loading={create.isPending}>Generate report</Button>
          </form>
        </Card>
        <Card title="Reports" className="lg:col-span-2">
          <Table rows={reports.data?.items ?? []} empty="No reports yet" columns={[
            { key: "title", label: "Title" },
            { key: "report_type", label: "Type", render: (r: Report) => humanize(r.report_type) },
            { key: "created_at", label: "Created", render: (r: Report) => fmtDate(r.created_at) },
            { key: "export", label: "Export", render: (r: Report) => (
              <div className="flex gap-1">{(["json", "csv", "html"] as const).map((fmt) => <Button key={fmt} variant="ghost" onClick={() => download(r, fmt)}>{fmt.toUpperCase()}</Button>)}</div>
            ) },
          ]} />
          <p className="mt-2 text-xs text-slate-500">PDF: open the HTML export and use your browser's print-to-PDF. API base: {API_URL}</p>
        </Card>
      </div>
    </>
  );
}
