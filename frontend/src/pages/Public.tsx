import { Activity, BarChart3, Brain, Grid3x3, ShieldCheck, Swords, Zap } from "lucide-react";
import { useState, type FormEvent } from "react";
import { Link, useNavigate } from "react-router-dom";
import { errorMessage } from "../api/client";
import { Button, Card, ErrorState, Field, Input } from "../components/ui";
import { useAuth } from "../hooks/useAuth";

const FEATURES = [
  { icon: Activity, title: "Statistical drift detection", body: "KS, PSI, Wasserstein, Jensen-Shannon, chi-square, MMD, ADWIN and more, with multiple-testing correction and effect sizes." },
  { icon: Zap, title: "Model stress testing", body: "Severity sweeps with real inference, repeated trials and label-validity checks for every perturbation." },
  { icon: Grid3x3, title: "Vulnerability maps", body: "Heatmaps built only from measured experiments, with failure-boundary intervals per scenario." },
  { icon: Swords, title: "Detector Arena", body: "Benchmark detectors on streams with known drift locations: detection rate, delay and false alarms." },
  { icon: Brain, title: "Explainability", body: "Permutation importance and SHAP attributions combined into evidence-backed investigation priorities." },
  { icon: ShieldCheck, title: "Honest by design", body: "No fabricated metrics: unavailable labels, undefined metrics and missing experiments are shown as such." },
];

export function Landing() {
  return (
    <div className="min-h-screen bg-gradient-to-b from-indigo-50 to-white dark:from-slate-950 dark:to-slate-900">
      <header className="mx-auto flex max-w-6xl items-center justify-between p-6">
        <span className="flex items-center gap-2 text-lg font-semibold"><BarChart3 className="h-6 w-6 text-indigo-600" aria-hidden /> DriftLens</span>
        <nav className="flex gap-3 text-sm">
          <Link to="/login" className="rounded-lg px-3 py-2 hover:bg-white/60">Sign in</Link>
          <Link to="/register" className="rounded-lg bg-indigo-600 px-3 py-2 font-medium text-white hover:bg-indigo-500">Create account</Link>
        </nav>
      </header>
      <section className="mx-auto max-w-4xl px-6 py-16 text-center">
        <h1 className="text-4xl font-bold tracking-tight sm:text-5xl">Detect drift. Discover weaknesses. Prevent model failures.</h1>
        <p className="mx-auto mt-5 max-w-2xl text-lg text-slate-600 dark:text-slate-300">
          An open-source reliability workbench for machine learning models: monitor data and predictions,
          stress-test models under controlled shifts, and turn findings into evidence-based actions.
        </p>
        <div className="mt-8 flex justify-center gap-3">
          <Link to="/register" className="rounded-lg bg-indigo-600 px-5 py-3 font-medium text-white hover:bg-indigo-500">Get started</Link>
          <Link to="/docs" className="rounded-lg border border-slate-300 px-5 py-3 font-medium hover:bg-white dark:border-slate-700 dark:hover:bg-slate-800">Read the docs</Link>
        </div>
      </section>
      <section className="mx-auto grid max-w-6xl gap-4 px-6 pb-20 sm:grid-cols-2 lg:grid-cols-3">
        {FEATURES.map(({ icon: Icon, title, body }) => (
          <Card key={title}>
            <Icon className="mb-3 h-6 w-6 text-indigo-600" aria-hidden />
            <h2 className="font-semibold">{title}</h2>
            <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">{body}</p>
          </Card>
        ))}
      </section>
    </div>
  );
}

function AuthShell({ title, children, footer }: { title: string; children: React.ReactNode; footer: React.ReactNode }) {
  return (
    <div className="flex min-h-screen items-center justify-center p-4">
      <div className="w-full max-w-sm">
        <Link to="/" className="mb-6 flex items-center justify-center gap-2 text-lg font-semibold"><BarChart3 className="h-6 w-6 text-indigo-600" aria-hidden /> DriftLens</Link>
        <Card title={title}>{children}</Card>
        <p className="mt-4 text-center text-sm text-slate-500">{footer}</p>
      </div>
    </div>
  );
}

export function Login() {
  const { login } = useAuth();
  const navigate = useNavigate();
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const submit = async (e: FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      await login(email, password);
      navigate("/projects");
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <AuthShell title="Sign in" footer={<>No account? <Link className="text-indigo-600" to="/register">Create one</Link></>}>
      <form onSubmit={submit} className="space-y-4">
        {error && <ErrorState message={error} />}
        <Field label="Email"><Input type="email" autoComplete="email" required value={email} onChange={(e) => setEmail(e.target.value)} /></Field>
        <Field label="Password"><Input type="password" autoComplete="current-password" required value={password} onChange={(e) => setPassword(e.target.value)} /></Field>
        <Button type="submit" loading={busy} className="w-full">Sign in</Button>
      </form>
    </AuthShell>
  );
}

export function Register() {
  const { register } = useAuth();
  const navigate = useNavigate();
  const [form, setForm] = useState({ email: "", password: "", fullName: "" });
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const submit = async (e: FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      await register(form.email, form.password, form.fullName);
      navigate("/projects");
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <AuthShell title="Create account" footer={<>Already registered? <Link className="text-indigo-600" to="/login">Sign in</Link></>}>
      <form onSubmit={submit} className="space-y-4">
        {error && <ErrorState message={error} />}
        <Field label="Name"><Input value={form.fullName} onChange={(e) => setForm({ ...form, fullName: e.target.value })} /></Field>
        <Field label="Email"><Input type="email" required value={form.email} onChange={(e) => setForm({ ...form, email: e.target.value })} /></Field>
        <Field label="Password" hint="At least 10 characters, mixing letters with digits or symbols.">
          <Input type="password" autoComplete="new-password" required minLength={10} value={form.password} onChange={(e) => setForm({ ...form, password: e.target.value })} />
        </Field>
        <Button type="submit" loading={busy} className="w-full">Create account</Button>
      </form>
    </AuthShell>
  );
}

export function NotFound() {
  return (
    <div className="flex min-h-[60vh] flex-col items-center justify-center gap-3 text-center">
      <p className="text-5xl font-bold text-indigo-600">404</p>
      <p className="text-lg font-medium">Page not found</p>
      <Link to="/projects" className="text-sm text-indigo-600">Back to projects</Link>
    </div>
  );
}
