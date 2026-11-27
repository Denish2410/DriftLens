import clsx from "clsx";
import {
  Activity,
  AlertOctagon,
  BarChart3,
  BookOpen,
  Boxes,
  Brain,
  Database,
  FileText,
  FlaskConical,
  Gauge,
  GitCompare,
  Grid3x3,
  History,
  LayoutDashboard,
  LogOut,
  Menu,
  Moon,
  RefreshCcw,
  Settings,
  ShieldCheck,
  Sigma,
  Sun,
  Swords,
  TrendingUp,
  Zap,
} from "lucide-react";
import { useEffect, useState } from "react";
import { Link, NavLink, Outlet, useNavigate, useParams } from "react-router-dom";
import { Spinner } from "../components/ui";
import { useAuth } from "../hooks/useAuth";
import { useProject } from "../hooks/useProjectData";

const NAV: { to: string; label: string; icon: typeof Gauge; end?: boolean }[] = [
  { to: "overview", label: "Overview", icon: LayoutDashboard },
  { to: "models", label: "Model registry", icon: Boxes },
  { to: "datasets", label: "Dataset studio", icon: Database },
  { to: "drift", label: "Drift explorer", icon: Activity },
  { to: "performance", label: "Performance", icon: Gauge, end: true },
  { to: "performance/estimated", label: "Estimated performance", icon: Sigma },
  { to: "quality", label: "Data quality", icon: ShieldCheck },
  { to: "simulation", label: "Simulation lab", icon: FlaskConical },
  { to: "stress", label: "Stress testing", icon: Zap },
  { to: "vulnerability", label: "Vulnerabilities", icon: Grid3x3 },
  { to: "explainability", label: "Explainability", icon: Brain },
  { to: "forecasting", label: "Forecasting", icon: TrendingUp },
  { to: "arena", label: "Detector Arena", icon: Swords },
  { to: "retraining", label: "Retraining", icon: RefreshCcw },
  { to: "experiments", label: "Experiments", icon: History },
  { to: "incidents", label: "Incidents", icon: AlertOctagon },
  { to: "reports", label: "Reports", icon: FileText },
];

export function useTheme(): [string, () => void] {
  const [theme, setTheme] = useState<string>(() => {
    try {
      return localStorage.getItem("driftlens.theme") ?? "light";
    } catch {
      return "light";
    }
  });
  useEffect(() => {
    document.documentElement.classList.toggle("dark", theme === "dark");
    try {
      localStorage.setItem("driftlens.theme", theme);
    } catch {
      /* ignore */
    }
  }, [theme]);
  return [theme, () => setTheme((t) => (t === "dark" ? "light" : "dark"))];
}

export function AppLayout() {
  const { user, loading, logout } = useAuth();
  const { projectId } = useParams();
  const project = useProject();
  const navigate = useNavigate();
  const [open, setOpen] = useState(false);
  const [theme, toggle] = useTheme();

  useEffect(() => {
    if (!loading && !user) navigate("/login", { replace: true });
  }, [loading, user, navigate]);

  if (loading || !user) return <Spinner label="Checking session…" />;

  return (
    <div className="flex min-h-screen">
      <aside
        className={clsx(
          "fixed inset-y-0 left-0 z-40 w-64 transform border-r border-slate-200 bg-white p-4 transition dark:border-slate-800 dark:bg-slate-900 lg:static lg:translate-x-0",
          open ? "translate-x-0" : "-translate-x-full",
        )}
      >
        <Link to="/projects" className="mb-6 flex items-center gap-2 text-lg font-semibold">
          <BarChart3 className="h-6 w-6 text-indigo-600" aria-hidden /> DriftLens
        </Link>
        {projectId && (
          <>
            <p className="mb-2 truncate px-2 text-xs font-semibold uppercase tracking-wide text-slate-500">
              {project.data?.name ?? "Project"}
            </p>
            <nav aria-label="Project navigation" className="flex flex-col gap-0.5">
              {NAV.map(({ to, label, icon: Icon, end }) => (
                <NavLink
                  key={to}
                  to={`/p/${projectId}/${to}`}
                  end={end}
                  onClick={() => setOpen(false)}
                  className={({ isActive }) =>
                    clsx(
                      "flex items-center gap-2.5 rounded-lg px-2 py-1.5 text-sm",
                      isActive
                        ? "bg-indigo-50 font-medium text-indigo-700 dark:bg-indigo-950/60 dark:text-indigo-300"
                        : "text-slate-600 hover:bg-slate-100 dark:text-slate-300 dark:hover:bg-slate-800",
                    )
                  }
                >
                  <Icon className="h-4 w-4" aria-hidden /> {label}
                </NavLink>
              ))}
            </nav>
          </>
        )}
        <div className="mt-6 flex flex-col gap-0.5 border-t border-slate-200 pt-4 text-sm dark:border-slate-800">
          <NavLink to="/projects" className="flex items-center gap-2.5 rounded-lg px-2 py-1.5 hover:bg-slate-100 dark:hover:bg-slate-800"><GitCompare className="h-4 w-4" aria-hidden /> All projects</NavLink>
          <NavLink to="/settings" className="flex items-center gap-2.5 rounded-lg px-2 py-1.5 hover:bg-slate-100 dark:hover:bg-slate-800"><Settings className="h-4 w-4" aria-hidden /> Settings</NavLink>
          <NavLink to="/docs" className="flex items-center gap-2.5 rounded-lg px-2 py-1.5 hover:bg-slate-100 dark:hover:bg-slate-800"><BookOpen className="h-4 w-4" aria-hidden /> Docs &amp; SDK</NavLink>
        </div>
      </aside>
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="flex items-center justify-between border-b border-slate-200 bg-white px-4 py-3 dark:border-slate-800 dark:bg-slate-900">
          <button className="lg:hidden" aria-label="Toggle navigation" onClick={() => setOpen((o) => !o)}>
            <Menu className="h-5 w-5" />
          </button>
          <div className="flex-1" />
          <div className="flex items-center gap-3 text-sm">
            <button aria-label="Toggle dark mode" onClick={toggle} className="rounded-lg p-2 hover:bg-slate-100 dark:hover:bg-slate-800">
              {theme === "dark" ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
            </button>
            <span className="hidden text-slate-500 sm:inline">{user.email}</span>
            <button onClick={() => logout().then(() => navigate("/login"))} className="flex items-center gap-1 rounded-lg px-2 py-1.5 hover:bg-slate-100 dark:hover:bg-slate-800">
              <LogOut className="h-4 w-4" aria-hidden /> Sign out
            </button>
          </div>
        </header>
        <main className="mx-auto w-full max-w-7xl flex-1 p-4 sm:p-6">
          <Outlet />
        </main>
      </div>
    </div>
  );
}
