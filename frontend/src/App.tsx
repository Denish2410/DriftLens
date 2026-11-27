import { Navigate, Route, Routes } from "react-router-dom";
import { AppLayout } from "./layouts/AppLayout";
import { DocsPage, SettingsPage } from "./pages/Account";
import { DatasetDetail, DatasetStudio } from "./pages/Datasets";
import { EstimatedPerformancePage } from "./pages/Estimation";
import { ExperimentDetail, ExperimentHistory, VulnerabilityExplorer } from "./pages/Experiments";
import { DetectorArena, ExplainabilityLab, ForecastingLab, RetrainingStudio, SimulationLab, StressLab } from "./pages/Labs";
import { ModelDetail, ModelRegistry } from "./pages/Models";
import { DataQualityPage, DriftExplorer, PerformancePage } from "./pages/Monitoring";
import { IncidentsPage, ReportsPage } from "./pages/Operations";
import { OverviewPage, Projects } from "./pages/Projects";
import { Landing, Login, NotFound, Register } from "./pages/Public";

export function App() {
  return (
    <Routes>
      <Route path="/" element={<Landing />} />
      <Route path="/login" element={<Login />} />
      <Route path="/register" element={<Register />} />
      <Route element={<AppLayout />}>
        <Route path="/projects" element={<Projects />} />
        <Route path="/settings" element={<SettingsPage />} />
        <Route path="/docs" element={<DocsPage />} />
        <Route path="/p/:projectId">
          <Route index element={<Navigate to="overview" replace />} />
          <Route path="overview" element={<OverviewPage />} />
          <Route path="models" element={<ModelRegistry />} />
          <Route path="models/:modelId" element={<ModelDetail />} />
          <Route path="models/:modelId/versions" element={<ModelDetail />} />
          <Route path="datasets" element={<DatasetStudio />} />
          <Route path="datasets/:datasetId" element={<DatasetDetail />} />
          <Route path="drift" element={<DriftExplorer />} />
          <Route path="performance" element={<PerformancePage />} />
          <Route path="performance/estimated" element={<EstimatedPerformancePage />} />
          <Route path="quality" element={<DataQualityPage />} />
          <Route path="simulation" element={<SimulationLab />} />
          <Route path="stress" element={<StressLab />} />
          <Route path="vulnerability" element={<VulnerabilityExplorer />} />
          <Route path="explainability" element={<ExplainabilityLab />} />
          <Route path="forecasting" element={<ForecastingLab />} />
          <Route path="arena" element={<DetectorArena />} />
          <Route path="retraining" element={<RetrainingStudio />} />
          <Route path="experiments" element={<ExperimentHistory />} />
          <Route path="experiments/:experimentId" element={<ExperimentDetail />} />
          <Route path="incidents" element={<IncidentsPage />} />
          <Route path="reports" element={<ReportsPage />} />
        </Route>
        <Route path="*" element={<NotFound />} />
      </Route>
    </Routes>
  );
}
