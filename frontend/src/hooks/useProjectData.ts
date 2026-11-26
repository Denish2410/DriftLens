import { useQuery } from "@tanstack/react-query";
import { useParams } from "react-router-dom";
import { api } from "../api/client";
import type { DetectorInfo, Experiment, PerturbationInfo, Project } from "../types/api";

export interface DatasetVersionOption {
  id: number;
  dataset_id: number;
  dataset_name: string;
  role: string;
  version: number;
  row_count: number;
  source: string;
  target_column: string | null;
  columns: string[];
  label: string;
}

export interface ModelVersionOption {
  id: number;
  model_id: number;
  model_name: string;
  task: string;
  version: string;
  source: string;
  features: string[];
  target_column: string | null;
  label: string;
}

export function useProjectId(): number {
  const { projectId } = useParams();
  return Number(projectId);
}

export function useProject() {
  const pid = useProjectId();
  return useQuery({
    queryKey: ["project", pid],
    enabled: Number.isFinite(pid),
    queryFn: () => api.get<Project>(`/projects/${pid}`),
  });
}

export function useDatasetVersions() {
  const pid = useProjectId();
  return useQuery({
    queryKey: ["dataset-versions", pid],
    queryFn: () => api.get<DatasetVersionOption[]>(`/projects/${pid}/datasets/versions/all`),
  });
}

export function useModelVersions() {
  const pid = useProjectId();
  return useQuery({
    queryKey: ["model-versions", pid],
    queryFn: () => api.get<ModelVersionOption[]>(`/projects/${pid}/models/versions/all`),
  });
}

export function useDetectors() {
  return useQuery({ queryKey: ["detectors"], queryFn: () => api.get<DetectorInfo[]>("/catalog/detectors"), staleTime: Infinity });
}

export function usePerturbations() {
  return useQuery({
    queryKey: ["perturbations"],
    queryFn: () => api.get<PerturbationInfo[]>("/catalog/perturbations"),
    staleTime: Infinity,
  });
}

/** Poll an experiment until it reaches a terminal state. */
export function useExperiment(experimentId: number | null) {
  const pid = useProjectId();
  return useQuery({
    queryKey: ["experiment", pid, experimentId],
    enabled: experimentId !== null,
    queryFn: () => api.get<Experiment>(`/projects/${pid}/experiments/${experimentId}`),
    refetchInterval: (q) => (q.state.data && ["queued", "running"].includes(q.state.data.status) ? 1500 : false),
  });
}
