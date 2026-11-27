// Shapes returned by the DriftLens API (subset used by the UI).

export interface Page<T> {
  items: T[];
  total: number;
  page: number;
  size: number;
}

export interface User {
  id: number;
  email: string;
  full_name: string;
  settings: Record<string, unknown>;
}

export interface TokenPair {
  access_token: string;
  refresh_token: string;
  expires_in: number;
}

export interface Project {
  id: number;
  name: string;
  description: string;
  alert_settings: Record<string, unknown>;
  created_at: string;
}

export type Task = "binary_classification" | "multiclass_classification" | "regression";

export interface Model {
  id: number;
  name: string;
  description: string;
  model_type: string;
  task: Task;
  status: string;
  evaluation_metrics: string[];
  thresholds: Record<string, number>;
  active_version_id: number | null;
  created_at: string;
}

export interface MetricValue {
  name: string;
  value: number | null;
  reason: string | null;
}

export interface ModelVersion {
  id: number;
  model_id: number;
  version: string;
  source: "internal" | "metadata_only";
  features: string[];
  categorical_features: string[];
  target_column: string | null;
  artifact_sha256: string | null;
  training_config: Record<string, unknown>;
  metrics: { metrics?: Record<string, MetricValue> };
  parent_version_id: number | null;
  notes: string;
  created_at: string;
}

export interface Dataset {
  id: number;
  name: string;
  role: string;
  description: string;
  created_at: string;
}

export interface ColumnSchema {
  type: string;
  nullable: boolean;
  min?: number;
  max?: number;
  cardinality?: number;
  categories?: string[];
}

export interface DatasetVersion {
  id: number;
  dataset_id: number;
  version: number;
  original_filename: string;
  sha256: string;
  size_bytes: number;
  row_count: number;
  column_count: number;
  schema: Record<string, ColumnSchema>;
  target_column: string | null;
  prediction_column: string | null;
  probability_column: string | null;
  timestamp_column: string | null;
  excluded_columns: string[];
  source: string;
  lineage: Record<string, unknown>;
  created_at: string;
}

export interface DetectorResult {
  detector: string;
  detector_version: string;
  feature: string | null;
  statistic: number | null;
  threshold: number;
  p_value: number | null;
  effect_size: number | null;
  drift_detected: boolean;
  status: string;
  reference_size: number;
  current_size: number;
  decision_basis: string;
  duration_ms: number;
  interpretation: string;
  details: Record<string, unknown>;
}

export interface FeatureDrift {
  feature: string;
  kind: string;
  drift_detected: boolean;
  drift_votes: number;
  evaluated: number;
  results: DetectorResult[];
}

export interface Analysis {
  id: number;
  kind: "drift" | "performance" | "data_quality";
  model_version_id: number | null;
  reference_dataset_version_id: number | null;
  current_dataset_version_id: number | null;
  config: Record<string, unknown>;
  summary: Record<string, unknown>;
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  result: Record<string, any>;
  duration_ms: number;
  created_at: string;
}

export type ExperimentStatus = "queued" | "running" | "completed" | "failed" | "cancelled";

export interface Experiment {
  id: number;
  type: string;
  name: string;
  status: ExperimentStatus;
  progress: number;
  config: Record<string, unknown>;
  seed: number;
  model_version_id: number | null;
  dataset_version_id: number | null;
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  summary: Record<string, any>;
  error: string | null;
  started_at: string | null;
  finished_at: string | null;
  duration_ms: number | null;
  created_at: string;
}

export interface Incident {
  id: number;
  type: string;
  severity: string;
  status: string;
  title: string;
  evidence: Record<string, unknown>;
  occurrences: number;
  first_seen_at: string;
  last_seen_at: string;
}

export interface IncidentEvent {
  id: number;
  event_type: string;
  from_status: string | null;
  to_status: string | null;
  note: string;
  created_at: string;
}

export interface Recommendation {
  id: number;
  type: string;
  severity: string;
  title: string;
  status: string;
  payload: {
    evidence: string[];
    suggested_action: string;
    expected_benefit: string;
    assumptions: string[];
    limitations: string[];
    affected_features: string[];
  };
  created_at: string;
}

export interface Report {
  id: number;
  report_type: string;
  title: string;
  created_at: string;
  content: Record<string, unknown>;
}

export interface DetectorInfo {
  name: string;
  data_kind: string;
  decision_basis: string;
  default_threshold: number;
  description: string;
}

export interface PerturbationInfo {
  name: string;
  applies_to: string;
  label_policy: string;
  supports_row_severity: boolean;
  description: string;
}

export interface ReliabilityBin {
  lower: number;
  upper: number;
  count: number;
  mean_predicted: number | null;
  observed_rate: number | null;
}

export interface CalibrationProfile {
  id: number;
  model_version_id: number;
  dataset_version_id: number | null;
  status: "ok" | "unavailable";
  method: string;
  quality: "good" | "acceptable" | "poor" | null;
  threshold: number;
  seed: number;
  reference_rows: number;
  leakage_guard: { strategy?: string; detail?: string; rows?: number };
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  profile: Record<string, any>;
  reportable: boolean;
  non_reportable_reason: string | null;
  created_at: string;
}

export interface EstimateResult {
  kind: "estimated" | "unavailable";
  metric: string;
  value: number | null;
  reason?: string;
  n?: number;
  sampling_interval?: [number, number];
  calibration_allowance?: number;
  interval?: [number, number];
  confidence_level?: number;
  predicted_positive_rate?: number;
  expected_positive_rate?: number;
  expected_confusion?: Record<string, number>;
  shift_checks?: Record<string, number>;
  calibration?: Record<string, string | number>;
  assumptions?: string[];
  warnings?: string[];
}

export interface PerformanceEstimate {
  id: number;
  model_version_id: number;
  calibration_profile_id: number | null;
  source: "dataset_version" | "ingested";
  dataset_version_id: number | null;
  window_start: string | null;
  window_end: string | null;
  metric: string;
  kind: "estimated" | "unavailable";
  value: number | null;
  interval_low: number | null;
  interval_high: number | null;
  threshold: number;
  sample_size: number;
  measured_value: number | null;
  measured_rows: number;
  result: EstimateResult;
  reportable: boolean;
  non_reportable_reason: string | null;
  created_at: string;
}
