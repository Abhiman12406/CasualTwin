/**
 * Typed REST & WebSocket API client matching `backend/schemas.py` and `backend/routers/`.
 */

export interface HealthResponse {
  status: string;
  version: string;
  duckdb_connected: boolean;
  sqlite_connected: boolean;
}

export interface NodeMetadataSchema {
  name: string;
  role: string;
  controllable: boolean;
  tier: number;
  unit: string;
  bounds: [number, number] | null;
}

export interface DatasetInfo {
  dataset_id: string;
  name: string;
  description: string;
  default_scenario: string;
  scenarios: string[];
  target_var: string;
  channels: NodeMetadataSchema[];
  available_locally: boolean;
}

export interface BenchmarkRunCreateRequest {
  scenario_name?: string;
  n_steps?: number;
  dt_seconds?: number;
  seed?: number;
  auto_discover?: boolean;
}

export type DatasetSource = "synthetic" | "tep" | "cmapss" | "swat";

export interface DatasetLoadRequest {
  dataset_source?: DatasetSource;
  scenario_name?: string;
  n_steps?: number;
  seed?: number;
  fixture_path?: string | null;
  auto_discover?: boolean;
}

export interface RunSummary {
  run_id: string;
  dataset_source: string;
  scenario_name: string;
  seed: number | null;
  status: string;
  created_at: string;
  target_var: string;
  n_points: number;
  n_events: number;
  channels: NodeMetadataSchema[];
}

export interface TelemetryPoint {
  timestamp_s: number;
  values: Record<string, number>;
}

export interface DiscreteEventRecord {
  timestamp_s: number;
  event_type: string;
  severity: number;
  metadata: Record<string, unknown>;
}

export interface TelemetryResponse {
  run_id: string;
  channels: string[];
  node_metadata: Record<string, NodeMetadataSchema>;
  points: TelemetryPoint[];
  events: DiscreteEventRecord[];
  total_points: number;
}

export interface DiscoveryRequest {
  run_id: string;
  max_lag?: number;
  alpha?: number;
  min_abs_corr?: number;
  method?: "auto" | "native" | "tigramite";
  target_var?: string | null;
}

export interface GraphNodeSchema {
  id: string;
  role: string;
  controllable: boolean;
  tier: number;
  unit: string;
  bounds: [number, number] | null;
  observational_correlation: number;
  interventional_risk_reduction: number;
}

export interface GraphEdgeSchema {
  source: string;
  target: string;
  lag: number;
  weight: number;
  p_value: number;
  score: number;
}

export interface CorrelationVsInterventionSchema {
  variable: string;
  observational_correlation: number;
  interventional_risk_reduction: number;
  controllable: boolean;
}

export interface CausalGraphResponse {
  graph_id: string;
  run_id: string;
  method_used: string;
  target_var: string;
  is_dag: boolean;
  nodes: GraphNodeSchema[];
  edges: GraphEdgeSchema[];
  correlation_vs_intervention: CorrelationVsInterventionSchema[];
  created_at: string;
}

export interface InterventionRequest {
  run_id: string;
  variable: string;
  delta_pct: number;
  horizon_steps?: number;
  n_rollouts?: number;
  target_var?: string | null;
  seed?: number | null;
}

export interface TrajectorySeriesSchema {
  steps: number[];
  mean: number[];
  p05: number[];
  p50: number[];
  p95: number[];
  std: number[];
}

export interface SimulationResponse {
  audit_id: string;
  run_id: string;
  variable: string;
  delta_pct: number;
  current_value: number;
  intervened_value: number;
  target_var: string;
  horizon_steps: number;
  n_rollouts: number;
  baseline_final_risk: number;
  intervened_final_risk: number;
  risk_reduction: number;
  relative_risk_ratio: number;
  e_value: number;
  baseline_trajectory: TrajectorySeriesSchema;
  intervened_trajectory: TrajectorySeriesSchema;
  all_baseline: Record<string, TrajectorySeriesSchema>;
  all_intervened: Record<string, TrajectorySeriesSchema>;
  mutilated_edges_removed: [string, string][];
}

export interface RecommendRequest {
  run_id: string;
  safety_threshold?: number;
  horizon_steps?: number;
  n_rollouts?: number;
  target_var?: string | null;
  seed?: number;
}

export interface RecourseCandidateSchema {
  variable: string;
  delta_pct: number;
  current_value: number;
  target_value: number;
  predicted_risk: number;
  risk_reduction: number;
  feasible: boolean;
}

export interface RecommendResponse {
  run_id: string;
  feasible: boolean;
  variable: string;
  interventions: Record<string, number>;
  delta_pct: number;
  delta_abs: number;
  current_value: number;
  target_value: number;
  baseline_risk: number;
  predicted_risk: number;
  risk_reduction: number;
  safety_threshold: number;
  evaluated_candidates: RecourseCandidateSchema[];
}

export interface ExplainRequest {
  run_id: string;
  safety_threshold?: number;
  horizon_steps?: number;
  n_placebo_trials?: number;
  n_sensitivity_trials?: number;
  target_var?: string | null;
  seed?: number;
}

export interface SpuriousCorrelateSchema {
  variable: string;
  observational_correlation: number;
  interventional_risk_reduction: number;
}

export interface ExplainResponse {
  run_id: string;
  summary: string;
  root_cause_variable: string;
  target_var: string;
  causal_paths: string[][];
  spurious_correlates: SpuriousCorrelateSchema[];
  baseline_risk: number;
  intervened_risk: number;
  risk_reduction: number;
  placebo_effect: number;
  placebo_passed: boolean;
  confounder_sensitivity_score: number;
  confounder_mean_effect: number;
  confounder_std_effect: number;
  confounder_passed: boolean;
  risk_ratio: number;
  e_value: number;
  all_checks_passed: boolean;
}

export interface InterventionAuditSchema {
  audit_id: string;
  run_id: string;
  variable: string;
  delta_pct: number;
  baseline_risk: number;
  predicted_risk: number;
  e_value: number | null;
  placebo_effect: number | null;
  created_at: string;
}

export interface WsStreamEventItem {
  timestamp_s: number;
  event_type: string;
  severity: number;
}

export interface WsTelemetryFrame {
  type: "telemetry_frame";
  run_id: string;
  index: number;
  total_frames: number;
  timestamp_s: number;
  values: Record<string, number>;
  events: WsStreamEventItem[];
}

export interface WsStreamComplete {
  type: "stream_complete";
  run_id: string;
  frames_sent: number;
}

export interface WsErrorMessage {
  type: "error";
  detail: string;
}

export type WsServerMessage = WsTelemetryFrame | WsStreamComplete | WsErrorMessage;

export type StreamConnectionStatus =
  | "idle"
  | "connecting"
  | "live"
  | "completed"
  | "reconnecting"
  | "polling"
  | "error";

export class ApiError extends Error {
  status: number;
  detail: string;

  constructor(status: number, detail: string) {
    super(`API Error (${status}): ${detail}`);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
  }
}

export function getApiBaseUrl(): string {
  const configured = process.env.NEXT_PUBLIC_API_BASE_URL;
  if (configured && configured.trim().length > 0) {
    return configured.replace(/\/+$/, "");
  }
  if (typeof window !== "undefined") {
    const host = window.location.hostname || "localhost";
    const protocol = window.location.protocol === "https:" ? "https:" : "http:";
    return `${protocol}//${host}:8000`;
  }
  return "http://localhost:8000";
}

export function getWsBaseUrl(): string {
  const configured = process.env.NEXT_PUBLIC_WS_BASE_URL;
  if (configured && configured.trim().length > 0) {
    return configured.replace(/\/+$/, "");
  }
  const httpBase = getApiBaseUrl();
  if (httpBase.startsWith("https://")) {
    return `wss://${httpBase.slice("https://".length)}`;
  }
  if (httpBase.startsWith("http://")) {
    return `ws://${httpBase.slice("http://".length)}`;
  }
  return httpBase;
}

async function parseErrorDetail(res: Response): Promise<string> {
  try {
    const body = (await res.json()) as {
      detail?: string | Array<{ msg?: string; loc?: Array<string | number> }>;
    };
    if (typeof body.detail === "string") {
      return body.detail;
    }
    if (Array.isArray(body.detail)) {
      return body.detail
        .map((item) => {
          const loc = item.loc ? item.loc.join(".") : "";
          return loc ? `${loc}: ${item.msg ?? "invalid"}` : (item.msg ?? "invalid");
        })
        .join("; ");
    }
  } catch {
    // ignore JSON parse failure on non-JSON error bodies
  }
  return res.statusText || "Request failed";
}

async function requestJson<T>(
  path: string,
  init: RequestInit = {},
): Promise<T> {
  const url = `${getApiBaseUrl()}${path}`;
  const headers = new Headers(init.headers);
  if (init.body && !(init.body instanceof FormData) && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }

  const res = await fetch(url, {
    ...init,
    headers,
    cache: "no-store",
  });

  if (!res.ok) {
    const detail = await parseErrorDetail(res);
    throw new ApiError(res.status, detail);
  }
  return (await res.json()) as T;
}

export async function getHealth(signal?: AbortSignal): Promise<HealthResponse> {
  return requestJson<HealthResponse>("/api/health", { signal });
}

export async function listDatasets(signal?: AbortSignal): Promise<DatasetInfo[]> {
  return requestJson<DatasetInfo[]>("/api/datasets", { signal });
}

export async function listRuns(signal?: AbortSignal): Promise<RunSummary[]> {
  return requestJson<RunSummary[]>("/api/runs", { signal });
}

export async function getRun(runId: string, signal?: AbortSignal): Promise<RunSummary> {
  return requestJson<RunSummary>(`/api/runs/${encodeURIComponent(runId)}`, { signal });
}

export async function createBenchmarkRun(
  payload: BenchmarkRunCreateRequest = {},
  signal?: AbortSignal,
): Promise<RunSummary> {
  return requestJson<RunSummary>("/api/runs/benchmark", {
    method: "POST",
    body: JSON.stringify(payload),
    signal,
  });
}

export async function loadDatasetRun(
  payload: DatasetLoadRequest,
  signal?: AbortSignal,
): Promise<RunSummary> {
  return requestJson<RunSummary>("/api/runs/load", {
    method: "POST",
    body: JSON.stringify(payload),
    signal,
  });
}

export interface UploadRunParams {
  file: File;
  scenario_name?: string;
  target_var?: string;
  timestamp_col?: string;
  column_roles?: Record<string, string>;
}

export async function uploadCustomRun(
  params: UploadRunParams,
  signal?: AbortSignal,
): Promise<RunSummary> {
  const form = new FormData();
  form.append("file", params.file);
  if (params.scenario_name) {
    form.append("scenario_name", params.scenario_name);
  }
  if (params.target_var) {
    form.append("target_var", params.target_var);
  }
  if (params.timestamp_col) {
    form.append("timestamp_col", params.timestamp_col);
  }
  if (params.column_roles && Object.keys(params.column_roles).length > 0) {
    form.append("column_roles_json", JSON.stringify(params.column_roles));
  }
  return requestJson<RunSummary>("/api/runs/upload", {
    method: "POST",
    body: form,
    signal,
  });
}

export interface TelemetryQueryParams {
  start_s?: number;
  end_s?: number;
  channels?: string[];
  limit?: number;
}

export async function getTelemetry(
  runId: string,
  params: TelemetryQueryParams = {},
  signal?: AbortSignal,
): Promise<TelemetryResponse> {
  const qs = new URLSearchParams();
  if (params.start_s !== undefined) qs.set("start_s", String(params.start_s));
  if (params.end_s !== undefined) qs.set("end_s", String(params.end_s));
  if (params.channels && params.channels.length > 0) {
    qs.set("channels", params.channels.join(","));
  }
  if (params.limit !== undefined) qs.set("limit", String(params.limit));
  const query = qs.toString();
  const suffix = query ? `?${query}` : "";
  return requestJson<TelemetryResponse>(
    `/api/telemetry/${encodeURIComponent(runId)}${suffix}`,
    { signal },
  );
}

export async function discoverGraph(
  payload: DiscoveryRequest,
  signal?: AbortSignal,
): Promise<CausalGraphResponse> {
  return requestJson<CausalGraphResponse>("/api/discover", {
    method: "POST",
    body: JSON.stringify(payload),
    signal,
  });
}

export async function getGraph(
  runId: string,
  signal?: AbortSignal,
): Promise<CausalGraphResponse> {
  return requestJson<CausalGraphResponse>(`/api/graph/${encodeURIComponent(runId)}`, {
    signal,
  });
}

export async function simulateIntervention(
  payload: InterventionRequest,
  signal?: AbortSignal,
): Promise<SimulationResponse> {
  return requestJson<SimulationResponse>("/api/simulate", {
    method: "POST",
    body: JSON.stringify(payload),
    signal,
  });
}

export async function listAudits(
  runId: string,
  signal?: AbortSignal,
): Promise<InterventionAuditSchema[]> {
  return requestJson<InterventionAuditSchema[]>(
    `/api/audits/${encodeURIComponent(runId)}`,
    { signal },
  );
}

export async function recommendRecourse(
  payload: RecommendRequest,
  signal?: AbortSignal,
): Promise<RecommendResponse> {
  return requestJson<RecommendResponse>("/api/recommend", {
    method: "POST",
    body: JSON.stringify(payload),
    signal,
  });
}

export async function explainRun(
  payload: ExplainRequest,
  signal?: AbortSignal,
): Promise<ExplainResponse> {
  return requestJson<ExplainResponse>("/api/explain", {
    method: "POST",
    body: JSON.stringify(payload),
    signal,
  });
}

export interface StreamTelemetryOptions {
  intervalMs?: number;
  startIdx?: number;
  stepSize?: number;
  maxFrames?: number;
  maxReconnectAttempts?: number;
  onFrame: (frame: WsTelemetryFrame) => void;
  onComplete?: (summary: WsStreamComplete) => void;
  onStatusChange?: (status: StreamConnectionStatus) => void;
  onError?: (detail: string) => void;
}

/**
 * Connect to `/ws/stream/{run_id}` with automatic reconnect backoff and REST polling fallback.
 */
export function connectTelemetryStream(
  runId: string,
  options: StreamTelemetryOptions,
): { close: () => void } {
  let closedByCaller = false;
  let completed = false;
  let socket: WebSocket | null = null;
  let reconnectTimer: ReturnType<typeof setTimeout> | null = null;
  let pollTimer: ReturnType<typeof setInterval> | null = null;
  let reconnectAttempts = 0;
  let lastIndex = Math.max(0, options.startIdx ?? 0);
  const maxReconnects = options.maxReconnectAttempts ?? 2;
  const stepSize = Math.max(1, options.stepSize ?? 1);
  const intervalMs = Math.max(20, options.intervalMs ?? 120);

  const setStatus = (next: StreamConnectionStatus) => {
    options.onStatusChange?.(next);
  };

  const stopTimers = () => {
    if (reconnectTimer !== null) {
      clearTimeout(reconnectTimer);
      reconnectTimer = null;
    }
    if (pollTimer !== null) {
      clearInterval(pollTimer);
      pollTimer = null;
    }
  };

  const startPollingFallback = async () => {
    if (closedByCaller || completed) return;
    setStatus("polling");
    try {
      const telemetry = await getTelemetry(runId);
      if (closedByCaller) return;
      const points = telemetry.points;
      let cursor = lastIndex;
      pollTimer = setInterval(() => {
        if (closedByCaller || cursor >= points.length) {
          stopTimers();
          if (!closedByCaller) {
            completed = true;
            setStatus("completed");
            options.onComplete?.({
              type: "stream_complete",
              run_id: runId,
              frames_sent: Math.max(0, cursor - (options.startIdx ?? 0)),
            });
          }
          return;
        }
        const pt = points[cursor];
        const bucket = Math.round(pt.timestamp_s);
        const frameEvents = telemetry.events
          .filter((ev) => Math.round(ev.timestamp_s) === bucket)
          .map((ev) => ({
            timestamp_s: ev.timestamp_s,
            event_type: ev.event_type,
            severity: ev.severity,
          }));
        options.onFrame({
          type: "telemetry_frame",
          run_id: runId,
          index: cursor,
          total_frames: points.length,
          timestamp_s: pt.timestamp_s,
          values: pt.values,
          events: frameEvents,
        });
        lastIndex = cursor + stepSize;
        cursor = lastIndex;
      }, intervalMs);
    } catch (err) {
      setStatus("error");
      options.onError?.(err instanceof Error ? err.message : "REST fallback failed");
    }
  };

  const openSocket = (startAt: number) => {
    if (closedByCaller || completed) return;
    const qs = new URLSearchParams({
      interval_ms: String(intervalMs),
      start_idx: String(startAt),
      step_size: String(stepSize),
    });
    if (options.maxFrames !== undefined) {
      qs.set("max_frames", String(options.maxFrames));
    }

    const wsUrl = `${getWsBaseUrl()}/ws/stream/${encodeURIComponent(runId)}?${qs.toString()}`;
    setStatus(reconnectAttempts > 0 ? "reconnecting" : "connecting");

    try {
      socket = new WebSocket(wsUrl);
    } catch {
      void startPollingFallback();
      return;
    }

    socket.onopen = () => {
      if (closedByCaller) {
        socket?.close();
        return;
      }
      reconnectAttempts = 0;
      setStatus("live");
    };

    socket.onmessage = (event: MessageEvent<string>) => {
      if (closedByCaller) return;
      let msg: WsServerMessage;
      try {
        msg = JSON.parse(event.data) as WsServerMessage;
      } catch {
        return;
      }
      if (msg.type === "telemetry_frame") {
        lastIndex = msg.index + stepSize;
        options.onFrame(msg);
      } else if (msg.type === "stream_complete") {
        completed = true;
        setStatus("completed");
        options.onComplete?.(msg);
      } else if (msg.type === "error") {
        completed = true;
        setStatus("error");
        options.onError?.(msg.detail);
      }
    };

    socket.onerror = () => {
      // handled in onclose
    };

    socket.onclose = (ev) => {
      if (closedByCaller || completed) return;
      if (ev.code === 1000) {
        completed = true;
        setStatus("completed");
        return;
      }
      if (reconnectAttempts < maxReconnects) {
        reconnectAttempts += 1;
        setStatus("reconnecting");
        reconnectTimer = setTimeout(() => {
          openSocket(lastIndex);
        }, 500 * reconnectAttempts);
      } else {
        void startPollingFallback();
      }
    };
  };

  openSocket(lastIndex);

  return {
    close: () => {
      closedByCaller = true;
      stopTimers();
      if (socket && socket.readyState <= WebSocket.OPEN) {
        socket.close(1000, "Client closed");
      }
      socket = null;
    },
  };
}
