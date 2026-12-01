import { afterEach, describe, expect, it, vi } from "vitest";
import {
  ApiError,
  connectTelemetryStream,
  getTelemetry,
  simulateIntervention,
  uploadCustomRun,
  type WsTelemetryFrame,
} from "@/lib/api";

describe("CausalTwin API client", () => {
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it("serializes telemetry query parameters properly", async () => {
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(
        JSON.stringify({
          run_id: "demo-1",
          channels: ["Actuator_X", "Failure_Risk"],
          node_metadata: {},
          points: [],
          events: [],
          total_points: 0,
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      ),
    );
    vi.stubGlobal("fetch", fetchMock);

    await getTelemetry("demo-1", {
      start_s: 10,
      end_s: 50,
      channels: ["Actuator_X", "Failure_Risk"],
      limit: 40,
    });

    const calledUrl = String(fetchMock.mock.calls[0][0]);
    expect(calledUrl).toContain("/api/telemetry/demo-1?");
    expect(calledUrl).toContain("start_s=10");
    expect(calledUrl).toContain("end_s=50");
    expect(calledUrl).toContain("channels=Actuator_X%2CFailure_Risk");
    expect(calledUrl).toContain("limit=40");
  });

  it("parses FastAPI error details into ApiError", async () => {
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(
        JSON.stringify({
          detail: [{ loc: ["body", "delta_pct"], msg: "Input should be >= -90" }],
        }),
        { status: 422, headers: { "Content-Type": "application/json" } },
      ),
    );
    vi.stubGlobal("fetch", fetchMock);

    await expect(
      simulateIntervention({
        run_id: "demo-1",
        variable: "Actuator_X",
        delta_pct: -150,
      }),
    ).rejects.toThrowError(ApiError);
  });

  it("streams telemetry frames over WebSocket and completes cleanly", async () => {
    const sockets: Array<{
      url: string;
      onopen: (() => void) | null;
      onmessage: ((ev: MessageEvent<string>) => void) | null;
      close: () => void;
    }> = [];

    class MockWebSocket {
      static OPEN = 1;
      readyState = 1;
      onopen: (() => void) | null = null;
      onmessage: ((ev: MessageEvent<string>) => void) | null = null;
      onerror: (() => void) | null = null;
      onclose: ((ev: CloseEvent) => void) | null = null;
      url: string;

      constructor(url: string) {
        this.url = url;
        sockets.push(this);
      }

      close() {
        this.readyState = 3;
      }
    }

    vi.stubGlobal("WebSocket", MockWebSocket);

    const frames: number[] = [];
    const statuses: string[] = [];
    let completedSent = 0;

    const handle = connectTelemetryStream("demo-1", {
      onStatusChange: (s) => statuses.push(s),
      onFrame: (f) => frames.push(f.timestamp_s),
      onComplete: (summary) => {
        completedSent = summary.frames_sent;
      },
    });

    expect(sockets).toHaveLength(1);
    sockets[0].onopen?.();
    sockets[0].onmessage?.({
      data: JSON.stringify({
        type: "telemetry_frame",
        run_id: "demo-1",
        index: 0,
        total_frames: 2,
        timestamp_s: 0,
        values: { Actuator_X: 60, Failure_Risk: 0.25 },
        events: [],
      }),
    } as MessageEvent<string>);
    sockets[0].onmessage?.({
      data: JSON.stringify({
        type: "stream_complete",
        run_id: "demo-1",
        frames_sent: 1,
      }),
    } as MessageEvent<string>);

    expect(frames).toEqual([0]);
    expect(completedSent).toBe(1);
    expect(statuses).toEqual(["connecting", "live", "completed"]);
    handle.close();
  });

  it("falls back to REST polling when WebSocket fails and closes", async () => {
    vi.useFakeTimers();

    const sockets: Array<{
      onclose: ((ev: CloseEvent) => void) | null;
      close: () => void;
    }> = [];

    class FailingWebSocket {
      static OPEN = 1;
      readyState = 1;
      onopen: (() => void) | null = null;
      onmessage: ((ev: MessageEvent<string>) => void) | null = null;
      onerror: (() => void) | null = null;
      onclose: ((ev: CloseEvent) => void) | null = null;

      constructor() {
        sockets.push(this);
      }

      close() {
        this.readyState = 3;
      }
    }

    const fetchMock = vi.fn().mockResolvedValue(
      new Response(
        JSON.stringify({
          run_id: "demo-1",
          channels: ["Actuator_X", "Failure_Risk"],
          node_metadata: {},
          points: [
            { timestamp_s: 0, values: { Actuator_X: 50, Failure_Risk: 0.1 } },
            { timestamp_s: 2, values: { Actuator_X: 75, Failure_Risk: 0.8 } },
          ],
          events: [{ timestamp_s: 2, event_type: "valve_trip", severity: 0.9, metadata: {} }],
          total_points: 2,
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      ),
    );

    vi.stubGlobal("WebSocket", FailingWebSocket);
    vi.stubGlobal("fetch", fetchMock);

    const statuses: string[] = [];
    const frames: WsTelemetryFrame[] = [];
    let completedFrames = -1;

    const handle = connectTelemetryStream("demo-1", {
      intervalMs: 50,
      maxReconnectAttempts: 1,
      onStatusChange: (s) => statuses.push(s),
      onFrame: (f) => frames.push(f),
      onComplete: (summary) => {
        completedFrames = summary.frames_sent;
      },
    });

    expect(sockets).toHaveLength(1);
    sockets[0].onclose?.({ code: 1006 } as CloseEvent);
    expect(statuses).toEqual(["connecting", "reconnecting"]);

    await vi.advanceTimersByTimeAsync(500);
    expect(sockets).toHaveLength(2);

    sockets[1].onclose?.({ code: 1006 } as CloseEvent);
    await vi.advanceTimersByTimeAsync(0);
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(String(fetchMock.mock.calls[0][0])).toContain("/api/telemetry/demo-1");

    await vi.advanceTimersByTimeAsync(50);
    await vi.advanceTimersByTimeAsync(50);
    await vi.advanceTimersByTimeAsync(50);

    expect(frames).toHaveLength(2);
    expect(frames[0].timestamp_s).toBe(0);
    expect(frames[0].events).toEqual([]);
    expect(frames[1].timestamp_s).toBe(2);
    expect(frames[1].events).toEqual([
      { timestamp_s: 2, event_type: "valve_trip", severity: 0.9 },
    ]);
    expect(completedFrames).toBe(2);
    expect(statuses).toEqual([
      "connecting",
      "reconnecting",
      "reconnecting",
      "polling",
      "completed",
    ]);

    handle.close();
  });

  it("serializes FormData and column_roles_json in uploadCustomRun", async () => {
    const mockSummary = {
      run_id: "custom-1",
      dataset_source: "custom_csv",
      scenario_name: "boiler_test",
      seed: null,
      status: "ready",
      created_at: "2026-12-01T00:00:00Z",
      target_var: "Failure_Risk",
      n_points: 2,
      n_events: 0,
      channels: [],
    };
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(JSON.stringify(mockSummary), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      }),
    );
    vi.stubGlobal("fetch", fetchMock);

    const file = new File(["t,Actuator_X,Failure_Risk\n0,50,0.1\n"], "plant.csv", {
      type: "text/csv",
    });

    const res = await uploadCustomRun({
      file,
      scenario_name: "boiler_test",
      target_var: "Failure_Risk",
      timestamp_col: "t",
      column_roles: {
        Actuator_X: "actuator",
        Failure_Risk: "failure",
      },
    });

    expect(res.run_id).toBe("custom-1");
    expect(fetchMock).toHaveBeenCalledTimes(1);

    const [calledUrl, init] = fetchMock.mock.calls[0] as [string, RequestInit];
    expect(calledUrl).toContain("/api/runs/upload");
    expect(init.method).toBe("POST");
    expect(init.body).toBeInstanceOf(FormData);
    expect(new Headers(init.headers).has("Content-Type")).toBe(false);

    const form = init.body as FormData;
    const uploadedFile = form.get("file") as File;
    expect(uploadedFile).toBeInstanceOf(File);
    expect(uploadedFile.name).toBe("plant.csv");
    expect(form.get("scenario_name")).toBe("boiler_test");
    expect(form.get("target_var")).toBe("Failure_Risk");
    expect(form.get("timestamp_col")).toBe("t");
    expect(form.get("column_roles_json")).toBe(
      JSON.stringify({ Actuator_X: "actuator", Failure_Risk: "failure" }),
    );
  });
});
