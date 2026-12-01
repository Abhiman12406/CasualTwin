# Database & Benchmark Dataset Integration Plan (from `RESEARCH/` & `dataset.md`)

## 1. Objective
Integrate the **analytical storage layer** (DuckDB + SQLite) and the **benchmark datasets** cataloged in [`RESEARCH/`](../RESEARCH) and [`dataset.md`](../dataset.md) into the full-stack CausalTwin platform so users can:
1. Persist and query high-frequency multi-channel telemetry and discrete events in **DuckDB**.
2. Persist run metadata, discovered dynamic DAGs, counterfactual simulation rollouts, and minimal recourse audit logs in **SQLite**.
3. Load, normalize, and run CausalTwin on **real/benchmark datasets** (Tennessee Eastman Process, SWaT, NASA C-MAPSS, and custom CSV/JSON uploads) alongside the built-in Synthetic SCM Sandbox.

---

## 2. Storage Architecture (`DuckDB` + `SQLite`)

### A. DuckDB (`data/causaltwin_telemetry.duckdb`) — Analytical Time-Series Store
Handles high-volume continuous telemetry, discrete event streams, and fast windowed SQL queries for causal discovery and chart rendering.

```sql
-- Continuous multi-channel telemetry (long or wide schema)
CREATE TABLE IF NOT EXISTS telemetry_points (
    run_id        VARCHAR NOT NULL,
    timestamp_s   DOUBLE NOT NULL,
    channel       VARCHAR NOT NULL,
    value         DOUBLE NOT NULL,
    is_controllable BOOLEAN DEFAULT FALSE
);
CREATE INDEX IF NOT EXISTS idx_telemetry_run_ts ON telemetry_points (run_id, timestamp_s);

-- Asynchronous discrete point-process events (valve trips, alerts, deployments)
CREATE TABLE IF NOT EXISTS discrete_events (
    run_id        VARCHAR NOT NULL,
    timestamp_s   DOUBLE NOT NULL,
    event_type    VARCHAR NOT NULL,
    severity      DOUBLE DEFAULT 1.0,
    metadata_json VARCHAR
);
```

### B. SQLite (`data/causaltwin_meta.db`) — Operational Metadata & Audit Store
Handles transactional run state, discovered DAG snapshots, and intervention audit trails.

```sql
CREATE TABLE IF NOT EXISTS runs (
    run_id         TEXT PRIMARY KEY,
    dataset_source TEXT NOT NULL,   -- 'synthetic' | 'tep' | 'swat' | 'cmapss' | 'upload'
    scenario_name  TEXT NOT NULL,
    seed           INTEGER,
    status         TEXT NOT NULL,   -- 'created' | 'discovered' | 'ready'
    created_at     TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS causal_graphs (
    graph_id       TEXT PRIMARY KEY,
    run_id         TEXT NOT NULL REFERENCES runs(run_id),
    nodes_json     TEXT NOT NULL,
    edges_json     TEXT NOT NULL,
    metrics_json   TEXT NOT NULL,   -- correlation vs interventional risk reduction
    created_at     TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS intervention_audits (
    audit_id       TEXT PRIMARY KEY,
    run_id         TEXT NOT NULL REFERENCES runs(run_id),
    variable       TEXT NOT NULL,
    delta_pct      REAL NOT NULL,
    baseline_risk  REAL NOT NULL,
    predicted_risk REAL NOT NULL,
    e_value        REAL,
    placebo_effect REAL,
    created_at     TEXT NOT NULL
);
```

---

## 3. Staged Dataset Connectors (`causaltwin/datasets/`)

Aligned with the staged adoption plan in [`dataset.md`](../dataset.md) and the errata in [`RESEARCH/FACT_CHECK_AUDIT.md`](../RESEARCH/FACT_CHECK_AUDIT.md):

| Stage | Dataset / Source | Schema & Domain Mapping | Integration Mechanism |
|---|---|---|---|
| **Stage 1 (v1 Core)** | **Synthetic SCM Sandbox** (`benchmark_data.py`) | `Actuator_X`, `Feed_Rate`, `Machine_Temp`, `Symptom_Z`, `Failure_Risk` + discrete events | Built-in deterministic generator; auto-seeded into DuckDB/SQLite on startup. |
| **Stage 2 (v1 Loader)** | **Tennessee Eastman Process (TEP)** | **53 channels** (`XMEAS 1–41` continuous + `XMV 1–12` manipulated valves, noting `XMV(12)` agitator speed may be constant) | CSV/Parquet loader (`causaltwin/datasets/tep_loader.py`) mapping `XMV` → controllable actuators and `XMEAS` → states/symptoms. |
| **Stage 3 (v1 Loader)** | **NASA C-MAPSS** (Turbofan Degradation) | 21 continuous sensor channels + operational settings + Remaining Useful Life (RUL) hazard | CSV loader (`causaltwin/datasets/cmapss_loader.py`) converting RUL to failure probability hazard. |
| **Stage 4 (v1 Loader)** | **SWaT (Secure Water Treatment)** | 51 continuous sensors & discrete actuators (11-day split: 7 days normal + 4 days attack) | CSV loader (`causaltwin/datasets/swat_loader.py`) with tag-to-tier mapping (P1–P6 stages). |
| **Stage 5 (UI Upload)** | **Custom CSV / JSON Upload** | User-supplied time-series + column role mapping (`actuator`, `state`, `symptom`, `failure`) | `POST /api/runs/upload` endpoint + UI modal in `RunControls`. |

---

## 4. API & Frontend Integration Points
- **Backend (`backend/routers/telemetry.py`):**
  - `GET /api/datasets` — lists available built-in & uploaded datasets (`synthetic`, `tep`, `cmapss`, `swat`) with channel metadata.
  - `POST /api/runs/load` — loads a selected dataset/scenario into DuckDB + SQLite and returns `run_id`.
  - `POST /api/runs/upload` — ingests user CSV/JSON telemetry into DuckDB + SQLite.
- **Frontend (`frontend/src/components/RunControls.tsx`):**
  - Dataset & Scenario dropdown in the top header bar (matching `reference_design.png`), plus an **"Upload CSV"** button so users can switch between Synthetic Valve Stiction, TEP Faults, C-MAPSS, SWaT, or their own data.

---

## 5. Verification Plan
- **DuckDB & SQLite Tests:** Verify schema creation, bulk telemetry insertion (>10,000 rows in <200ms), windowed queries, and audit log persistence in `tests/test_backend_db.py`.
- **Dataset Loader Tests:** Verify each loader (`tep`, `cmapss`, `swat`) on lightweight fixture CSVs in `tests/fixtures/`, ensuring controllable vs. symptom metadata and strict non-NaN output.
