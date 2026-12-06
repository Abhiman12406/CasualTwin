# CausalTwin: Continuous Causal Digital Twin AI Engine

**Discovers why a system is failing, simulates counterfactual interventions, and prescribes minimal actionable recourse.**

| Resource | Live Link |
| :--- | :--- |
| **Live Web App (Vercel)** | [https://casual-twin-lake.vercel.app](https://casual-twin-lake.vercel.app) |
| **Backend API (Render)** | [https://causaltwin-api-ot1p.onrender.com](https://causaltwin-api-ot1p.onrender.com) |
| **API Health Check** | [https://causaltwin-api-ot1p.onrender.com/api/health](https://causaltwin-api-ot1p.onrender.com/api/health) |
| **API Docs (Swagger)** | [https://causaltwin-api-ot1p.onrender.com/docs](https://causaltwin-api-ot1p.onrender.com/docs) |

---

## 1. Problem Statement

Conventional AI and predictive-maintenance systems operate on **Pearl's Level 1 (Association / Correlation: $P(Y \mid X)$)**. In complex manufacturing, energy, aerospace, water-treatment, and cloud environments, dozens of sensors and alerts spike together as a fault develops. A correlation-based model can predict *that* a failure is likely, but cannot distinguish between:

- **"Sensor Z is correlated with the failure"** *(a downstream symptom)*, and
- **"Adjusting Actuator X will actually prevent the failure"** *(an upstream controllable root cause)*.

| Paradigm | Question Answered | Outcome During an Incident |
| :--- | :--- | :--- |
| **Level 1: Association** | *What is correlated with failure?* | Flags downstream symptoms (`Symptom_Z`); intervening yields **0.0% recovery**. |
| **Level 2: Intervention** | *What happens if we set $\text{do}(X = x)$?* | Isolates true causal levers (`Actuator_X`); quantifies actual risk reduction. |
| **Level 3: Counterfactual** | *What is the smallest fix to stay safe?* | Prescribes minimal actuator shift without unnecessary system shutdowns. |

---

## 2. Proposed Solution

**CausalTwin** is a full-stack Causal Digital Twin platform that continuously constructs, updates, and audits a causal representation of a dynamic system across six stages:

1. **Dual-Stream Ingestion ([`causaltwin/ingestion.py`](causaltwin/ingestion.py)):** Synchronizes continuous multivariate sensor telemetry with asynchronous discrete event logs using decaying **Hawkes intensity kernels**.
2. **Tier-Constrained Dynamic Causal Discovery ([`causaltwin/discovery.py`](causaltwin/discovery.py)):** Learns time-lagged Directed Acyclic Graphs (DAGs) under domain tier constraints (`actuator -> state -> symptom -> failure`) so downstream symptoms cannot masquerade as root causes.
3. **Structural Causal Model & Graphical Surgery ([`causaltwin/scm.py`](causaltwin/scm.py)):** Fits SCMs (`neural` MLPs for compact systems and fast `native` ridge regression for 50+ channel industrial plants) and executes `do(X = x)` via `DoEngine` by severing incoming edges to the intervened variable.
4. **Monte Carlo What-If Simulator ([`causaltwin/simulator.py`](causaltwin/simulator.py)):** Rolls out multi-horizon forward trajectories (50-200 stochastic paths over 15-80 steps) with P10-P90 uncertainty envelopes.
5. **Minimal Actionable Recourse ([`causaltwin/recommender.py`](causaltwin/recommender.py)):** Searches controllable actuators for the smallest percentage adjustment that brings peak failure risk below the operator's safety threshold (e.g., 20%).
6. **Confidence & Refutation Layer ([`causaltwin/explanation.py`](causaltwin/explanation.py)):** Automatically runs **placebo-treatment** and **confounder-sensitivity** falsification tests and generates plain-language diagnostic explanations.

---

## 3. Architecture

### Detailed Component & Data-Flow Topology

```mermaid
flowchart TB
    subgraph VERCEL["Frontend Command Center (Vercel -- Next.js 16 / React 19)"]
        direction TB
        UI["UI Views & Panels (page.tsx)<br/>RunControls | KpiStrip | CausalGraphView | WhatIfLab<br/>TelemetryChart | CorrelationChart | RecoursePanel | CsvUploadModal"]
        HOOK["Session State Hook<br/>(hooks/useCausalTwinSession.ts)"]
        CLIENT["Typed REST & WS Client<br/>(lib/api.ts + lib/dagLayout.ts)"]
        UI <--> HOOK <--> CLIENT
    end

    subgraph RENDER["Backend API & Causal Engine (Render -- FastAPI / Uvicorn)"]
        direction TB
        MW["FastAPI App (backend/main.py)<br/>CORSMiddleware | Security Headers | Exception Handler"]
        ROUTERS["API Routers (backend/routers/)<br/>telemetry.py (/api/runs, /ws/stream) | causal.py (/api/discover, /api/graph)<br/>simulate.py (/api/simulate) | recommend.py (/api/recommend, /api/explain)"]
        SVC["Orchestration & In-Memory Cache<br/>(backend/service.py -- CausalTwinService)"]

        subgraph ENGINE["CausalTwin AI Engine (causaltwin/)"]
            direction LR
            DS["datasets.py<br/>(Synthetic, TEP,<br/>C-MAPSS, SWaT)"] --> ING["ingestion.py<br/>(Hawkes Kernel<br/>Dual-Stream Sync)"]
            ING --> DISC["discovery.py<br/>(Time-Lagged DAG<br/>+ Tier Constraints)"]
            DISC --> SCM["scm.py<br/>(Neural/Ridge SCM<br/>+ DoEngine Surgery)"]
            SCM --> SIM["simulator.py<br/>(Monte Carlo<br/>What-If Rollouts)"]
            SCM --> REC["recommender.py<br/>(Minimal Actuator<br/>Recourse Search)"]
            SCM --> EXP["explanation.py<br/>(Placebo & Confounder<br/>Refutation Audits)"]
        end

        subgraph STORAGE["Dual Persistence Layer (backend/db.py -- DatabaseManager)"]
            direction LR
            DUCK["DuckDB<br/>telemetry_points & discrete_events"]
            SQLITE["SQLite<br/>runs, causal_graphs & audits"]
        end

        MW --> ROUTERS --> SVC
        SVC <--> ENGINE
        SVC <--> DUCK
        SVC <--> SQLITE
    end

    CLIENT <-->|"HTTPS JSON + Multipart Upload"| MW
    CLIENT <-->|"WSS Live Telemetry Stream"| MW
```

### How Components Are Attached

1. **Frontend UI -> Session Hook -> API Client (`frontend/src/`):**
   - `app/page.tsx` composes the 6 dashboard views and passes user actions (switching datasets, dragging the What-If `delta%` slider, triggering recourse, or starting WebSocket replay) into `hooks/useCausalTwinSession.ts`.
   - `useCausalTwinSession.ts` coordinates parallel hydration (`getHealth`, `listDatasets`, `listRuns`, `getTelemetry`, `getGraph`, `simulate`, `recommend`, `explain`) and delegates all network calls to `lib/api.ts`.
   - `lib/api.ts` attaches `NEXT_PUBLIC_API_BASE_URL` for REST requests and automatically upgrades `https://` to `wss://` (or uses `NEXT_PUBLIC_WS_BASE_URL`) for `/ws/stream/{run_id}`.

2. **Edge Middleware -> Routers -> Service (`backend/`):**
   - `backend/main.py` wraps all routes in `CORSMiddleware` (validating `CAUSALTWIN_CORS_ORIGINS` and `CAUSALTWIN_CORS_ORIGIN_REGEX`), injects security headers (`X-Frame-Options`, `X-Content-Type-Options`, `CSP`), and registers a global exception handler so even unexpected `500` responses preserve CORS headers.
   - `backend/dependencies.py` injects the singleton `CausalTwinService` (initialized in FastAPI `lifespan`) into the 4 modular routers under `backend/routers/`.
   - `CausalTwinService` (`backend/service.py`) caches synchronized run artifacts (`_RunArtifacts`) in memory under a thread lock (`RLock`) so repeated simulations and recourse queries execute without re-reading raw telemetry from disk.

3. **Service -> Dual Database Layer (`backend/db.py`):**
   - **DuckDB** stores high-volume wide/melted time-series (`telemetry_points`) and discrete point-process logs (`discrete_events`) using bulk DataFrame view inserts.
   - **SQLite** stores lightweight relational metadata (`runs`, `node_metadata`), serialized discovered DAGs/edges, and refutation audit results.

4. **Service -> CausalTwin AI Pipeline (`causaltwin/`):**
   - **Ingest:** `datasets.py` (or uploaded CSV/JSON) feeds `ingestion.py`, which aligns continuous sensors and Hawkes-decayed event intensities into a unified state table.
   - **Discover & Fit:** `discovery.py` builds a tier-constrained, time-lagged DAG; `scm.py` fits node equations (`neural` MLP for `<= 15` nodes, `native` ridge regression for `> 15` nodes) and exposes `DoEngine` for graphical surgery.
   - **Simulate, Prescribe & Audit:** `simulator.py`, `recommender.py`, and `explanation.py` all consume the fitted `StructuralCausalModel` to run counterfactual rollouts, find the minimal actuator fix, and verify causal robustness via placebo and confounder tests.

### API Surface (`backend/routers/`)

| Endpoint | Method | Purpose |
| :--- | :--- | :--- |
| `/api/health` | `GET` | Service, DuckDB, and SQLite health check |
| `/api/datasets` | `GET` | List built-in dataset connectors and channel metadata |
| `/api/runs` | `GET` | List persisted telemetry runs |
| `/api/runs/benchmark` | `POST` | Generate and persist a synthetic benchmark run |
| `/api/runs/load` | `POST` | Load Synthetic, TEP, C-MAPSS, or SWaT datasets |
| `/api/runs/upload` | `POST` | Ingest custom CSV or JSON telemetry with column role mapping |
| `/api/discover` | `POST` | Run dynamic DAG discovery, SCM fitting, and Level 1 vs. Level 2 scoring |
| `/api/simulate` | `POST` | Execute Monte Carlo counterfactual what-if rollouts |
| `/api/recommend` | `POST` | Compute Pareto-minimal actionable recourse on controllable actuators |
| `/api/explain` | `POST` | Run placebo-treatment and confounder-sensitivity refutation audits |
| `/ws/stream/{run_id}` | `WS` | Live frame-by-frame telemetry and event replay stream |

### Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Causal AI & Scientific Python** | Python 3.11+, NumPy, SciPy, Pandas, scikit-learn, NetworkX, Matplotlib *(optional: DoWhy, Tigramite, PyTorch)* |
| **Backend & Storage** | FastAPI, Uvicorn, Pydantic v2, pydantic-settings, DuckDB, SQLite, WebSockets |
| **Frontend Command Center** | Next.js 16 (App Router, Turbopack), React 19, TypeScript, Tailwind CSS v4, Recharts, Lucide React |
| **Quality & Testing** | pytest, pytest-cov, httpx, Ruff, Vitest, Testing Library, ESLint |
| **Infrastructure & Hosting** | Docker, Docker Compose, Vercel (Frontend), Render (Backend) |

### Supported Datasets

| Dataset | Domain | Key Capability |
| :--- | :--- | :--- |
| **Synthetic SCM Sandbox** | Valve stiction & cyber-physical control | Known ground-truth DAG for Level 1 vs. Level 2 benchmarking |
| **Tennessee Eastman Process (TEP)** | Chemical plant (55 channels) | High-dimensional industrial fault scenarios (`idv4_cooling_water`, `idv1_feed_ratio`) |
| **NASA C-MAPSS Turbofan** | Aerospace propulsion (`FD001_turbofan`) | Sensor degradation and remaining-useful-life risk modeling |
| **SWaT Water Treatment** | Cyber-physical infrastructure | Tank overflow attack (`p1_tank_overflow_attack`) causal isolation |
| **Custom CSV / JSON Upload** | User-supplied telemetry | Interactive upload with custom target variable and column roles |

---

## 4. Impact and Benefits

### Level 1 Correlation vs. Level 2 Intervention Benchmark (`valve_stiction`)

| Variable | Role | Level 1 Correlation | Level 2 Interventional Risk Reduction | Actionable? |
| :--- | :--- | :--- | :--- | :--- |
| **`Actuator_X`** | Controllable Actuator | `+0.734` | **+53.4%** | **Yes -- True Root Cause** |
| **`Symptom_Z`** | Read-Only Symptom | `+0.567` | **0.0%** | **No -- Spurious Correlate** |

- **Eliminates wasted interventions:** Operators stop chasing downstream alarms and vibrations that have zero causal leverage on failure risk.
- **Minimizes operational disruption:** Prescribes the smallest actuator adjustment (e.g., `-32%` on `Actuator_X` to drop failure risk to `18.9%`, below the `20%` safety limit) instead of costly full-line shutdowns.
- **Verifiable operator trust:** Every recommendation is paired with automated placebo-treatment and confounder-sensitivity refutation audits.
- **Interactive multi-domain scale:** Adaptive SCM selection (`neural` for compact systems, `native` ridge regression for 50+ channel plants) delivers sub-3-second discovery even on 55-variable TEP runs.

---

## 5. Deployment

### Local Development

**Backend:**
```bash
pip install -e ".[dev]"
uvicorn backend.main:app --reload --port 8000
```

**Frontend:**
```bash
cd frontend
npm ci
npm run dev
```

**Full Stack via Docker Compose:**
```bash
docker compose up --build
```

### Production: Frontend on Vercel + Backend on Render

1. **Backend on Render ([`render.yaml`](render.yaml)):**
   - Deploy from the repository root using `render.yaml` (service `causaltwin-api`, health check `/api/health`).
   - Configure environment variables in Render:

| Variable | Example Value | Description |
| :--- | :--- | :--- |
| `CAUSALTWIN_CORS_ORIGINS` | `["https://casual-twin-lake.vercel.app"]` | JSON array or comma-separated allowed origins |
| `CAUSALTWIN_CORS_ORIGIN_REGEX` | `^https://casual-twin-lake(-[a-z0-9-]+)?\.vercel\.app$` | Optional regex for Vercel preview URLs |
| `CAUSALTWIN_SEED_DEFAULT_RUN` | `true` | Seeds `demo-valve-stiction` on startup |

2. **Frontend on Vercel ([`frontend/vercel.json`](frontend/vercel.json)):**
   - Import the repository in Vercel and set **Root Directory** to `frontend`.
   - Configure environment variables in Vercel:

| Variable | Example Value | Description |
| :--- | :--- | :--- |
| `NEXT_PUBLIC_API_BASE_URL` | `https://causaltwin-api-ot1p.onrender.com` | Deployed Render backend HTTPS URL |
| `NEXT_PUBLIC_WS_BASE_URL` | `wss://causaltwin-api-ot1p.onrender.com` | Optional (`wss://` is derived automatically if omitted) |
