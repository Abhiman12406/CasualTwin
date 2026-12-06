# CausalTwin™ — Continuous Causal Digital Twin AI Engine

> **Live Frontend (Vercel):** `https://casual-twin-lake.vercel.app`  
> **Backend API (Render):** `https://causaltwin-api-ot1p.onrender.com`

---

## 1. Problem Statement

Most AI and predictive-maintenance systems operate at **Pearl's Level 1 (Association / Observation: $P(Y \mid X)$)**. In complex cyber-physical, manufacturing, energy, and cloud environments, dozens of sensors and alerts change simultaneously when a fault develops. Conventional ML models can predict *that* a failure is likely, but cannot reliably distinguish between:

- **"Sensor Z is correlated with the failure"** *(a downstream symptom)*, and
- **"Changing Actuator X would actually prevent the failure"** *(an upstream controllable root cause)*.

Intervening on a correlated symptom produces **0% system recovery** and wastes critical response time.

---

## 2. Proposed Solution

**CausalTwin™** elevates digital twins from correlation-based monitoring to **Pearl's Level 2 (Intervention: $P(Y \mid \text{do}(X = x))$)** and **Level 3 (Counterfactuals)**. It continuously builds and updates a causal representation of a dynamic system:

1. **Dual-Stream Ingestion (`causaltwin/ingestion.py`):** Synchronizes continuous multivariate sensor telemetry with asynchronous discrete event logs using decaying **Hawkes intensity kernels**.
2. **Tier-Constrained Dynamic Causal Discovery (`causaltwin/discovery.py`):** Discovers time-lagged Directed Acyclic Graphs (DAGs) under domain tier constraints (`actuator → state → symptom → failure`) so downstream symptoms cannot masquerade as root causes.
3. **Structural Causal Model & Graphical Surgery (`causaltwin/scm.py`):** Fits SCMs (`neural` MLPs for compact systems, fast `native` ridge regression for 50+ channel industrial plants) and executes `do(X = x)` via `DoEngine` by severing incoming edges to the intervened variable.
4. **Monte Carlo What-If Simulator (`causaltwin/simulator.py`):** Simulates multi-horizon forward trajectories (50–200 stochastic paths) under candidate interventions with confidence envelopes.
5. **Minimal Actionable Recourse (`causaltwin/recommender.py`):** Searches controllable actuators for the smallest $\Delta\%$ adjustment that brings peak failure risk below the target safety threshold (e.g., 20%).
6. **Confidence & Refutation Layer (`causaltwin/explanation.py`):** Validates every causal recommendation using automated **placebo-treatment** and **confounder-sensitivity** falsification tests.

---

## 3. Architecture

```mermaid
flowchart LR
    UI["Next.js 16 Command Center<br/>(Vercel: React 19, Recharts, Tailwind CSS)"]
    API["FastAPI + Uvicorn<br/>(Render: REST + WebSocket /ws/stream)"]
    ENGINE["CausalTwin Engine<br/>(Discovery, SCM do-Calculus, Simulator, Recourse, Audit)"]
    DUCK["DuckDB<br/>(Telemetry Points & Events)"]
    SQLITE["SQLite<br/>(Runs, DAGs & Audits)"]

    UI <-->|"HTTPS REST + WSS"| API
    API <--> ENGINE
    API <--> DUCK
    API <--> SQLITE
```

### Key Components & Tech Stack
- **Causal AI Engine (`causaltwin/`):** Python 3.11+, NumPy, SciPy, Pandas, scikit-learn, NetworkX, Matplotlib (optional `dowhy`, `tigramite`, `torch`).
- **Backend & Persistence (`backend/`):** FastAPI, Uvicorn, Pydantic v2 / `pydantic-settings`, **DuckDB** (columnar telemetry), **SQLite** (metadata & causal graphs), WebSockets.
- **Frontend (`frontend/`):** Next.js 16 (App Router, Turbopack), React 19, TypeScript, Tailwind CSS v4, Recharts, Lucide React.
- **Supported Datasets:** Built-in connectors for **Synthetic SCM Sandbox**, **Tennessee Eastman Process (TEP)**, **NASA C-MAPSS Turbofan**, **SWaT Water Treatment**, plus **custom CSV/JSON upload**.

---

## 4. Impact and Benefits

- **Separates Root Cause from Symptoms:** Benchmarks *Observational Correlation $|r|$* against *Interventional Risk Reduction* side-by-side (e.g., in the valve-stiction scenario, `Actuator_X` achieves **+53.4%** interventional risk reduction while `Symptom_Z` yields **0.0%** despite high correlation).
- **Minimal Operational Disruption:** Recommends the smallest actuator change needed to restore safety (e.g., `-32%` on `Actuator_X` to drop failure risk below `20%`) instead of costly full-system shutdowns.
- **Verifiable Operator Trust:** Automated placebo and confounder-sensitivity audits guard against spurious recommendations before operators take action.
- **Scales Across Domains:** Sub-3-second discovery on 50+ channel industrial plants (TEP) as well as compact cyber-physical twins and custom uploaded telemetry.

---

## 5. Deployment

### Local Development
```bash
# Backend
pip install -e ".[dev]"
uvicorn backend.main:app --reload --port 8000

# Frontend (in frontend/)
npm ci
npm run dev
```
Or run both services locally with Docker:
```bash
docker compose up --build
```

### Production: Frontend on Vercel + Backend on Render

1. **Backend on Render ([`render.yaml`](render.yaml)):**
   - Deploy from the repository root using `render.yaml` (`causaltwin-api`, health check `/api/health`).
   - Set environment variables in Render:
     - `CAUSALTWIN_CORS_ORIGINS`: JSON array or comma-separated list of allowed frontend origins, e.g. `["https://casual-twin-lake.vercel.app"]`.
     - `CAUSALTWIN_CORS_ORIGIN_REGEX` *(optional)*: Regex for Vercel preview URLs, e.g. `^https://casual-twin-lake(-[a-z0-9-]+)?\.vercel\.app$`.
     - `CAUSALTWIN_SEED_DEFAULT_RUN`: `true` (seeds `demo-valve-stiction` on startup).

2. **Frontend on Vercel ([`frontend/vercel.json`](frontend/vercel.json)):**
   - Import the repository in Vercel and set **Root Directory** to `frontend`.
   - Set environment variables in Vercel:
     - `NEXT_PUBLIC_API_BASE_URL`: Your Render backend `https://...onrender.com` URL.
     - `NEXT_PUBLIC_WS_BASE_URL` *(optional)*: Derived automatically as `wss://...` from `NEXT_PUBLIC_API_BASE_URL` if omitted.
