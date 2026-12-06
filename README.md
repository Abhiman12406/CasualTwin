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

### System Topology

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
